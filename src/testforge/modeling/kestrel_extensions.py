"""MOBIUS-inspired frozen-core isolated extensions for `Kestrel` / `Herb-150M/380M`.

Guarantees zero destructive cross-task interference by:
  1. Computing a deterministic SHA-256 `core_fingerprint` over all non-adapter
     core parameters (names, shapes, dtypes, and raw bytes).
  2. Wrapping target attention projections with `TaskLoRALinear` (reusing
     `testforge.modeling.span_head`) so `task_lora_context(None)` runs plain
     `F.linear(x, weight, bias)` -> bit-exact `0.0` core diff.
  3. Providing an `O(L)` cosine `LinearWordPointerHead` + hysteresis run
     decoder (`start_threshold=0.5`, `continue_threshold=0.4`) so long
     documents (`L=8192+`) avoid `O(L^2)` span pair matrices.
  4. Validating `core_fingerprint` strictly on `load_extension_bundle(...)`
     and raising `ValueError` on any mismatch.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from testforge.modeling.span_head import (
    TaskLoRALinear,
    load_flat_safetensors,
    save_flat_safetensors,
    task_lora_context,
    wrap_linears_with_task_lora,
)

__all__ = [
    "ExtensionSpec",
    "KestrelExtensionManager",
    "LinearWordPointerHead",
    "compute_core_fingerprint",
    "decode_hysteresis_runs",
    "is_extension_param_name",
    "load_extension_bundle",
    "save_extension_bundle",
]


def is_extension_param_name(name: str) -> bool:
    """Return True for LoRA adapter or extension-head parameter names."""
    return (
        ".lora_A." in name
        or ".lora_B." in name
        or name.startswith(("lora_A.", "lora_B.", "extension_heads."))
    )


def compute_core_fingerprint(model: nn.Module) -> str:
    """Compute a deterministic SHA-256 digest of all non-adapter core parameters.

    Identical before and after `wrap_linears_with_task_lora(...)` because
    `TaskLoRALinear` preserves the base `weight`/`bias` parameter names and
    only adds `.lora_A.<adapter>` / `.lora_B.<adapter>`.
    """
    h = hashlib.sha256()
    items = sorted(
        ((n, p) for n, p in model.named_parameters() if not is_extension_param_name(n)),
        key=lambda kv: kv[0],
    )
    for name, param in items:
        t = param.detach().cpu().contiguous()
        meta = f"{name}|{tuple(t.shape)}|{t.dtype}|".encode("utf-8")
        h.update(meta)
        if t.numel() > 0:
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class LinearWordPointerHead(nn.Module):
    """`O(L)` low-rank cosine word-pointer head (no `O(L^2)` pair matrix).

    Projects each token representation `h_i` and a query representation `q`
    (either supplied explicitly or a learned prototype vector) into a shared
    `rank`-dimensional unit sphere, emitting per-token logits:
        `logit_i = exp(log_scale) * cos(W_tok h_i, W_q q) + bias`
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        rank: int = 256,
        init_scale: float = 10.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be > 0, got {rank}")
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.tok_proj = nn.Linear(self.hidden_size, self.rank, bias=False)
        self.query_proj = nn.Linear(self.hidden_size, self.rank, bias=False)
        self.default_query = nn.Parameter(torch.randn(1, self.rank) * 0.02)
        self.log_scale = nn.Parameter(torch.tensor(float(torch.log(torch.tensor(max(init_scale, 1e-4)))), dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.dropout = nn.Dropout(float(dropout)) if dropout > 0.0 else nn.Identity()

    def forward(
        self,
        hidden_states: torch.Tensor,  # [B, L, H] or [L, H]
        query: torch.Tensor | None = None,  # [B, H], [H], or None
        *,
        token_mask: torch.Tensor | None = None,  # [B, L] or [L] bool
    ) -> torch.Tensor:
        squeezed = hidden_states.ndim == 2
        h = hidden_states.unsqueeze(0) if squeezed else hidden_states
        bsz, seq_len, _ = h.shape

        # Compute in FP32 for cosine stability on long sequences.
        h_f = self.dropout(h).float()
        tok_v = F.normalize(F.linear(h_f, self.tok_proj.weight.float()), dim=-1)  # [B, L, R]

        if query is None:
            q_v = F.normalize(self.default_query.float(), dim=-1).expand(bsz, -1)  # [B, R]
        else:
            q_in = query.float()
            if q_in.ndim == 1:
                q_in = q_in.unsqueeze(0).expand(bsz, -1)
            q_v = F.normalize(F.linear(q_in, self.query_proj.weight.float()), dim=-1)  # [B, R]

        scale = self.log_scale.float().exp().clamp(min=1e-4, max=100.0)
        logits = torch.einsum("blr,br->bl", tok_v, q_v) * scale + self.bias.float()

        if token_mask is not None:
            m = token_mask.unsqueeze(0) if (squeezed and token_mask.ndim == 1) else token_mask
            logits = logits.masked_fill(~m.bool(), -1e4)

        return logits.squeeze(0) if squeezed else logits


def decode_hysteresis_runs(
    probs: Sequence[float] | torch.Tensor,
    *,
    start_threshold: float = 0.5,
    continue_threshold: float = 0.4,
    min_len: int = 1,
    token_offsets: Sequence[tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """Decode contiguous token spans with dual-threshold hysteresis.

    A run opens when `p[i] >= start_threshold` and stays open while
    `p[i] >= continue_threshold`. Closing happens at the first index strictly
    below `continue_threshold` (or end of sequence).
    """
    if continue_threshold > start_threshold:
        raise ValueError(
            f"continue_threshold ({continue_threshold}) must be <= start_threshold ({start_threshold})"
        )
    if isinstance(probs, torch.Tensor):
        vals = [float(x) for x in probs.detach().cpu().reshape(-1).tolist()]
    else:
        vals = [float(x) for x in probs]

    runs: list[dict[str, Any]] = []
    in_run = False
    start = 0
    for i, p in enumerate(vals):
        if not in_run:
            if p >= start_threshold:
                in_run = True
                start = i
        else:
            if p < continue_threshold:
                if (i - start) >= min_len:
                    seg = vals[start:i]
                    item: dict[str, Any] = {
                        "start": start,
                        "end": i,
                        "peak_score": max(seg),
                        "mean_score": sum(seg) / len(seg),
                    }
                    if token_offsets is not None:
                        item["char_start"] = int(token_offsets[start][0])
                        item["char_end"] = int(token_offsets[i - 1][1])
                    runs.append(item)
                in_run = False

    if in_run and (len(vals) - start) >= min_len:
        seg = vals[start:]
        item = {
            "start": start,
            "end": len(vals),
            "peak_score": max(seg),
            "mean_score": sum(seg) / len(seg),
        }
        if token_offsets is not None:
            item["char_start"] = int(token_offsets[start][0])
            item["char_end"] = int(token_offsets[len(vals) - 1][1])
        runs.append(item)

    return runs


@dataclass
class ExtensionSpec:
    """Metadata stored alongside an isolated extension safetensors bundle."""

    name: str
    adapter_name: str
    rank: int
    alpha: float
    core_fingerprint: str
    target_suffixes: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    head_type: str | None = None
    head_hidden_size: int | None = None
    head_rank: int = 256
    fork_tokens: int = 0
    start_threshold: float = 0.5
    continue_threshold: float = 0.4

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["target_suffixes"] = list(self.target_suffixes)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExtensionSpec":
        return cls(
            name=str(data["name"]),
            adapter_name=str(data.get("adapter_name", data["name"])),
            rank=int(data["rank"]),
            alpha=float(data["alpha"]),
            core_fingerprint=str(data["core_fingerprint"]),
            target_suffixes=tuple(str(x) for x in data.get("target_suffixes", ("q_proj", "k_proj", "v_proj", "o_proj"))),
            head_type=data.get("head_type"),
            head_hidden_size=int(data["head_hidden_size"]) if data.get("head_hidden_size") is not None else None,
            head_rank=int(data.get("head_rank", 256)),
            fork_tokens=int(data.get("fork_tokens", 0)),
            start_threshold=float(data.get("start_threshold", 0.5)),
            continue_threshold=float(data.get("continue_threshold", 0.4)),
        )


def _add_adapter_to_wrapped_linears(
    root: nn.Module,
    adapter_name: str,
    *,
    rank: int,
    alpha: float,
    target_suffixes: Sequence[str],
) -> list[str]:
    """Wrap matching `nn.Linear`s (if needed) and register `adapter_name` on all `TaskLoRALinear`s."""
    wrapped = wrap_linears_with_task_lora(
        root,
        target_suffixes=target_suffixes,
        adapter_names=(adapter_name,),
        rank=rank,
        alpha=alpha,
    )
    touched: list[str] = list(wrapped)
    for path, mod in root.named_modules():
        if isinstance(mod, TaskLoRALinear) and adapter_name not in mod.lora_A:
            if mod.rank != int(rank):
                raise ValueError(
                    f"Existing TaskLoRALinear at {path!r} has rank={mod.rank}, cannot register rank={rank}"
                )
            dev = mod.weight.device
            a = torch.empty(mod.rank, mod.in_features, device=dev, dtype=torch.float32)
            nn.init.kaiming_uniform_(a, a=5.0**0.5)
            mod.lora_A[adapter_name] = nn.Parameter(a)
            mod.lora_B[adapter_name] = nn.Parameter(
                torch.zeros(mod.out_features, mod.rank, device=dev, dtype=torch.float32)
            )
            mod.adapter_names = tuple(mod.lora_names if hasattr(mod, "lora_names") else (*mod.adapter_names, adapter_name))
            touched.append(path)
    return touched


class KestrelExtensionManager:
    """Manages frozen-core TaskLoRA adapters and `O(L)` word-pointer heads."""

    def __init__(
        self,
        core_model: nn.Module,
        *,
        target_root: nn.Module | None = None,
        target_suffixes: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
        freeze_core: bool = True,
    ) -> None:
        self.core_model = core_model
        self.target_root = target_root if target_root is not None else getattr(core_model, "encoder", core_model)
        self.target_suffixes = tuple(target_suffixes)
        self.core_fingerprint = compute_core_fingerprint(core_model)
        self.specs: dict[str, ExtensionSpec] = {}
        self.heads: nn.ModuleDict = nn.ModuleDict()
        self.wrapped_paths: list[str] = []
        if freeze_core:
            self.freeze_core()

    def freeze_core(self) -> None:
        """Freeze every non-extension parameter in `core_model`."""
        for name, param in self.core_model.named_parameters():
            if not is_extension_param_name(name):
                param.requires_grad = False

    def verify_core_intact(self) -> None:
        """Raise `RuntimeError` if any non-adapter core weight mutated."""
        now = compute_core_fingerprint(self.core_model)
        if now != self.core_fingerprint:
            raise RuntimeError(
                f"Core fingerprint mutated! expected={self.core_fingerprint[:12]} got={now[:12]}"
            )

    def register_extension(
        self,
        name: str,
        *,
        rank: int = 16,
        alpha: float = 32.0,
        head_type: str | None = "word_pointer",
        head_hidden_size: int | None = None,
        head_rank: int = 256,
        fork_tokens: int = 0,
        start_threshold: float = 0.5,
        continue_threshold: float = 0.4,
    ) -> ExtensionSpec:
        """Register a named isolated LoRA adapter + optional `LinearWordPointerHead`."""
        if name in self.specs:
            raise ValueError(f"Extension {name!r} is already registered")
        touched = _add_adapter_to_wrapped_linears(
            self.target_root,
            name,
            rank=rank,
            alpha=alpha,
            target_suffixes=self.target_suffixes,
        )
        if not self.wrapped_paths:
            self.wrapped_paths = touched

        dev = next(self.target_root.parameters()).device
        resolved_hidden = head_hidden_size
        if head_type == "word_pointer":
            if resolved_hidden is None:
                cfg = getattr(self.core_model, "cfg", None) or getattr(self.core_model, "config", None)
                resolved_hidden = int(getattr(cfg, "hidden_size"))
            self.heads[name] = LinearWordPointerHead(resolved_hidden, rank=head_rank).to(device=dev)
        elif head_type is not None:
            raise ValueError(f"Unsupported head_type={head_type!r}")

        spec = ExtensionSpec(
            name=name,
            adapter_name=name,
            rank=int(rank),
            alpha=float(alpha),
            core_fingerprint=self.core_fingerprint,
            target_suffixes=self.target_suffixes,
            head_type=head_type,
            head_hidden_size=resolved_hidden,
            head_rank=int(head_rank),
            fork_tokens=int(fork_tokens),
            start_threshold=float(start_threshold),
            continue_threshold=float(continue_threshold),
        )
        self.specs[name] = spec
        self.freeze_core()
        return spec

    def extension_parameters(self, name: str) -> list[nn.Parameter]:
        """Return trainable parameters belonging strictly to extension `name`."""
        if name not in self.specs:
            raise KeyError(f"Unknown extension {name!r}")
        params: list[nn.Parameter] = []
        for mod in self.target_root.modules():
            if isinstance(mod, TaskLoRALinear) and name in mod.lora_A:
                params.append(mod.lora_A[name])
                params.append(mod.lora_B[name])
        if name in self.heads:
            params.extend(self.heads[name].parameters())
        return params

    @contextlib.contextmanager
    def extension_context(self, name: str | None) -> Iterator[None]:
        """Activate an extension adapter, or `None` for bit-exact core execution."""
        if name is not None and name not in self.specs:
            raise KeyError(f"Unknown extension {name!r}; registered={list(self.specs)}")
        with task_lora_context(name):
            yield

    def export_state_dict(self, name: str) -> dict[str, torch.Tensor]:
        """Collect all LoRA + head tensors strictly for extension `name`."""
        if name not in self.specs:
            raise KeyError(f"Unknown extension {name!r}")
        out: dict[str, torch.Tensor] = {}
        for path, mod in self.target_root.named_modules():
            if isinstance(mod, TaskLoRALinear) and name in mod.lora_A:
                prefix = f"adapter.{path}" if path else "adapter"
                out[f"{prefix}.lora_A"] = mod.lora_A[name].detach().cpu().contiguous()
                out[f"{prefix}.lora_B"] = mod.lora_B[name].detach().cpu().contiguous()
        if name in self.heads:
            for k, v in self.heads[name].state_dict().items():
                out[f"head.{k}"] = v.detach().cpu().contiguous()
        return out

    def load_state_dict(self, name: str, tensors: Mapping[str, torch.Tensor]) -> None:
        """Load adapter + head tensors into an already-registered extension."""
        if name not in self.specs:
            raise KeyError(f"Unknown extension {name!r}")
        mod_map = {path: mod for path, mod in self.target_root.named_modules() if isinstance(mod, TaskLoRALinear)}
        loaded_adapter = 0
        head_sd: dict[str, torch.Tensor] = {}
        for k, v in tensors.items():
            if k.startswith("adapter.") and k.endswith(".lora_A"):
                path = k[len("adapter.") : -len(".lora_A")]
                mod = mod_map[path]
                with torch.no_grad():
                    mod.lora_A[name].copy_(v.to(device=mod.lora_A[name].device, dtype=mod.lora_A[name].dtype))
                loaded_adapter += 1
            elif k.startswith("adapter.") and k.endswith(".lora_B"):
                path = k[len("adapter.") : -len(".lora_B")]
                mod = mod_map[path]
                with torch.no_grad():
                    mod.lora_B[name].copy_(v.to(device=mod.lora_B[name].device, dtype=mod.lora_B[name].dtype))
            elif k.startswith("head."):
                head_sd[k[len("head.") :]] = v
        if loaded_adapter == 0 and any(k.startswith("adapter.") for k in tensors):
            raise RuntimeError(f"No adapter tensors loaded for extension {name!r}")
        if name in self.heads and head_sd:
            self.heads[name].load_state_dict(head_sd, strict=True)

    def save_bundle(self, name: str, out_dir: str | Path) -> Path:
        """Save `extension.json` + `extension.safetensors` for one extension."""
        return save_extension_bundle(self, name, out_dir)

    def load_bundle(self, ext_dir: str | Path) -> ExtensionSpec:
        """Load and fingerprint-verify an extension bundle onto this manager."""
        return load_extension_bundle(self, ext_dir)


def save_extension_bundle(manager: KestrelExtensionManager, name: str, out_dir: str | Path) -> Path:
    """Persist an isolated extension's metadata + safetensors bundle."""
    spec = manager.specs[name]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors = manager.export_state_dict(name)
    save_flat_safetensors(tensors, out / "extension.safetensors")
    (out / "extension.json").write_text(json.dumps(spec.to_dict(), indent=2) + "\n", encoding="utf-8")
    return out


def load_extension_bundle(manager: KestrelExtensionManager, ext_dir: str | Path) -> ExtensionSpec:
    """Load an extension bundle after strictly verifying `core_fingerprint`."""
    p = Path(ext_dir)
    spec = ExtensionSpec.from_dict(json.loads((p / "extension.json").read_text(encoding="utf-8")))
    current_fp = compute_core_fingerprint(manager.core_model)
    if spec.core_fingerprint != current_fp:
        raise ValueError(
            f"Extension {spec.name!r} core_fingerprint mismatch: "
            f"bundle={spec.core_fingerprint[:12]} != model={current_fp[:12]}"
        )
    if spec.name not in manager.specs:
        manager.register_extension(
            spec.name,
            rank=spec.rank,
            alpha=spec.alpha,
            head_type=spec.head_type,
            head_hidden_size=spec.head_hidden_size,
            head_rank=spec.head_rank,
            fork_tokens=spec.fork_tokens,
            start_threshold=spec.start_threshold,
            continue_threshold=spec.continue_threshold,
        )
    tensors = load_flat_safetensors(p / "extension.safetensors")
    manager.load_state_dict(spec.name, tensors)
    return spec
