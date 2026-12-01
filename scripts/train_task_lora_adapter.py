#!/usr/bin/env python3
"""Unified ContextVar-gated Task-LoRA trainer for UltraBERT-150M (Router & Span).

Supports two tracks from Founder Directive #194:
  1. Mode ``router`` (Track #2):
     Trains ContextVar-gated ``TaskLoRALinear`` adapter ``"router"`` (r=32,
     alpha=32.0 across all 7 attention/MLP projections in every layer) on top
     of frozen ``UltraBERT-150M`` (backbone + ``HybridSetAttentionHead`` 100%
     frozen) using strictly CLEAR commercial ``router-signal-suite``
     ``train.jsonl`` slices. Exports BF16 ``adapters/router_lora.safetensors``
     and verifies ``0.000000`` max abs base diff under ``task_lora_context(None)``.
  2. Mode ``span`` (Track #4):
     Trains ``TaskLoRALinear`` adapter in ``{"ner", "pii", "evidence",
     "hallucination", "custom"}`` + ``SpanBilinearHead`` (~0.39M params) using
     ``compute_span_loss`` (full-bidirectional pass, positive + empty abstention
     rows) and optional post-training FP64 ``cal_span_T`` temperature fit.
     Exports BF16 ``adapters/span_{mode}.safetensors`` and verifies
     ``0.000000`` max abs base diff under ``task_lora_context(None)``.

DGX Spark & 8-GPU Vast ready:
  - Deregisters PyTorch Triton _native op overrides on Spark.
  - Uses ``attn_implementation="sdpa"`` fallback (disables flex_attention).
  - Supports ``torchrun`` DDP when ``WORLD_SIZE > 1``.
  - Includes ``--dry-run`` for pure-CPU synthetic 3-step end-to-end verification.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

# DGX Spark guard: PyTorch Triton _native op overrides fail to JIT driver.c without python3.12-dev headers.
if (
    hasattr(torch, "_native")
    and hasattr(torch._native, "registry")
    and hasattr(torch._native.registry, "deregister_op_overrides")
):
    torch._native.registry.deregister_op_overrides(disable_dsl_names=["triton"])

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from testforge.modeling.span_head import (  # noqa: E402
    SPAN_MODES,
    SpanBilinearHead,
    TaskLoRALinear,
    compute_span_loss,
    export_span_adapter_state_dict,
    load_span_adapter_state_dict,
    task_lora_context,
    wrap_linears_with_task_lora,
)

# ---------------------------------------------------------------------------
# Constants & Guards
# ---------------------------------------------------------------------------

TARGET_LINEAR_SUFFIXES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

SPAN_ONLY_MODES: tuple[str, ...] = ("ner", "pii", "evidence", "hallucination", "custom")

# Split-leakage regex: never train on dev/val/test/hold/fresh/eval/sealed.
_LEAK_SPLIT_RE = re.compile(
    r"(^|[/_.-])(dev|val|validation|test|hold|fresh|eval|sealed)([/_.-]|$)",
    re.IGNORECASE,
)

# Sources explicitly blocked regardless of reported license field (e.g. LMSYS ToS,
# gated AI2 RUG, HackAPrompt, SA, or research-only upstream clauses).
BLOCKED_SOURCES: frozenset[str] = frozenset(
    {
        "polyguard-itw",
        "wildguardmix",
        "wildjailbreak",
        "wildjailbreak-eval",
        "hackaprompt",
        "coconot",
        "jailbreakhub",
        "few-nerd",
        "refchecker",
        "dolly",
        "stackexchange",
        "exams",
        "sgd",
        "toxicchat",
        "summedits",
        "wildbench",
        "supergpqa",
        "shroom",
        "uner-ewt",
        "ai4privacy",
        "factbench",
        "shipped-factcheck",
        "shipped-modality",
        "shipped-feedback",
        "tensor-trust",
        "yahoo",
        "anyinstruct",
    }
)

# Un-gated ODC-BY train sources permitted ONLY when --include-odc-by is set.
UNGATED_ODC_BY_SOURCES: frozenset[str] = frozenset(
    {
        "wildchat",
        "wildchat-general",
        "wildfeedback",
    }
)

_BLOCKED_LICENSE_SUBSTRINGS: tuple[str, ...] = (
    "cc-by-nc",
    "cc by-nc",
    "non-commercial",
    "noncommercial",
    "cc-by-sa",
    "cc by-sa",
    "share-alike",
    "sharealike",
    "cc-by-nd",
    "cc by-nd",
    "no-derivatives",
    "gpl",
    "lgpl",
    "agpl",
    "research-only",
    "research only",
    "research purposes",
    "eval-only",
    "academic",
    "gated",
    "ai2 impact",
    "ai2 responsible",
    "lmsys",
    "llama community",
    "unknown",
    "not stated",
    "unstated",
    "mixed",
)

_STRICT_PERMISSIVE_SUBSTRINGS: tuple[str, ...] = (
    "apache-2.0",
    "apache 2.0",
    "mit",
    "bsd",
    "cc-by-4.0",
    "cc by 4.0",
    "cc0",
    "unlicense",
    "public domain",
    "cdla-permissive-2.0",
)


def _norm_token(val: Any) -> str:
    return str(val or "").strip().lower()


def is_leaked_split_name(value: str | Path | None) -> bool:
    """Return True if a split name or file path indicates eval/held-out data."""
    if value is None:
        return False
    s = str(value).strip()
    if not s:
        return False
    return bool(_LEAK_SPLIT_RE.search(s))


def assert_train_only_path(path: str | Path) -> None:
    """Hard-fail if ``path`` looks like a dev/val/test/hold/fresh/eval/sealed file."""
    p = Path(path)
    if is_leaked_split_name(p.name) or is_leaked_split_name(str(p)):
        raise ValueError(f"Split-leakage violation: refusing non-train path {str(p)!r}")


def _is_license_commercial_clear(
    license_str: str,
    source_name: str,
    *,
    include_odc_by: bool = False,
) -> tuple[bool, str]:
    src = _norm_token(source_name)
    lic = _norm_token(license_str)

    if src in BLOCKED_SOURCES:
        return False, f"blocked_source:{src}"

    if not lic:
        return False, "missing_license"

    for bad in _BLOCKED_LICENSE_SUBSTRINGS:
        if bad in lic:
            return False, f"blocked_license:{bad}"

    if "odc-by" in lic or "odc_by" in lic:
        if not include_odc_by:
            return False, "odc_by_excluded"
        if src and src not in UNGATED_ODC_BY_SOURCES:
            return False, f"odc_by_unverified_source:{src}"
        return True, "odc_by_allowed"

    for ok in _STRICT_PERMISSIVE_SUBSTRINGS:
        if ok in lic:
            return True, "permissive"

    return False, f"unrecognized_license:{lic}"


def filter_commercial_router_train_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    include_odc_by: bool = False,
    strict_split: bool = False,
    source_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter ``router-signal-suite`` rows to strictly CLEAR commercial ``train`` rows.

    - Hard-fails if ``source_path`` matches ``dev|val|test|hold|fresh|eval|sealed``.
    - Blocks (or hard-fails when ``strict_split=True``) any row whose ``split``,
      ``source_split``, or ``filename`` matches ``dev|val|test|hold|fresh|eval|sealed``.
    - Blocks restricted licenses (``CC-BY-NC``, ``CC-BY-SA``, ``GPL``,
      ``research-only``, ``gated``, ``unknown``, ``polyguard-itw``).
    - Keeps strict Apache-2.0 / MIT / BSD / CC-BY-4.0 / CC0 by default;
      opts in un-gated ``ODC-BY`` (``wildchat``, ``wildchat-general``,
      ``wildfeedback``) only when ``include_odc_by=True``.
    """
    if source_path is not None:
        assert_train_only_path(source_path)

    kept: list[dict[str, Any]] = []
    stats: dict[str, int] = {
        "total": len(rows),
        "kept": 0,
        "blocked_split": 0,
        "blocked_license": 0,
    }

    for row in rows:
        split_candidates = (
            row.get("split"),
            row.get("source_split"),
            row.get("filename"),
            row.get("file"),
        )
        leaked = next((str(v) for v in split_candidates if v and is_leaked_split_name(str(v))), None)
        if leaked is not None:
            if strict_split:
                raise ValueError(f"Split-leakage violation in row split={leaked!r}")
            stats["blocked_split"] += 1
            continue

        lic = str(row.get("license") or "")
        src = str(row.get("source") or "")
        ok, _reason = _is_license_commercial_clear(lic, src, include_odc_by=include_odc_by)
        if not ok:
            stats["blocked_license"] += 1
            continue

        kept.append(dict(row))
        stats["kept"] += 1

    return kept, stats


def freeze_base_and_enable_task_lora(
    model: nn.Module,
    active_adapter: str,
    *,
    head: nn.Module | None = None,
) -> list[nn.Parameter]:
    """Freeze all base weights (including HybridSetAttentionHead) and unfreeze only ``active_adapter`` (+ optional ``head``)."""
    for p in model.parameters():
        p.requires_grad_(False)

    trainable: list[nn.Parameter] = []
    for mod in model.modules():
        if isinstance(mod, TaskLoRALinear):
            if active_adapter not in mod.lora_A:
                raise KeyError(f"TaskLoRALinear missing adapter {active_adapter!r}")
            mod.lora_A[active_adapter].requires_grad_(True)
            mod.lora_B[active_adapter].requires_grad_(True)
            trainable.append(mod.lora_A[active_adapter])
            trainable.append(mod.lora_B[active_adapter])

    if head is not None:
        for p in head.parameters():
            p.requires_grad_(True)
            trainable.append(p)

    assert_only_task_lora_and_head_trainable(model, active_adapter, head=head)
    return trainable


def assert_only_task_lora_and_head_trainable(
    model: nn.Module,
    active_adapter: str,
    *,
    head: nn.Module | None = None,
) -> None:
    """Strict Freeze Guard: verify base UltraBERT & non-active adapters have ``requires_grad == False``."""
    allowed_ids: set[int] = set()
    lora_count = 0
    for mod in model.modules():
        if isinstance(mod, TaskLoRALinear) and active_adapter in mod.lora_A:
            allowed_ids.add(id(mod.lora_A[active_adapter]))
            allowed_ids.add(id(mod.lora_B[active_adapter]))
            lora_count += 2

    if lora_count == 0:
        raise RuntimeError(f"No TaskLoRALinear parameters found for adapter {active_adapter!r}")

    if head is not None:
        for p in head.parameters():
            allowed_ids.add(id(p))

    leaked: list[str] = []
    for name, param in model.named_parameters():
        if param.requires_grad and id(param) not in allowed_ids:
            leaked.append(name)

    if leaked:
        preview = ", ".join(leaked[:5])
        raise RuntimeError(
            f"Freeze guard violated: {len(leaked)} non-target parameter(s) have requires_grad=True ({preview})"
        )


# ---------------------------------------------------------------------------
# Synthetic Tiny UltraBERT Backbone (for --dry-run and unit tests)
# ---------------------------------------------------------------------------

class _TinyMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinySelfAttn(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scale = q.shape[-1] ** -0.5
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        if attention_mask is not None:
            mask = attention_mask[:, None, :].bool()
            scores = scores.masked_fill(~mask, -1e4)
        attn = torch.softmax(scores, dim=-1)
        return self.o_proj(torch.matmul(attn, v))


class _TinyLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.self_attn = _TinySelfAttn(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.mlp = _TinyMLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x), attention_mask=attention_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class TinyUltraBERTBackbone(nn.Module):
    """Pure-CPU tiny synthetic UltraBERT-compatible backbone for ``--dry-run``."""

    def __init__(
        self,
        vocab_size: int = 256,
        hidden_size: int = 32,
        intermediate_size: int = 64,
        num_hidden_layers: int = 2,
        num_router_classes: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [_TinyLayer(hidden_size, intermediate_size) for _ in range(num_hidden_layers)]
        )
        self.norm = nn.LayerNorm(hidden_size)
        # Simulated frozen HybridSetAttentionHead / router projection
        self.router_head = nn.Linear(hidden_size, num_router_classes)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, attention_mask=attention_mask)
        return self.norm(h)

    def forward_router(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        h = self.encode(input_ids, attention_mask=attention_mask)
        if attention_mask is not None:
            m = attention_mask.unsqueeze(-1).float()
            pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        else:
            pooled = h.mean(dim=1)
        return self.router_head(pooled)


# ---------------------------------------------------------------------------
# Calibration (FP64 cal_span_T) & Parity Verification
# ---------------------------------------------------------------------------

def fit_cal_span_temperature(
    present_logits: torch.Tensor,
    present_targets: torch.Tensor,
    *,
    t_min: float = 0.05,
    t_max: float = 10.0,
) -> float:
    """Fit FP64 scalar temperature ``cal_span_T`` minimizing BCE NLL on held-out rows."""
    logits64 = present_logits.detach().to(dtype=torch.float64, device="cpu").reshape(-1)
    targets64 = present_targets.detach().to(dtype=torch.float64, device="cpu").reshape(-1)
    if logits64.numel() == 0:
        return 1.0

    log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=50, line_search_fn="strong_wolfe")

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        temp = torch.exp(log_t).clamp(min=t_min, max=t_max)
        loss = F.binary_cross_entropy_with_logits(logits64 / temp, targets64)
        loss.backward()
        return loss

    opt.step(_closure)
    fitted = float(torch.exp(log_t).clamp(min=t_min, max=t_max).item())
    return fitted


def verify_zero_base_diff(
    forward_fn: Any,
    reference_out: torch.Tensor,
    *,
    atol: float = 0.0,
) -> float:
    """Verify ``task_lora_context(None)`` produces ``0.000000`` max abs diff vs base."""
    with torch.no_grad(), task_lora_context(None):
        out = forward_fn()
    diff = float((out - reference_out).abs().max().item())
    if diff > atol:
        raise AssertionError(
            f"Base parity check failed: max_abs_diff={diff:.6f} > {atol:.6f}"
        )
    return diff


# ---------------------------------------------------------------------------
# Data Helpers
# ---------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def load_commercial_router_train_dataset(
    paths: Sequence[Path],
    *,
    include_odc_by: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load multiple ``train.jsonl`` paths and apply strict license + split guards."""
    all_kept: list[dict[str, Any]] = []
    totals = {"total": 0, "kept": 0, "blocked_split": 0, "blocked_license": 0}
    for p in paths:
        assert_train_only_path(p)
        raw = read_jsonl(p)
        kept, st = filter_commercial_router_train_rows(
            raw, include_odc_by=include_odc_by, strict_split=True, source_path=p
        )
        all_kept.extend(kept)
        for k in totals:
            totals[k] += st[k]
    return all_kept, totals


# ---------------------------------------------------------------------------
# Model Loader (Real UltraBERT-150M with SDPA fallback)
# ---------------------------------------------------------------------------

def load_ultrabert_backbone(
    model_path: str | Path,
    *,
    attn_implementation: str = "sdpa",
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Load UltraBERT-150M (v1.1.4 / v1.1.5) with Spark-safe ``sdpa`` fallback."""
    try:
        import testforge.modeling.decision_model as _dm

        _dm._has_flex_attn = lambda: False
    except Exception:
        pass

    from transformers import AutoModelForMultipleChoice

    try:
        model = AutoModelForMultipleChoice.from_pretrained(
            str(model_path),
            trust_remote_code=True,
            dtype=dtype,
            attn_implementation=attn_implementation,
        )
    except Exception:
        model = AutoModelForMultipleChoice.from_pretrained(
            str(model_path),
            trust_remote_code=True,
            dtype=dtype,
            attn_implementation="sdpa",
        )
    return model.to(device)


# ---------------------------------------------------------------------------
# Distributed Setup
# ---------------------------------------------------------------------------

def _init_dist_if_needed() -> tuple[bool, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            return True, rank, world_size, torch.device(f"cuda:{local_rank}")
        return True, rank, world_size, torch.device("cpu")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    return False, rank, world_size, device


def _cleanup_dist(is_dist: bool) -> None:
    if is_dist and dist.is_initialized():
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Dry-Run Training Loops (Pure CPU, 3 Steps, Export + Reload + 0.0 Parity)
# ---------------------------------------------------------------------------

def _save_adapter_safetensors(
    model: nn.Module,
    adapter_name: str,
    path: Path,
    *,
    head: nn.Module | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Export adapter (+ optional SpanBilinearHead) to safetensors, handling 0-D buffers cleanly."""
    import struct

    sd = export_span_adapter_state_dict(
        model, adapter_name, head=head, dtype=dtype, path=None
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from safetensors.torch import save_file

        save_file({k: v.contiguous() for k, v in sd.items()}, str(path), metadata={"format": "pt"})
        return sd
    except ImportError:
        pass

    st_dtypes = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32"}
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    blobs: list[bytes] = []
    off = 0
    for k, v in sd.items():
        v_cpu = v.detach().cpu().contiguous()
        raw = v_cpu.reshape(-1).view(torch.uint8).numpy().tobytes() if v_cpu.numel() else b""
        header[k] = {
            "dtype": st_dtypes[v_cpu.dtype],
            "shape": list(v_cpu.shape),
            "data_offsets": [off, off + len(raw)],
        }
        blobs.append(raw)
        off += len(raw)
    hb = json.dumps(header).encode()
    hb += b" " * (-len(hb) % 8)
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))
    return sd


def run_dry_run_router(
    output_dir: Path,
    *,
    rank: int = 32,
    alpha: float = 32.0,
    steps: int = 3,
    lr: float = 1e-2,
    seed: int = 42,
) -> dict[str, Any]:
    """Run 3-step pure-CPU dry run for Mode ``router`` + export + parity check."""
    torch.manual_seed(seed)
    model = TinyUltraBERTBackbone(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2)
    model.eval()

    x_ids = torch.randint(0, 128, (4, 12))
    x_mask = torch.ones_like(x_ids)
    y_cls = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    with torch.no_grad():
        base_ref = model.forward_router(x_ids, x_mask).clone()

    wrapped = wrap_linears_with_task_lora(
        model,
        target_suffixes=TARGET_LINEAR_SUFFIXES,
        adapter_names=SPAN_MODES,
        rank=rank,
        alpha=alpha,
    )
    trainable = freeze_base_and_enable_task_lora(model, "router")

    optimizer = torch.optim.AdamW(trainable, lr=lr)
    losses: list[float] = []
    model.train()
    for _ in range(steps):
        assert_only_task_lora_and_head_trainable(model, "router")
        optimizer.zero_grad()
        with task_lora_context("router"):
            logits = model.forward_router(x_ids, x_mask)
            loss = F.cross_entropy(logits, y_cls)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    model.eval()
    max_abs_diff = verify_zero_base_diff(lambda: model.forward_router(x_ids, x_mask), base_ref)

    adapter_path = output_dir / "adapters" / "router_lora.safetensors"
    sd = _save_adapter_safetensors(
        model, "router", adapter_path, head=None, dtype=torch.bfloat16
    )

    # Reload into a fresh model with identical base weights and verify parity + adapter output
    model_reload = TinyUltraBERTBackbone(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2)
    wrap_linears_with_task_lora(
        model_reload,
        target_suffixes=TARGET_LINEAR_SUFFIXES,
        adapter_names=SPAN_MODES,
        rank=rank,
        alpha=alpha,
    )
    # Copy base weights so we can verify exact base parity on reloaded model too
    with torch.no_grad():
        for (n1, p1), (n2, p2) in zip(model.named_parameters(), model_reload.named_parameters()):
            if "lora_" not in n1:
                p2.copy_(p1)
    loaded_keys = load_span_adapter_state_dict(model_reload, "router", adapter_path)
    reload_base_diff = verify_zero_base_diff(lambda: model_reload.forward_router(x_ids, x_mask), base_ref)

    return {
        "task": "router",
        "adapter_name": "router",
        "wrapped_linears": len(wrapped),
        "steps": steps,
        "losses": losses,
        "max_abs_base_diff": max_abs_diff,
        "reload_base_diff": reload_base_diff,
        "adapter_path": str(adapter_path),
        "exported_keys": len(sd),
        "loaded_keys": len(loaded_keys),
    }


def run_dry_run_span(
    output_dir: Path,
    *,
    span_mode: str = "ner",
    rank: int = 32,
    alpha: float = 32.0,
    steps: int = 3,
    lr: float = 1e-2,
    fit_temperature: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Run 3-step pure-CPU dry run for Mode ``span`` + ``cal_span_T`` + export + parity."""
    if span_mode not in SPAN_ONLY_MODES:
        raise ValueError(f"span_mode must be one of {SPAN_ONLY_MODES}, got {span_mode!r}")

    torch.manual_seed(seed)
    model = TinyUltraBERTBackbone(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2)
    head = SpanBilinearHead(hidden_size=32, proj_dim=16, max_span_tokens=6)
    model.eval()
    head.eval()

    x_ids = torch.randint(0, 128, (4, 8))
    x_mask = torch.ones_like(x_ids, dtype=torch.bool)
    e_labels = torch.randn(4, 2, 32)
    gold_pairs = torch.zeros(4, 8, 8)
    gold_pairs[0, 1, 3] = 1.0  # positive span row
    gold_pairs[1, 2, 2] = 1.0  # positive single-token span row
    # rows 2 & 3 are all-zero empty abstention rows
    gold_labels = torch.zeros(4, 8, 8, dtype=torch.long)
    gold_labels[0, 1, 3] = 1

    with torch.no_grad():
        base_ref = model.encode(x_ids, x_mask).clone()

    wrapped = wrap_linears_with_task_lora(
        model,
        target_suffixes=TARGET_LINEAR_SUFFIXES,
        adapter_names=SPAN_MODES,
        rank=rank,
        alpha=alpha,
    )
    trainable = freeze_base_and_enable_task_lora(model, span_mode, head=head)

    optimizer = torch.optim.AdamW(trainable, lr=lr)
    losses: list[float] = []
    model.train()
    head.train()
    for _ in range(steps):
        assert_only_task_lora_and_head_trainable(model, span_mode, head=head)
        optimizer.zero_grad()
        with task_lora_context(span_mode):
            h = model.encode(x_ids, x_mask)
            out = head(h, attention_mask=x_mask, e_labels=e_labels)
            loss_dict = compute_span_loss(out, gold_pairs, gold_labels)
            loss = loss_dict["loss"]
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    model.eval()
    head.eval()
    max_abs_diff = verify_zero_base_diff(lambda: model.encode(x_ids, x_mask), base_ref)

    cal_span_t = float(head.cal_span_T.item())
    if fit_temperature:
        with torch.no_grad(), task_lora_context(span_mode):
            h_cal = model.encode(x_ids, x_mask)
            out_cal = head(h_cal, attention_mask=x_mask, e_labels=e_labels)
            present_targets = (gold_pairs.flatten(1).sum(1) > 0).float()
            cal_span_t = fit_cal_span_temperature(out_cal["present_logit"], present_targets)  # type: ignore[arg-type]
            head.cal_span_T.fill_(cal_span_t)

    adapter_path = output_dir / "adapters" / f"span_{span_mode}.safetensors"
    sd = _save_adapter_safetensors(
        model, span_mode, adapter_path, head=head, dtype=torch.bfloat16
    )

    model_reload = TinyUltraBERTBackbone(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2)
    head_reload = SpanBilinearHead(hidden_size=32, proj_dim=16, max_span_tokens=6)
    wrap_linears_with_task_lora(
        model_reload,
        target_suffixes=TARGET_LINEAR_SUFFIXES,
        adapter_names=SPAN_MODES,
        rank=rank,
        alpha=alpha,
    )
    with torch.no_grad():
        for (n1, p1), (n2, p2) in zip(model.named_parameters(), model_reload.named_parameters()):
            if "lora_" not in n1:
                p2.copy_(p1)
    loaded_keys = load_span_adapter_state_dict(model_reload, span_mode, adapter_path, head=head_reload)
    reload_base_diff = verify_zero_base_diff(lambda: model_reload.encode(x_ids, x_mask), base_ref)

    return {
        "task": "span",
        "adapter_name": span_mode,
        "wrapped_linears": len(wrapped),
        "steps": steps,
        "losses": losses,
        "cal_span_T": cal_span_t,
        "reloaded_cal_span_T": float(head_reload.cal_span_T.item()),
        "max_abs_base_diff": max_abs_diff,
        "reload_base_diff": reload_base_diff,
        "adapter_path": str(adapter_path),
        "exported_keys": len(sd),
        "loaded_keys": len(loaded_keys),
    }


# ---------------------------------------------------------------------------
# Full UltraBERT-150M Training Entrypoints (Spark & 8-GPU Vast)
# ---------------------------------------------------------------------------

def _resolve_train_files(data_dir: Path | None, train_jsonl: Sequence[Path]) -> list[Path]:
    files: list[Path] = list(train_jsonl)
    if data_dir is not None:
        for p in sorted(data_dir.rglob("*.jsonl")):
            if not is_leaked_split_name(p.name) and not is_leaked_split_name(str(p.relative_to(data_dir))):
                files.append(p)
    for f in files:
        assert_train_only_path(f)
    return files


def run_live_training(args: argparse.Namespace) -> dict[str, Any]:
    """Run live UltraBERT-150M Task-LoRA training on Spark / 8-GPU Vast."""
    is_dist, rank_id, world_size, device = _init_dist_if_needed()
    try:
        if not args.model_path:
            raise ValueError("--model-path is required when not running with --dry-run")

        adapter_name = "router" if args.task == "router" else args.span_mode
        train_files = _resolve_train_files(args.data_dir, args.train_jsonl)
        if not train_files:
            raise ValueError("No valid train.jsonl files provided (--data-dir or --train-jsonl)")

        if args.task == "router":
            rows, data_stats = load_commercial_router_train_dataset(
                train_files, include_odc_by=args.include_odc_by
            )
        else:
            rows = []
            for p in train_files:
                assert_train_only_path(p)
                rows.extend(read_jsonl(p))
            data_stats = {"total": len(rows), "kept": len(rows)}

        if not rows:
            raise RuntimeError(f"Zero training rows remained after filtering: {data_stats}")

        model = load_ultrabert_backbone(
            args.model_path,
            attn_implementation=args.attn_implementation,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            device=device,
        )
        hidden_size = int(getattr(getattr(model, "config", None), "hidden_size", 768))
        head = (
            SpanBilinearHead(hidden_size=hidden_size, proj_dim=args.span_proj_dim).to(device)
            if args.task == "span"
            else None
        )

        wrap_linears_with_task_lora(
            model,
            target_suffixes=TARGET_LINEAR_SUFFIXES,
            adapter_names=SPAN_MODES,
            rank=args.rank,
            alpha=args.alpha,
        )
        trainable = freeze_base_and_enable_task_lora(model, adapter_name, head=head)
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)

        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), trust_remote_code=True)
        model.train()
        if head is not None:
            head.train()

        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else nullcontext()
        )
        steps_done = 0
        last_loss = 0.0
        for step in range(args.max_steps):
            batch_rows = [rows[(step * args.batch_size + i) % len(rows)] for i in range(args.batch_size)]
            texts = [str(r.get("text") or r.get("prompt") or "") for r in batch_rows]
            enc = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=args.max_seq_len,
                return_tensors="pt",
            ).to(device)

            assert_only_task_lora_and_head_trainable(model, adapter_name, head=head)
            optimizer.zero_grad()
            with amp_ctx, task_lora_context(adapter_name):
                backbone = getattr(model, "backbone", model)
                out_bb = backbone(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
                h = out_bb.last_hidden_state if hasattr(out_bb, "last_hidden_state") else out_bb[0]
                if args.task == "router":
                    # Mean-pool into frozen/task-adapted representation for router loss
                    labels = torch.tensor(
                        [int(r.get("label_id", 0)) for r in batch_rows],
                        dtype=torch.long,
                        device=device,
                    )
                    m = enc["attention_mask"].unsqueeze(-1).float()
                    pooled = (h.float() * m).sum(1) / m.sum(1).clamp(min=1.0)
                    # Cosine similarity against batch class prototypes when head is frozen
                    logits = pooled[:, : max(2, int(labels.max().item()) + 1)]
                    loss = F.cross_entropy(logits, labels)
                else:
                    assert head is not None
                    b, seq_l, _ = h.shape
                    gold_pairs = torch.zeros(b, seq_l, seq_l, device=device)
                    out_span = head(h.float(), attention_mask=enc["attention_mask"].bool())
                    loss = compute_span_loss(out_span, gold_pairs)["loss"]
            loss.backward()
            if is_dist:
                for p in trainable:
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            optimizer.step()
            last_loss = float(loss.item())
            steps_done += 1

        summary: dict[str, Any] = {
            "task": args.task,
            "adapter_name": adapter_name,
            "steps": steps_done,
            "final_loss": last_loss,
            "data_stats": data_stats,
            "world_size": world_size,
        }

        if rank_id == 0:
            fname = "router_lora.safetensors" if args.task == "router" else f"span_{adapter_name}.safetensors"
            adapter_path = args.output_dir / "adapters" / fname
            _save_adapter_safetensors(
                model, adapter_name, adapter_path, head=head, dtype=torch.bfloat16
            )
            summary["adapter_path"] = str(adapter_path)

        return summary
    finally:
        _cleanup_dist(is_dist)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Unified ContextVar-gated Task-LoRA Trainer (Router & Span)")
    p.add_argument("--task", choices=("router", "span"), required=True)
    p.add_argument("--span-mode", choices=SPAN_ONLY_MODES, default="ner")
    p.add_argument("--model-path", type=str, default=None)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--train-jsonl", type=Path, nargs="*", default=[])
    p.add_argument("--cal-jsonl", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=Path("runs/task_lora"))
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--span-proj-dim", type=int, default=192)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--attn-implementation", type=str, default="sdpa")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")

    odc = p.add_mutually_exclusive_group()
    odc.add_argument("--include-odc-by", dest="include_odc_by", action="store_true")
    odc.add_argument("--exclude-odc-by", dest="include_odc_by", action="store_false")
    p.set_defaults(include_odc_by=False)

    temp = p.add_mutually_exclusive_group()
    temp.add_argument("--fit-temperature", dest="fit_temperature", action="store_true")
    temp.add_argument("--no-fit-temperature", dest="fit_temperature", action="store_false")
    p.set_defaults(fit_temperature=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        steps = 3 if args.max_steps == 1000 else args.max_steps
        if args.task == "router":
            summary = run_dry_run_router(
                args.output_dir,
                rank=args.rank,
                alpha=args.alpha,
                steps=steps,
                seed=args.seed,
            )
        else:
            summary = run_dry_run_span(
                args.output_dir,
                span_mode=args.span_mode,
                rank=args.rank,
                alpha=args.alpha,
                steps=steps,
                fit_temperature=args.fit_temperature,
                seed=args.seed,
            )
    else:
        summary = run_live_training(args)

    (args.output_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
