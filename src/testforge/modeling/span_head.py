"""Gated-LoRA ``"type": "span"`` module + decoder for ``/v1/systemone``.

Pieces (see ``docs/HERB_SPAN_API_CONTRACT.md``):

1. ``TaskLoRALinear`` + ``task_lora_context(adapter_name)``: multi-adapter
   generalisation of ``ModalityLoRALinear``. ``adapter_name=None`` executes
   ``F.linear(x, weight, bias)`` directly -> exact 0.0 diff for noul/choice/
   score/box requests. Flat per-adapter safetensors export/load.
2. ``SpanBilinearHead``: start/end boundary logits, biaffine pair existence
   ``[B, L, L]`` (strict ``i <= j``, width <= ``max_span_tokens``), label
   logits ``[B, L, L, C]`` against label prototypes, calibrated ``present_prob``.
3. ``compute_span_loss``: focal-BCE training loss with empty-abstention support.
4. ``decode_spans``: pure-Python Unicode-scalar (+ optional UTF-16) decoder
   that returns the exact ``answers.<qid>`` payload.
"""

from __future__ import annotations

import contextlib
import json
import math
import struct
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

SPAN_MODES = ("ner", "pii", "evidence", "hallucination", "router", "custom")
_NEG = -1e4

_ACTIVE_TASK_LORA: ContextVar[str | None] = ContextVar("task_lora_adapter", default=None)


@contextlib.contextmanager
def task_lora_context(adapter_name: str | None) -> Iterator[None]:
    """Select the active task adapter (``None`` -> base weights, exact)."""
    token = _ACTIVE_TASK_LORA.set(adapter_name)
    try:
        yield
    finally:
        _ACTIVE_TASK_LORA.reset(token)


def active_task_adapter() -> str | None:
    return _ACTIVE_TASK_LORA.get()


class TaskLoRALinear(nn.Module):
    """``nn.Linear`` wrapper hosting several named flat LoRA adapters."""

    def __init__(
        self,
        base_linear: nn.Linear,
        adapter_names: Sequence[str] = SPAN_MODES,
        *,
        rank: int = 16,
        alpha: float = 16.0,
    ) -> None:
        super().__init__()
        if not isinstance(base_linear, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(base_linear).__name__}")
        if rank <= 0:
            raise ValueError("rank must be > 0")
        self.weight = base_linear.weight
        self.bias = base_linear.bias
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.adapter_names = tuple(adapter_names)
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        dev = base_linear.weight.device
        for name in self.adapter_names:
            a = torch.empty(self.rank, self.in_features, device=dev)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            self.lora_A[name] = nn.Parameter(a)
            self.lora_B[name] = nn.Parameter(torch.zeros(self.out_features, self.rank, device=dev))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        name = _ACTIVE_TASK_LORA.get()
        if name is None:
            return F.linear(x, self.weight, self.bias)
        if name not in self.lora_A:
            raise KeyError(f"Unknown task adapter {name!r}; have {self.adapter_names}")
        base = F.linear(x, self.weight, self.bias)
        a = self.lora_A[name].to(x.dtype)
        b = self.lora_B[name].to(x.dtype)
        return base + self.scaling * F.linear(F.linear(x, a), b)


def wrap_linears_with_task_lora(
    model: nn.Module,
    target_suffixes: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    adapter_names: Sequence[str] = SPAN_MODES,
    *,
    rank: int = 16,
    alpha: float = 16.0,
) -> list[str]:
    """Replace matching ``nn.Linear`` children in place; return wrapped paths."""
    wrapped: list[str] = []
    for path, module in list(model.named_modules()):
        for cname, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and cname in target_suffixes:
                setattr(module, cname, TaskLoRALinear(child, adapter_names, rank=rank, alpha=alpha))
                wrapped.append(f"{path}.{cname}" if path else cname)
    return wrapped


# ---------------------------------------------------------------- safetensors
_ST_DTYPES = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32"}
_ST_REV = {v: k for k, v in _ST_DTYPES.items()}


def save_flat_safetensors(tensors: Mapping[str, torch.Tensor], path: str | Path) -> None:
    try:
        from safetensors.torch import save_file

        save_file({k: v.contiguous() for k, v in tensors.items()}, str(path), metadata={"format": "pt"})
        return
    except ImportError:
        pass
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    blobs, off = [], 0
    for k, v in tensors.items():
        v = v.detach().cpu().contiguous()
        raw = v.view(torch.uint8).numpy().tobytes() if v.numel() else b""
        header[k] = {"dtype": _ST_DTYPES[v.dtype], "shape": list(v.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hb = json.dumps(header).encode()
    hb += b" " * (-len(hb) % 8)
    Path(path).write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))


def load_flat_safetensors(path: str | Path) -> dict[str, torch.Tensor]:
    data = Path(path).read_bytes()
    (n,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + n])
    base = 8 + n
    out: dict[str, torch.Tensor] = {}
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        s, e = meta["data_offsets"]
        dt = _ST_REV[meta["dtype"]]
        buf = bytearray(data[base + s : base + e])
        t = torch.frombuffer(buf, dtype=torch.uint8).clone() if buf else torch.zeros(0, dtype=torch.uint8)
        out[k] = t.view(dt).reshape(meta["shape"])
    return out


def export_span_adapter_state_dict(
    model: nn.Module,
    adapter_name: str,
    *,
    head: nn.Module | None = None,
    dtype: torch.dtype = torch.bfloat16,
    path: str | Path | None = None,
) -> dict[str, torch.Tensor]:
    """Flat ``{module_path}.lora_A/.lora_B`` (+ ``span_head.*``) for one adapter.

    When ``path`` is given, also writes ``adapters/span_{mode}.safetensors``.
    """
    sd: dict[str, torch.Tensor] = {}
    for mpath, m in model.named_modules():
        if isinstance(m, TaskLoRALinear) and adapter_name in m.lora_A:
            sd[f"{mpath}.lora_A"] = m.lora_A[adapter_name].detach().to(dtype).cpu().clone()
            sd[f"{mpath}.lora_B"] = m.lora_B[adapter_name].detach().to(dtype).cpu().clone()
    if not sd:
        raise KeyError(f"No TaskLoRALinear carries adapter {adapter_name!r}")
    if head is not None:
        for k, v in head.state_dict().items():
            sd[f"span_head.{k}"] = v.detach().to(dtype).cpu().clone()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        save_flat_safetensors(sd, path)
    return sd


def load_span_adapter_state_dict(
    model: nn.Module,
    adapter_name: str,
    state: Mapping[str, torch.Tensor] | str | Path,
    *,
    head: nn.Module | None = None,
) -> list[str]:
    """Load a flat adapter (dict or safetensors path) into ``adapter_name``; returns loaded keys."""
    if isinstance(state, (str, Path)):
        state = load_flat_safetensors(state)
    loaded: list[str] = []
    mods = dict(model.named_modules())
    for key, val in state.items():
        if key.startswith("span_head."):
            continue
        mpath, _, leaf = key.rpartition(".")
        m = mods.get(mpath)
        if not isinstance(m, TaskLoRALinear) or leaf not in ("lora_A", "lora_B"):
            raise KeyError(f"Unexpected adapter key {key!r}")
        p = (m.lora_A if leaf == "lora_A" else m.lora_B)[adapter_name]
        if tuple(p.shape) != tuple(val.shape):
            raise ValueError(f"{key}: shape {tuple(val.shape)} != {tuple(p.shape)}")
        with torch.no_grad():
            p.copy_(val.to(p.dtype))
        loaded.append(key)
    if head is not None:
        hs = {k[len("span_head.") :]: v for k, v in state.items() if k.startswith("span_head.")}
        head.load_state_dict({k: v.to(head.state_dict()[k].dtype) for k, v in hs.items()})
    return loaded


# ------------------------------------------------------------------ the head
class SpanBilinearHead(nn.Module):
    """Biaffine span head over full-bidirectional last-layer hidden states."""

    def __init__(
        self,
        hidden_size: int = 768,
        proj_dim: int = 192,
        max_span_tokens: int = 64,
        cal_span_T: float = 1.0,
        label_scale: float = 10.0,
    ) -> None:
        super().__init__()
        self.max_span_tokens = int(max_span_tokens)
        self.proj_dim = int(proj_dim)
        self.start_proj = nn.Linear(hidden_size, proj_dim)
        self.end_proj = nn.Linear(hidden_size, proj_dim)
        self.start_out = nn.Linear(proj_dim, 1)
        self.end_out = nn.Linear(proj_dim, 1)
        self.biaffine = nn.Parameter(torch.randn(proj_dim, proj_dim) * proj_dim**-0.5)
        self.width_emb = nn.Embedding(self.max_span_tokens, 1)
        nn.init.zeros_(self.width_emb.weight)
        self.span_proj = nn.Linear(proj_dim, proj_dim, bias=False)
        self.label_proj = nn.Linear(hidden_size, proj_dim, bias=False)
        self.present = nn.Linear(hidden_size + 1, 1)
        self.label_scale = float(label_scale)
        self.register_buffer("cal_span_T", torch.tensor(float(cal_span_T)))

    def pair_mask(self, length: int, device: torch.device | None = None) -> torch.Tensor:
        idx = torch.arange(length, device=device)
        width = idx[None, :] - idx[:, None] + 1
        return (width >= 1) & (width <= self.max_span_tokens)

    def forward(
        self,
        h_target: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        e_labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        b, l, _ = h_target.shape
        if attention_mask is None:
            attention_mask = torch.ones(b, l, dtype=torch.bool, device=h_target.device)
        tok = attention_mask.bool()
        s = F.gelu(self.start_proj(h_target))
        e = F.gelu(self.end_proj(h_target))
        start_logits = self.start_out(s).squeeze(-1).masked_fill(~tok, _NEG)
        end_logits = self.end_out(e).squeeze(-1).masked_fill(~tok, _NEG)

        pair = torch.einsum("bid,de,bje->bij", s, self.biaffine, e) / math.sqrt(self.proj_dim)
        widx = (torch.arange(l, device=h_target.device)[None, :] - torch.arange(l, device=h_target.device)[:, None]).clamp(0, self.max_span_tokens - 1)
        pair = pair + self.width_emb(widx).squeeze(-1)[None]
        valid = self.pair_mask(l, h_target.device)[None] & tok[:, :, None] & tok[:, None, :]
        pair_logits = pair.masked_fill(~valid, _NEG)

        label_logits = None
        label_probs = None
        if e_labels is not None:
            span_vec = F.normalize(self.span_proj(s[:, :, None, :] + e[:, None, :, :]), dim=-1)
            proto = F.normalize(self.label_proj(e_labels), dim=-1)
            label_logits = torch.einsum("bijd,bcd->bijc", span_vec, proto) * self.label_scale
            label_probs = (
                torch.softmax(label_logits, dim=-1) if label_logits.shape[-1] > 1 else torch.ones_like(label_logits)
            )

        denom = tok.sum(1, keepdim=True).clamp(min=1)
        mean = (h_target * tok[..., None]).sum(1) / denom
        top = pair_logits.flatten(1).max(dim=1).values.unsqueeze(-1).clamp(min=_NEG)
        present_logit = self.present(torch.cat([mean, top], dim=-1)).squeeze(-1)
        present_prob = torch.sigmoid(present_logit / self.cal_span_T)
        return {
            "start_logits": start_logits,
            "end_logits": end_logits,
            "pair_logits": pair_logits,
            "valid_mask": valid,
            "label_logits": label_logits,
            "label_probs": label_probs,
            "present_logit": present_logit,
            "present_prob": present_prob,
        }


def _focal_bce(logits: torch.Tensor, target: torch.Tensor, gamma: float, alpha: float) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * target + (1 - p) * (1 - target)
    at = alpha * target + (1 - alpha) * (1 - target)
    return at * (1 - pt).pow(gamma) * bce


def compute_span_loss(
    out: Mapping[str, torch.Tensor | None],
    gold_pairs: torch.Tensor,
    gold_labels: torch.Tensor | None = None,
    *,
    gamma: float = 2.0,
    alpha: float = 0.75,
    neg_scale: float = 20.0,
) -> dict[str, torch.Tensor]:
    """``gold_pairs`` ``[B, L, L]`` 0/1 (all-zero row = abstention);
    ``gold_labels`` ``[B, L, L]`` long (label idx at gold spans, ignored elsewhere).

    Uses positive-normalized focal loss + scaled hard-negative focal loss so ~3 positive
    spans per sequence are never drowned out by O(L^2) negative (i, j) pairs.
    """
    valid = out["valid_mask"].bool()  # type: ignore[union-attr]
    pair_logits = out["pair_logits"]  # type: ignore[assignment]
    gold = gold_pairs.float() * valid
    bce_raw = F.binary_cross_entropy_with_logits(pair_logits, gold, reduction="none")  # type: ignore[arg-type]
    p_sig = torch.sigmoid(pair_logits)  # type: ignore[arg-type]
    pos_mask = valid & (gold >= 0.5)
    neg_mask = valid & (gold < 0.5)
    pos_l = (
        (alpha * (1.0 - p_sig).pow(gamma) * bce_raw * pos_mask).sum() / pos_mask.sum().clamp(min=1.0)
        if pos_mask.any()
        else pair_logits.new_zeros(())  # type: ignore[union-attr]
    )
    neg_l = (
        ((1.0 - alpha) * p_sig.pow(gamma) * bce_raw * neg_mask).sum()
        / neg_mask.sum().clamp(min=1.0)
        * float(neg_scale)
    )
    pair_l = pos_l + neg_l

    tok = out["start_logits"] > _NEG / 2  # type: ignore[operator]
    g_start = (gold.sum(2) > 0).float()
    g_end = (gold.sum(1) > 0).float()
    be = F.binary_cross_entropy_with_logits
    pw = pair_logits.new_tensor(4.0)  # type: ignore[union-attr]
    start_l = (be(out["start_logits"], g_start, pos_weight=pw, reduction="none") * tok).sum() / tok.sum().clamp(min=1)  # type: ignore[arg-type]
    end_l = (be(out["end_logits"], g_end, pos_weight=pw, reduction="none") * tok).sum() / tok.sum().clamp(min=1)  # type: ignore[arg-type]

    present_t = (gold.flatten(1).sum(1) > 0).float()
    present_l = be(out["present_logit"], present_t)  # type: ignore[arg-type]

    label_l = pair_logits.new_zeros(())  # type: ignore[union-attr]
    if out["label_logits"] is not None and gold_labels is not None:
        sel = gold.bool()
        if sel.any():
            label_l = F.cross_entropy(out["label_logits"][sel], gold_labels[sel])  # type: ignore[index]
    total = pair_l + 0.5 * (start_l + end_l) + present_l + label_l
    return {"loss": total, "pair": pair_l, "start": start_l, "end": end_l, "present": present_l, "label": label_l}


# ------------------------------------------------------------------- decoder
_BPE_MARKERS = "\u0120\u2581"  # Ġ ▁


def candidates_from_head(
    out: Mapping[str, torch.Tensor | None],
    token_offsets: Sequence[tuple[int, int]],
    label_names: Sequence[str],
    *,
    batch_index: int = 0,
    min_confidence: float = 0.05,
) -> list[dict[str, Any]]:
    """Turn head output into decoder candidates. ``token_offsets[t]`` are the
    target-token offsets (``(0, 0)`` special tokens are skipped)."""
    pair = torch.sigmoid(out["pair_logits"][batch_index].detach())  # type: ignore[index]
    lp = out["label_probs"][batch_index].detach() if out["label_probs"] is not None else None  # type: ignore[index]
    n = min(len(token_offsets), pair.shape[0])
    cands: list[dict[str, Any]] = []
    ii, jj = torch.nonzero(pair >= min_confidence, as_tuple=True)
    for i, j in zip(ii.tolist(), jj.tolist()):
        if i >= n or j >= n or j < i:
            continue
        a, b = token_offsets[i][0], token_offsets[j][1]
        if token_offsets[i] == (0, 0) or token_offsets[j] == (0, 0):
            continue
        ex = float(pair[i, j])
        probs = {name: float(lp[i, j, c]) for c, name in enumerate(label_names)} if lp is not None else {label_names[0]: 1.0}
        best = max(probs, key=probs.get)  # type: ignore[arg-type]
        cands.append({"start": a, "end": b, "label": best, "confidence": ex * probs[best], "label_probabilities": probs})
    return cands


def _byte_to_char_map(text: str) -> list[int]:
    m: list[int] = []
    for ci, ch in enumerate(text):
        m.extend([ci] * len(ch.encode("utf-8")))
    m.append(len(text))
    return m


def decode_spans(
    target_text: str,
    candidates: Sequence[Mapping[str, Any]],
    *,
    mode: str = "custom",
    target: str = "",
    threshold: float = 0.5,
    max_spans: int = 32,
    allow_overlap: bool = False,
    present_prob: float = 0.0,
    offset_unit: str = "char",
    ndigits: int | None = 4,
) -> dict[str, Any]:
    """Decode candidates into the ``answers.<qid>`` span payload.

    Each candidate: ``start``/``end`` offsets into the RAW unescaped
    ``target_text`` (``offset_unit`` ``"char"`` = Unicode scalars, or ``"byte"`` =
    UTF-8 byte offsets as from Rust ``tokenizers``), ``confidence``, optional
    ``label`` (default ``mode``) and ``label_probabilities``.

    Leading BPE markers (``Ġ``/``▁``) and leading/trailing whitespace are
    stripped so ``text == target_text[start:end]``. ``utf16_start``/``utf16_end``
    are emitted only when they differ from the scalar offsets.
    Overlap: ``allow_overlap=False`` -> greedy NMS across all labels;
    ``True`` -> only same-label overlaps are suppressed.
    """
    if offset_unit not in ("char", "byte"):
        raise ValueError("offset_unit must be 'char' or 'byte'")
    n = len(target_text)
    bmap = _byte_to_char_map(target_text) if offset_unit == "byte" else None
    norm: list[dict[str, Any]] = []
    for c in candidates:
        a, b = int(c["start"]), int(c["end"])
        if bmap is not None:
            if not (0 <= a < len(bmap) and 0 <= b < len(bmap)):
                continue
            a, b = bmap[a], bmap[b]
        a, b = max(0, a), min(n, b)
        while a < b and (target_text[a] in _BPE_MARKERS or target_text[a].isspace()):
            a += 1
        while b > a and target_text[b - 1].isspace():
            b -= 1
        conf = float(c["confidence"])
        if not (0 <= a < b <= n) or conf < threshold:
            continue
        label = c.get("label") or mode
        norm.append({"start": a, "end": b, "label": label, "confidence": conf, "probs": c.get("label_probabilities")})

    norm.sort(key=lambda s: (-s["confidence"], s["start"], s["end"]))
    kept: list[dict[str, Any]] = []
    for s in norm:
        clash = any(
            s["start"] < k["end"] and k["start"] < s["end"] and (not allow_overlap or k["label"] == s["label"])
            for k in kept
        )
        if not clash:
            kept.append(s)
        if len(kept) >= max_spans:
            break
    kept.sort(key=lambda s: (s["start"], -s["confidence"]))

    r = (lambda v: round(v, ndigits)) if ndigits is not None else (lambda v: v)
    spans = []
    for s in kept:
        item: dict[str, Any] = {
            "text": target_text[s["start"] : s["end"]],
            "start": s["start"],
            "end": s["end"],
            "label": s["label"],
            "confidence": r(s["confidence"]),
        }
        u0 = len(target_text[: s["start"]].encode("utf-16-le")) // 2
        u1 = len(target_text[: s["end"]].encode("utf-16-le")) // 2
        if u0 != s["start"] or u1 != s["end"]:
            item["utf16_start"], item["utf16_end"] = u0, u1
        if s["probs"]:
            item["label_probabilities"] = {k: r(float(v)) for k, v in s["probs"].items()}
        spans.append(item)
    return {
        "type": "span",
        "mode": mode,
        "target": target,
        "target_char_len": n,
        "present_prob": r(float(present_prob)),
        "spans": spans,
    }
