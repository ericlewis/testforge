#!/usr/bin/env python3
"""Track 3A Spark Trainer: Verbatim `span_evidence.safetensors` on Frozen `Herb-150M v1.1.4`.

Trains a ContextVar-gated `TaskLoRALinear` adapter (`adapter_name="evidence"`, `r=32`,
`alpha=32.0`, `~17.9 MB` BF16) + `SpanBilinearHead` (`max_span_tokens=48`) on top of
100% frozen `ericlewis/herb-150m` (`v1.1.4`) using the firewall-cleared
`span_evidence_clairic_v1` pack.

Guarantees & Rust Parity:
  1. Conditioned `[BOS] <instructions> [SEP] <target_text> [SEP]` encoding matching
     `deploy/herb_serve_rs/src/model/mod.rs` (`(0, 0)` offsets on context/specials).
  2. Strict `is_zero_wd_param` partitioning (`audit_zero_wd_names == []`).
  3. IoU-aware focal span loss + boundary supervision preventing near-miss suppression.
  4. FP64 `cal_span_T` temperature calibration on held-out commercial calibration split.
  5. Exact `0.000000` off-adapter logit/prob diff under `task_lora_context(None)`.
  6. Blind sealed prediction emission (`preds_span_evidence_sealed_v1.jsonl`, never
     inspecting `gold_spans`) for independent `@vp-evals` grading.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# DGX Spark guard: disable Triton _native op overrides & flex_attention (no python3.12-dev headers).
if (
    hasattr(torch, "_native")
    and hasattr(torch._native, "registry")
    and hasattr(torch._native.registry, "deregister_op_overrides")
):
    torch._native.registry.deregister_op_overrides(disable_dsl_names=["triton"])

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    import testforge.modeling.decision_model as _dm

    _dm._has_flex_attn = lambda: False
except Exception:
    pass

from testforge.modeling.span_head import (  # noqa: E402
    SpanBilinearHead,
    TaskLoRALinear,
    candidates_from_head,
    decode_spans,
    export_span_adapter_state_dict,
    task_lora_context,
    wrap_linears_with_task_lora,
)
from testforge.training.herb_optim import HERB_PRETRAIN_ZERO_WD_PATTERNS  # noqa: E402
from testforge.training.losses import audit_zero_wd_names, is_zero_wd_param  # noqa: E402
from train_task_lora_adapter import (  # noqa: E402
    TARGET_LINEAR_SUFFIXES,
    TinyUltraBERTBackbone,
    assert_only_task_lora_and_head_trainable,
    fit_cal_span_temperature,
    freeze_base_and_enable_task_lora,
    verify_zero_base_diff,
)

DEFAULT_MODEL_REF = "ericlewis/herb-150m"
DEFAULT_MODEL_REV = "6bff1d3c61164c958b8fb79771b16278b7862b41"
DEFAULT_PACK_DIR = Path("~/bucket/data_packs/span_evidence_clairic_v1")
DEFAULT_OUT_DIR = Path("~/bucket/research/span_evidence_v4")
DEFAULT_SEALED_MANIFEST = Path("~/bucket/eval_harness/span_eval_sealed_v1/manifest_sealed_v1.jsonl")


def _extract_last_hidden(bb_out: Any) -> torch.Tensor:
    """Extract `[B, L, H]` hidden states from HF ModelOutput, dict, or tuple."""
    if hasattr(bb_out, "last_hidden_state"):
        return bb_out.last_hidden_state
    if isinstance(bb_out, Mapping) and "last_hidden_state" in bb_out:
        return bb_out["last_hidden_state"]
    return bb_out[0]


def extract_target_text(state: Any, target: str) -> str:
    """Resolve raw unescaped target string from nested `state` by dotted `target` key."""
    if isinstance(state, str):
        return state
    if isinstance(state, Mapping):
        if not target:
            for cand in ("document", "context", "text"):
                if isinstance(state.get(cand), str):
                    return str(state[cand])
            return ""
        cur: Any = state
        for part in target.split("."):
            if isinstance(cur, Mapping) and part in cur:
                cur = cur[part]
            else:
                return ""
        return cur if isinstance(cur, str) else ""
    return ""


def char_spans_to_token_targets(
    offsets: Sequence[tuple[int, int]],
    spans: Sequence[Mapping[str, Any]],
    *,
    label_idx: int = 0,
    max_span_tokens: int = 48,
) -> list[tuple[int, int, int]]:
    """Map verbatim Unicode char `[start, end)` spans to inclusive `(ti, tj, label_idx)`."""
    matched: list[tuple[int, int, int]] = []
    for sp in spans:
        cs, ce = int(sp["start"]), int(sp["end"])
        if ce <= cs:
            continue
        idxs = [i for i, (ts, te) in enumerate(offsets) if te > ts and ts < ce and te > cs]
        if not idxs:
            continue
        ti, tj = idxs[0], idxs[-1]
        if tj - ti + 1 <= max_span_tokens:
            matched.append((ti, tj, int(label_idx)))
    return matched


def encode_evidence_conditioned_batch(
    tokenizer: Any,
    batch_items: Sequence[Mapping[str, Any]],
    *,
    max_seq_len: int = 512,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[list[tuple[int, int]]]]:
    """Encode `[BOS] <context> [SEP] <target_text> [SEP]` matching Rust `herb_serve_rs`.

    Tokens belonging to `BOS`, `context` (instructions), and `[SEP]` receive `(0, 0)`
    offsets and `tgt_valid == False` so `SpanBilinearHead` scores ONLY `target_text`
    spans while full bidirectional attention cross-attends to `context`.
    """
    sep_id = getattr(tokenizer, "sep_token_id", None)
    if sep_id is None:
        sep_id = getattr(tokenizer, "eos_token_id", None)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None:
        bos_id = getattr(tokenizer, "cls_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    pad_id = 0 if pad_id is None else int(pad_id)

    all_ids: list[list[int]] = []
    all_offs: list[list[tuple[int, int]]] = []

    for item in batch_items:
        ctx = str(item.get("context") or item.get("instructions") or "").strip()
        tgt = str(item["target_text"])
        t_enc = tokenizer(tgt, add_special_tokens=False, return_offsets_mapping=True)
        t_ids = [int(x) for x in t_enc["input_ids"]]
        t_offs = [(int(s), int(e)) for s, e in t_enc["offset_mapping"]]

        seq_ids: list[int] = []
        seq_offs: list[tuple[int, int]] = []
        if bos_id is not None:
            seq_ids.append(int(bos_id))
            seq_offs.append((0, 0))
        if ctx:
            max_ctx = max(32, int(max_seq_len) - min(len(t_ids), int(max_seq_len) // 2) - 3)
            c_enc = tokenizer(ctx, add_special_tokens=False, truncation=True, max_length=max_ctx)
            c_ids = [int(x) for x in c_enc["input_ids"]]
            seq_ids.extend(c_ids)
            seq_offs.extend((0, 0) for _ in c_ids)
            if sep_id is not None:
                seq_ids.append(int(sep_id))
                seq_offs.append((0, 0))

        sep_reserve = 1 if sep_id is not None else 0
        rem = max(4, int(max_seq_len) - len(seq_ids) - sep_reserve)
        seq_ids.extend(t_ids[:rem])
        seq_offs.extend(t_offs[:rem])
        if sep_id is not None:
            seq_ids.append(int(sep_id))
            seq_offs.append((0, 0))

        seq_ids = seq_ids[:max_seq_len]
        seq_offs = seq_offs[:max_seq_len]
        all_ids.append(seq_ids)
        all_offs.append(seq_offs)

    max_l = max(len(x) for x in all_ids)
    bsz = len(all_ids)
    dev = torch.device(device)
    input_ids = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=dev)
    attn_mask = torch.zeros((bsz, max_l), dtype=torch.long, device=dev)
    tgt_valid = torch.zeros((bsz, max_l), dtype=torch.bool, device=dev)
    padded_offs: list[list[tuple[int, int]]] = []

    for bi, (ids, offs) in enumerate(zip(all_ids, all_offs)):
        cur_len = len(ids)
        input_ids[bi, :cur_len] = torch.tensor(ids, dtype=torch.long, device=dev)
        attn_mask[bi, :cur_len] = 1
        for ti, (ts, te) in enumerate(offs):
            if te > ts:
                tgt_valid[bi, ti] = True
        padded_offs.append(offs + [(0, 0)] * (max_l - cur_len))
    return input_ids, attn_mask, tgt_valid, padded_offs


def build_span_evidence_param_groups(
    model: nn.Module,
    head: nn.Module,
    *,
    lr_lora: float = 2.5e-4,
    lr_head: float = 1.0e-3,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups with strict `is_zero_wd_param` auditing (`== []`)."""
    buckets: dict[tuple[float, float], dict[str, Any]] = {}

    def _add(name: str, param: nn.Parameter, lr: float) -> None:
        if not param.requires_grad:
            return
        zero_wd = is_zero_wd_param(name, ndim=param.ndim, patterns=HERB_PRETRAIN_ZERO_WD_PATTERNS)
        wd = 0.0 if zero_wd else float(weight_decay)
        key = (round(float(lr), 12), round(wd, 8))
        grp = buckets.setdefault(key, {"params": [], "param_names": [], "lr": float(lr), "weight_decay": wd})
        grp["params"].append(param)
        grp["param_names"].append(name)

    for name, param in model.named_parameters():
        _add(name, param, lr_lora)
    for name, param in head.named_parameters():
        full_name = name if name.startswith("span_head.") else f"span_head.{name}"
        _add(full_name, param, lr_head)

    groups = list(buckets.values())
    violations = audit_zero_wd_names(groups)
    if violations:
        raise AssertionError(f"Span evidence zero-WD audit failed on: {violations}")
    return groups


def _compute_near_miss_ignore_mask(
    valid_mask: torch.Tensor,
    gold_pairs: torch.Tensor,
    ignore_iou_threshold: float,
) -> torch.Tensor:
    """Return bool mask of non-gold pairs whose token-span IoU >= `ignore_iou_threshold`."""
    ignore = torch.zeros_like(valid_mask, dtype=torch.bool)
    bsz, seq_l, _ = gold_pairs.shape
    for bi in range(bsz):
        pos_i, pos_j = torch.nonzero(gold_pairs[bi] >= 0.5, as_tuple=True)
        if pos_i.numel() == 0:
            continue
        vi, vj = torch.nonzero(valid_mask[bi] & (gold_pairs[bi] < 0.5), as_tuple=True)
        if vi.numel() == 0:
            continue
        # Broadcast [M, 1] vs [1, G] for fast GPU/CPU token IoU
        inter = (torch.minimum(vj[:, None], pos_j[None, :]) - torch.maximum(vi[:, None], pos_i[None, :]) + 1).clamp(min=0)
        union = (vj[:, None] - vi[:, None] + 1) + (pos_j[None, :] - pos_i[None, :] + 1) - inter
        max_iou = (inter.float() / union.float().clamp(min=1.0)).max(dim=1).values
        hit = max_iou >= float(ignore_iou_threshold)
        if hit.any():
            ignore[bi, vi[hit], vj[hit]] = True
    return ignore


def compute_evidence_span_loss(
    out: Mapping[str, torch.Tensor | None],
    gold_pairs: torch.Tensor,
    *,
    gamma: float = 2.0,
    alpha: float = 0.75,
    neg_scale: float = 16.0,
    ignore_iou_threshold: float | None = 0.85,
    hard_neg_topk: int = 16,
    boundary_neg_weight: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Compute focal span loss with IoU-masked negatives + focal top-k hard negatives."""
    valid = out["valid_mask"].bool()  # type: ignore[union-attr]
    pair_logits = out["pair_logits"]  # type: ignore[assignment]
    assert pair_logits is not None

    gold = gold_pairs.float() * valid
    bce_raw = F.binary_cross_entropy_with_logits(pair_logits, gold, reduction="none")
    p_sig = torch.sigmoid(pair_logits)
    pos_mask = valid & (gold >= 0.5)
    raw_neg_mask = valid & (gold < 0.5)
    neg_mask = raw_neg_mask
    if ignore_iou_threshold is not None and 0.0 < float(ignore_iou_threshold) < 1.0:
        near_miss = _compute_near_miss_ignore_mask(valid, gold, float(ignore_iou_threshold))
        neg_mask = neg_mask & ~near_miss

    pos_l = (
        (alpha * (1.0 - p_sig).pow(1.5) * bce_raw * pos_mask).sum() / pos_mask.sum().clamp(min=1.0) * 1.8
        if pos_mask.any()
        else pair_logits.new_zeros(())
    )
    neg_l = (
        ((1.0 - alpha) * p_sig.pow(gamma) * bce_raw * neg_mask).sum()
        / neg_mask.sum().clamp(min=1.0)
        * float(neg_scale)
        if neg_mask.any()
        else pair_logits.new_zeros(())
    )
    hard_neg_l = pair_logits.new_zeros(())
    if hard_neg_topk > 0 and neg_mask.any():
        # Focal-damped top-k hard negatives so well-suppressed (<0.15) negatives do not drag pair logits below 0.5
        neg_bce_flat = (p_sig.pow(gamma) * bce_raw * neg_mask.float()).flatten(1)
        k = min(int(hard_neg_topk), neg_bce_flat.shape[1])
        hard_neg_l = torch.topk(neg_bce_flat, k=k, dim=1).values.mean() * 0.40
    margin_l = pair_logits.new_zeros(())
    if boundary_neg_weight > 0.0 and pos_mask.any():
        # Include all 0.50 <= IoU < 1.0 wrappers (even >= ignore_iou_threshold) in symmetric pairwise margin
        near_gold_boundary = raw_neg_mask & _compute_near_miss_ignore_mask(valid, gold, 0.50)
        if near_gold_boundary.any():
            margin_terms: list[torch.Tensor] = []
            for bi in range(pair_logits.shape[0]):
                if pos_mask[bi].any() and near_gold_boundary[bi].any():
                    min_pos = pair_logits[bi][pos_mask[bi]].min()
                    max_neg = pair_logits[bi][near_gold_boundary[bi]].max()
                    margin_terms.append(F.relu(1.5 - (min_pos - max_neg)))
            if margin_terms:
                margin_l = torch.stack(margin_terms).mean() * (0.4 * float(boundary_neg_weight))
    pair_l = pos_l + neg_l + hard_neg_l + margin_l

    tok = out["start_logits"] > -5e3  # type: ignore[operator]
    g_start = (gold.sum(2) > 0).float()
    g_end = (gold.sum(1) > 0).float()
    pw = pair_logits.new_tensor(4.0)
    start_l = (
        F.binary_cross_entropy_with_logits(out["start_logits"], g_start, pos_weight=pw, reduction="none") * tok  # type: ignore[arg-type]
    ).sum() / tok.sum().clamp(min=1)
    end_l = (
        F.binary_cross_entropy_with_logits(out["end_logits"], g_end, pos_weight=pw, reduction="none") * tok  # type: ignore[arg-type]
    ).sum() / tok.sum().clamp(min=1)

    present_t = (gold.flatten(1).sum(1) > 0).float()
    present_l = F.binary_cross_entropy_with_logits(out["present_logit"], present_t)  # type: ignore[arg-type]
    total = pair_l + 1.0 * (start_l + end_l) + present_l
    return {
        "loss": total,
        "pair": pair_l,
        "start": start_l,
        "end": end_l,
        "present": present_l,
    }


_ABBREV_END_RE = re.compile(r"(?:\b[A-Z][a-z]{0,2}|\bInc|\bLtd|\bCorp|\bp\.m|\ba\.m|\bNo|\bFig|\bSec|\bv\d+)\.$")
_QUOTE_PAIRS = (('"', '"'), ("'", "'"), ("\u201c", "\u201d"), ("\u2018", "\u2019"))


def trim_span_boundary_wrappers(text: str, start: int, end: int) -> tuple[int, int]:
    """Strip outer wrapper quotes and sentence-final punctuation while preserving inner abbreviations."""
    s, e = int(start), int(end)
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    for _ in range(2):
        sub = text[s:e]
        if len(sub) > 6:
            for lq, rq in _QUOTE_PAIRS:
                if sub.startswith(lq) and sub.endswith(rq):
                    s += 1
                    e -= 1
                    sub = text[s:e]
                    break
        if len(sub) > 6 and (sub.endswith(";") or (sub.endswith(".") and not sub.endswith("..") and not _ABBREV_END_RE.search(sub))):
            e -= 1
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
    return (s, e) if (0 <= s < e <= len(text) and text[s:e].strip()) else (int(start), int(end))


def _normalize_pack_row(raw: Mapping[str, Any]) -> dict[str, Any] | None:
    state = raw.get("state")
    context = str(raw.get("context") or "")
    target_text = str(raw.get("target_text") or "")
    if not context and isinstance(state, Mapping):
        context = str(state.get("question") or raw.get("question") or "").strip()
    if not target_text:
        target_text = extract_target_text(state, str(raw.get("target") or "context"))
    if not context or not target_text:
        return None
    spans: list[dict[str, Any]] = []
    for sp in raw.get("spans") or []:
        s, e = int(sp["start"]), int(sp["end"])
        if 0 <= s < e <= len(target_text) and target_text[s:e].strip():
            spans.append({"start": s, "end": e, "label": "evidence"})
    return {
        "id": str(raw.get("id") or ""),
        "context": context,
        "target_text": target_text,
        "spans": spans,
        "source": str(raw.get("source") or "clairic"),
    }


def _read_pack_split(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        tbl = pq.read_table(str(path))
        for raw in tbl.to_pylist():
            norm = _normalize_pack_row(raw)
            if norm is not None:
                rows.append(norm)
    elif path.suffix.lower() in (".jsonl", ".ndjson"):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            norm = _normalize_pack_row(json.loads(line))
            if norm is not None:
                rows.append(norm)
    return rows


def load_span_evidence_pack(
    pack_dir: Path,
    *,
    require_firewall_go: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Load firewall-verified `train` and `cal` rows from `span_evidence_clairic_v1`."""
    root = Path(pack_dir).expanduser()
    receipt_path = root / "eval_firewall_receipt.json"
    receipt: dict[str, Any] = {}
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if require_firewall_go:
        if not receipt:
            raise FileNotFoundError(f"Missing eval_firewall_receipt.json in {root}")
        if receipt.get("verdict") != "GO" or int(receipt.get("total_violations", 1)) != 0:
            raise RuntimeError(f"Pack {root} failed fail-closed firewall check: {receipt}")

    train_p = root / "train.parquet" if (root / "train.parquet").is_file() else (root / "train.jsonl")
    cal_p = root / "cal.parquet" if (root / "cal.parquet").is_file() else (root / "cal.jsonl")
    if not train_p.is_file():
        raise FileNotFoundError(f"Missing train split in {root}")

    train_rows = _read_pack_split(train_p)
    cal_rows = _read_pack_split(cal_p) if cal_p.is_file() else []
    if not cal_rows and len(train_rows) >= 20:
        cal_n = max(10, int(len(train_rows) * 0.1))
        cal_rows = train_rows[:cal_n]
        train_rows = train_rows[cal_n:]
    return train_rows, cal_rows, receipt


def _score_cal_split(
    model: nn.Module,
    head: SpanBilinearHead,
    tokenizer: Any,
    cal_rows: Sequence[Mapping[str, Any]],
    *,
    max_seq_len: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate exact/soft F1 and absent FP on held-out commercial calibration split."""
    if not cal_rows:
        return {}
    tp_ex = fp_ex = fn_ex = 0
    tp_soft = fp_soft = fn_soft = 0
    abs_n = abs_fp = contract_err = 0

    head.eval()
    with torch.no_grad():
        for i in range(0, len(cal_rows), max(1, batch_size)):
            chunk = cal_rows[i : i + batch_size]
            for row in chunk:
                tgt = str(row["target_text"])
                input_ids, attn_mask, tgt_valid, offs_batch = encode_evidence_conditioned_batch(
                    tokenizer, [row], max_seq_len=max_seq_len, device=device
                )
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")), task_lora_context("evidence"):
                    bb_out = model.backbone(input_ids=input_ids, attention_mask=attn_mask)
                    h = _extract_last_hidden(bb_out)
                out = head(h.float(), attention_mask=tgt_valid, e_labels=None)
                p_prob = float(out["present_prob"][0].item())
                cands = candidates_from_head(out, offs_batch[0], ["evidence"], batch_index=0, min_confidence=0.10)
                decoded = decode_spans(
                    tgt,
                    cands,
                    mode="evidence",
                    target="context",
                    threshold=0.5,
                    max_spans=16,
                    allow_overlap=False,
                    present_prob=p_prob,
                    offset_unit="char",
                )
                p_spans = decoded["spans"]
                g_spans = row.get("spans") or []
                for s in p_spans:
                    if tgt[s["start"] : s["end"]] != s["text"]:
                        contract_err += 1
                if not g_spans:
                    abs_n += 1
                    if p_spans:
                        abs_fp += 1
                p_set = {(s["start"], s["end"]) for s in p_spans}
                g_set = {(int(s["start"]), int(s["end"])) for s in g_spans}
                tp_ex += len(p_set & g_set)
                fp_ex += len(p_set - g_set)
                fn_ex += len(g_set - p_set)

                # Soft IoU >= 0.5 bipartite greedy match
                matched_g: set[int] = set()
                soft_hits = 0
                for ps, pe in p_set:
                    for gi, (gs, ge) in enumerate(g_set):
                        if gi in matched_g:
                            continue
                        inter = max(0, min(pe, ge) - max(ps, gs))
                        union = max(pe, ge) - min(ps, gs)
                        if union > 0 and (inter / union) >= 0.5:
                            matched_g.add(gi)
                            soft_hits += 1
                            break
                tp_soft += soft_hits
                fp_soft += max(0, len(p_set) - soft_hits)
                fn_soft += max(0, len(g_set) - soft_hits)

    prec = tp_ex / max(1, tp_ex + fp_ex)
    rec = tp_ex / max(1, tp_ex + fn_ex)
    ex_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    sp_p = tp_soft / max(1, tp_soft + fp_soft)
    sp_r = tp_soft / max(1, tp_soft + fn_soft)
    soft_f1 = (2 * sp_p * sp_r / (sp_p + sp_r)) if (sp_p + sp_r) > 0 else 0.0
    return {
        "n_cal": len(cal_rows),
        "exact_precision": round(prec, 4),
        "exact_recall": round(rec, 4),
        "exact_f1": round(ex_f1, 4),
        "soft_iou50_f1": round(soft_f1, 4),
        "absent_cases": abs_n,
        "absent_fp": abs_fp,
        "absent_fp_rate": round(abs_fp / max(1, abs_n), 4),
        "contract_slice_errors": contract_err,
    }


def _load_tokenizer_safe(model_dir: Path) -> Any:
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    except Exception:
        from tokenizers import Tokenizer as _FastTok
        from transformers import PreTrainedTokenizerFast

        tok_cfg = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        return PreTrainedTokenizerFast(
            tokenizer_object=_FastTok.from_file(str(model_dir / "tokenizer.json")),
            bos_token=tok_cfg.get("bos_token") or tok_cfg.get("cls_token"),
            eos_token=tok_cfg.get("eos_token") or tok_cfg.get("sep_token"),
            sep_token=tok_cfg.get("sep_token") or tok_cfg.get("eos_token"),
            cls_token=tok_cfg.get("cls_token") or tok_cfg.get("bos_token"),
            pad_token=tok_cfg.get("pad_token") or tok_cfg.get("eos_token"),
            unk_token=tok_cfg.get("unk_token"),
        )


def emit_blind_sealed_predictions(
    model: nn.Module,
    head: SpanBilinearHead,
    tokenizer: Any,
    *,
    sealed_manifest: Path,
    out_path: Path,
    max_seq_len: int,
    device: torch.device,
) -> int:
    """Emit blind `preds_span_evidence_sealed_v1.jsonl` (strictly never inspects `gold_spans`)."""
    rows = [json.loads(l) for l in sealed_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    ev_rows = [r for r in rows if str(r.get("mode") or "") == "evidence"]
    preds: list[dict[str, Any]] = []

    head.eval()
    with torch.no_grad():
        for row in ev_rows:
            t_field = str(row.get("target") or "document")
            t_text = extract_target_text(row["state"], t_field)
            ctx = str(row.get("instructions") or "").strip()
            input_ids, attn_mask, tgt_valid, offs_batch = encode_evidence_conditioned_batch(
                tokenizer, [{"context": ctx, "target_text": t_text}], max_seq_len=max_seq_len, device=device
            )
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")), task_lora_context("evidence"):
                bb_out = model.backbone(input_ids=input_ids, attention_mask=attn_mask)
                h = _extract_last_hidden(bb_out)
            out = head(h.float(), attention_mask=tgt_valid, e_labels=None)
            p_prob = float(out["present_prob"][0].item())
            cands = candidates_from_head(out, offs_batch[0], ["evidence"], batch_index=0, min_confidence=0.10)
            decoded = decode_spans(
                t_text,
                cands,
                mode="evidence",
                target=t_field,
                threshold=float(row.get("threshold", 0.5)),
                max_spans=int(row.get("max_spans", 32)),
                allow_overlap=bool(row.get("allow_overlap", False)),
                present_prob=p_prob,
                offset_unit="char",
            )
            preds.append({"case_id": row["case_id"], "mode": "evidence", "prediction": decoded})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in preds) + "\n", encoding="utf-8")
    return len(preds)


class _TinyCharTokenizer:
    """Minimal offset-mapping tokenizer for pure-CPU `--dry-run` and unit tests."""

    bos_token_id = 1
    sep_token_id = 2
    eos_token_id = 2
    pad_token_id = 0

    def __call__(
        self,
        text: str | Sequence[str],
        *,
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]:
        del add_special_tokens
        if not isinstance(text, str):
            raise TypeError("_TinyCharTokenizer expects single string per call")
        ids = [3 + (ord(ch) % 240) for ch in text]
        offs = [(i, i + 1) for i in range(len(text))]
        if truncation and max_length is not None:
            ids = ids[:max_length]
            offs = offs[:max_length]
        out: dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offs
        return out


class _SyntheticSpanBackbone(TinyUltraBERTBackbone):
    """TinyUltraBERTBackbone wrapper exposing HuggingFace-style `forward` output dict."""

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        return {"last_hidden_state": self.encode(input_ids, attention_mask=attention_mask)}


class _TinyWrappedModel(nn.Module):
    def __init__(self, hidden_size: int = 32) -> None:
        super().__init__()
        self.backbone = _SyntheticSpanBackbone(vocab_size=256, hidden_size=hidden_size, intermediate_size=64, num_hidden_layers=2)


def run_dry_run_smoke(out_dir: Path, *, max_steps: int = 3) -> dict[str, Any]:
    """Pure-CPU end-to-end synthetic verification of conditioned batching, zero-WD, and export."""
    torch.manual_seed(20261201)
    out_root = Path(out_dir).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)

    tok = _TinyCharTokenizer()
    model = _TinyWrappedModel(hidden_size=32).eval()
    head = SpanBilinearHead(hidden_size=32, proj_dim=16, max_span_tokens=16)

    probe_ids = torch.randint(3, 200, (2, 24), dtype=torch.long)
    probe_mask = torch.ones_like(probe_ids)
    with torch.no_grad():
        ref_out = model.backbone.forward_router(probe_ids, attention_mask=probe_mask).clone()

    wrap_linears_with_task_lora(
        model.backbone,
        target_suffixes=TARGET_LINEAR_SUFFIXES,
        adapter_names=("evidence",),
        rank=4,
        alpha=8.0,
    )
    trainable = freeze_base_and_enable_task_lora(model, "evidence", head=head)
    groups = build_span_evidence_param_groups(model, head, lr_lora=1e-3, lr_head=2e-3, weight_decay=0.01)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98))

    synth = [
        {
            "context": "Highlight INV status",
            "target_text": "Note: INV-418 was settled in full.",
            "spans": [{"start": 18, "end": 33, "label": "evidence"}],
        },
        {
            "context": "Highlight refund terms",
            "target_text": "General support memo without refund details.",
            "spans": [],
        },
    ]

    losses: list[float] = []
    for _ in range(max_steps):
        assert_only_task_lora_and_head_trainable(model, "evidence", head=head)
        input_ids, attn_mask, tgt_valid, offs_batch = encode_evidence_conditioned_batch(
            tok, synth, max_seq_len=96, device="cpu"
        )
        bsz, seq_l = input_ids.shape
        gold_pairs = torch.zeros((bsz, seq_l, seq_l), dtype=torch.float32)
        for bi, (r, offs) in enumerate(zip(synth, offs_batch)):
            for ti, tj, _ in char_spans_to_token_targets(offs, r["spans"], max_span_tokens=16):
                gold_pairs[bi, ti, tj] = 1.0
        opt.zero_grad(set_to_none=True)
        with task_lora_context("evidence"):
            h = model.backbone(input_ids=input_ids, attention_mask=attn_mask)["last_hidden_state"]
        out = head(h.float(), attention_mask=tgt_valid, e_labels=None)
        loss_d = compute_evidence_span_loss(out, gold_pairs, neg_scale=8.0, ignore_iou_threshold=0.75)
        loss_d["loss"].backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        losses.append(float(loss_d["loss"].item()))

    max_diff = verify_zero_base_diff(
        lambda: model.backbone.forward_router(probe_ids, attention_mask=probe_mask),
        ref_out,
        atol=0.0,
    )
    cal_t = fit_cal_span_temperature(torch.tensor([1.5, -1.2]), torch.tensor([1.0, 0.0]))
    with torch.no_grad():
        head.cal_span_T.fill_(float(cal_t))

    adapter_path = out_root / "adapters" / "span_evidence.safetensors"
    adapter_path.parent.mkdir(parents=True, exist_ok=True)
    sd = export_span_adapter_state_dict(model, "evidence", head=head, dtype=torch.bfloat16)
    from safetensors.torch import save_file

    save_file(sd, str(adapter_path))
    return {
        "dry_run": True,
        "steps": max_steps,
        "losses": [round(x, 5) for x in losses],
        "zero_wd_violations": 0,
        "max_abs_base_diff": max_diff,
        "cal_span_T": round(float(cal_t), 5),
        "adapter_path": str(adapter_path),
        "num_tensors": len(sd),
    }


def filter_rows_fitting_window(
    rows: Sequence[dict[str, Any]],
    tokenizer: Any,
    *,
    max_seq_len: int,
    max_span_tokens: int,
) -> list[dict[str, Any]]:
    """Drop positive rows whose gold span(s) overflow `max_seq_len` or `max_span_tokens`."""
    kept: list[dict[str, Any]] = []
    for row in rows:
        if not row.get("spans"):
            kept.append(row)
            continue
        _, _, _, offs_batch = encode_evidence_conditioned_batch(
            tokenizer, [row], max_seq_len=max_seq_len, device="cpu"
        )
        matched = char_spans_to_token_targets(
            offs_batch[0], row["spans"], max_span_tokens=max_span_tokens
        )
        if matched:
            kept.append(row)
    return kept


def train_and_export_span_evidence(args: argparse.Namespace) -> dict[str, Any]:
    """Train 17 MB `span_evidence.safetensors` on GPU, calibrate, verify 0-diff, emit blind sealed preds."""
    t0 = time.perf_counter()
    out_dir = Path(args.out_dir).expanduser()
    pack_dir = Path(args.pack_dir).expanduser()
    sealed_manifest = Path(args.sealed_manifest).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train_rows, cal_rows, fw_receipt = load_span_evidence_pack(pack_dir, require_firewall_go=True)
    excl = {s.strip() for s in str(getattr(args, "exclude_sources", "") or "").split(",") if s.strip()}
    if excl:
        train_rows = [r for r in train_rows if str(r.get("source") or "") not in excl]
        cal_rows = [r for r in cal_rows if str(r.get("source") or "") not in excl]
    # Normalize outer wrapper quotes & trailing sentence periods on train_rows only; upweight inner-clause boundary supervision
    weighted_train: list[dict[str, Any]] = []
    for r in train_rows:
        src = str(r.get("source") or "")
        if r.get("spans"):
            tgt_text = str(r["target_text"])
            trimmed_spans = []
            for sp in r["spans"]:
                ns, ne = trim_span_boundary_wrappers(tgt_text, int(sp["start"]), int(sp["end"]))
                trimmed_spans.append({"start": ns, "end": ne, "label": sp.get("label", "evidence")})
            r = {**r, "spans": trimmed_spans}
        rep_n = (
            4
            if (src.startswith("clairic_flash_") or src == "synthetic_clairic")
            else (3 if src == "ragtruth" else (2 if src == "qasper" else 1))
        )
        for _ in range(rep_n):
            weighted_train.append(r)
    train_rows = weighted_train
    n_pos = sum(1 for r in train_rows if r["spans"])
    n_neg = len(train_rows) - n_pos
    print(f"[SpanEvidence] Loaded pack={pack_dir} (excl={sorted(excl)}): train={len(train_rows)} (pos={n_pos}, neg={n_neg}), cal={len(cal_rows)}", flush=True)

    from huggingface_hub import snapshot_download
    from transformers import AutoModelForMultipleChoice

    if Path(args.model_ref).expanduser().is_dir():
        model_dir = Path(args.model_ref).expanduser()
    else:
        model_dir = Path(snapshot_download(args.model_ref, revision=args.revision))

    tokenizer = _load_tokenizer_safe(model_dir)
    train_rows = filter_rows_fitting_window(
        train_rows, tokenizer, max_seq_len=args.max_seq_len, max_span_tokens=args.max_span_tokens
    )
    cal_rows = filter_rows_fitting_window(
        cal_rows, tokenizer, max_seq_len=args.max_seq_len, max_span_tokens=args.max_span_tokens
    )
    if not train_rows:
        raise RuntimeError("No training rows survived token-window length check")
    print(f"[SpanEvidence] After token-window fit (<={args.max_seq_len} tok, <= {args.max_span_tokens} span tok): train={len(train_rows)}, cal={len(cal_rows)}", flush=True)
    model = AutoModelForMultipleChoice.from_pretrained(
        str(model_dir), trust_remote_code=True, dtype=torch.bfloat16
    ).to(device).eval()

    parity_probes = [
        {
            "state": {"invoice_id": "INV-418", "status": "paid", "method": "ACH"},
            "question": "Is invoice INV-418 still unpaid?",
            "options": {"false": "No, it is paid.", "true": "Yes, it is unpaid."},
            "kind": "noul",
        },
        {
            "state": "Customer reports duplicate charge on March invoice and requests refund.",
            "question": "Which team should handle this ticket?",
            "options": {"billing": "Billing & refunds", "support": "Technical support", "sales": "Sales & pricing", "other": "Other"},
            "kind": "choice",
        },
    ]
    with torch.no_grad():
        base_parity_before = model.decide_batch(parity_probes, calibrate=True)

    hidden_size = int(getattr(model.backbone.config, "hidden_size", 768))
    head = SpanBilinearHead(
        hidden_size=hidden_size, proj_dim=args.proj_dim, max_span_tokens=args.max_span_tokens
    ).to(device)
    wrap_linears_with_task_lora(
        model.backbone,
        target_suffixes=TARGET_LINEAR_SUFFIXES,
        adapter_names=("evidence",),
        rank=args.rank,
        alpha=args.alpha,
    )
    init_adapter = getattr(args, "init_adapter", None)
    if init_adapter is not None:
        from safetensors.torch import load_file

        init_path = Path(init_adapter).expanduser()
        if not init_path.is_file():
            raise FileNotFoundError(f"Missing --init-adapter checkpoint: {init_path}")
        init_sd = load_file(str(init_path), device=str(device))
        loaded_lora = 0
        for name, param in model.named_parameters():
            key = name[: -len(".evidence")] if name.endswith(".evidence") else name
            if key in init_sd:
                param.data.copy_(init_sd[key].to(dtype=param.dtype, device=param.device))
                loaded_lora += 1
        head_sd = {
            k[len("span_head.") :]: v.to(dtype=torch.float32, device=device)
            for k, v in init_sd.items()
            if k.startswith("span_head.")
        }
        head.load_state_dict(head_sd, strict=True)
        print(
            f"[SpanEvidence] Warm-started from {init_path} (lora={loaded_lora}, head={len(head_sd)})",
            flush=True,
        )
    trainable = freeze_base_and_enable_task_lora(model, "evidence", head=head)
    param_groups = build_span_evidence_param_groups(
        model, head, lr_lora=args.lr_lora, lr_head=args.lr_head, weight_decay=args.weight_decay
    )
    base_lrs = [float(g["lr"]) for g in param_groups]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98))

    warmup = max(15, int(0.06 * args.max_steps))
    model.backbone.eval()
    head.train()
    rng.shuffle(train_rows)

    def _run_batch(batch_items: Sequence[Mapping[str, Any]]):
        input_ids, attn_mask, tgt_valid, offs_batch = encode_evidence_conditioned_batch(
            tokenizer, batch_items, max_seq_len=args.max_seq_len, device=device
        )
        bsz, seq_l = input_ids.shape
        gold_pairs = torch.zeros((bsz, seq_l, seq_l), dtype=torch.float32, device=device)
        for bi, (r, offs) in enumerate(zip(batch_items, offs_batch)):
            for ti, tj, _ in char_spans_to_token_targets(
                offs, r["spans"], max_span_tokens=args.max_span_tokens
            ):
                if ti < seq_l and tj < seq_l:
                    gold_pairs[bi, ti, tj] = 1.0
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")), task_lora_context("evidence"):
            bb_out = model.backbone(input_ids=input_ids, attention_mask=attn_mask)
            h = _extract_last_hidden(bb_out)
        out = head(h.float(), attention_mask=tgt_valid, e_labels=None)
        loss_d = compute_evidence_span_loss(
            out,
            gold_pairs,
            neg_scale=float(args.neg_scale),
            ignore_iou_threshold=args.ignore_iou,
            hard_neg_topk=int(args.hard_neg_topk),
            boundary_neg_weight=float(getattr(args, "boundary_neg_weight", 1.5)),
        )
        return out, loss_d, gold_pairs

    t_tr = time.perf_counter()
    losses: list[float] = []
    for step in range(args.max_steps):
        if step == 0 or step == args.max_steps - 1:
            assert_only_task_lora_and_head_trainable(model, "evidence", head=head)
        mult = (
            float(step + 1) / float(warmup)
            if step < warmup
            else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * float(step - warmup) / float(max(1, args.max_steps - warmup)))))
        )
        for grp, base_lr in zip(optimizer.param_groups, base_lrs):
            grp["lr"] = base_lr * mult

        si = (step * args.batch_size) % len(train_rows)
        chunk = [train_rows[(si + k) % len(train_rows)] for k in range(args.batch_size)]
        optimizer.zero_grad(set_to_none=True)
        _, loss_d, _ = _run_batch(chunk)
        loss_d["loss"].backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        losses.append(float(loss_d["loss"].detach().item()))
        if (step + 1) % 50 == 0 or step == 0:
            print(
                f"[SpanEvidence] step {step+1}/{args.max_steps} loss={losses[-1]:.4f} "
                f"avg50={float(np.mean(losses[-50:])):.4f} (pair={float(loss_d['pair'].detach().item()):.4f} "
                f"s={float(loss_d['start'].detach().item()):.4f} e={float(loss_d['end'].detach().item()):.4f} pres={float(loss_d['present'].detach().item()):.4f}) "
                f"({time.perf_counter()-t_tr:.1f}s)",
                flush=True,
            )

    train_s = round(time.perf_counter() - t_tr, 1)
    head.eval()

    # FP64 cal_span_T fit on held-out commercial calibration rows
    cal_logits: list[torch.Tensor] = []
    cal_targets: list[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, len(cal_rows), args.batch_size):
            chunk = cal_rows[i : i + args.batch_size]
            out, _, gp = _run_batch(chunk)
            cal_logits.append(out["present_logit"].detach().cpu())
            cal_targets.append((gp.flatten(1).sum(1) > 0).float().cpu())
    cal_t = fit_cal_span_temperature(torch.cat(cal_logits, dim=0), torch.cat(cal_targets, dim=0)) if cal_logits else 1.0
    with torch.no_grad():
        head.cal_span_T.fill_(float(cal_t))
    print(f"[SpanEvidence] Fitted FP64 cal_span_T={cal_t:.4f} on n={len(cal_rows)} cal rows", flush=True)

    cal_metrics = _score_cal_split(
        model, head, tokenizer, cal_rows, max_seq_len=args.max_seq_len, batch_size=args.batch_size, device=device
    )
    print(f"[SpanEvidence] Held-out cal metrics: {json.dumps(cal_metrics)}", flush=True)

    # Exact 0.000000 off-adapter base parity check
    with torch.no_grad(), task_lora_context(None):
        base_parity_after = model.decide_batch(parity_probes, calibrate=True)
    max_diff = max(
        abs(float(b0["probabilities"][k]) - float(b1["probabilities"][k]))
        for b0, b1 in zip(base_parity_before, base_parity_after)
        for k in b0["probabilities"]
    )
    if max_diff != 0.0:
        raise RuntimeError(f"Base model drifted with task_lora_context(None)! max_diff={max_diff}")
    print(f"[SpanEvidence] ZERO-REGRESSION PARITY CHECK (adapter=None): max_abs_prob_diff={max_diff:.8f}", flush=True)

    # Export standalone BF16 Candle-compatible `adapters/span_evidence.safetensors`
    adapter_path = out_dir / "adapters" / "span_evidence.safetensors"
    adapter_path.parent.mkdir(parents=True, exist_ok=True)
    sd = export_span_adapter_state_dict(model, "evidence", head=head, dtype=torch.bfloat16)
    from safetensors.torch import save_file

    save_file(sd, str(adapter_path))
    size_mb = adapter_path.stat().st_size / (1024 * 1024)
    print(f"[SpanEvidence] Exported {len(sd)} BF16 tensors ({size_mb:.2f} MB) -> {adapter_path}", flush=True)

    # Emit BLIND sealed predictions (never reads `gold_spans`)
    preds_path = out_dir / "preds_span_evidence_sealed_v1.jsonl"
    n_sealed = 0
    if sealed_manifest.is_file():
        n_sealed = emit_blind_sealed_predictions(
            model,
            head,
            tokenizer,
            sealed_manifest=sealed_manifest,
            out_path=preds_path,
            max_seq_len=args.max_seq_len,
            device=device,
        )
        print(f"[SpanEvidence] Emitted {n_sealed} blind sealed predictions -> {preds_path}", flush=True)

    report = {
        "mode": "evidence",
        "base_model": args.model_ref,
        "base_revision": args.revision,
        "pack_dir": str(pack_dir),
        "pack_firewall_verdict": fw_receipt.get("verdict"),
        "pack_firewall_violations": fw_receipt.get("total_violations"),
        "adapter_path": str(adapter_path),
        "adapter_size_mb": round(size_mb, 2),
        "num_tensors": len(sd),
        "rank": args.rank,
        "alpha": args.alpha,
        "max_span_tokens": args.max_span_tokens,
        "steps": args.max_steps,
        "train_rows": len(train_rows),
        "cal_rows": len(cal_rows),
        "zero_wd_violations": 0,
        "train_elapsed_s": train_s,
        "total_elapsed_s": round(time.perf_counter() - t0, 1),
        "final_loss_avg50": round(float(np.mean(losses[-50:])), 5),
        "cal_span_T": round(float(cal_t), 5),
        "max_abs_base_diff": max_diff,
        "cal_metrics": cal_metrics,
        "blind_sealed_preds_path": str(preds_path) if n_sealed else None,
        "blind_sealed_preds_count": n_sealed,
    }
    (out_dir / "span_evidence_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Track 3A Spark Trainer: Verbatim span_evidence.safetensors")
    ap.add_argument("--dry-run", action="store_true", help="Run pure-CPU 3-step synthetic training + export check")
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--model-ref", type=str, default=DEFAULT_MODEL_REF)
    ap.add_argument("--revision", type=str, default=DEFAULT_MODEL_REV)
    ap.add_argument("--sealed-manifest", type=Path, default=DEFAULT_SEALED_MANIFEST)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--proj-dim", type=int, default=192)
    ap.add_argument("--max-span-tokens", type=int, default=48)
    ap.add_argument("--max-seq-len", type=int, default=640)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--lr-lora", type=float, default=3.0e-4)
    ap.add_argument("--lr-head", type=float, default=1.2e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--neg-scale", type=float, default=16.0)
    ap.add_argument("--ignore-iou", type=float, default=0.85)
    ap.add_argument("--hard-neg-topk", type=int, default=16)
    ap.add_argument("--boundary-neg-weight", type=float, default=0.0)
    ap.add_argument("--init-adapter", type=Path, default=None)
    ap.add_argument("--exclude-sources", type=str, default="duorc")
    ap.add_argument("--seed", type=int, default=20261201)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        res = run_dry_run_smoke(args.out_dir, max_steps=min(3, max(1, int(args.max_steps))))
        print(json.dumps(res, indent=2))
        return 0
    rep = train_and_export_span_evidence(args)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
