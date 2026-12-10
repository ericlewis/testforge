#!/usr/bin/env python3
"""Evaluate Frozen Qwen4-35B-A3B Before (1-tok Logprob) vs After (Clef Head) on `fixed-1k` & RW-V2.

Produces a unified Before -> After comparison covering:
  1. Full 1,000-row `fixed-1k` (`DI 0.3`, explicitly tagged `panel_scope: incomplete_screen_not_official_di`,
     targeting `HomeAppliance`, `When2Call`, `MMLU-Pro`, `GSM8K`, `BFCL`, `RouterBench`, plus sub-question
     `Brier`, `ECE`, and `soft_nll`).
  2. Matched `realworld_multimodal_v2` (160 real/blank/swap VQA images) testing zero-shot transfer
     through Qwen4's native ViT -> QSA layers -> Clef head.
  3. Exact B200 single-pass latency (`ms` p50/p95 & peak VRAM) for `1q` vs shared-state `1+9q`.
"""

from __future__ import annotations

import argparse
import collections
from contextlib import contextmanager
import gzip
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from bench_qwen4_35b_a3b_spark import (  # noqa: E402
    OPTION_ALPHABET,
    _answer_from_prediction,
    _router_quality_score,
    format_state_text,
    score_dataset_slice,
)
from build_realworld_multimodal_v2 import load_realworld_v2_as_ood_items  # noqa: E402
from summarize_di03_english_split import build_english_breakout_report  # noqa: E402
from testforge.calibration.metrics import evaluate_predictions  # noqa: E402
from testforge.core.types import KIND_TO_TYPE_ID  # noqa: E402
from testforge.eval.di_herb_eg2_engine import _resolve_noul_probabilities  # noqa: E402
from testforge.eval.di_herb_rust_engine import _remap_answer, format_systemone_question  # noqa: E402
from testforge.eval.vision_ood_gate import make_blank_control_image  # noqa: E402
from testforge.modeling.herb_embeddinggemma2 import (  # noqa: E402
    _serialize_state_text,
    apply_eg2_modality_type_calibrator,
    infer_eg2_item_modality,
    move_model_inputs,
    ordered_option_pairs,
)
from testforge.modeling.herb_qwen4_clef import (  # noqa: E402
    DEFAULT_QWEN4_MODEL_ID,
    HerbQwen4Clef,
    _backbone_has_linear_attention,
    build_option_token_ids_tensor,
    load_qwen4_clef_checkpoint,
    move_qwen4_backbone_to_device,
    prepare_qwen4_decision_batch,
    prepare_qwen4_shared_prefix_row,
    prepare_qwen4_shared_state_isolated_row,
    split_row_into_independent_questions,
)

EVAL_PACKING_MODES: tuple[str, ...] = (
    "packed",
    "independent",
    "shared_prefix_fork",
    "batched_prefix_fork",
    "shared_state_isolated",
    "compare",
)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")


def _load_fixed1k_rows(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.name.endswith(".gz") else open
    rows: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for raw in fh:
            if raw.strip():
                rows.append(json.loads(raw))
    return rows


def _percentile_ms(xs: Sequence[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = min(len(s) - 1, max(0, math.ceil(len(s) * q) - 1))
    return round(float(s[idx]), 2)


def compute_subquestion_calibration_metrics(
    rows: Sequence[Mapping[str, Any]],
    preds_by_rid: Mapping[str, Mapping[str, Any]],
    *,
    return_included_ids: bool = False,
    allowed_question_ids: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Compute sub-question `Brier`, `ECE`, `soft_nll`, `mean_conf`, exclusions, and imputations against `expected`."""
    probs_all: list[list[float]] = []
    targets_all: list[list[float]] = []
    qtypes_all: list[int] = []
    included_pairs: list[tuple[str, str]] = []
    n_total_questions = 0
    excluded_by_reason: dict[str, int] = {}
    excluded_by_dataset: dict[str, int] = {}
    imputation_counts: dict[str, int] = {}

    def _record_exclusion(reason: str, ds_name: str) -> None:
        excluded_by_reason[reason] = excluded_by_reason.get(reason, 0) + 1
        excluded_by_dataset[ds_name] = excluded_by_dataset.get(ds_name, 0) + 1

    for row in rows:
        ev = row.get("_evaluation") or {}
        rid = str(ev.get("run_id") or row.get("id"))
        ds_name = str(ev.get("dataset") or row.get("dataset") or "unknown")
        pred_map = preds_by_rid.get(rid) or {}
        qs = row.get("questions") or {}
        exp_map = row.get("expected") or {}
        for key, qspec in qs.items():
            key_str = str(key)
            if allowed_question_ids is not None and (rid, key_str) not in allowed_question_ids:
                continue
            n_total_questions += 1
            if key not in exp_map:
                _record_exclusion("missing_expected_key", ds_name)
                continue
            if key not in pred_map or not isinstance(pred_map[key], Mapping):
                _record_exclusion("missing_prediction", ds_name)
                continue
            payload, score_remap = format_systemone_question(qspec)
            kind = str(payload["type"]).lower()
            ans = pred_map[key]
            gold = exp_map[key]
            raw_pmap = ans.get("probabilities")
            pmap = raw_pmap if isinstance(raw_pmap, Mapping) else {}
            if kind == "noul":
                if gold is None:
                    _record_exclusion("noul_null_gold", ds_name)
                    continue
                if isinstance(gold, bool):
                    g_bool = gold
                else:
                    g_norm = str(gold).strip().lower()
                    if g_norm in ("true", "yes", "1"):
                        g_bool = True
                    elif g_norm in ("false", "no", "0"):
                        g_bool = False
                    else:
                        _record_exclusion("noul_unrecognized_gold", ds_name)
                        continue
                if ans.get("noul") is not None:
                    p_t = float(ans["noul"])
                elif pmap.get("true") is not None:
                    p_t = float(pmap["true"])
                else:
                    p_t = 0.5
                    imputation_counts["noul_default_0.5"] = imputation_counts.get("noul_default_0.5", 0) + 1
                p_f = max(0.0, min(1.0, 1.0 - p_t))
                probs_all.append([p_f, p_t])
                targets_all.append([0.0, 1.0] if g_bool else [1.0, 0.0])
                qtypes_all.append(KIND_TO_TYPE_ID["noul"])
                included_pairs.append((rid, key_str))
            elif kind == "score":
                if gold is None:
                    _record_exclusion("score_null_gold", ds_name)
                    continue
                levels = list(payload["criteria"])
                gold_str = str(gold)
                if score_remap is not None and gold_str in score_remap:
                    g_idx = score_remap.index(gold_str)
                elif gold in levels:
                    g_idx = levels.index(gold)
                else:
                    str_levels = [str(v) for v in levels]
                    if gold_str in str_levels:
                        g_idx = str_levels.index(gold_str)
                    elif gold_str.isdigit() and 0 <= int(gold_str) < len(levels):
                        g_idx = int(gold_str)
                    else:
                        _record_exclusion("score_unrecognized_gold", ds_name)
                        continue
                key_order = list(score_remap) if score_remap is not None else [str(i) for i in range(len(levels))]
                if all(k in pmap for k in key_order):
                    vec = [max(0.0, float(pmap[k])) for k in key_order]
                elif all(str(v) in pmap for v in levels):
                    vec = [max(0.0, float(pmap[str(v)])) for v in levels]
                else:
                    k_keys = [str(i) for i in range(len(levels))]
                    vec = [max(0.0, float(pmap.get(k, 0.0))) for k in k_keys]
                tot = sum(vec)
                if tot > 1e-12:
                    vec = [v / tot for v in vec]
                else:
                    vec = [1.0 / len(levels)] * len(levels)
                    imputation_counts["score_uniform_fallback"] = (
                        imputation_counts.get("score_uniform_fallback", 0) + 1
                    )
                t_vec = [1.0 if i == g_idx else 0.0 for i in range(len(levels))]
                probs_all.append(vec)
                targets_all.append(t_vec)
                qtypes_all.append(KIND_TO_TYPE_ID["score"])
                included_pairs.append((rid, key_str))
            else:
                crit = payload.get("criteria") or {}
                c_keys = [str(k) for k in crit.keys()]
                if len(c_keys) < 2:
                    _record_exclusion("choice_lt2_options", ds_name)
                    continue
                if gold is None:
                    _record_exclusion("choice_null_gold", ds_name)
                    continue
                g_str = str(gold)
                if g_str not in c_keys:
                    _record_exclusion("choice_unrecognized_gold", ds_name)
                    continue
                vec = [max(0.0, float(pmap.get(k, 0.0))) for k in c_keys]
                tot = sum(vec)
                if tot > 1e-12:
                    vec = [v / tot for v in vec]
                else:
                    vec = [1.0 / len(c_keys)] * len(c_keys)
                    imputation_counts["choice_uniform_fallback"] = (
                        imputation_counts.get("choice_uniform_fallback", 0) + 1
                    )
                t_vec = [1.0 if k == g_str else 0.0 for k in c_keys]
                probs_all.append(vec)
                targets_all.append(t_vec)
                qtypes_all.append(KIND_TO_TYPE_ID["choice"])
                included_pairs.append((rid, key_str))

    sorted_pairs = sorted(included_pairs)
    ids_sha256 = hashlib.sha256("\n".join(f"{r}\t{k}" for r, k in sorted_pairs).encode("utf-8")).hexdigest()
    n_sub = len(probs_all)
    n_excluded = sum(excluded_by_reason.values())
    cov_rate = round(n_sub / float(n_total_questions), 5) if n_total_questions > 0 else 0.0

    if not probs_all:
        out: dict[str, Any] = {
            "n_subquestions": 0,
            "accuracy": 0.0,
            "brier": 0.0,
            "ece": 0.0,
            "soft_nll": 0.0,
            "mean_conf": 0.0,
        }
    else:
        ev = evaluate_predictions(probs_all, targets_all, qtypes_all)
        out = {
            "n_subquestions": int(ev["n_rows"]),
            "accuracy": round(float(ev["accuracy"]), 5),
            "brier": round(float(ev["brier"]), 5),
            "ece": round(float(ev["ece"]), 5),
            "soft_nll": round(float(ev["soft_nll"]), 5),
            "mean_conf": round(float(ev["mean_conf"]), 5),
        }
    out.update(
        {
            "n_total_questions": n_total_questions,
            "n_excluded": n_excluded,
            "coverage_rate": cov_rate,
            "excluded_by_reason": dict(sorted(excluded_by_reason.items())),
            "excluded_by_dataset": dict(sorted(excluded_by_dataset.items())),
            "imputation_counts": dict(sorted(imputation_counts.items())),
            "matched_question_ids_sha256": ids_sha256,
        }
    )
    if return_included_ids:
        out["included_question_ids"] = [[r, k] for r, k in sorted_pairs]
    return out


def compute_matched_calibration_comparison(
    rows: Sequence[Mapping[str, Any]],
    before_preds: Mapping[str, Mapping[str, Any]],
    after_preds: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare Before vs After sub-question calibration strictly on the matched included-ID intersection."""
    before_full = compute_subquestion_calibration_metrics(rows, before_preds, return_included_ids=True)
    after_full = compute_subquestion_calibration_metrics(rows, after_preds, return_included_ids=True)
    before_ids = {(str(r), str(k)) for r, k in before_full["included_question_ids"]}
    after_ids = {(str(r), str(k)) for r, k in after_full["included_question_ids"]}
    matched_ids = before_ids & after_ids

    acos_ids: set[tuple[str, str]] = set()
    non_acos_ids: set[tuple[str, str]] = set()
    k_le_26_ids: set[tuple[str, str]] = set()
    k_gt_26_ids: set[tuple[str, str]] = set()
    for row in rows:
        ev = row.get("_evaluation") or {}
        rid = str(ev.get("run_id") or row.get("id"))
        ds_name = str(ev.get("dataset") or row.get("dataset") or "unknown")
        for key, qspec in (row.get("questions") or {}).items():
            qid = (rid, str(key))
            if qid not in matched_ids:
                continue
            if ds_name == "ACOS":
                acos_ids.add(qid)
            else:
                non_acos_ids.add(qid)
            opt_items, qtype, _ = build_zero_shot_option_mapping(qspec)
            if qtype != "noul" and len(opt_items) > 26:
                k_gt_26_ids.add(qid)
            else:
                k_le_26_ids.add(qid)

    k_le_26_non_acos_ids = k_le_26_ids & non_acos_ids
    slice_id_sets: dict[str, set[tuple[str, str]]] = {
        "overall": matched_ids,
        "acos_only": acos_ids,
        "non_acos": non_acos_ids,
        "k_le_26": k_le_26_ids,
        "k_le_26_non_acos": k_le_26_non_acos_ids,
        "k_gt_26": k_gt_26_ids,
    }

    slices_out: dict[str, dict[str, Any]] = {}
    for slice_name, s_ids in slice_id_sets.items():
        b_slice = compute_subquestion_calibration_metrics(rows, before_preds, allowed_question_ids=s_ids)
        a_slice = compute_subquestion_calibration_metrics(rows, after_preds, allowed_question_ids=s_ids)
        slices_out[slice_name] = {
            "n_matched": len(s_ids),
            "before": b_slice,
            "after": a_slice,
        }

    matched_sha = hashlib.sha256("\n".join(f"{r}\t{k}" for r, k in sorted(matched_ids)).encode("utf-8")).hexdigest()
    n_total = int(before_full["n_total_questions"])
    cov_rate = round(len(matched_ids) / float(n_total), 5) if n_total > 0 else 0.0

    def _arm_summary(res: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "n_subquestions": int(res["n_subquestions"]),
            "n_excluded": int(res["n_excluded"]),
            "coverage_rate": float(res["coverage_rate"]),
            "excluded_by_reason": dict(res["excluded_by_reason"]),
            "excluded_by_dataset": dict(res["excluded_by_dataset"]),
            "imputation_counts": dict(res["imputation_counts"]),
            "matched_question_ids_sha256": str(res["matched_question_ids_sha256"]),
        }

    return {
        "n_total_questions": n_total,
        "n_before": len(before_ids),
        "n_after": len(after_ids),
        "n_matched": len(matched_ids),
        "n_before_only": len(before_ids - after_ids),
        "n_after_only": len(after_ids - before_ids),
        "id_set_identical": before_ids == after_ids,
        "coverage_rate": cov_rate,
        "matched_question_ids_sha256": matched_sha,
        "before_arm": _arm_summary(before_full),
        "after_arm": _arm_summary(after_full),
        "slices": slices_out,
    }


def _extract_di_benchmark_slices(slice_metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Pull canonical headline benchmark names cleanly from `per_dataset`."""
    pd = slice_metrics.get("per_dataset") or {}
    targets = {
        "HomeAppliance": "Home appliance simulator",
        "When2Call": "When2Call MCQ",
        "MMLU-Pro": "MMLU-Pro",
        "GSM8K": "GSM8K",
        "BFCL": "BFCL",
        "RouterBench": "RouterBench",
    }
    out: dict[str, Any] = {}
    for alias, ds_name in targets.items():
        if ds_name in pd:
            out[alias] = pd[ds_name]
    return out


def _extract_special_token_signature(
    input_ids_1d: Sequence[int],
    attention_mask_1d: Sequence[int],
    tokenizer: Any,
) -> dict[str, Any]:
    """Extract active non-pad token IDs and special-token `(pos, id)` pairs."""
    special_ids: set[int] = set(int(x) for x in (getattr(tokenizer, "all_special_ids", None) or ()))
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        val = getattr(tokenizer, attr, None)
        if val is not None:
            special_ids.add(int(val))
    active_ids = [int(tid) for tid, m in zip(input_ids_1d, attention_mask_1d) if int(m) != 0]
    active_specials = [(pos, tid) for pos, tid in enumerate(active_ids) if tid in special_ids]
    return {
        "active_ids": active_ids,
        "active_specials": active_specials,
        "pad_count": len(input_ids_1d) - len(active_ids),
    }


def _render_chat_template_text(
    processor: Any | None,
    messages: Sequence[Mapping[str, Any]],
    *,
    add_generation_prompt: bool,
) -> str:
    """Render chat messages into a canonical template string when supported."""
    if processor is not None and hasattr(processor, "apply_chat_template"):
        try:
            rendered = processor.apply_chat_template(
                [list(messages)],
                tokenize=False,
                add_generation_prompt=bool(add_generation_prompt),
                enable_thinking=False,
            )
            if isinstance(rendered, str):
                return rendered
            if isinstance(rendered, (list, tuple)) and rendered and isinstance(rendered[0], str):
                return str(rendered[0])
        except (TypeError, ValueError):
            pass
    parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content")
        if isinstance(content, list):
            txt = "".join(str(p.get("text", "")) for p in content if isinstance(p, Mapping) and p.get("type") == "text")
        else:
            txt = str(content or "")
        parts.append(f"[{role}]{txt}\n")
    if add_generation_prompt:
        parts.append("<asst>")
    return "".join(parts)


def _tokenize_chat_messages(
    processor: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    add_generation_prompt: bool,
) -> tuple[list[int], list[int]]:
    """Tokenize a 1-item chat conversation identically to `score_zero_shot_1tok_logprob_batch`."""
    tokenizer = getattr(processor, "tokenizer", processor)
    orig_side = getattr(tokenizer, "padding_side", "right")
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "left"
    try:
        if hasattr(processor, "apply_chat_template"):
            try:
                batch_in = dict(
                    processor.apply_chat_template(
                        [list(messages)],
                        tokenize=True,
                        return_dict=True,
                        add_generation_prompt=bool(add_generation_prompt),
                        return_tensors="pt",
                        padding=True,
                        enable_thinking=False,
                    )
                )
            except TypeError:
                content = messages[-1]["content"]
                txt = (
                    "".join(str(p.get("text", "")) for p in content if isinstance(p, Mapping) and p.get("type") == "text")
                    if isinstance(content, list)
                    else str(content)
                )
                batch_in = dict(tokenizer([txt], padding=True, truncation=False, return_tensors="pt"))
        else:
            content = messages[-1]["content"]
            txt = str(content)
            batch_in = dict(tokenizer([txt], padding=True, truncation=False, return_tensors="pt"))
    finally:
        if hasattr(tokenizer, "padding_side"):
            tokenizer.padding_side = orig_side

    ids_row = [int(x) for x in batch_in["input_ids"][0].detach().cpu().tolist()]
    att_tensor = batch_in.get("attention_mask")
    att_row = (
        [int(x) for x in att_tensor[0].detach().cpu().tolist()]
        if att_tensor is not None
        else [1] * len(ids_row)
    )
    return ids_row, att_row


def _inspect_prompt_delimiters(
    prompt_text: str,
    system_message: str | None,
    *,
    add_generation_prompt: bool,
) -> dict[str, Any]:
    """Capture structural delimiters, question/option formatting, and response cues."""
    return {
        "has_context_header": prompt_text.startswith("Context:\n") or ("\nContext:\n" in prompt_text),
        "has_zs_question_header": ("Question:\n" in prompt_text) or ("Question 1:\n" in prompt_text),
        "has_legacy_question_header": ("Question: " in prompt_text) or ("Question 1: " in prompt_text),
        "has_zs_options_header": "\n\nOptions:\n" in prompt_text,
        "has_legacy_options_header": "\nOptions:" in prompt_text,
        "has_letter_option_delimiter": ") " in prompt_text,
        "has_bullet_option_delimiter": "\n- " in prompt_text,
        "response_cue": ("\n\nAnswer:" if prompt_text.endswith("Answer:") else ""),
        "add_generation_prompt": bool(add_generation_prompt),
        "has_system_message": system_message is not None,
        "system_message": system_message or "",
    }


def _snapshot_clef_eval_items(
    processor: Any | None,
    rows: Sequence[Mapping[str, Any]],
    *,
    prompt_style: str,
    eval_packing_mode: str,
    max_state_chars: int,
    max_seq_len: int,
) -> list[dict[str, Any]]:
    """Render and optionally tokenize Clef eval items (`independent` or `packed`)."""
    from testforge.modeling.herb_qwen4_clef import _format_single_row_prompt

    style_norm = str(prompt_style or "clef_legacy").strip().lower()
    add_gen = style_norm != "clef_legacy"
    packed_rows, meta_rows = _build_clef_eval_rows(rows, preserve_choice_order=add_gen)

    items: list[tuple[int, str, dict[str, Any]]] = []
    if eval_packing_mode == "independent":
        for ri, (prow, rmeta) in enumerate(zip(packed_rows, meta_rows)):
            for (qid, _kind, _remap), ind_r in zip(rmeta, split_row_into_independent_questions(prow)):
                items.append((ri, str(qid), ind_r))
    else:
        for ri, prow in enumerate(packed_rows):
            items.append((ri, "*", prow))

    tokenizer = getattr(processor, "tokenizer", processor) if processor is not None else None
    snaps: list[dict[str, Any]] = []
    for ri, qid, item in items:
        untrunc_txt, _, _, _ = _format_single_row_prompt(
            item, max_state_chars=0, strip_state=False, prompt_style=style_norm
        )
        p_txt, _q_meta, imgs, sys_msg = _format_single_row_prompt(
            item, max_state_chars=int(max_state_chars), strip_state=False, prompt_style=style_norm
        )
        char_truncated = (p_txt != untrunc_txt) or ("...[state truncated]..." in p_txt)
        content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in imgs]
        content.append({"type": "text", "text": p_txt})
        msgs: list[dict[str, Any]] = []
        if sys_msg is not None:
            msgs.append({"role": "system", "content": sys_msg})
        msgs.append({"role": "user", "content": content})

        rendered_chat = _render_chat_template_text(processor, msgs, add_generation_prompt=add_gen)
        delimiters = _inspect_prompt_delimiters(p_txt, sys_msg, add_generation_prompt=add_gen)

        active_ids: list[int] = []
        active_specials: list[tuple[int, int]] = []
        anchor_positions: list[int] = []
        seq_truncated = False
        overflow_error = False
        if processor is not None:
            try:
                batch = prepare_qwen4_decision_batch(
                    processor,
                    [item],
                    max_state_chars=int(max_state_chars),
                    max_seq_len=int(max_seq_len) if int(max_seq_len) > 0 else None,
                    on_overflow="truncate_state",
                    prompt_style=style_norm,
                )
                ids_row = [int(x) for x in batch["model_inputs"]["input_ids"][0].detach().cpu().tolist()]
                att_tensor = batch["model_inputs"].get("attention_mask")
                att_row = (
                    [int(x) for x in att_tensor[0].detach().cpu().tolist()]
                    if att_tensor is not None
                    else [1] * len(ids_row)
                )
                sig = _extract_special_token_signature(ids_row, att_row, tokenizer)
                active_ids = sig["active_ids"]
                active_specials = sig["active_specials"]
                anchor_positions = [int(x) for x in batch["anchor_positions"]]

                untrunc_batch = prepare_qwen4_decision_batch(
                    processor,
                    [item],
                    max_state_chars=0,
                    max_seq_len=None,
                    on_overflow="truncate_state",
                    prompt_style=style_norm,
                )
                u_ids = [int(x) for x in untrunc_batch["model_inputs"]["input_ids"][0].detach().cpu().tolist()]
                u_att_t = untrunc_batch["model_inputs"].get("attention_mask")
                u_att = [int(x) for x in u_att_t[0].detach().cpu().tolist()] if u_att_t is not None else [1] * len(u_ids)
                u_active = _extract_special_token_signature(u_ids, u_att, tokenizer)["active_ids"]
                seq_truncated = active_ids != u_active
            except ValueError:
                overflow_error = True
                seq_truncated = True

        snaps.append(
            {
                "row_index": ri,
                "qid": qid,
                "system_message": sys_msg or "",
                "user_text": p_txt,
                "rendered_chat_text": rendered_chat,
                "delimiters": delimiters,
                "active_ids": active_ids,
                "active_specials": active_specials,
                "anchor_positions": anchor_positions,
                "truncation_flags": {
                    "state_truncated": bool(char_truncated or seq_truncated),
                    "char_truncated": bool(char_truncated),
                    "seq_truncated": bool(seq_truncated),
                    "overflow_error": bool(overflow_error),
                    "max_state_chars": int(max_state_chars),
                    "max_seq_len": int(max_seq_len),
                },
            }
        )
    return snaps


def _snapshot_native_before_items(
    processor: Any | None,
    rows: Sequence[Mapping[str, Any]],
    *,
    max_seq_len: int,
) -> list[dict[str, Any]]:
    """Render and optionally tokenize native `Before` (`score_zero_shot_1tok_logprob_batch`) items."""
    tokenizer = getattr(processor, "tokenizer", processor) if processor is not None else None
    snaps: list[dict[str, Any]] = []
    for ri, row in enumerate(rows):
        state_txt = format_state_text(row.get("state"))
        for qid, qspec in (row.get("questions") or {}).items():
            opt_items, _qtype, _ = build_zero_shot_option_mapping(qspec)
            msgs = build_zero_shot_question_prompt(state_txt, qspec, opt_items)
            sys_msg = str(msgs[0]["content"])
            user_txt = str(msgs[1]["content"])
            rendered_chat = _render_chat_template_text(processor, msgs, add_generation_prompt=True)
            delimiters = _inspect_prompt_delimiters(user_txt, sys_msg, add_generation_prompt=True)

            active_ids: list[int] = []
            active_specials: list[tuple[int, int]] = []
            anchor_positions: list[int] = []
            exceeds_max_seq_len = False
            if processor is not None:
                ids_row, att_row = _tokenize_chat_messages(processor, msgs, add_generation_prompt=True)
                sig = _extract_special_token_signature(ids_row, att_row, tokenizer)
                active_ids = sig["active_ids"]
                active_specials = sig["active_specials"]
                anchor_positions = [max(0, len(active_ids) - 1)]
                exceeds_max_seq_len = bool(int(max_seq_len) > 0 and len(active_ids) > int(max_seq_len))

            snaps.append(
                {
                    "row_index": ri,
                    "qid": str(qid),
                    "system_message": sys_msg,
                    "user_text": user_txt,
                    "rendered_chat_text": rendered_chat,
                    "delimiters": delimiters,
                    "active_ids": active_ids,
                    "active_specials": active_specials,
                    "anchor_positions": anchor_positions,
                    "truncation_flags": {
                        "state_truncated": False,
                        "exceeds_max_seq_len": bool(exceeds_max_seq_len),
                        "max_state_chars": 0,
                        "max_seq_len": int(max_seq_len),
                    },
                }
            )
    return snaps


def _compare_same_path_zero_residual(
    zr_snaps: Sequence[Mapping[str, Any]],
    tr_snaps: Sequence[Mapping[str, Any]],
    *,
    tokenized: bool,
) -> dict[str, Any]:
    """Verify exact rendered, delimiter, special-token, truncation, and token-ID identity on the Clef path."""
    rendered_mismatches = 0
    delimiter_mismatches = 0
    special_token_mismatches = 0
    truncation_flag_mismatches = 0
    token_id_mismatches = 0
    sample_diffs: list[dict[str, Any]] = []

    count_mismatch = len(zr_snaps) != len(tr_snaps)
    for idx, (a, b) in enumerate(zip(zr_snaps, tr_snaps)):
        r_diff = (
            a["user_text"] != b["user_text"]
            or a["system_message"] != b["system_message"]
            or a["rendered_chat_text"] != b["rendered_chat_text"]
        )
        d_diff = a["delimiters"] != b["delimiters"]
        t_diff = a["truncation_flags"] != b["truncation_flags"]
        s_diff = bool(tokenized) and (a["active_specials"] != b["active_specials"])
        id_diff = bool(tokenized) and (
            a["active_ids"] != b["active_ids"] or a["anchor_positions"] != b["anchor_positions"]
        )
        if r_diff:
            rendered_mismatches += 1
        if d_diff:
            delimiter_mismatches += 1
        if t_diff:
            truncation_flag_mismatches += 1
        if s_diff:
            special_token_mismatches += 1
        if id_diff:
            token_id_mismatches += 1
        if (r_diff or d_diff or t_diff or s_diff or id_diff) and len(sample_diffs) < 3:
            sample_diffs.append(
                {
                    "item_index": idx,
                    "row_index": a["row_index"],
                    "qid": a["qid"],
                    "rendered_diff": r_diff,
                    "delimiter_diff": d_diff,
                    "truncation_diff": t_diff,
                    "special_token_diff": s_diff,
                    "token_id_diff": id_diff,
                    "zero_residual_truncation": a["truncation_flags"],
                    "trained_truncation": b["truncation_flags"],
                }
            )

    items_checked = min(len(zr_snaps), len(tr_snaps))
    passed = (
        (items_checked > 0)
        and (not count_mismatch)
        and rendered_mismatches == 0
        and delimiter_mismatches == 0
        and truncation_flag_mismatches == 0
        and ((not tokenized) or (special_token_mismatches == 0 and token_id_mismatches == 0))
    )
    return {
        "comparison_kind": "input_parity",
        "input_parity_scope": "same_path_zero_residual",
        "is_paired_score_delta": False,
        "pass": bool(passed),
        "items_checked": items_checked,
        "item_count_mismatch": bool(count_mismatch),
        "rendered_prompt_mismatches": rendered_mismatches,
        "template_delimiter_mismatches": delimiter_mismatches,
        "special_token_mismatches": special_token_mismatches,
        "truncation_flag_mismatches": truncation_flag_mismatches,
        "token_id_mismatches": token_id_mismatches,
        "token_ids_identical": bool(tokenized and passed),
        "special_tokens_identical": bool(tokenized and not count_mismatch and special_token_mismatches == 0),
        "truncation_flags_identical": bool(not count_mismatch and truncation_flag_mismatches == 0),
        "sample_diffs": sample_diffs,
    }


def _compare_native_before_vs_clef_after(
    before_snaps: Sequence[Mapping[str, Any]],
    after_snaps: Sequence[Mapping[str, Any]],
    *,
    after_prompt_style: str,
    eval_packing_mode: str,
    tokenized: bool,
) -> dict[str, Any]:
    """Compare native `Before` vs `After` Clef honestly as a `pipeline_comparison` with structural diffs."""
    diff_tags: set[str] = set()
    delimiter_diff_keys: set[str] = set()
    sample_diffs: list[dict[str, Any]] = []

    rendered_matches = 0
    rendered_mismatches = 0
    token_id_matches = 0
    token_id_mismatches = 0
    special_token_matches = 0
    special_token_mismatches = 0
    truncation_flag_matches = 0
    truncation_flag_mismatches = 0

    before_by_key = {(s["row_index"], s["qid"]): s for s in before_snaps}
    after_by_key = {(s["row_index"], s["qid"]): s for s in after_snaps}

    if eval_packing_mode != "independent" or len(before_snaps) != len(after_snaps):
        diff_tags.add(f"packing_mismatch:{eval_packing_mode}_vs_native_per_question")
        rendered_mismatches = len(before_snaps)
        token_id_mismatches = len(before_snaps) if tokenized else 0
        special_token_mismatches = len(before_snaps) if tokenized else 0
        truncation_flag_mismatches = sum(
            1
            for s in after_snaps
            if s["truncation_flags"].get("state_truncated") or s["truncation_flags"].get("overflow_error")
        )
    else:
        for key, b in before_by_key.items():
            a = after_by_key.get(key)
            if a is None:
                diff_tags.add("missing_after_question")
                rendered_mismatches += 1
                if tokenized:
                    token_id_mismatches += 1
                    special_token_mismatches += 1
                continue
            same_rendered = (
                b["user_text"] == a["user_text"]
                and b["system_message"] == a["system_message"]
                and b["rendered_chat_text"] == a["rendered_chat_text"]
            )
            if same_rendered:
                rendered_matches += 1
            else:
                rendered_mismatches += 1
                if b["system_message"] != a["system_message"]:
                    diff_tags.add("system_message_diff")
                if b["delimiters"] != a["delimiters"]:
                    for dk in b["delimiters"]:
                        if b["delimiters"][dk] != a["delimiters"].get(dk):
                            delimiter_diff_keys.add(dk)
                    diff_tags.add("delimiter_diff")
                elif b["user_text"] != a["user_text"]:
                    diff_tags.add("user_text_field_diff")

            b_trunc = bool(b["truncation_flags"].get("exceeds_max_seq_len", False))
            a_trunc = bool(
                a["truncation_flags"].get("state_truncated", False)
                or a["truncation_flags"].get("overflow_error", False)
            )
            if b_trunc == a_trunc:
                truncation_flag_matches += 1
            else:
                truncation_flag_mismatches += 1
                diff_tags.add("truncation_diff")

            if tokenized:
                if b["active_specials"] == a["active_specials"]:
                    special_token_matches += 1
                else:
                    special_token_mismatches += 1
                    diff_tags.add("special_token_diff")
                if b["active_ids"] == a["active_ids"]:
                    token_id_matches += 1
                else:
                    token_id_mismatches += 1
                    diff_tags.add("token_id_diff")

            if (not same_rendered or b_trunc != a_trunc) and len(sample_diffs) < 3:
                sample_diffs.append(
                    {
                        "row_index": key[0],
                        "qid": key[1],
                        "before_system_message": b["system_message"],
                        "after_system_message": a["system_message"],
                        "before_delimiters": b["delimiters"],
                        "after_delimiters": a["delimiters"],
                        "before_truncation": b["truncation_flags"],
                        "after_truncation": a["truncation_flags"],
                    }
                )

    n_q = len(before_snaps)
    exact_token_identity = bool(
        tokenized
        and n_q > 0
        and eval_packing_mode == "independent"
        and len(before_snaps) == len(after_snaps)
        and token_id_mismatches == 0
        and special_token_mismatches == 0
        and truncation_flag_mismatches == 0
    )
    return {
        "comparison_kind": "pipeline_comparison",
        "is_paired_score_delta": False,
        "before_prompt_style": "native_zero_shot",
        "after_prompt_style": str(after_prompt_style),
        "eval_packing_mode": str(eval_packing_mode),
        "questions_checked": n_q,
        "rendered_string_matches": rendered_matches,
        "rendered_string_mismatches": rendered_mismatches,
        "token_id_matches": token_id_matches,
        "token_id_mismatches": token_id_mismatches,
        "exact_token_identity": exact_token_identity,
        "special_token_matches": special_token_matches,
        "special_token_mismatches": special_token_mismatches,
        "truncation_flag_matches": truncation_flag_matches,
        "truncation_flag_mismatches": truncation_flag_mismatches,
        "structural_diffs": sorted(diff_tags),
        "delimiter_diffs": sorted(delimiter_diff_keys),
        "sample_diffs": sample_diffs,
    }


def verify_matched_prompt_serializer_pin(
    rows: Sequence[Mapping[str, Any]],
    *,
    processor: Any | None = None,
    after_prompt_style: str = "zero_shot_exact",
    zero_residual_prompt_style: str | None = None,
    eval_packing_mode: str = "independent",
    max_state_chars: int = 0,
    zero_residual_max_state_chars: int | None = None,
    max_seq_len: int = 8192,
    zero_residual_max_seq_len: int | None = None,
    zero_residual_processor: Any | None = None,
    require_exact_native_token_identity: bool = False,
    require_tokenizer: bool = True,
    raise_on_fail: bool = True,
    max_token_check_rows: int = 0,
) -> dict[str, Any]:
    """Fail-closed verify state serializer, same-path tokenized parity, and native-vs-Clef pipeline diffs."""
    from testforge.modeling.herb_qwen4_clef import _format_qwen4_state_text

    rows_list = list(rows)
    rows_checked = len(rows_list)
    questions_checked = sum(len(r.get("questions") or {}) for r in rows_list)
    failure_reasons: list[str] = []

    if rows_checked == 0 or questions_checked == 0:
        failure_reasons.append(f"empty_coverage:rows_checked={rows_checked},questions_checked={questions_checked}")
        rep_empty = {
            "pass": False,
            "failure_reasons": failure_reasons,
            "rows_checked": rows_checked,
            "questions_checked": questions_checked,
            "rows_verified": rows_checked,
            "before_state_serializer": "format_state_text",
            "after_state_serializer": "_format_qwen4_state_text",
            "serializer_mismatches": 0,
            "exact_state_serializer_match": False,
            "tokenized_verification_executed": False,
            "same_path_zero_residual": {
                "comparison_kind": "input_parity",
                "input_parity_scope": "same_path_zero_residual",
                "is_paired_score_delta": False,
                "pass": False,
                "items_checked": 0,
            },
            "native_before_vs_clef_after": {
                "comparison_kind": "pipeline_comparison",
                "is_paired_score_delta": False,
                "questions_checked": 0,
                "exact_token_identity": False,
            },
            "denominators_isolated": ["k_le_26", "k_gt_26"],
            "canonical_serving_mode": "independent",
        }
        if raise_on_fail:
            raise ValueError(f"Prompt comparator pin failed coverage check: {failure_reasons[0]}")
        return rep_empty

    serializer_mismatches = 0
    for row in rows_list:
        st = row.get("state")
        if _format_qwen4_state_text(st) != format_state_text(st):
            serializer_mismatches += 1
    if serializer_mismatches > 0:
        failure_reasons.append(f"state_serializer_mismatch:{serializer_mismatches}/{rows_checked}")

    if require_tokenizer and processor is None:
        failure_reasons.append("missing_processor_for_tokenized_verification")

    check_rows = rows_list[: int(max_token_check_rows)] if int(max_token_check_rows) > 0 else rows_list
    check_questions = sum(len(r.get("questions") or {}) for r in check_rows)
    if check_questions == 0:
        failure_reasons.append(f"empty_token_check_questions:rows={len(check_rows)}")

    zr_style = str(zero_residual_prompt_style or after_prompt_style)
    zr_state_chars = int(max_state_chars if zero_residual_max_state_chars is None else zero_residual_max_state_chars)
    zr_seq_len = int(max_seq_len if zero_residual_max_seq_len is None else zero_residual_max_seq_len)
    zr_proc = processor if zero_residual_processor is None else zero_residual_processor
    tokenized = processor is not None

    zr_snaps = _snapshot_clef_eval_items(
        zr_proc,
        check_rows,
        prompt_style=zr_style,
        eval_packing_mode=eval_packing_mode,
        max_state_chars=zr_state_chars,
        max_seq_len=zr_seq_len,
    )
    tr_snaps = _snapshot_clef_eval_items(
        processor,
        check_rows,
        prompt_style=after_prompt_style,
        eval_packing_mode=eval_packing_mode,
        max_state_chars=int(max_state_chars),
        max_seq_len=int(max_seq_len),
    )
    same_path = _compare_same_path_zero_residual(zr_snaps, tr_snaps, tokenized=tokenized)
    if not same_path["pass"]:
        failure_reasons.append(
            "same_path_zero_residual_drift:"
            f"rendered={same_path['rendered_prompt_mismatches']},"
            f"delim={same_path['template_delimiter_mismatches']},"
            f"special={same_path['special_token_mismatches']},"
            f"trunc={same_path['truncation_flag_mismatches']},"
            f"ids={same_path['token_id_mismatches']}"
        )

    native_snaps = _snapshot_native_before_items(processor, check_rows, max_seq_len=int(max_seq_len))
    native_vs_clef = _compare_native_before_vs_clef_after(
        native_snaps,
        tr_snaps,
        after_prompt_style=after_prompt_style,
        eval_packing_mode=eval_packing_mode,
        tokenized=tokenized,
    )
    if require_exact_native_token_identity and not native_vs_clef["exact_token_identity"]:
        failure_reasons.append(
            "native_vs_clef_token_mismatch:"
            f"diffs={native_vs_clef['structural_diffs']},"
            f"token_id_mismatches={native_vs_clef['token_id_mismatches']}"
        )

    passed = len(failure_reasons) == 0
    rep = {
        "pass": bool(passed),
        "failure_reasons": failure_reasons,
        "rows_checked": rows_checked,
        "questions_checked": questions_checked,
        "token_check_rows": len(check_rows),
        "token_check_questions": check_questions,
        "rows_verified": rows_checked,
        "before_state_serializer": "format_state_text",
        "after_state_serializer": "_format_qwen4_state_text",
        "serializer_mismatches": serializer_mismatches,
        "exact_state_serializer_match": serializer_mismatches == 0,
        "tokenized_verification_executed": bool(tokenized),
        "same_path_zero_residual": same_path,
        "native_before_vs_clef_after": native_vs_clef,
        "denominators_isolated": ["k_le_26", "k_gt_26"],
        "canonical_serving_mode": "independent",
    }
    if raise_on_fail and not passed:
        raise ValueError(f"Prompt comparator pin failed: {'; '.join(failure_reasons)}")
    return rep


def audit_option_token_coverage(tokenizer: Any, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Audit single-token `lm_head` option-code coverage across `k <= 26` vs `k > 26` questions."""
    from testforge.modeling.herb_qwen4_clef import _option_codes_for_count

    q_le26 = 0
    q_gt26 = 0
    covered_single_tok = 0
    uncovered_multi_tok = 0
    has_encode = hasattr(tokenizer, "encode")
    for row in rows:
        for _qk, qspec in (row.get("questions") or {}).items():
            opt_items, qtype, _ = build_zero_shot_option_mapping(qspec)
            k = len(opt_items)
            if qtype == "noul" or k <= 26:
                q_le26 += 1
            else:
                q_gt26 += 1
            if not has_encode:
                continue
            codes = ["A", "B"] if qtype == "noul" else _option_codes_for_count(k)
            all_ok = True
            for code in codes:
                ok_var = False
                for variant in (code, f" {code}"):
                    ids = [int(t) for t in tokenizer.encode(variant, add_special_tokens=False)]
                    if len(ids) == 1:
                        ok_var = True
                        break
                if not ok_var:
                    all_ok = False
                    break
            if all_ok:
                covered_single_tok += 1
            else:
                uncovered_multi_tok += 1
    return {
        "questions_k_le_26": q_le26,
        "questions_k_gt_26": q_gt26,
        "single_token_covered_questions": covered_single_tok,
        "multi_token_uncovered_questions": uncovered_multi_tok,
        "native_lm_head_residual_parity_claimed_on": "k_le_26_single_token_only",
    }


def _count_k_le_26_vs_k_gt_26_questions(row: Mapping[str, Any]) -> tuple[int, int]:
    """Return `(n_k_le_26_questions, n_k_gt_26_questions)` for one Decision Index row."""
    le26 = 0
    gt26 = 0
    for qspec in (row.get("questions") or {}).values():
        if not isinstance(qspec, Mapping):
            continue
        opt_items, qtype, _ = build_zero_shot_option_mapping(qspec)
        if qtype != "noul" and len(opt_items) > 26:
            gt26 += 1
        else:
            le26 += 1
    return le26, gt26


def summarize_k_le_26_vs_k_gt_26(
    rows: Sequence[Mapping[str, Any]],
    slice_preds: Mapping[str, Mapping[str, Any]],
    raw_preds: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Isolate `k <= 26` vs `k > 26` row and question denominators (`no lm_head parity claimed on k > 26`)."""
    rows_le26: list[Mapping[str, Any]] = []
    rows_gt26: list[Mapping[str, Any]] = []
    q_le26_total = 0
    q_gt26_total = 0
    for row in rows:
        q_le, q_gt = _count_k_le_26_vs_k_gt_26_questions(row)
        q_le26_total += q_le
        q_gt26_total += q_gt
        if q_gt > 0:
            rows_gt26.append(row)
        else:
            rows_le26.append(row)
    out: dict[str, Any] = {
        "rows_k_le_26": len(rows_le26),
        "rows_k_gt_26": len(rows_gt26),
        "questions_k_le_26": q_le26_total,
        "questions_k_gt_26": q_gt26_total,
        "native_lm_head_residual_parity_claimed_on": "k_le_26_single_token_only",
    }
    if rows_le26:
        sm_le = score_dataset_slice(rows_le26, slice_preds)
        out["k_le_26"] = {
            "macro_row_score": sm_le["macro_row_score"],
            "micro_field_accuracy": sm_le["micro_field_accuracy"],
            "subquestion_calibration": compute_subquestion_calibration_metrics(rows_le26, raw_preds),
        }
    if rows_gt26:
        sm_gt = score_dataset_slice(rows_gt26, slice_preds)
        out["k_gt_26"] = {
            "macro_row_score": sm_gt["macro_row_score"],
            "micro_field_accuracy": sm_gt["micro_field_accuracy"],
            "subquestion_calibration": compute_subquestion_calibration_metrics(rows_gt26, raw_preds),
        }
    return out


@contextmanager
def unadapted_clef_control(model: HerbQwen4Clef):
    """Temporarily yield an unadapted Clef control (`alpha_clef=0.0`, `tau_lm=1.0`, LoRA disabled)."""
    from testforge.modeling.herb_qwen4_clef import HerbQwen4ClefConfig, _iter_lora_modules

    lora_mods = list(_iter_lora_modules(model.backbone))
    prev_lora = [bool(getattr(mod, "lora_enabled", True)) for _, mod in lora_mods]
    for _, mod in lora_mods:
        mod.lora_enabled = False

    has_residual = (getattr(model, "alpha_clef", None) is not None) and (getattr(model, "tau_lm", None) is not None)
    if has_residual:
        prev_alpha = model.alpha_clef.detach().clone()
        prev_tau = model.tau_lm.detach().clone()
        with torch.no_grad():
            model.alpha_clef.fill_(0.0)
            model.tau_lm.fill_(1.0)
        try:
            yield model
        finally:
            with torch.no_grad():
                model.alpha_clef.copy_(prev_alpha)
                model.tau_lm.copy_(prev_tau)
            for (_, mod), was_en in zip(lora_mods, prev_lora):
                mod.lora_enabled = was_en
    else:
        has_lm_reader = bool(model._has_active_lm_reader())
        lm_mode_ctrl = "full" if has_lm_reader else str(getattr(model.config, "lm_head_mode", "none") or "none")
        cfg_ctrl = HerbQwen4ClefConfig.from_backbone_config(
            model.backbone.config,
            hook_layer_scope=str(getattr(model.config, "hook_layer_scope", "qsa") or "qsa"),
            truncate_num_layers=getattr(model.config, "truncate_num_layers", None),
            head_width=int(getattr(model.config, "head_width", 256)),
            sab_heads=int(getattr(model.config, "sab_heads", 4)),
            sab_ffn=int(getattr(model.config, "sab_ffn", 512)),
            prompt_style=str(getattr(model.config, "prompt_style", "zero_shot_shared") or "zero_shot_shared"),
            lm_head_mode=lm_mode_ctrl,
            use_lm_head_residual=has_lm_reader,
            alpha_clef_init=0.0,
            tau_lm_init=1.0,
            use_lora=False,
        )
        ctrl = HerbQwen4Clef(backbone=model.backbone, config=cfg_ctrl).eval()
        dev = next(model.head.parameters()).device
        ctrl.head.to(device=dev, dtype=torch.float32)
        if ctrl.alpha_clef is not None:
            ctrl.alpha_clef.data = ctrl.alpha_clef.data.to(device=dev, dtype=torch.float32)
        if ctrl.tau_lm is not None:
            ctrl.tau_lm.data = ctrl.tau_lm.data.to(device=dev, dtype=torch.float32)
        try:
            yield ctrl
        finally:
            for (_, mod), was_en in zip(lora_mods, prev_lora):
                mod.lora_enabled = was_en


def _gold_prob_from_pred(pred_entry: Mapping[str, Any] | None, qtype: str, gold: Any) -> float | None:
    if not isinstance(pred_entry, Mapping):
        return None
    pmap = pred_entry.get("probabilities")
    if not isinstance(pmap, Mapping):
        return None
    if qtype == "noul":
        p_t, p_f = _resolve_noul_probabilities(pmap)
        g_pos = bool(gold) if isinstance(gold, bool) else str(gold).strip().lower() in ("true", "yes", "1", "t", "y")
        return float(p_t if g_pos else p_f)
    gk = str(gold)
    if gk in pmap:
        return float(pmap[gk])
    return None


def _summarize_paired_question_bucket(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n_q = len(records)
    if n_q == 0:
        return {
            "n_questions": 0,
            "control_accuracy": 0.0,
            "trained_accuracy": 0.0,
            "delta_accuracy": 0.0,
            "improved_questions": 0,
            "regressed_questions": 0,
            "tied_questions": 0,
        }
    c_acc = sum(float(r["control_score"]) for r in records) / float(n_q)
    t_acc = sum(float(r["trained_score"]) for r in records) / float(n_q)
    improved = sum(1 for r in records if float(r["delta_score"]) > 0.0)
    regressed = sum(1 for r in records if float(r["delta_score"]) < 0.0)
    tied = n_q - improved - regressed
    return {
        "n_questions": n_q,
        "control_accuracy": round(c_acc, 6),
        "trained_accuracy": round(t_acc, 6),
        "delta_accuracy": round(t_acc - c_acc, 6),
        "improved_questions": improved,
        "regressed_questions": regressed,
        "tied_questions": tied,
    }


def _question_single_token_option_covered(
    tokenizer: Any | None,
    qtype: str,
    k_opts: int,
) -> bool | None:
    """Return True if all canonical option codes tokenize to 1 token, False if any doesn't, None if unavailable."""
    if tokenizer is None or not hasattr(tokenizer, "encode"):
        return None
    from testforge.modeling.herb_qwen4_clef import _option_codes_for_count

    codes = ["A", "B"] if qtype == "noul" else _option_codes_for_count(int(k_opts))
    for code in codes:
        ok_var = False
        for variant in (code, f" {code}"):
            ids = [int(t) for t in tokenizer.encode(variant, add_special_tokens=False)]
            if len(ids) == 1:
                ok_var = True
                break
        if not ok_var:
            return False
    return True


def _summarize_dataset_balanced_accuracy(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute pooled micro and dataset-balanced macro field accuracy across gold-bearing questions."""
    gold_recs = [r for r in records if r.get("gold") is not None]
    by_ds: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for r in gold_recs:
        ds = str(r.get("dataset") or "unknown")
        by_ds[ds].append(r)

    per_ds: dict[str, dict[str, Any]] = {}
    for ds_name, ds_recs in sorted(by_ds.items()):
        n_q = len(ds_recs)
        c_acc = sum(float(x["control_score"]) for x in ds_recs) / float(n_q)
        t_acc = sum(float(x["trained_score"]) for x in ds_recs) / float(n_q)
        per_ds[ds_name] = {
            "n_questions": n_q,
            "control_accuracy": round(c_acc, 6),
            "trained_accuracy": round(t_acc, 6),
            "delta_accuracy": round(t_acc - c_acc, 6),
        }

    def _macro_summary(ds_items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not ds_items:
            return {
                "n_datasets": 0,
                "control_macro_accuracy": 0.0,
                "trained_macro_accuracy": 0.0,
                "delta_macro_accuracy": 0.0,
            }
        n_ds = len(ds_items)
        c_m = sum(float(x["control_accuracy"]) for x in ds_items) / float(n_ds)
        t_m = sum(float(x["trained_accuracy"]) for x in ds_items) / float(n_ds)
        return {
            "n_datasets": n_ds,
            "control_macro_accuracy": round(c_m, 6),
            "trained_macro_accuracy": round(t_m, 6),
            "delta_macro_accuracy": round(t_m - c_m, 6),
        }

    def _micro_summary(xs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n_q = len(xs)
        if n_q == 0:
            return {
                "n_questions": 0,
                "control_accuracy": 0.0,
                "trained_accuracy": 0.0,
                "delta_accuracy": 0.0,
            }
        c_a = sum(float(x["control_score"]) for x in xs) / float(n_q)
        t_a = sum(float(x["trained_score"]) for x in xs) / float(n_q)
        return {
            "n_questions": n_q,
            "control_accuracy": round(c_a, 6),
            "trained_accuracy": round(t_a, 6),
            "delta_accuracy": round(t_a - c_a, 6),
        }

    ex_acos_ds = [v for k, v in per_ds.items() if k != "ACOS"]
    non_acos_gold = [r for r in gold_recs if str(r.get("dataset") or "unknown") != "ACOS"]
    return {
        "n_gold_questions": len(gold_recs),
        "pooled_micro": _micro_summary(gold_recs),
        "pooled_non_acos": _micro_summary(non_acos_gold),
        "all_gold_datasets": _macro_summary(list(per_ds.values())),
        "ex_acos_gold_datasets": _macro_summary(ex_acos_ds),
        "per_dataset": per_ds,
    }


def _inspect_control_probability_vector(
    pred_entry: Mapping[str, Any] | None,
    qtype: str,
    k_opts: int,
    ctrl_p: float | None,
) -> dict[str, Any]:
    """Inspect whether control `probabilities` expose a full uniform `1/k` vector vs gold-prob-only equality."""
    prob_gold_1k = bool(ctrl_p is not None and k_opts > 0 and abs(float(ctrl_p) - (1.0 / float(k_opts))) <= 1e-6)
    pmap = pred_entry.get("probabilities") if isinstance(pred_entry, Mapping) else None
    if not isinstance(pmap, Mapping):
        return {
            "control_full_vector_available": False,
            "control_prob_gold_equals_1_over_k": prob_gold_1k,
            "control_full_vector_uniform_1_over_k": None,
        }

    if qtype == "noul":
        has_full = ("true" in pmap and "false" in pmap) or len(pmap) >= 2
        denom_k = 2
    else:
        has_full = k_opts > 0 and len(pmap) >= k_opts
        denom_k = k_opts

    if not has_full:
        return {
            "control_full_vector_available": False,
            "control_prob_gold_equals_1_over_k": prob_gold_1k,
            "control_full_vector_uniform_1_over_k": None,
        }

    vals = [float(v) for v in pmap.values()]
    target = 1.0 / float(denom_k)
    full_uniform = bool(vals and all(abs(v - target) <= 1e-6 for v in vals))
    return {
        "control_full_vector_available": True,
        "control_prob_gold_equals_1_over_k": prob_gold_1k,
        "control_full_vector_uniform_1_over_k": full_uniform,
    }


def score_paired_control_vs_trained_questions(
    rows: Sequence[Mapping[str, Any]],
    control_preds: Mapping[str, Mapping[str, Any]],
    trained_preds: Mapping[str, Mapping[str, Any]],
    *,
    prompt_comparator_pin: Mapping[str, Any] | None = None,
    control_spec: Mapping[str, Any] | None = None,
    tokenizer: Any | None = None,
    option_coverage_by_qid: Mapping[tuple[str, str], bool] | None = None,
) -> dict[str, Any]:
    """Score identical cases per-question for unadapted Clef control (`alpha=0, LoRA off`) vs `trained_clef`."""
    resolved_control_spec = dict(
        control_spec
        or {
            "control_type": "unadapted_clef_zero_residual_no_lora",
            "alpha_clef": 0.0,
            "tau_lm": 1.0,
            "lora_disabled": True,
        }
    )
    alpha_zero = float(resolved_control_spec.get("alpha_clef", 0.0)) == 0.0
    per_question_scores: list[dict[str, Any]] = []
    rows_k_le_26 = 0
    rows_k_gt_26 = 0

    for row in rows:
        ev = row.get("_evaluation") or {}
        rid = str(ev.get("run_id") or row.get("id"))
        ds_name = str(ev.get("dataset") or "")
        ctrl_map = control_preds.get(rid) or {}
        trn_map = trained_preds.get(rid) or {}
        ctrl_detail = _score_row_and_fields_detail(row, ctrl_map)
        trn_detail = _score_row_and_fields_detail(row, trn_map)
        ctrl_fields = {str(f["qid"]): f for f in ctrl_detail["fields"]}
        qs = row.get("questions") or {}

        row_has_gt26 = False
        for trn_f in trn_detail["fields"]:
            qid = str(trn_f["qid"])
            ctrl_f = ctrl_fields.get(qid)
            if ctrl_f is None:
                continue
            qspec = qs.get(qid)
            if isinstance(qspec, Mapping):
                try:
                    opt_items, qtype, _ = build_zero_shot_option_mapping(qspec)
                    k_opts = len(opt_items)
                except ValueError:
                    qtype = str(qspec.get("type") or qspec.get("kind") or "choice").lower()
                    crit = qspec.get("criteria") or qspec.get("options") or {}
                    k_opts = len(crit) if isinstance(crit, (Mapping, list, tuple)) else 0
            else:
                qtype = str((trn_map.get(qid) or {}).get("type") or "choice").lower()
                k_opts = len((trn_map.get(qid) or {}).get("probabilities") or {})
            is_gt26 = (qtype != "noul") and (k_opts > 26)
            if is_gt26:
                row_has_gt26 = True
            c_sc = 1.0 if ctrl_f["hit"] else 0.0
            t_sc = 1.0 if trn_f["hit"] else 0.0
            ctrl_entry = ctrl_map.get(qid)
            ctrl_p = _gold_prob_from_pred(ctrl_entry, qtype, trn_f["gold"])
            trn_p = _gold_prob_from_pred(trn_map.get(qid), qtype, trn_f["gold"])
            if option_coverage_by_qid is not None and (rid, qid) in option_coverage_by_qid:
                opt_cov: bool | None = bool(option_coverage_by_qid[(rid, qid)])
            else:
                opt_cov = _question_single_token_option_covered(tokenizer, qtype, k_opts)
            cov_status = "covered" if opt_cov is True else ("uncovered" if opt_cov is False else "unknown")
            vec_info = _inspect_control_probability_vector(ctrl_entry, qtype, k_opts, ctrl_p)
            full_vec_avail = bool(vec_info["control_full_vector_available"])
            full_vec_unif = vec_info["control_full_vector_uniform_1_over_k"]
            degen_uniform = bool(
                is_gt26
                and (
                    full_vec_unif is True
                    or (opt_cov is False and alpha_zero and not full_vec_avail)
                )
            )
            per_question_scores.append(
                {
                    "run_id": rid,
                    "qid": qid,
                    "dataset": ds_name,
                    "q_type": qtype,
                    "k_options": int(k_opts),
                    "denominator_bucket": "k_gt_26" if is_gt26 else "k_le_26",
                    "option_single_token_covered": opt_cov,
                    "option_coverage_status": cov_status,
                    "control_full_vector_available": full_vec_avail,
                    "control_prob_gold_equals_1_over_k": bool(vec_info["control_prob_gold_equals_1_over_k"]),
                    "control_full_vector_uniform_1_over_k": full_vec_unif,
                    "control_degenerate_uniform_1_over_k": degen_uniform,
                    "gold": trn_f["gold"],
                    "control_pred": ctrl_f["pred"],
                    "trained_pred": trn_f["pred"],
                    "control_score": c_sc,
                    "trained_score": t_sc,
                    "delta_score": t_sc - c_sc,
                    "control_prob_gold": ctrl_p,
                    "trained_prob_gold": trn_p,
                }
            )
        if row_has_gt26:
            rows_k_gt_26 += 1
        else:
            rows_k_le_26 += 1

    le26_recs = [r for r in per_question_scores if r["denominator_bucket"] == "k_le_26"]
    gt26_recs = [r for r in per_question_scores if r["denominator_bucket"] == "k_gt_26"]
    gt26_covered_recs = [r for r in gt26_recs if r["option_single_token_covered"] is True]
    gt26_uncovered_recs = [r for r in gt26_recs if r["option_single_token_covered"] is False]
    gt26_unknown_recs = [r for r in gt26_recs if r["option_single_token_covered"] is None]
    gt26_covered_summary = {
        **_summarize_paired_question_bucket(gt26_covered_recs),
        "control_degenerate_uniform_1_over_k": any(
            bool(r["control_degenerate_uniform_1_over_k"]) for r in gt26_covered_recs
        ),
    }
    gt26_uncovered_summary = {
        **_summarize_paired_question_bucket(gt26_uncovered_recs),
        "control_degenerate_uniform_1_over_k": bool(
            gt26_uncovered_recs
            and any(bool(r["control_degenerate_uniform_1_over_k"]) for r in gt26_uncovered_recs)
        ),
    }
    gt26_unknown_summary = {
        **_summarize_paired_question_bucket(gt26_unknown_recs),
        "control_degenerate_uniform_1_over_k": any(
            bool(r["control_degenerate_uniform_1_over_k"]) for r in gt26_unknown_recs
        ),
    }
    pin_data = dict(prompt_comparator_pin) if isinstance(prompt_comparator_pin, Mapping) else {}
    same_path_parity = pin_data.get(
        "same_path_zero_residual",
        {
            "comparison_kind": "input_parity",
            "input_parity_scope": "same_path_zero_residual",
            "is_paired_score_delta": False,
        },
    )
    pipeline_cmp = pin_data.get(
        "native_before_vs_clef_after",
        {
            "comparison_kind": "pipeline_comparison",
            "is_paired_score_delta": False,
        },
    )

    any_gt26_uniform = any(bool(r["control_degenerate_uniform_1_over_k"]) for r in gt26_recs)
    return {
        "comparison_kind": "paired_unadapted_control_vs_trained_clef",
        "is_paired_score_delta": True,
        "control_spec": resolved_control_spec,
        "n_paired_rows": len(rows),
        "n_paired_questions": len(per_question_scores),
        "rows_k_le_26": rows_k_le_26,
        "rows_k_gt_26": rows_k_gt_26,
        "n_questions_k_le_26": len(le26_recs),
        "n_questions_k_gt_26": len(gt26_recs),
        "overall": _summarize_paired_question_bucket(per_question_scores),
        "dataset_balanced_field_accuracy": _summarize_dataset_balanced_accuracy(per_question_scores),
        "k_le_26": _summarize_paired_question_bucket(le26_recs),
        "k_gt_26": {
            **_summarize_paired_question_bucket(gt26_recs),
            "native_lm_head_residual_parity_claimed": False,
            "control_degenerate_uniform_1_over_k": bool(any_gt26_uniform),
            "k_gt_26_single_token_covered": gt26_covered_summary,
            "k_gt_26_multi_token_uncovered": gt26_uncovered_summary,
            "k_gt_26_coverage_unknown": gt26_unknown_summary,
        },
        "k_gt_26_single_token_covered": gt26_covered_summary,
        "k_gt_26_multi_token_uncovered": gt26_uncovered_summary,
        "k_gt_26_coverage_unknown": gt26_unknown_summary,
        "same_path_input_parity": same_path_parity,
        "native_before_vs_clef_after": pipeline_cmp,
        "per_question_scores": per_question_scores,
    }


def evaluate_unadapted_clef_control_vs_trained(
    model: HerbQwen4Clef,
    processor: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    max_seq_len: int = 8192,
    batch_size: int = 4,
    eval_packing_mode: str = "independent",
    trained_preds: Mapping[str, Mapping[str, Any]] | None = None,
    prompt_comparator_pin: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run paired identical-case evaluation of unadapted Clef control (`alpha_clef=0`, no LoRA) vs `trained_clef`."""
    prompt_style = str(getattr(getattr(model, "config", None), "prompt_style", "clef_legacy") or "clef_legacy")
    max_state_chars = int(getattr(getattr(model, "config", None), "max_state_chars", 0) or 0)
    packed_rows, meta_rows = _build_clef_eval_rows(rows, preserve_choice_order=(prompt_style != "clef_legacy"))

    if trained_preds is None:
        trn_det = predict_qwen4_clef_rows_detailed(
            model,
            processor,
            packed_rows,
            device=device,
            max_seq_len=max_seq_len,
            batch_size=batch_size,
            eval_packing_mode=eval_packing_mode,
        )
        trained_preds, _ = _decode_clef_row_predictions(rows, meta_rows, trn_det["probs"])

    with unadapted_clef_control(model) as ctrl_model:
        ctrl_det = predict_qwen4_clef_rows_detailed(
            ctrl_model,
            processor,
            packed_rows,
            device=device,
            max_seq_len=max_seq_len,
            batch_size=batch_size,
            eval_packing_mode=eval_packing_mode,
        )
    control_preds, _ = _decode_clef_row_predictions(rows, meta_rows, ctrl_det["probs"])

    pin = prompt_comparator_pin
    if pin is None:
        pin_packing = "independent" if eval_packing_mode in ("independent", "compare") else str(eval_packing_mode)
        pin = verify_matched_prompt_serializer_pin(
            rows,
            processor=processor,
            after_prompt_style=prompt_style,
            eval_packing_mode=pin_packing,
            max_state_chars=max_state_chars,
            max_seq_len=int(max_seq_len),
            raise_on_fail=False,
        )

    return score_paired_control_vs_trained_questions(
        rows,
        control_preds,
        trained_preds,
        prompt_comparator_pin=pin,
        tokenizer=getattr(processor, "tokenizer", processor),
    )


def _score_with_decision_index_if_available(
    rows: Sequence[Mapping[str, Any]],
    preds_by_rid: Mapping[str, Mapping[str, Any]],
    out_dir: Path,
    label: str,
    *,
    suite_dir: Path | None = None,
    di_src_dir: Path | None = None,
) -> dict[str, Any]:
    """Write `results.jsonl`, invoke `decision_index.pipeline.score_run`, & preserve incomplete tag."""
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.jsonl"
    with res_path.open("w", encoding="utf-8") as wf:
        for row in rows:
            rid = str((row.get("_evaluation") or {}).get("run_id") or row.get("id"))
            pred = preds_by_rid.get(rid)
            status = "ok" if pred is not None else "unsupported"
            wf.write(
                json.dumps(
                    {
                        "run_id": rid,
                        "status": status,
                        "http_wall_ms": 0.0,
                        "total_wall_ms": 0.0,
                        "response": {"answers": pred} if pred is not None else None,
                    }
                )
                + "\n"
            )

    if di_src_dir is not None and di_src_dir.expanduser().is_dir():
        src_p = str(di_src_dir.expanduser() / "src")
        if src_p not in sys.path:
            sys.path.insert(0, src_p)
        root_p = str(di_src_dir.expanduser())
        if root_p not in sys.path:
            sys.path.insert(0, root_p)

    try:
        from decision_index import editions
        from decision_index.pipeline import score_run
    except ImportError as exc:
        return {"available": False, "error": str(exc), "results_jsonl": str(res_path)}

    class _SampleSuite:
        edition = editions.get("0.3")

        def rows(self, apply_exclusions: bool = False):
            return iter(rows)

    scored_dir = out_dir / "scored"
    scored_dir.mkdir(parents=True, exist_ok=True)
    score_run(_SampleSuite(), res_path, label, scored_dir)
    idx_obj = json.loads((scored_dir / "index.json").read_text(encoding="utf-8"))
    scores_block = idx_obj.get("scores") or {}
    payload = {
        "screen": True,
        "complete": False,
        "completed": len(rows),
        "total": 109759,
        "panel_scope": "incomplete_screen_not_official_di",
        "decision_index": round(float(scores_block.get("balanced_skill", 0.0)), 4),
        "raw_index": round(float(scores_block.get("balanced_raw", 0.0)), 4),
        "breadth_skill": round(float(scores_block.get("breadth_skill", 0.0)), 4),
        "areas": idx_obj.get("areas") or {},
        "counts": idx_obj.get("counts") or {},
    }
    scores_path = out_dir / "scores.json"
    scores_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    out_summary: dict[str, Any] = {"available": True, **payload, "scores_json": str(scores_path)}
    if suite_dir is not None and suite_dir.expanduser().is_dir():
        en_rep = build_english_breakout_report(
            suite_dir=suite_dir.expanduser(),
            results_path=res_path,
            scores_json_path=scores_path,
            edition="0.3",
        )
        out_summary["english_breakout"] = {
            "panel_scope": en_rep.get("panel_scope"),
            "english": en_rep.get("english"),
            "non_english_n": (en_rep.get("non_english") or {}).get("n_rows"),
        }
    return out_summary


def format_option_codes(n: int) -> list[str]:
    """Return deterministic prefix-free option codes (`A..Z` for `n<=26`, fixed-width base-26 above)."""
    if n <= len(OPTION_ALPHABET):
        return [OPTION_ALPHABET[i] for i in range(max(0, int(n)))]
    base = len(OPTION_ALPHABET)
    width = 2
    while (base**width) < n:
        width += 1
    codes: list[str] = []
    for idx in range(n):
        rem = idx
        chars: list[str] = []
        for _ in range(width):
            chars.append(OPTION_ALPHABET[rem % base])
            rem //= base
        codes.append("".join(reversed(chars)))
    return codes


def build_zero_shot_option_mapping(
    question_spec: Mapping[str, Any],
) -> tuple[list[tuple[str, Any, str]], str, list[str] | None]:
    """Map arbitrary `noul`, `score`, or `choice` (including >26 options) onto option codes."""
    raw_kind = str(question_spec.get("type", question_spec.get("kind", "choice")) or "choice").strip().lower()
    if raw_kind == "verify":
        raw_kind = "noul"

    if raw_kind == "noul":
        payload, _ = format_systemone_question(question_spec)
        crit = payload.get("criteria") if isinstance(payload.get("criteria"), Mapping) else {}
        t_desc = str(crit.get("true", "True — supported / condition holds"))
        f_desc = str(crit.get("false", "False — unsupported / condition does not hold"))
        return [("A", True, f"TRUE: {t_desc}"), ("B", False, f"FALSE: {f_desc}")], "noul", None

    if raw_kind == "score":
        payload, score_remap = format_systemone_question(question_spec)
        levels = list(payload["criteria"])
        codes = format_option_codes(len(levels))
        items: list[tuple[str, Any, str]] = []
        for idx, desc_val in enumerate(levels):
            canon = score_remap[idx] if score_remap is not None else str(idx)
            desc = str(desc_val if desc_val is not None else canon)
            items.append((codes[idx], canon, desc))
        return items, "score", score_remap

    raw_opts = question_spec.get("criteria")
    if raw_opts is None:
        raw_opts = question_spec.get("options")
    if isinstance(raw_opts, Mapping):
        pairs = [(str(k), str(raw_opts[k] if raw_opts[k] is not None else k)) for k in raw_opts.keys()]
    elif isinstance(raw_opts, (list, tuple)):
        pairs = [(str(k), str(k)) for k in raw_opts]
    else:
        raise ValueError(f"choice question missing dict/list criteria/options: {question_spec!r}")
    if len(pairs) < 2:
        raise ValueError(f"choice question requires >= 2 options, got {len(pairs)}")
    codes = format_option_codes(len(pairs))
    items = [(codes[idx], canon, desc) for idx, (canon, desc) in enumerate(pairs)]
    return items, "choice", None


def build_zero_shot_question_prompt(
    state_text: str,
    question_spec: Mapping[str, Any],
    option_items: Sequence[tuple[str, Any, str]],
) -> list[dict[str, str]]:
    """Build zero-shot chat messages supporting both single-letter and multi-char option codes."""
    codes = [code for code, _, _ in option_items]
    if len(codes) <= 26 and all(len(c) == 1 for c in codes):
        code_hint = f"single capital option letter from [{', '.join(codes)}]"
    else:
        code_hint = f"exact option code ({codes[0]} .. {codes[-1]}) matching one of the choices"
    sys_msg = (
        f"You are a precise decision evaluator. Reply with ONLY the {code_hint} "
        "with no punctuation or explanation."
    )
    raw_instr = question_spec.get("instructions")
    if raw_instr is None:
        raw_instr = question_spec.get("prompt")
    if raw_instr is None:
        raw_instr = question_spec.get("question")
    if isinstance(raw_instr, Mapping):
        q_inst = json.dumps(raw_instr, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    else:
        q_inst = str(raw_instr or "").strip()
    opts_block = "\n".join(f"{code}) {desc}" for code, _, desc in option_items)
    suffix = f"Question:\n{q_inst}\n\nOptions:\n{opts_block}\n\nAnswer:"
    user_text = f"Context:\n{state_text}\n\n{suffix}" if state_text else suffix
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_text},
    ]


def _code_candidate_token_seqs(tokenizer: Any, code: str) -> list[tuple[int, ...]]:
    """Return distinct candidate token-ID tuples representing option `code` (`code` and `' ' + code`)."""
    seqs: list[tuple[int, ...]] = []
    if not hasattr(tokenizer, "encode"):
        return seqs
    for variant in (code, f" {code}"):
        ids = [int(t) for t in tokenizer.encode(variant, add_special_tokens=False)]
        if ids:
            tup = tuple(ids)
            if tup not in seqs:
                seqs.append(tup)
    return seqs


@torch.inference_mode()
def score_zero_shot_1tok_logprob_batch(
    backbone: Any,
    processor: Any,
    items: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    batch_size: int = 8,
) -> tuple[list[dict[str, Any]], list[float]]:
    """Score zero-shot Qwen4 option code logprobs (`1-tok` fast path + multi-token prefix extensions)."""
    tokenizer = getattr(processor, "tokenizer", processor)
    orig_side = getattr(tokenizer, "padding_side", "right")
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "left"
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)

    results: list[dict[str, Any]] = []
    lat_ms: list[float] = []
    bs = max(1, int(batch_size))
    try:
        for start in range(0, len(items), bs):
            chunk = items[start : start + bs]
            convs: list[list[dict[str, Any]]] = []
            opt_sets: list[list[tuple[str, Any, str]]] = []
            for it in chunk:
                convs.append(list(it["messages"]))
                opt_sets.append(list(it["option_items"]))

            if hasattr(processor, "apply_chat_template"):
                try:
                    batch_in = processor.apply_chat_template(
                        convs,
                        tokenize=True,
                        return_dict=True,
                        add_generation_prompt=True,
                        return_tensors="pt",
                        padding=True,
                        enable_thinking=False,
                    )
                    batch_in = dict(batch_in)
                except TypeError:
                    texts = [m[-1]["content"] if isinstance(m[-1]["content"], str) else str(m[-1]["content"]) for m in convs]
                    batch_in = dict(tokenizer(texts, padding=True, return_tensors="pt"))
            else:
                texts = [str(m[-1]["content"]) for m in convs]
                batch_in = dict(tokenizer(texts, padding=True, return_tensors="pt"))

            dev_in = move_model_inputs(batch_in, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = backbone(**dev_in, logits_to_keep=1, use_cache=False, return_dict=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            prefill_dt_ms = (time.perf_counter() - t0) * 1000.0

            first_lps = torch.log_softmax(out.logits[:, -1, :].float().cpu(), dim=-1)

            # Precompute candidate token tuples & any multi-token strict prefixes needing continuation.
            cand_seqs_by_item: list[list[tuple[str, list[tuple[int, ...]]]]] = []
            needed_prefixes: list[tuple[int, tuple[int, ...]]] = []
            seen_pref: set[tuple[int, tuple[int, ...]]] = set()
            has_multimodal_tensors = "pixel_values" in batch_in
            for bi, opt_items in enumerate(opt_sets):
                per_opt: list[tuple[str, list[tuple[int, ...]]]] = []
                for code, _canon, _desc in opt_items:
                    seqs = _code_candidate_token_seqs(tokenizer, code)
                    per_opt.append((code, seqs))
                    if not has_multimodal_tensors:
                        for seq in seqs:
                            for m in range(1, len(seq)):
                                key_p = (bi, seq[:m])
                                if key_p not in seen_pref:
                                    seen_pref.add(key_p)
                                    needed_prefixes.append(key_p)
                cand_seqs_by_item.append(per_opt)

            cont_lps: dict[tuple[int, tuple[int, ...]], torch.Tensor] = {}
            cont_dt_ms = 0.0
            if needed_prefixes:
                raw_ids = batch_in["input_ids"]
                raw_mask = batch_in["attention_mask"]
                prompt_toks = [
                    [int(t) for t, m in zip(raw_ids[bi].tolist(), raw_mask[bi].tolist()) if int(m) == 1]
                    for bi in range(len(chunk))
                ]
                ext_bs = max(4, bs)
                for c_start in range(0, len(needed_prefixes), ext_bs):
                    sub_prefs = needed_prefixes[c_start : c_start + ext_bs]
                    seqs_ext = [prompt_toks[bi] + list(pref) for bi, pref in sub_prefs]
                    max_l = max(len(s) for s in seqs_ext)
                    ext_ids = torch.tensor([[pad_id] * (max_l - len(s)) + s for s in seqs_ext], dtype=torch.long, device=device)
                    ext_mask = torch.tensor([[0] * (max_l - len(s)) + [1] * len(s) for s in seqs_ext], dtype=torch.long, device=device)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    tc0 = time.perf_counter()
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        c_out = backbone(input_ids=ext_ids, attention_mask=ext_mask, logits_to_keep=1, use_cache=False, return_dict=True)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    cont_dt_ms += (time.perf_counter() - tc0) * 1000.0
                    c_lp = torch.log_softmax(c_out.logits[:, -1, :].float().cpu(), dim=-1)
                    for row_i, key_p in enumerate(sub_prefs):
                        cont_lps[key_p] = c_lp[row_i]

            per_item_ms = (prefill_dt_ms + cont_dt_ms) / float(max(1, len(chunk)))
            for bi, (opt_items, per_opt) in enumerate(zip(opt_sets, cand_seqs_by_item)):
                lat_ms.append(per_item_ms)
                lp_by_code: dict[str, float] = {}
                raw_mass = 0.0
                for (code, _canon, _desc), (_code2, seqs) in zip(opt_items, per_opt):
                    if seqs:
                        seq_vals: list[float] = []
                        for seq in seqs:
                            lp_seq = float(first_lps[bi, seq[0]].item())
                            for m in range(1, len(seq)):
                                pref_row = cont_lps.get((bi, seq[:m]))
                                if pref_row is None:
                                    break
                                lp_seq += float(pref_row[seq[m]].item())
                            seq_vals.append(lp_seq)
                        m_val = max(seq_vals)
                        lp = m_val + math.log(sum(math.exp(v - m_val) for v in seq_vals))
                        raw_mass += sum(math.exp(v) for v in seq_vals)
                    else:
                        lp = -30.0
                    lp_by_code[code] = lp
                m_all = max(lp_by_code.values())
                lse = m_all + math.log(sum(math.exp(v - m_all) for v in lp_by_code.values()))
                probs_l = {code: math.exp(v - lse) for code, v in lp_by_code.items()}
                best_code = max(probs_l, key=lambda c: probs_l[c])
                canon_probs = {canon: probs_l[code] for code, canon, _ in opt_items}
                best_canon = next(canon for code, canon, _ in opt_items if code == best_code)
                results.append(
                    {
                        "best_canonical": best_canon,
                        "probs_by_canonical": canon_probs,
                        "valid_raw_mass": min(1.0, raw_mass),
                    }
                )
    finally:
        if hasattr(tokenizer, "padding_side"):
            tokenizer.padding_side = orig_side
    return results, lat_ms


def _run_before_fixed1k_and_rwv2(
    backbone: Any,
    processor: Any,
    rows: Sequence[Mapping[str, Any]],
    rwv2_items: Sequence[Any],
    *,
    device: torch.device,
    batch_size: int,
    out_dir: Path,
    suite_dir: Path | None,
    di_src_dir: Path | None,
) -> dict[str, Any]:
    """Evaluate zero-shot `Qwen4-35B-A3B` (`1-tok logprob`) on `fixed-1k` and `rwv2`."""
    flat_specs: list[dict[str, Any]] = []
    for row in rows:
        rid = str(row["_evaluation"]["run_id"])
        state_txt = format_state_text(row.get("state"))
        for key, qspec in row["questions"].items():
            opt_items, qtype, score_remap = build_zero_shot_option_mapping(qspec)
            msgs = build_zero_shot_question_prompt(state_txt, qspec, opt_items)
            flat_specs.append(
                {
                    "rid": rid,
                    "key": key,
                    "qtype": qtype,
                    "score_remap": score_remap,
                    "option_items": opt_items,
                    "messages": msgs,
                }
            )

    scored_lp, lat_ms = score_zero_shot_1tok_logprob_batch(
        backbone, processor, flat_specs, device=device, batch_size=batch_size
    )
    preds: dict[str, dict[str, Any]] = collections.defaultdict(dict)
    valid_masses: list[float] = []
    for spec, res in zip(flat_specs, scored_lp):
        valid_masses.append(float(res["valid_raw_mass"]))
        if spec["qtype"] == "noul":
            p_t = float(res["probs_by_canonical"].get(True, 0.5))
            preds[spec["rid"]][spec["key"]] = {
                "type": "noul",
                "value": bool(p_t >= 0.5),
                "noul": p_t,
                "probabilities": {"true": p_t, "false": 1.0 - p_t},
            }
        elif spec["qtype"] == "score":
            pmap = {str(k): float(v) for k, v in res["probs_by_canonical"].items()}
            best_k = str(res["best_canonical"])
            keys_list = list(pmap.keys())
            try:
                exp_v = sum(float(k) * float(pmap[k]) for k in keys_list)
            except ValueError:
                exp_v = sum(float(i) * float(pmap[k]) for i, k in enumerate(keys_list))
            preds[spec["rid"]][spec["key"]] = {
                "type": "score",
                "score": best_k,
                "expected": float(exp_v),
                "probabilities": pmap,
            }
        else:
            pmap = {str(k): float(v) for k, v in res["probs_by_canonical"].items()}
            best_k = max(pmap.keys(), key=lambda k: pmap[k])
            preds[spec["rid"]][spec["key"]] = {
                "type": "choice",
                "choice": best_k if isinstance(res["best_canonical"], str) else res["best_canonical"],
                "probabilities": pmap,
            }

    slice_preds = {
        rid: {
            k: ({**v, "choice": v["score"]} if v.get("type") == "score" and "choice" not in v else v)
            for k, v in pmap.items()
        }
        for rid, pmap in preds.items()
    }
    slice_metrics = score_dataset_slice(rows, slice_preds)
    sub_cal = compute_subquestion_calibration_metrics(rows, preds)
    tok_cov = audit_option_token_coverage(getattr(processor, "tokenizer", processor), rows)
    denom_split = summarize_k_le_26_vs_k_gt_26(rows, slice_preds, preds)
    di_res = _score_with_decision_index_if_available(
        rows, preds, out_dir / "before_fixed1k", "qwen4_before_zeroshot", suite_dir=suite_dir, di_src_dir=di_src_dir
    )

    rwv2_res: dict[str, Any] = {}
    if rwv2_items:
        rwv2_res = _eval_rwv2_before(backbone, processor, rwv2_items, device=device, batch_size=min(batch_size, 4))

    return {
        "mode": "before_zeroshot_1tok_logprob",
        "fixed1k": {
            "macro_row_score": slice_metrics["macro_row_score"],
            "micro_field_accuracy": slice_metrics["micro_field_accuracy"],
            "headline_slices": _extract_di_benchmark_slices(slice_metrics),
            "per_dataset": slice_metrics["per_dataset"],
            "subquestion_calibration": sub_cal,
            "lm_head_option_coverage": tok_cov,
            "denominator_isolation": denom_split,
            "decision_index_screen": di_res,
            "valid_mass_mean": round(statistics.mean(valid_masses), 4) if valid_masses else 0.0,
            "subquestion_lat_ms_p50": _percentile_ms(lat_ms, 0.50),
            "subquestion_lat_ms_p95": _percentile_ms(lat_ms, 0.95),
        },
        "realworld_multimodal_v2": rwv2_res,
    }


def _eval_rwv2_before(
    backbone: Any,
    processor: Any,
    items: Sequence[Any],
    *,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    def _build_mm_items(img_fn: Callable[[int, Any], Any]) -> list[dict[str, Any]]:
        reqs: list[dict[str, Any]] = []
        for idx, it in enumerate(items):
            im = img_fn(idx, it)
            if str(it.kind).lower() == "noul":
                opt_items = [("A", "true", "True"), ("B", "false", "False")]
            else:
                opts = it.options or {}
                ks = list(opts.keys())
                opt_items = [(OPTION_ALPHABET[i], str(k), str(opts[k])) for i, k in enumerate(ks)]
            letters = ", ".join(l for l, _, _ in opt_items)
            opts_blk = "\n".join(f"{l}) {d}" for l, _, d in opt_items)
            sys_txt = f"Inspect the image and reply with ONLY one capital letter from [{letters}]."
            prompt_txt = f"{it.state}\n{it.question}\n\nOptions:\n{opts_blk}\n\nAnswer:".strip()
            reqs.append(
                {
                    "option_items": opt_items,
                    "messages": [
                        {"role": "system", "content": sys_txt},
                        {"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt_txt}]},
                    ],
                }
            )
        return reqs

    n = len(items)
    real_res, lat_real = score_zero_shot_1tok_logprob_batch(backbone, processor, _build_mm_items(lambda _i, it: it.image), device=device, batch_size=batch_size)
    blank_res, _ = score_zero_shot_1tok_logprob_batch(backbone, processor, _build_mm_items(lambda _i, it: make_blank_control_image(it.image)), device=device, batch_size=batch_size)
    swap_res, _ = score_zero_shot_1tok_logprob_batch(backbone, processor, _build_mm_items(lambda i, _it: items[(i + max(1, n // 3)) % n].image), device=device, batch_size=batch_size)
    return _summarize_rwv2_results(items, [r["probs_by_canonical"] for r in real_res], [r["probs_by_canonical"] for r in blank_res], [r["probs_by_canonical"] for r in swap_res], lat_real)


def _summarize_rwv2_results(
    items: Sequence[Any],
    real_maps: Sequence[Mapping[Any, float]],
    blank_maps: Sequence[Mapping[Any, float]],
    swap_maps: Sequence[Mapping[Any, float]],
    lat_ms: Sequence[float],
) -> dict[str, Any]:
    probs_r: list[list[float]] = []
    targets: list[list[float]] = []
    qtypes: list[int] = []
    hits_r = hits_b = hits_s = flips_b = flips_s = 0
    by_bm: dict[str, list[tuple[int, int, int]]] = collections.defaultdict(list)
    _pos_noul = {"true", "yes", "1"}

    for it, mr, mb, ms in zip(items, real_maps, blank_maps, swap_maps):
        kind = str(it.kind).lower()
        opts = it.options if it.options is not None else {"false": "No / False", "true": "Yes / True"}
        ks = [k for k, _ in ordered_option_pairs(opts, kind)]
        gk = str(it.gold_label)
        if gk not in ks and kind == "noul":
            gk = "true" if gk.strip().lower() in _pos_noul else "false"
        gidx = ks.index(gk)
        pr = [float(mr.get(k, mr.get(k == "true", 0.0))) for k in ks]
        pb = [float(mb.get(k, mb.get(k == "true", 0.0))) for k in ks]
        ps = [float(ms.get(k, ms.get(k == "true", 0.0))) for k in ks]
        probs_r.append(pr)
        targets.append([1.0 if i == gidx else 0.0 for i in range(len(ks))])
        qtypes.append(KIND_TO_TYPE_ID.get(kind, 0))
        ir, ib, isw = int(np.argmax(pr)), int(np.argmax(pb)), int(np.argmax(ps))
        hr, hb, hs = int(ir == gidx), int(ib == gidx), int(isw == gidx)
        hits_r += hr
        hits_b += hb
        hits_s += hs
        flips_b += int(ir != ib)
        flips_s += int(ir != isw)
        by_bm[str(it.benchmark)].append((hr, hb, int(ir != ib)))

    n = max(1, len(items))
    ev = evaluate_predictions(probs_r, targets, qtypes)
    return {
        "n": len(items),
        "real_acc": round(hits_r / n, 5),
        "blank_acc": round(hits_b / n, 5),
        "swap_acc": round(hits_s / n, 5),
        "real_minus_blank_lift_pp": round((hits_r - hits_b) / n * 100.0, 2),
        "real_minus_swap_lift_pp": round((hits_r - hits_s) / n * 100.0, 2),
        "blank_flip_rate": round(flips_b / n, 4),
        "swap_flip_rate": round(flips_s / n, 4),
        "ece": round(float(ev["ece"]), 5),
        "nll": round(float(ev["soft_nll"]), 5),
        "brier": round(float(ev["brier"]), 5),
        "wall_ms_p50": _percentile_ms(lat_ms, 0.50),
        "wall_ms_p95": _percentile_ms(lat_ms, 0.95),
        "by_benchmark": {
            bm: {
                "n": len(vs),
                "real_acc": round(sum(r for r, _, _ in vs) / len(vs), 4),
                "blank_acc": round(sum(b for _, b, _ in vs) / len(vs), 4),
                "lift_pp": round((sum(r - b for r, b, _ in vs)) / len(vs) * 100.0, 2),
            }
            for bm, vs in sorted(by_bm.items())
        },
    }


def _run_packed_clef_batches(
    model: HerbQwen4Clef,
    processor: Any,
    item_rows: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    max_seq_len: int,
    batch_size: int,
    apply_calibration: bool,
) -> tuple[list[list[dict[str, float]]], list[list[list[float]]], list[float]]:
    """Run standard batched `forward_decisions` over `item_rows`, returning `(probs, logits, per_item_ms)`."""
    bs = max(1, int(batch_size))
    out_probs: list[list[dict[str, float]]] = [[] for _ in item_rows]
    out_logits: list[list[list[float]]] = [[] for _ in item_rows]
    item_ms: list[float] = [0.0] * len(item_rows)
    cfg = getattr(model, "config", None)

    def _run_sub(sub_indices: Sequence[int]) -> None:
        sub_rows = [item_rows[i] for i in sub_indices]
        prompt_style = str(getattr(cfg, "prompt_style", "clef_legacy") or "clef_legacy")
        batch = prepare_qwen4_decision_batch(
            processor,
            sub_rows,
            max_state_chars=0,
            max_seq_len=max_seq_len,
            on_overflow="error",
            prompt_style=prompt_style,
        )
        seq_len = int(batch["model_inputs"]["input_ids"].shape[1])
        if len(sub_rows) > 1 and (len(sub_rows) * seq_len) > 24576:
            mid = max(1, len(sub_indices) // 2)
            _run_sub(sub_indices[:mid])
            _run_sub(sub_indices[mid:])
            return

        dev_in = move_model_inputs(batch["model_inputs"], device)
        opt_tids = None
        if getattr(getattr(model, "config", None), "use_lm_head_residual", False):
            opt_tids = build_option_token_ids_tensor(
                getattr(processor, "tokenizer", processor),
                batch["opt_keys"],
                batch["q_types"],
                device=device,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(
                model_inputs=dev_in,
                question_spans=batch["question_spans"],
                option_spans=batch["option_spans"],
                q_types=batch["q_types"].to(device=device),
                row_indices=batch["row_indices"],
                option_token_ids=opt_tids,
                anchor_positions=batch.get("anchor_positions"),
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        per_item_dt = dt_ms / float(max(1, len(sub_indices)))
        for idx_s in sub_indices:
            item_ms[idx_s] = per_item_dt

        logits = out["logits"].detach().float().cpu()
        opt_mask = out["opt_mask"].detach().cpu()
        if apply_calibration and cfg is not None:
            mods = [infer_eg2_item_modality(sub_rows[ri]) for ri in batch["row_indices"]]
            logits = apply_eg2_modality_type_calibrator(logits, batch["q_types"], opt_mask, cfg, mods)

        for qi, (ri_local, keys) in enumerate(zip(batch["row_indices"], batch["opt_keys"])):
            orig_i = sub_indices[ri_local]
            k = len(keys)
            valid = logits[qi, :k].masked_fill(~opt_mask[qi, :k], -1e4)
            probs = torch.softmax(valid, dim=-1).tolist()
            out_probs[orig_i].append({str(ok): float(pv) for ok, pv in zip(keys, probs)})
            out_logits[orig_i].append([float(v) for v in valid.tolist()])

    for start in range(0, len(item_rows), bs):
        _run_sub(list(range(start, min(len(item_rows), start + bs))))
    return out_probs, out_logits, item_ms


SHARED_PREFIX_FORK_LATENCY_NOTE = (
    "shared_prefix_fork executes M suffix branches serially after 1x [STATE] prefill "
    "and never inherits packed Clef ~132 ms single-pass latency."
)


def _summarize_path_latencies(
    row_paths: Sequence[str],
    row_lat_ms: Sequence[float],
    packed_rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Aggregate per-row `p50_ms` / `p95_ms` and question counts strictly by execution path."""
    by_path_ms: dict[str, list[float]] = collections.defaultdict(list)
    by_path_qs: dict[str, int] = collections.defaultdict(int)
    for path, dt, row in zip(row_paths, row_lat_ms, packed_rows):
        by_path_ms[path].append(float(dt))
        by_path_qs[path] += len(row.get("questions") or [])
    return {
        path: {
            "n_rows": len(dts),
            "n_questions": int(by_path_qs[path]),
            "p50_ms": _percentile_ms(dts, 0.50),
            "p95_ms": _percentile_ms(dts, 0.95),
        }
        for path, dts in sorted(by_path_ms.items())
    }


@torch.inference_mode()
def predict_qwen4_clef_rows_detailed(
    model: HerbQwen4Clef,
    processor: Any,
    packed_rows: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    max_seq_len: int = 32768,
    batch_size: int = 4,
    apply_calibration: bool = True,
    eval_packing_mode: str = "packed",
    fallback_to_independent: bool = True,
) -> dict[str, Any]:
    """Score Clef rows under `packed`, `independent`, `shared_prefix_fork`, `batched_prefix_fork`, or `shared_state_isolated`."""
    mode = str(eval_packing_mode or "packed").strip().lower()
    if mode not in ("packed", "independent", "shared_prefix_fork", "batched_prefix_fork", "shared_state_isolated"):
        raise ValueError(
            f"Unsupported eval_packing_mode={eval_packing_mode!r}; "
            "expected packed/independent/shared_prefix_fork/batched_prefix_fork/shared_state_isolated"
        )

    model.eval()
    cfg = getattr(model, "config", None)

    if mode == "packed":
        probs, logits, lat_ms = _run_packed_clef_batches(
            model, processor, packed_rows,
            device=device, max_seq_len=max_seq_len, batch_size=batch_size, apply_calibration=apply_calibration,
        )
        row_paths = ["packed"] * len(packed_rows)
        return {
            "probs": probs,
            "logits": logits,
            "lat_ms": lat_ms,
            "eval_packing_mode": mode,
            "row_paths": row_paths,
            "path_latency_summary_ms": _summarize_path_latencies(row_paths, lat_ms, packed_rows),
            "actual_forked_rows": 0,
            "single_q_rows": 0,
            "cache_fallback_rows": 0,
        }

    if mode == "independent":
        flat_items: list[dict[str, Any]] = []
        flat_owners: list[int] = []
        for orig_i, row in enumerate(packed_rows):
            for ind_r in split_row_into_independent_questions(row):
                flat_items.append(ind_r)
                flat_owners.append(orig_i)

        flat_probs, flat_logits, flat_ms = _run_packed_clef_batches(
            model, processor, flat_items,
            device=device, max_seq_len=max_seq_len, batch_size=batch_size, apply_calibration=apply_calibration,
        )
        out_probs: list[list[dict[str, float]]] = [[] for _ in packed_rows]
        out_logits: list[list[list[float]]] = [[] for _ in packed_rows]
        row_ms = [0.0] * len(packed_rows)
        for owner, qp, ql, dt in zip(flat_owners, flat_probs, flat_logits, flat_ms):
            out_probs[owner].extend(qp)
            out_logits[owner].extend(ql)
            row_ms[owner] += dt
        row_paths = ["independent"] * len(packed_rows)
        return {
            "probs": out_probs,
            "logits": out_logits,
            "lat_ms": row_ms,
            "eval_packing_mode": mode,
            "row_paths": row_paths,
            "path_latency_summary_ms": _summarize_path_latencies(row_paths, row_ms, packed_rows),
            "actual_forked_rows": 0,
            "single_q_rows": 0,
            "cache_fallback_rows": 0,
        }

    # mode in ("shared_prefix_fork", "batched_prefix_fork", "shared_state_isolated"): unbatched bs=1 per row.
    out_probs = [[] for _ in packed_rows]
    out_logits = [[] for _ in packed_rows]
    row_ms = []
    row_paths: list[str] = []
    actual_forked_rows = 0
    actual_batched_forked_rows = 0
    actual_isolated_rows = 0
    single_q_rows = 0
    cache_fallback_rows = 0

    for orig_i, row in enumerate(packed_rows):
        ind_rows = split_row_into_independent_questions(row)
        if not ind_rows:
            row_ms.append(0.0)
            row_paths.append("empty")
            continue
        if len(ind_rows) == 1:
            p1, l1, t1 = _run_packed_clef_batches(
                model, processor, ind_rows,
                device=device, max_seq_len=max_seq_len, batch_size=1, apply_calibration=apply_calibration,
            )
            out_probs[orig_i] = p1[0]
            out_logits[orig_i] = l1[0]
            row_ms.append(t1[0])
            row_paths.append("single_q")
            single_q_rows += 1
            continue

        prompt_style = str(getattr(cfg, "prompt_style", "clef_legacy") or "clef_legacy")
        prep = prepare_qwen4_shared_prefix_row(
            processor, row, max_state_chars=0, max_seq_len=max_seq_len, on_overflow="error",
            prompt_style=prompt_style,
        )
        dev_prefix = move_model_inputs(prep["prefix_inputs"], device)
        dev_suffixes = [move_model_inputs(s, device) for s in prep["suffix_inputs_list"]]
        dev_ind_batches = [
            {**b, "model_inputs": move_model_inputs(b["model_inputs"], device)}
            for b in prep["independent_batches"]
        ]
        if mode == "batched_prefix_fork":
            fwd_fn = model.forward_batched_prefix_fork
        elif mode == "shared_state_isolated":
            fwd_fn = model.forward_shared_state_isolated
        else:
            fwd_fn = model.forward_shared_prefix_fork
        opt_tids = None
        if cfg is not None and getattr(cfg, "use_lm_head_residual", False):
            opt_tids = build_option_token_ids_tensor(
                getattr(processor, "tokenizer", processor),
                prep["opt_keys"],
                prep["q_types"],
                device=device,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = fwd_fn(
                prefix_inputs=dev_prefix,
                suffix_inputs_list=dev_suffixes,
                question_spans=prep["question_spans"],
                option_spans=prep["option_spans"],
                q_types=prep["q_types"].to(device=device),
                fallback_to_independent=fallback_to_independent,
                independent_batches=dev_ind_batches,
                option_token_ids=opt_tids,
                anchor_positions=prep.get("anchor_positions"),
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        row_ms.append((time.perf_counter() - t0) * 1000.0)
        if bool(out.get("cache_fallback")):
            cache_fallback_rows += 1
            row_paths.append("fallback_independent")
        elif mode == "batched_prefix_fork":
            actual_batched_forked_rows += 1
            row_paths.append("batched_prefix_fork_actual")
        elif mode == "shared_state_isolated":
            actual_isolated_rows += 1
            row_paths.append("shared_state_isolated_actual")
        else:
            actual_forked_rows += 1
            row_paths.append("fork_serial_suffix_actual")

        logits = out["logits"].detach().float().cpu()
        opt_mask = out["opt_mask"].detach().cpu()
        if apply_calibration and cfg is not None:
            mod = infer_eg2_item_modality(row)
            logits = apply_eg2_modality_type_calibrator(
                logits, prep["q_types"], opt_mask, cfg, [mod] * len(prep["opt_keys"])
            )
        for qi, keys in enumerate(prep["opt_keys"]):
            k = len(keys)
            valid = logits[qi, :k].masked_fill(~opt_mask[qi, :k], -1e4)
            probs = torch.softmax(valid, dim=-1).tolist()
            out_probs[orig_i].append({str(ok): float(pv) for ok, pv in zip(keys, probs)})
            out_logits[orig_i].append([float(v) for v in valid.tolist()])

    res_payload: dict[str, Any] = {
        "probs": out_probs,
        "logits": out_logits,
        "lat_ms": row_ms,
        "eval_packing_mode": mode,
        "row_paths": row_paths,
        "path_latency_summary_ms": _summarize_path_latencies(row_paths, row_ms, packed_rows),
        "actual_forked_rows": actual_forked_rows,
        "actual_batched_forked_rows": actual_batched_forked_rows,
        "actual_isolated_rows": actual_isolated_rows,
        "single_q_rows": single_q_rows,
        "cache_fallback_rows": cache_fallback_rows,
    }
    if mode == "shared_prefix_fork":
        res_payload["latency_note"] = SHARED_PREFIX_FORK_LATENCY_NOTE
    return res_payload


@torch.inference_mode()
def predict_qwen4_clef_rows(
    model: HerbQwen4Clef,
    processor: Any,
    packed_rows: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    max_seq_len: int = 32768,
    batch_size: int = 4,
    apply_calibration: bool = True,
    eval_packing_mode: str = "packed",
) -> tuple[list[list[dict[str, float]]], list[float]]:
    """Score single-question or multi-question Clef rows and return `(probs_per_q, per_row_ms)`."""
    res = predict_qwen4_clef_rows_detailed(
        model,
        processor,
        packed_rows,
        device=device,
        max_seq_len=max_seq_len,
        batch_size=batch_size,
        apply_calibration=apply_calibration,
        eval_packing_mode=eval_packing_mode,
    )
    return res["probs"], res["lat_ms"]


def _build_clef_eval_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    preserve_choice_order: bool = False,
) -> tuple[list[dict[str, Any]], list[list[tuple[str, str, list[str] | None]]]]:
    """Convert `fixed-1k` rows into Clef evaluation payloads & subquestion metadata."""
    packed_rows: list[dict[str, Any]] = []
    meta_rows: list[list[tuple[str, str, list[str] | None]]] = []
    for row in rows:
        q_entries: list[dict[str, Any]] = []
        r_meta: list[tuple[str, str, list[str] | None]] = []
        for qid, qspec in row["questions"].items():
            payload, score_remap = format_systemone_question(qspec)
            kind = str(payload["type"]).lower()
            instr = payload.get("instructions", "")
            q_txt = (
                json.dumps(instr, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                if isinstance(instr, (Mapping, list, tuple))
                else str(instr or "").strip()
            )
            if kind == "noul":
                crit = payload.get("criteria")
                opts = (
                    {str(k): str(v or "") for k, v in crit.items()}
                    if (isinstance(crit, Mapping) and len(crit) >= 2)
                    else {"false": "No / False", "true": "Yes / True"}
                )
            elif kind == "score":
                opts = {str(i): str(v if v is not None else i) for i, v in enumerate(list(payload["criteria"]))}
            else:
                opts = {str(k): str(v if v is not None else k) for k, v in payload["criteria"].items()}
            q_entries.append(
                {
                    "qid": str(qid),
                    "question": q_txt,
                    "options": opts,
                    "kind": kind,
                    "preserve_option_order": (kind == "score") or (preserve_choice_order and kind == "choice"),
                }
            )
            r_meta.append((str(qid), kind, score_remap))
        row_payload: dict[str, Any] = {"state": row.get("state"), "questions": q_entries}
        if "images" in row:
            row_payload["images"] = row["images"]
        packed_rows.append(row_payload)
        meta_rows.append(r_meta)
    return packed_rows, meta_rows


def _decode_clef_row_predictions(
    rows: Sequence[Mapping[str, Any]],
    meta_rows: Sequence[Sequence[tuple[str, str, list[str] | None]]],
    prob_rows: Sequence[Sequence[Mapping[str, float]]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Decode raw option probabilities into canonical SystemOne `preds` and `slice_preds`."""
    preds: dict[str, dict[str, Any]] = {}
    for row, r_meta, q_probs in zip(rows, meta_rows, prob_rows):
        rid = str(row["_evaluation"]["run_id"])
        ans_map: dict[str, Any] = {}
        for (qid, kind, score_remap), pmap in zip(r_meta, q_probs):
            if kind == "noul":
                p_t, p_f = _resolve_noul_probabilities(pmap)
                ans_map[qid] = {
                    "type": "noul",
                    "value": bool(p_t >= p_f),
                    "noul": p_t,
                    "probabilities": {"true": p_t, "false": p_f},
                }
            elif kind == "score":
                keys = list(pmap.keys())
                best_k = max(keys, key=lambda k: pmap[k])
                try:
                    exp_v = sum(float(k) * float(pmap[k]) for k in keys)
                except ValueError:
                    exp_v = sum(float(i) * float(pmap[k]) for i, k in enumerate(keys))
                ans = _remap_answer(
                    {"type": "score", "score": best_k, "expected": float(exp_v), "probabilities": pmap},
                    score_remap,
                )
                if score_remap is not None and best_k.isdigit() and int(best_k) < len(score_remap):
                    ans["score"] = score_remap[int(best_k)]
                ans_map[qid] = ans
            else:
                best_k = max(pmap.keys(), key=lambda k: pmap[k])
                ans_map[qid] = {"type": "choice", "choice": best_k, "probabilities": pmap}
        preds[rid] = ans_map

    slice_preds = {
        rid: {
            k: ({**v, "choice": v["score"]} if v.get("type") == "score" and "choice" not in v else v)
            for k, v in pmap.items()
        }
        for rid, pmap in preds.items()
    }
    return preds, slice_preds


def _row_char_length(row: Mapping[str, Any]) -> int:
    state_len = len(_serialize_state_text(row.get("state")))
    q_len = sum(len(json.dumps(q, ensure_ascii=False, sort_keys=True)) for q in (row.get("questions") or {}).values())
    return state_len + q_len


def classify_fixed1k_row_buckets(
    rows: Sequence[Mapping[str, Any]],
    *,
    long_threshold_chars: int = 0,
) -> dict[str, Any]:
    """Partition rows into `multi_q` (`>=2q`) vs matched `1q_short` / `1q_long` controls."""
    multi_rows: list[Mapping[str, Any]] = []
    single_records: list[tuple[int, str, Mapping[str, Any]]] = []
    row_bucket_by_rid: dict[str, str] = {}
    row_char_len_by_rid: dict[str, int] = {}

    for row in rows:
        rid = str(row["_evaluation"]["run_id"])
        clen = _row_char_length(row)
        row_char_len_by_rid[rid] = clen
        n_q = len(row.get("questions") or {})
        if n_q >= 2:
            multi_rows.append(row)
            row_bucket_by_rid[rid] = "multi_q"
        else:
            single_records.append((clen, rid, row))

    single_records.sort(key=lambda x: (x[0], x[1]))
    short_rows: list[Mapping[str, Any]] = []
    long_rows: list[Mapping[str, Any]] = []
    threshold_used = int(long_threshold_chars)
    if single_records:
        if threshold_used > 0:
            for clen, rid, row in single_records:
                if clen <= threshold_used:
                    short_rows.append(row)
                    row_bucket_by_rid[rid] = "1q_short"
                else:
                    long_rows.append(row)
                    row_bucket_by_rid[rid] = "1q_long"
        else:
            mid = len(single_records) // 2
            threshold_used = single_records[mid][0] if mid < len(single_records) else single_records[-1][0]
            for idx, (_clen, rid, row) in enumerate(single_records):
                if idx < mid:
                    short_rows.append(row)
                    row_bucket_by_rid[rid] = "1q_short"
                else:
                    long_rows.append(row)
                    row_bucket_by_rid[rid] = "1q_long"

    single_lens = [clen for clen, _, _ in single_records]
    return {
        "buckets": {
            "multi_q": multi_rows,
            "1q_all": [r for _, _, r in single_records],
            "1q_short": short_rows,
            "1q_long": long_rows,
        },
        "row_bucket_by_rid": row_bucket_by_rid,
        "row_char_len_by_rid": row_char_len_by_rid,
        "1q_length_stats": {
            "n_1q": len(single_records),
            "threshold_chars": threshold_used,
            "char_len_min": min(single_lens) if single_lens else 0,
            "char_len_median": int(statistics.median(single_lens)) if single_lens else 0,
            "char_len_max": max(single_lens) if single_lens else 0,
        },
    }


def _normalize_pred_map_for_field_scoring(pred_map: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize canonical `score` answers to include `choice` without mutating raw prediction payloads."""
    out: dict[str, Any] = {}
    for k, v in pred_map.items():
        if isinstance(v, Mapping) and str(v.get("type") or "").lower() == "score" and "choice" not in v and "score" in v:
            out[k] = {**v, "choice": v["score"]}
        else:
            out[k] = v
    return out


def _score_row_and_fields_detail(
    row: Mapping[str, Any],
    pred_map: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute exact row score and per-field hits matching `score_dataset_slice`."""
    norm_pred_map = _normalize_pred_map_for_field_scoring(pred_map)
    ev = row.get("_evaluation") or {}
    cat_id = ev.get("catalog_id")
    sc_block = row.get("scoring") or {}
    sc_type = sc_block.get("type")
    fields: list[dict[str, Any]] = []

    if sc_type == "routing_outcome":
        q_pred = _answer_from_prediction(row, norm_pred_map, "quality")
        c_pred = _answer_from_prediction(row, norm_pred_map, "cost_aware")
        _, q_val, _ = _router_quality_score(row, q_pred, "quality")
        for key, pval in (("quality", q_pred), ("cost_aware", c_pred)):
            gval = row["expected"][key]
            fields.append({"qid": key, "pred": pval, "gold": gval, "hit": bool(pval == gval)})
        f_acc = sum(1 for f in fields if f["hit"]) / float(max(1, len(fields)))
        return {"row_score": float(q_val), "field_accuracy": f_acc, "n_fields": len(fields), "fields": fields}

    accepted = sc_block.get("accepted")
    for key in row["expected"]:
        pval = _answer_from_prediction(row, norm_pred_map, key)
        gval = row["expected"][key]
        if accepted and cat_id in (31, 50):
            hit = pval in accepted
        else:
            hit = pval == gval
        fields.append({"qid": str(key), "pred": pval, "gold": gval, "hit": bool(hit)})

    exact = bool(fields) and all(f["hit"] for f in fields)
    f_acc = sum(1 for f in fields if f["hit"]) / float(max(1, len(fields)))
    row_score = (1.0 if exact else 0.0) if cat_id in (1, 9, 33, 38) else f_acc
    return {"row_score": float(row_score), "field_accuracy": float(f_acc), "n_fields": len(fields), "fields": fields}


def run_qwen4_clef_packing_comparison(
    model: HerbQwen4Clef,
    processor: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    max_seq_len: int = 32768,
    batch_size: int = 4,
    out_dir: Path | None = None,
    suite_dir: Path | None = None,
    di_src_dir: Path | None = None,
    long_threshold_chars: int = 0,
    include_shared_prefix_fork: bool = True,
) -> dict[str, Any]:
    """Run matched same-checkpoint `packed` vs `independent` vs `shared_prefix_fork` control."""
    prompt_style_after = str(getattr(getattr(model, "config", None), "prompt_style", "clef_legacy") or "clef_legacy")
    packed_rows, meta_rows = _build_clef_eval_rows(rows, preserve_choice_order=(prompt_style_after != "clef_legacy"))
    modes_to_run = ["packed", "independent"]
    if include_shared_prefix_fork:
        modes_to_run.append("shared_prefix_fork")

    raw_by_mode: dict[str, dict[str, Any]] = {}
    preds_by_mode: dict[str, dict[str, dict[str, Any]]] = {}
    slice_preds_by_mode: dict[str, dict[str, dict[str, Any]]] = {}
    summary_by_mode: dict[str, dict[str, Any]] = {}

    for mode in modes_to_run:
        res = predict_qwen4_clef_rows_detailed(
            model,
            processor,
            packed_rows,
            device=device,
            max_seq_len=max_seq_len,
            batch_size=batch_size,
            eval_packing_mode=mode,
        )
        preds, slice_preds = _decode_clef_row_predictions(rows, meta_rows, res["probs"])
        slice_metrics = score_dataset_slice(rows, slice_preds)
        sub_cal = compute_subquestion_calibration_metrics(rows, preds)
        di_res: dict[str, Any] = {}
        if out_dir is not None:
            di_res = _score_with_decision_index_if_available(
                rows,
                preds,
                out_dir / f"after_{mode}",
                f"qwen4_clef_{mode}",
                suite_dir=suite_dir,
                di_src_dir=di_src_dir,
            )
        raw_by_mode[mode] = res
        preds_by_mode[mode] = preds
        slice_preds_by_mode[mode] = slice_preds
        summary_by_mode[mode] = {
            "macro_row_score": slice_metrics["macro_row_score"],
            "micro_field_accuracy": slice_metrics["micro_field_accuracy"],
            "headline_slices": _extract_di_benchmark_slices(slice_metrics),
            "per_dataset": slice_metrics["per_dataset"],
            "subquestion_calibration": sub_cal,
            "decision_index_screen": di_res,
            "row_lat_ms_p50": _percentile_ms(res["lat_ms"], 0.50),
            "row_lat_ms_p95": _percentile_ms(res["lat_ms"], 0.95),
            "actual_forked_rows": int(res.get("actual_forked_rows", 0)),
            "single_q_rows": int(res.get("single_q_rows", 0)),
            "cache_fallback_rows": int(res.get("cache_fallback_rows", 0)),
            "path_latency_summary_ms": res.get("path_latency_summary_ms") or {},
        }

    def _score_subset_modes(sub_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not sub_rows:
            return {"n_rows": 0, "n_fields": 0, "n_questions": 0, "by_mode": {}, "deltas": {}, "per_dataset": {}}
        b_by_mode: dict[str, Any] = {}
        for mode in modes_to_run:
            sm = score_dataset_slice(sub_rows, slice_preds_by_mode[mode])
            b_by_mode[mode] = {
                "macro_row_score": sm["macro_row_score"],
                "micro_field_accuracy": sm["micro_field_accuracy"],
                "n_rows": sm["n_rows"],
                "n_fields": sm["n_fields"],
                "per_dataset": sm["per_dataset"],
            }
        deltas: dict[str, Any] = {
            "independent_minus_packed": {
                "macro_row_score_delta": round(
                    b_by_mode["independent"]["macro_row_score"] - b_by_mode["packed"]["macro_row_score"], 4
                ),
                "micro_field_accuracy_delta": round(
                    b_by_mode["independent"]["micro_field_accuracy"] - b_by_mode["packed"]["micro_field_accuracy"], 4
                ),
            }
        }
        if include_shared_prefix_fork:
            deltas["shared_prefix_fork_minus_packed"] = {
                "macro_row_score_delta": round(
                    b_by_mode["shared_prefix_fork"]["macro_row_score"] - b_by_mode["packed"]["macro_row_score"], 4
                ),
                "micro_field_accuracy_delta": round(
                    b_by_mode["shared_prefix_fork"]["micro_field_accuracy"] - b_by_mode["packed"]["micro_field_accuracy"], 4
                ),
            }
            deltas["shared_prefix_fork_minus_independent"] = {
                "macro_row_score_delta": round(
                    b_by_mode["shared_prefix_fork"]["macro_row_score"] - b_by_mode["independent"]["macro_row_score"], 4
                ),
                "micro_field_accuracy_delta": round(
                    b_by_mode["shared_prefix_fork"]["micro_field_accuracy"] - b_by_mode["independent"]["micro_field_accuracy"], 4
                ),
            }
        per_ds_delta: dict[str, Any] = {}
        for ds in sorted(b_by_mode["packed"]["per_dataset"]):
            dp = b_by_mode["packed"]["per_dataset"][ds]
            di = b_by_mode["independent"]["per_dataset"][ds]
            entry: dict[str, Any] = {
                "n_rows": dp["n_rows"],
                "n_fields": dp["n_fields"],
                "packed_score": dp["score"],
                "independent_score": di["score"],
                "delta_ind_minus_packed_score": round(di["score"] - dp["score"], 4),
                "packed_field_accuracy": dp["field_accuracy"],
                "independent_field_accuracy": di["field_accuracy"],
                "delta_ind_minus_packed_field_acc": round(di["field_accuracy"] - dp["field_accuracy"], 4),
            }
            if include_shared_prefix_fork:
                df = b_by_mode["shared_prefix_fork"]["per_dataset"][ds]
                entry["shared_prefix_fork_score"] = df["score"]
                entry["shared_prefix_fork_field_accuracy"] = df["field_accuracy"]
                entry["delta_fork_minus_packed_score"] = round(df["score"] - dp["score"], 4)
                entry["delta_fork_minus_packed_field_acc"] = round(df["field_accuracy"] - dp["field_accuracy"], 4)
            per_ds_delta[ds] = entry
        return {
            "n_rows": b_by_mode["packed"]["n_rows"],
            "n_fields": b_by_mode["packed"]["n_fields"],
            "n_questions": sum(len(r.get("questions") or {}) for r in sub_rows),
            "by_mode": {k: {kk: vv for kk, vv in v.items() if kk != "per_dataset"} for k, v in b_by_mode.items()},
            "deltas": deltas,
            "per_dataset": per_ds_delta,
        }

    bucket_info = classify_fixed1k_row_buckets(rows, long_threshold_chars=long_threshold_chars)
    slice_breakout: dict[str, Any] = {
        bname: _score_subset_modes(brows) for bname, brows in bucket_info["buckets"].items()
    }

    # Exact per-row / per-field deltas + independent vs shared_prefix_fork logit parity
    per_row_deltas: list[dict[str, Any]] = []
    all_logit_diffs: list[float] = []
    all_prob_diffs: list[float] = []
    bucket_logit_diffs: dict[str, list[float]] = collections.defaultdict(list)
    row_logit_diffs_by_idx: list[list[float]] = [[] for _ in rows]
    row_prob_diffs_by_idx: list[list[float]] = [[] for _ in rows]

    for row_i, row in enumerate(rows):
        rid = str(row["_evaluation"]["run_id"])
        ds = str(row["_evaluation"]["dataset"])
        bucket = bucket_info["row_bucket_by_rid"][rid]
        det_p = _score_row_and_fields_detail(row, slice_preds_by_mode["packed"].get(rid) or {})
        det_i = _score_row_and_fields_detail(row, slice_preds_by_mode["independent"].get(rid) or {})
        det_f = (
            _score_row_and_fields_detail(row, slice_preds_by_mode["shared_prefix_fork"].get(rid) or {})
            if include_shared_prefix_fork
            else None
        )

        row_max_logit_diff = 0.0
        q_logit_diff_by_qid: dict[str, float] = {}
        if include_shared_prefix_fork:
            r_meta = meta_rows[row_i]
            ind_qs = raw_by_mode["independent"]["logits"][row_i]
            fork_qs = raw_by_mode["shared_prefix_fork"]["logits"][row_i]
            ind_ps = raw_by_mode["independent"]["probs"][row_i]
            fork_ps = raw_by_mode["shared_prefix_fork"]["probs"][row_i]
            for (qid, _kind, _remap), l_ind, l_fork, p_ind, p_fork in zip(
                r_meta, ind_qs, fork_qs, ind_ps, fork_ps
            ):
                q_ldiff = max((abs(a - b) for a, b in zip(l_ind, l_fork)), default=0.0)
                q_pdiff = max((abs(p_ind[k] - p_fork[k]) for k in p_ind), default=0.0)
                q_logit_diff_by_qid[str(qid)] = q_ldiff
                all_logit_diffs.append(q_ldiff)
                all_prob_diffs.append(q_pdiff)
                bucket_logit_diffs[bucket].append(q_ldiff)
                row_logit_diffs_by_idx[row_i].append(q_ldiff)
                row_prob_diffs_by_idx[row_i].append(q_pdiff)
                row_max_logit_diff = max(row_max_logit_diff, q_ldiff)

        det_i_by_qid = {str(f["qid"]): f for f in det_i["fields"]}
        det_f_by_qid = {str(f["qid"]): f for f in det_f["fields"]} if det_f is not None else {}

        field_entries: list[dict[str, Any]] = []
        for fp in det_p["fields"]:
            qid_str = str(fp["qid"])
            f_ind = det_i_by_qid.get(qid_str, fp)
            fe: dict[str, Any] = {
                "qid": qid_str,
                "gold": fp["gold"],
                "pred_packed": fp["pred"],
                "pred_independent": f_ind["pred"],
                "hit_packed": fp["hit"],
                "hit_independent": f_ind["hit"],
                "hit_delta_ind_minus_packed": int(f_ind["hit"]) - int(fp["hit"]),
            }
            if det_f is not None:
                ff = det_f_by_qid[qid_str]
                fe["pred_shared_prefix_fork"] = ff["pred"]
                fe["hit_shared_prefix_fork"] = ff["hit"]
                fe["hit_delta_fork_minus_packed"] = int(ff["hit"]) - int(fp["hit"])
                if qid_str in q_logit_diff_by_qid:
                    fe["max_abs_logit_diff_ind_vs_fork"] = round(q_logit_diff_by_qid[qid_str], 8)
            field_entries.append(fe)

        row_rec: dict[str, Any] = {
            "run_id": rid,
            "dataset": ds,
            "n_questions": len(row.get("questions") or {}),
            "bucket": bucket,
            "char_len": bucket_info["row_char_len_by_rid"][rid],
            "row_score_packed": round(det_p["row_score"], 4),
            "row_score_independent": round(det_i["row_score"], 4),
            "delta_ind_minus_packed": round(det_i["row_score"] - det_p["row_score"], 4),
            "field_acc_packed": round(det_p["field_accuracy"], 4),
            "field_acc_independent": round(det_i["field_accuracy"], 4),
            "fields": field_entries,
        }
        if det_f is not None:
            row_rec["shared_prefix_fork_path"] = raw_by_mode["shared_prefix_fork"]["row_paths"][row_i]
            row_rec["row_score_shared_prefix_fork"] = round(det_f["row_score"], 4)
            row_rec["delta_fork_minus_packed"] = round(det_f["row_score"] - det_p["row_score"], 4)
            row_rec["field_acc_shared_prefix_fork"] = round(det_f["field_accuracy"], 4)
            row_rec["max_abs_logit_diff_ind_vs_fork"] = round(row_max_logit_diff, 8)
        per_row_deltas.append(row_rec)

    max_logit_diff = max(all_logit_diffs, default=0.0)
    parity_summary: dict[str, Any] = {
        "compared": bool(include_shared_prefix_fork),
        "n_questions_compared": len(all_logit_diffs),
        "max_abs_logit_diff": round(max_logit_diff, 8),
        "mean_abs_logit_diff": round(statistics.mean(all_logit_diffs), 8) if all_logit_diffs else 0.0,
        "max_abs_prob_diff": round(max(all_prob_diffs, default=0.0), 8),
        "by_bucket_max_abs_logit_diff": {
            b: round(max(vals), 8) for b, vals in sorted(bucket_logit_diffs.items())
        },
        "all_close_1e4": bool(max_logit_diff <= 1e-4),
    }

    fork_vs_fallback_breakout: dict[str, Any] = {}
    per_path_latency_ms: dict[str, Any] = {
        "independent": summary_by_mode["independent"]["path_latency_summary_ms"].get(
            "independent", {"n_rows": 0, "n_questions": 0, "p50_ms": 0.0, "p95_ms": 0.0}
        ),
        "packed": summary_by_mode["packed"]["path_latency_summary_ms"].get(
            "packed", {"n_rows": 0, "n_questions": 0, "p50_ms": 0.0, "p95_ms": 0.0}
        ),
        "latency_note": SHARED_PREFIX_FORK_LATENCY_NOTE,
    }
    if include_shared_prefix_fork:
        fork_paths = raw_by_mode["shared_prefix_fork"]["row_paths"]
        fork_lat_summary = raw_by_mode["shared_prefix_fork"]["path_latency_summary_ms"]
        for pname in ("fork_serial_suffix_actual", "fallback_independent", "single_q"):
            per_path_latency_ms[pname] = fork_lat_summary.get(
                pname, {"n_rows": 0, "n_questions": 0, "p50_ms": 0.0, "p95_ms": 0.0}
            )

        path_groups = {
            "fork_only": [i for i, p in enumerate(fork_paths) if p == "fork_serial_suffix_actual"],
            "fallback_only": [i for i, p in enumerate(fork_paths) if p == "fallback_independent"],
            "single_q_only": [i for i, p in enumerate(fork_paths) if p == "single_q"],
            "fallback_or_single_q": [i for i, p in enumerate(fork_paths) if p in ("fallback_independent", "single_q")],
        }
        for gname, idxs in path_groups.items():
            sub_rows = [rows[i] for i in idxs]
            scored = _score_subset_modes(sub_rows)
            g_ldiffs = [d for i in idxs for d in row_logit_diffs_by_idx[i]]
            g_pdiffs = [d for i in idxs for d in row_prob_diffs_by_idx[i]]
            g_max_ldiff = max(g_ldiffs, default=0.0)
            fork_vs_fallback_breakout[gname] = {
                **scored,
                "parity_independent_vs_shared_prefix_fork": {
                    "n_questions_compared": len(g_ldiffs),
                    "max_abs_logit_diff": round(g_max_ldiff, 8),
                    "mean_abs_logit_diff": round(statistics.mean(g_ldiffs), 8) if g_ldiffs else 0.0,
                    "max_abs_prob_diff": round(max(g_pdiffs, default=0.0), 8),
                    "all_close_1e4": bool(g_max_ldiff <= 1e-4) if g_ldiffs else True,
                },
            }

    return {
        "schema_version": "qwen4_clef_packing_compare_v1",
        "modes_evaluated": modes_to_run,
        "1q_length_stats": bucket_info["1q_length_stats"],
        "summary_by_mode": summary_by_mode,
        "slice_breakout": slice_breakout,
        "fork_vs_fallback_breakout": fork_vs_fallback_breakout,
        "per_path_latency_ms": per_path_latency_ms,
        "parity_independent_vs_shared_prefix_fork": parity_summary,
        "per_row_deltas": per_row_deltas,
    }


def _run_after_fixed1k_and_rwv2(
    model: HerbQwen4Clef,
    processor: Any,
    rows: Sequence[Mapping[str, Any]],
    rwv2_items: Sequence[Any],
    *,
    device: torch.device,
    max_seq_len: int,
    batch_size: int,
    out_dir: Path,
    suite_dir: Path | None,
    di_src_dir: Path | None,
    eval_packing_mode: str = "packed",
    prompt_comparator_pin: Mapping[str, Any] | None = None,
    include_paired_control: bool = True,
) -> dict[str, Any]:
    """Evaluate trained Clef head (`0` generated tokens) on `fixed-1k` & `rwv2`."""
    prompt_style_after = str(getattr(getattr(model, "config", None), "prompt_style", "clef_legacy") or "clef_legacy")
    packed_rows, meta_rows = _build_clef_eval_rows(rows, preserve_choice_order=(prompt_style_after != "clef_legacy"))
    det_res = predict_qwen4_clef_rows_detailed(
        model,
        processor,
        packed_rows,
        device=device,
        max_seq_len=max_seq_len,
        batch_size=batch_size,
        eval_packing_mode=eval_packing_mode,
    )
    prob_rows = det_res["probs"]
    row_lat_ms = det_res["lat_ms"]

    preds, slice_preds = _decode_clef_row_predictions(rows, meta_rows, prob_rows)
    slice_metrics = score_dataset_slice(rows, slice_preds)
    sub_cal = compute_subquestion_calibration_metrics(rows, preds)
    tok_cov = audit_option_token_coverage(getattr(processor, "tokenizer", processor), rows)
    denom_split = summarize_k_le_26_vs_k_gt_26(rows, slice_preds, preds)
    has_lm_reader = bool(model._has_active_lm_reader())
    paired_ctrl = (
        evaluate_unadapted_clef_control_vs_trained(
            model,
            processor,
            rows,
            device=device,
            max_seq_len=max_seq_len,
            batch_size=batch_size,
            eval_packing_mode=eval_packing_mode,
            trained_preds=preds,
            prompt_comparator_pin=prompt_comparator_pin,
        )
        if (include_paired_control and has_lm_reader)
        else ({"status": "skipped", "reason": "no_active_lm_head_or_option_slice"} if include_paired_control else None)
    )
    di_res = _score_with_decision_index_if_available(
        rows, preds, out_dir / "after_fixed1k", "qwen4_clef_after", suite_dir=suite_dir, di_src_dir=di_src_dir
    )

    rwv2_res: dict[str, Any] = {}
    if rwv2_items:
        n = len(rwv2_items)

        def _rw_rows(img_fn: Callable[[int, Any], Any]) -> list[dict[str, Any]]:
            return [
                {
                    "state": it.state,
                    "question": it.question,
                    "options": it.options if it.options is not None else {"false": "No / False", "true": "Yes / True"},
                    "kind": it.kind,
                    "images": [img_fn(i, it)],
                }
                for i, it in enumerate(rwv2_items)
            ]

        pr_real, lat_rw = predict_qwen4_clef_rows(model, processor, _rw_rows(lambda _i, it: it.image), device=device, max_seq_len=max_seq_len, batch_size=min(batch_size, 4))
        pr_blank, _ = predict_qwen4_clef_rows(model, processor, _rw_rows(lambda _i, it: make_blank_control_image(it.image)), device=device, max_seq_len=max_seq_len, batch_size=min(batch_size, 4))
        pr_swap, _ = predict_qwen4_clef_rows(model, processor, _rw_rows(lambda i, _it: rwv2_items[(i + max(1, n // 3)) % n].image), device=device, max_seq_len=max_seq_len, batch_size=min(batch_size, 4))
        rwv2_res = _summarize_rwv2_results(
            rwv2_items, [x[0] for x in pr_real], [x[0] for x in pr_blank], [x[0] for x in pr_swap], lat_rw
        )

    out_payload: dict[str, Any] = {
        "mode": "after_clef_head",
        "eval_packing_mode": eval_packing_mode,
        "actual_forked_rows": int(det_res.get("actual_forked_rows", 0)),
        "actual_batched_forked_rows": int(det_res.get("actual_batched_forked_rows", 0)),
        "actual_isolated_rows": int(det_res.get("actual_isolated_rows", 0)),
        "single_q_rows": int(det_res.get("single_q_rows", 0)),
        "cache_fallback_rows": int(det_res.get("cache_fallback_rows", 0)),
        "path_latency_summary_ms": det_res.get("path_latency_summary_ms") or {},
        "fixed1k": {
            "macro_row_score": slice_metrics["macro_row_score"],
            "micro_field_accuracy": slice_metrics["micro_field_accuracy"],
            "headline_slices": _extract_di_benchmark_slices(slice_metrics),
            "per_dataset": slice_metrics["per_dataset"],
            "subquestion_calibration": sub_cal,
            "lm_head_option_coverage": tok_cov,
            "denominator_isolation": denom_split,
            "paired_control_vs_trained": paired_ctrl,
            "decision_index_screen": di_res,
            "row_lat_ms_p50": _percentile_ms(row_lat_ms, 0.50),
            "row_lat_ms_p95": _percentile_ms(row_lat_ms, 0.95),
        },
        "realworld_multimodal_v2": rwv2_res,
    }
    if eval_packing_mode == "shared_prefix_fork":
        out_payload["latency_note"] = SHARED_PREFIX_FORK_LATENCY_NOTE
    return out_payload


@torch.inference_mode()
def measure_b200_clef_latency(
    model: HerbQwen4Clef,
    processor: Any,
    *,
    device: torch.device,
    reps: int = 8,
    include_before_baseline: bool = True,
) -> dict[str, Any]:
    """Measure warmup-excluded single-pass B200 latency (`ms` p50/p95) for `1q` and `1+9q`."""
    state_ctx = " ".join(f"Telemetry line {i}: status=nominal lane={i % 4}." for i in range(120))
    q_template = lambda qi: {
        "qid": f"q{qi}",
        "question": f"Which routing lane handles event {qi}?",
        "options": {"a": "Primary", "b": "Secondary", "c": "Hold", "d": "Escalate"},
        "kind": "choice",
    }
    row_1q = {"state": state_ctx, "questions": [q_template(0)]}
    row_1p9q = {"state": state_ctx, "questions": [q_template(i) for i in range(10)]}

    def _measure_unbatched(
        call_fn: Callable[[], Mapping[str, Any]],
        *,
        actual_tokens: int,
        n_questions: int,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(2):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _ = call_fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times: list[float] = []
        last_out: Mapping[str, Any] = {}
        for _ in range(max(1, int(reps))):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ts = time.perf_counter()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                last_out = call_fn()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - ts) * 1000.0)
        peak_mb = (torch.cuda.max_memory_allocated(device) / (1024.0**2)) if device.type == "cuda" else 0.0
        res_m: dict[str, Any] = {
            "actual_tokens": int(actual_tokens),
            "n_questions": int(n_questions),
            "batch_size": 1,
            "p50_ms": _percentile_ms(times, 0.50),
            "p95_ms": _percentile_ms(times, 0.95),
            "peak_vram_mb": round(peak_mb, 1),
        }
        if extra:
            res_m.update(extra)
        if "exact_isolation_guaranteed" in last_out:
            res_m["exact_isolation_guaranteed"] = bool(last_out["exact_isolation_guaranteed"])
        return res_m

    def _bench_clef(row_obj: Mapping[str, Any]) -> dict[str, Any]:
        b = prepare_qwen4_decision_batch(processor, [row_obj], max_state_chars=0, max_seq_len=8192)
        dev_in = move_model_inputs(b["model_inputs"], device)
        qt = b["q_types"].to(device=device)
        return _measure_unbatched(
            lambda: model(
                model_inputs=dev_in,
                question_spans=b["question_spans"],
                option_spans=b["option_spans"],
                q_types=qt,
                row_indices=b["row_indices"],
            ),
            actual_tokens=int(dev_in["input_ids"].shape[1]),
            n_questions=len(b["question_spans"]),
        )

    def _bench_isolated(row_obj: Mapping[str, Any]) -> dict[str, Any]:
        prep = prepare_qwen4_shared_state_isolated_row(processor, row_obj, max_state_chars=0, max_seq_len=8192)
        if prep["isolated_inputs"] is None:
            return _bench_clef(row_obj)
        dev_iso = move_model_inputs(prep["isolated_inputs"], device)
        qt = prep["q_types"].to(device=device)
        q_count = len(prep["isolated_question_spans"])
        return _measure_unbatched(
            lambda: model.forward_decisions(
                dev_iso,
                prep["isolated_question_spans"],
                prep["isolated_option_spans"],
                qt,
                row_indices=[0] * q_count,
            ),
            actual_tokens=int(prep["total_tokens"]),
            n_questions=q_count,
            extra={
                "prefix_tokens": int(prep["l_common"]),
                "isolated_single_pass": True,
                "exact_isolation_guaranteed": bool(
                    not hasattr(model, "backbone") or not _backbone_has_linear_attention(model.backbone)
                ),
            },
        )

    def _bench_batched_prefix_fork(row_obj: Mapping[str, Any]) -> dict[str, Any]:
        prompt_style = str(getattr(getattr(model, "config", None), "prompt_style", "clef_legacy") or "clef_legacy")
        prep = prepare_qwen4_shared_prefix_row(
            processor, row_obj, max_state_chars=0, max_seq_len=8192, prompt_style=prompt_style
        )
        dev_prefix = move_model_inputs(prep["prefix_inputs"], device)
        dev_suffixes = [move_model_inputs(s, device) for s in prep["suffix_inputs_list"]]
        qt = prep["q_types"].to(device=device)
        opt_tids = (
            build_option_token_ids_tensor(
                getattr(processor, "tokenizer", processor),
                prep["opt_keys"],
                prep["q_types"],
                device=device,
            )
            if getattr(getattr(model, "config", None), "use_lm_head_residual", False)
            else None
        )
        prefix_len = int(dev_prefix["input_ids"].shape[1])
        suffix_tokens = sum(int(s["input_ids"].shape[1]) for s in dev_suffixes)
        return _measure_unbatched(
            lambda: model.forward_batched_prefix_fork(
                prefix_inputs=dev_prefix,
                suffix_inputs_list=dev_suffixes,
                question_spans=prep["question_spans"],
                option_spans=prep["option_spans"],
                q_types=qt,
                fallback_to_independent=False,
                option_token_ids=opt_tids,
                anchor_positions=prep.get("anchor_positions"),
            ),
            actual_tokens=prefix_len + suffix_tokens,
            n_questions=len(prep["question_spans"]),
            extra={"prefix_tokens": prefix_len, "batched_prefix_fork": True},
        )

    def _bench_independent(nq: int) -> dict[str, Any]:
        row_nq = {
            "_evaluation": {"run_id": f"lat_ind_{nq}q"},
            "state": state_ctx,
            "questions": {
                f"q{i}": {
                    "type": "choice",
                    "instructions": q_template(i)["question"],
                    "criteria": q_template(i)["options"],
                }
                for i in range(nq)
            },
        }
        packed_nq, _ = _build_clef_eval_rows([row_nq], preserve_choice_order=True)
        return _measure_unbatched(
            lambda: predict_qwen4_clef_rows_detailed(
                model,
                processor,
                packed_nq,
                device=device,
                max_seq_len=8192,
                batch_size=8,
                apply_calibration=False,
                eval_packing_mode="independent",
            ),
            actual_tokens=int(len(packed_nq)),
            n_questions=nq,
            extra={"eval_packing_mode": "independent", "batch_size": 8},
        )

    out: dict[str, Any] = {
        "clef_1q": _bench_clef(row_1q),
        "clef_1p9q_single_pass": _bench_clef(row_1p9q),
        "independent_1q": _bench_independent(1),
        "independent_2q": _bench_independent(2),
        "independent_4q": _bench_independent(4),
    }
    if hasattr(model, "backbone") and _backbone_has_linear_attention(model.backbone):
        out["clef_1p9q_shared_state_isolated"] = {
            "status": "skipped_linear_attention",
            "exact_isolation_guaranteed": False,
            "reason": "4D isolated attention mask is unsupported on linear-attention/compression-mask backbones",
        }
    else:
        try:
            out["clef_1p9q_shared_state_isolated"] = _bench_isolated(row_1p9q)
        except torch.OutOfMemoryError as exc:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            out["clef_1p9q_shared_state_isolated"] = {"status": "oom_skipped", "error": str(exc)[:300]}
    try:
        out["clef_1p9q_batched_prefix_fork"] = _bench_batched_prefix_fork(row_1p9q)
    except torch.OutOfMemoryError as exc:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        out["clef_1p9q_batched_prefix_fork"] = {"status": "oom_skipped", "error": str(exc)[:300]}

    if include_before_baseline and getattr(model.backbone, "lm_head", None) is not None and getattr(model.config, "truncate_num_layers", None) is None:
        item_1q = {
            "option_items": [("A", "a", "Primary"), ("B", "b", "Secondary"), ("C", "c", "Hold"), ("D", "d", "Escalate")],
            "messages": build_zero_shot_question_prompt(state_ctx, {"instructions": "Which routing lane handles event 0?", "criteria": {"a": "Primary", "b": "Secondary", "c": "Hold", "d": "Escalate"}}, [("A", "a", "Primary"), ("B", "b", "Secondary"), ("C", "c", "Hold"), ("D", "d", "Escalate")]),
        }
        # Warmup
        score_zero_shot_1tok_logprob_batch(model.backbone, processor, [item_1q] * 2, device=device, batch_size=1)
        t_1q: list[float] = []
        for _ in range(max(1, int(reps))):
            _, dts = score_zero_shot_1tok_logprob_batch(model.backbone, processor, [item_1q], device=device, batch_size=1)
            t_1q.append(dts[0])
        out["before_zeroshot_1q"] = {"n_questions": 1, "p50_ms": _percentile_ms(t_1q, 0.50), "p95_ms": _percentile_ms(t_1q, 0.95)}
        out["before_zeroshot_1p9q_sequential_est"] = {
            "n_questions": 10,
            "p50_ms": round(out["before_zeroshot_1q"]["p50_ms"] * 10.0, 2),
            "p95_ms": round(out["before_zeroshot_1q"]["p95_ms"] * 10.0, 2),
        }
    return out


@torch.inference_mode()
def evaluate_trained_fork_parity(
    clef_model: HerbQwen4Clef,
    processor: Any,
    *,
    device: torch.device,
    max_seq_len: int = 8192,
    cf_delta_tol: float = 0.05,
) -> dict[str, Any]:
    """[EXPERIMENTAL DIAGNOSTIC] Compare `forward_batched_prefix_fork` vs canonical `independent` on active slots.

    Quarantined for exact serving on BF16 ``Qwen4Moe`` (native HF BF16 ``GatedDeltaNet`` prefix-cache splits
    exhibit ``~0.01`` mean / ``~0.08`` max prob drift vs uncached ``1q``). Emits question-keyed predictions,
    normalized active-slot logits (``log_softmax``), probabilities, and paired counterfactual flips across
    Add, Reorder, Short/Long sibling suffix, and State A->B inversion.
    """
    tok = getattr(processor, "tokenizer", processor)
    prompt_style = str(getattr(getattr(clef_model, "config", None), "prompt_style", "zero_shot_shared") or "zero_shot_shared")
    if prompt_style == "zero_shot_exact":
        prompt_style = "zero_shot_shared"

    q_health = {"qid": "q_health", "question": "Is the primary cluster nominal?", "options": {"false": "No / False", "true": "Yes / True"}, "kind": "noul"}
    q_short = {"qid": "q_short", "question": "Lane?", "options": {"a": "Primary", "b": "Backup"}, "kind": "choice"}
    q_action = {"qid": "q_action", "question": "Select operational traffic posture given current telemetry.", "options": {"a": "Keep nominal primary routing unchanged", "b": "Initiate emergency failover to backup", "c": "Hold non-critical traffic"}, "kind": "choice"}
    q_long = {
        "qid": "q_long",
        "question": "Considering shard replication lag, error budgets, and failover readiness across all zones, choose the highest-priority mitigation plan.",
        "options": {
            "a": "Continue normal automated operations without manual intervention",
            "b": "Declare incident, freeze deploys, and drain unhealthy primary",
            "c": "Throttle batch jobs by 20 percent and monitor for 15 minutes",
            "d": "Page database reliability on-call for manual check",
        },
        "kind": "choice",
    }
    st_nominal = "Cluster telemetry report: latency=11ms, packet_loss=0.00%, node_health=NOMINAL, replication_lag=2ms, failover=NOT_NEEDED, all systems healthy."
    st_critical = "Cluster telemetry report: latency=980ms, packet_loss=48.50%, node_health=CRITICAL_OUTAGE, replication_lag=45000ms, failover=EMERGENCY_REQUIRED_NOW, all primary nodes down."

    cases = {
        "base_2q": {"state": st_nominal, "questions": [q_health, q_action]},
        "add_3q_long_sib": {"state": st_nominal, "questions": [q_health, q_action, q_long]},
        "add_3q_short_sib": {"state": st_nominal, "questions": [q_health, q_action, q_short]},
        "reorder_3q_long_first": {"state": st_nominal, "questions": [q_long, q_health, q_action]},
        "counterfactual_state_A": {"state": st_nominal, "questions": [q_health, q_action]},
        "counterfactual_state_B": {"state": st_critical, "questions": [q_health, q_action]},
    }

    case_reports: dict[str, Any] = {}
    all_norm_ldiffs: list[float] = []
    all_prob_diffs: list[float] = []
    top1_all_match = True
    ind_logits_by_case: dict[str, list[torch.Tensor]] = {}

    for cname, crow in cases.items():
        prep = prepare_qwen4_shared_prefix_row(
            processor, crow, max_state_chars=0, max_seq_len=max_seq_len, on_overflow="error",
            prompt_style=prompt_style,
        )
        opt_tids = (
            build_option_token_ids_tensor(tok, prep["opt_keys"], prep["q_types"], device=device)
            if getattr(getattr(clef_model, "config", None), "use_lm_head_residual", False)
            else None
        )
        dev_ind = [{**b, "model_inputs": move_model_inputs(b["model_inputs"], device)} for b in prep["independent_batches"]]
        dev_pref = move_model_inputs(prep["prefix_inputs"], device)
        dev_sufs = [move_model_inputs(s, device) for s in prep["suffix_inputs_list"]]
        qt = prep["q_types"].to(device=device)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            t0 = time.perf_counter()
            out_ind = clef_model.forward_independent(dev_ind, option_token_ids=opt_tids)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_ind = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            out_b64 = clef_model.forward_batched_prefix_fork(
                prefix_inputs=dev_pref,
                suffix_inputs_list=dev_sufs,
                question_spans=prep["question_spans"],
                option_spans=prep["option_spans"],
                q_types=qt,
                pad_prefix_to_chunk_size=64,
                option_token_ids=opt_tids,
                anchor_positions=prep.get("anchor_positions"),
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_b64 = (time.perf_counter() - t0) * 1000.0

        q_out: dict[str, Any] = {}
        case_ind_l: list[torch.Tensor] = []
        for qi, qm in enumerate(prep["question_meta"]):
            ks = prep["opt_keys"][qi]
            k = len(ks)
            l_ind = torch.log_softmax(out_ind["logits"][qi, :k].detach().float().cpu(), dim=-1)
            l_b64 = torch.log_softmax(out_b64["logits"][qi, :k].detach().float().cpu(), dim=-1)
            p_ind = l_ind.exp()
            p_b64 = l_b64.exp()
            case_ind_l.append(l_ind)
            ldiff = (l_ind - l_b64).abs()
            pdiff = (p_ind - p_b64).abs()
            all_norm_ldiffs.extend(ldiff.tolist())
            all_prob_diffs.extend(pdiff.tolist())
            t1_ind = ks[int(p_ind.argmax())]
            t1_b64 = ks[int(p_b64.argmax())]
            if t1_ind != t1_b64:
                top1_all_match = False
            q_out[qm["qid"]] = {
                "opt_keys": ks,
                "independent": {"top1": t1_ind, "probs": [round(float(x), 6) for x in p_ind.tolist()], "norm_logits": [round(float(x), 6) for x in l_ind.tolist()]},
                "batched_fork_chunk64": {
                    "top1": t1_b64,
                    "probs": [round(float(x), 6) for x in p_b64.tolist()],
                    "norm_logits": [round(float(x), 6) for x in l_b64.tolist()],
                    "max_abs_norm_logit_diff": round(float(ldiff.max()), 6),
                    "mean_abs_norm_logit_diff": round(float(ldiff.mean()), 6),
                    "max_abs_prob_diff": round(float(pdiff.max()), 6),
                },
            }
        ind_logits_by_case[cname] = case_ind_l
        case_reports[cname] = {"latency_ms": {"independent": round(dt_ind, 2), "batched_fork_chunk64": round(dt_b64, 2)}, "questions": q_out}

    ca = case_reports["counterfactual_state_A"]["questions"]
    cb = case_reports["counterfactual_state_B"]["questions"]
    paired_flips = {
        qid: {
            "ind_A": ca[qid]["independent"]["top1"],
            "ind_B": cb[qid]["independent"]["top1"],
            "fork64_A": ca[qid]["batched_fork_chunk64"]["top1"],
            "fork64_B": cb[qid]["batched_fork_chunk64"]["top1"],
            "paired_flip_matches_independent": (
                (ca[qid]["independent"]["top1"] != cb[qid]["independent"]["top1"])
                and (ca[qid]["independent"]["top1"] == ca[qid]["batched_fork_chunk64"]["top1"])
                and (cb[qid]["independent"]["top1"] == cb[qid]["batched_fork_chunk64"]["top1"])
            ),
        }
        for qid in ("q_health", "q_action")
    }
    cf_delta = max(
        float((lb - la).abs().max().item())
        for la, lb in zip(ind_logits_by_case["counterfactual_state_A"], ind_logits_by_case["counterfactual_state_B"])
    )
    alpha_val = float(clef_model.alpha_clef.item()) if getattr(clef_model, "alpha_clef", None) is not None else None
    tau_val = float(clef_model.tau_lm.item()) if getattr(clef_model, "tau_lm", None) is not None else None
    return {
        "schema_version": "herb_pro_v2_fork_parity_diagnostic_v1",
        "serving_status": "experimental_non_exact_bf16_deltanet_quarantined",
        "canonical_serving_mode": "independent",
        "alpha_clef": alpha_val,
        "tau_lm": tau_val,
        "has_trainable_or_loaded_lora": bool(getattr(clef_model, "adapted_lora_modules", [])),
        "max_abs_norm_logit_diff_active": round(max(all_norm_ldiffs, default=0.0), 6),
        "mean_abs_norm_logit_diff_active": round(sum(all_norm_ldiffs) / max(1, len(all_norm_ldiffs)), 6),
        "max_abs_prob_diff_active": round(max(all_prob_diffs, default=0.0), 6),
        "mean_abs_prob_diff_active": round(sum(all_prob_diffs) / max(1, len(all_prob_diffs)), 6),
        "top1_all_match": top1_all_match,
        "counterfactual_state_delta": round(cf_delta, 4),
        "counterfactual_delta_ok": bool(cf_delta > float(cf_delta_tol)),
        "paired_counterfactual_flips": paired_flips,
        "cases": case_reports,
    }


@torch.inference_mode()
def run_herb_pro_v2_no_training_gate(
    backbone: Any,
    processor: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    max_seq_len: int = 8192,
    batch_size: int = 4,
    prob_tol: float = 1e-3,
    cf_delta_tol: float = 0.05,
) -> dict[str, Any]:
    """Fail-closed `<10 min` pre-training gate verifying step-0 `Before` parity (`k<=26`) & fork diagnostic.

    1) `gate1_zero_residual_before_parity`: Construct `HerbQwen4Clef` (`use_lm_head_residual=True`,
       `alpha_clef_init=0.0`, `tau_lm_init=1.0`, `prompt_style="zero_shot_exact"`) and verify on
       pinned `fixed-1k` `k<=26` single-token questions exact agreement (`<= 1e-3`) with native
       `score_zero_shot_1tok_logprob_batch` under canonical `independent` (`batch_size=1`).
    2) `gate2_batched_prefix_fork_diagnostic`: Run quarantined experimental `evaluate_trained_fork_parity`
       to log active-slot normalized logit/prob drift and paired counterfactual flip consistency.
    """
    from testforge.modeling.herb_qwen4_clef import HerbQwen4Clef, HerbQwen4ClefConfig, _format_qwen4_state_text

    gate_rows = list(rows)
    if not gate_rows:
        raise ValueError("run_herb_pro_v2_no_training_gate requires at least 1 fixed1k row")

    # 1) Gate 1: Zero-residual step-0 `alpha_clef=0.0` vs native `Before` baseline on `k<=26` questions.
    flat_specs: list[dict[str, Any]] = []
    filtered_rows: list[dict[str, Any]] = []
    gt26_skipped = 0
    for row in gate_rows:
        st_txt = _format_qwen4_state_text(row.get("state"))
        kept_qs: dict[str, Any] = {}
        for key, qspec in row["questions"].items():
            opt_items, qtype, _ = build_zero_shot_option_mapping(qspec)
            if len(opt_items) > 26:
                gt26_skipped += 1
                continue
            kept_qs[key] = qspec
            msgs = build_zero_shot_question_prompt(st_txt, qspec, opt_items)
            flat_specs.append(
                {
                    "key": key,
                    "qtype": qtype,
                    "option_items": opt_items,
                    "messages": msgs,
                }
            )
        if kept_qs:
            filtered_rows.append({**row, "questions": kept_qs})

    before_lp, _ = score_zero_shot_1tok_logprob_batch(
        backbone, processor, flat_specs, device=device, batch_size=1
    )
    cfg_exact = HerbQwen4ClefConfig.from_backbone_config(
        backbone.config,
        hook_layer_scope="all_upper",
        prompt_style="zero_shot_exact",
        use_lm_head_residual=True,
        alpha_clef_init=0.0,
        tau_lm_init=1.0,
        use_lora=False,
    )
    clef_exact = HerbQwen4Clef(backbone=backbone, config=cfg_exact).eval()
    clef_exact.head.to(device=device, dtype=torch.float32)
    clef_exact.alpha_clef.data = clef_exact.alpha_clef.data.to(device=device, dtype=torch.float32)
    clef_exact.tau_lm.data = clef_exact.tau_lm.data.to(device=device, dtype=torch.float32)

    packed_gate_rows, _meta_gate = _build_clef_eval_rows(filtered_rows, preserve_choice_order=True)
    det_exact = predict_qwen4_clef_rows_detailed(
        clef_exact,
        processor,
        packed_gate_rows,
        device=device,
        max_seq_len=max_seq_len,
        batch_size=1,
        apply_calibration=False,
        eval_packing_mode="independent",
    )

    prob_diffs: list[float] = []
    exact_top1_matches = 0
    total_qs = 0
    cursor = 0
    for row, row_probs in zip(filtered_rows, det_exact["probs"]):
        for qi, _q_key in enumerate(row["questions"].keys()):
            spec = flat_specs[cursor]
            bef = before_lp[cursor]
            aft = row_probs[qi]
            cursor += 1
            total_qs += 1
            if spec["qtype"] == "noul":
                b_true = float(bef["probs_by_canonical"].get(True, 0.5))
                a_true = float(aft.get("true", 0.5))
                prob_diffs.append(abs(b_true - a_true))
                if (b_true >= 0.5) == (a_true >= 0.5):
                    exact_top1_matches += 1
            else:
                b_probs = {str(k): float(v) for k, v in bef["probs_by_canonical"].items()}
                prob_diffs.append(max(abs(bv - float(aft.get(k, 0.0))) for k, bv in b_probs.items()))
                b_top = max(b_probs.keys(), key=lambda kk: b_probs[kk])
                a_top = max(aft.keys(), key=lambda kk: aft[kk])
                if str(b_top) == str(a_top):
                    exact_top1_matches += 1

    prompt_pin = verify_matched_prompt_serializer_pin(
        filtered_rows if filtered_rows else gate_rows,
        processor=processor,
        after_prompt_style="zero_shot_exact",
        eval_packing_mode="independent",
        max_state_chars=0,
        max_seq_len=int(max_seq_len),
        require_exact_native_token_identity=False,
        raise_on_fail=False,
    )
    max_prob_diff = max(prob_diffs, default=0.0)
    gate1_ok = (
        (total_qs > 0)
        and (exact_top1_matches == total_qs)
        and (max_prob_diff <= float(prob_tol))
        and bool(prompt_pin["pass"])
    )

    # 2) Gate 2: Experimental diagnostic on quarantined `batched_prefix_fork`.
    cfg_shared = HerbQwen4ClefConfig.from_backbone_config(
        backbone.config,
        hook_layer_scope="all_upper",
        prompt_style="zero_shot_shared",
        use_lm_head_residual=True,
        alpha_clef_init=0.0,
        tau_lm_init=1.0,
        use_lora=False,
    )
    clef_shared = HerbQwen4Clef(backbone=backbone, config=cfg_shared).eval()
    clef_shared.head.to(device=device, dtype=torch.float32)
    clef_shared.alpha_clef.data = clef_shared.alpha_clef.data.to(device=device, dtype=torch.float32)
    clef_shared.tau_lm.data = clef_shared.tau_lm.data.to(device=device, dtype=torch.float32)
    fork_diag = evaluate_trained_fork_parity(
        clef_shared, processor, device=device, max_seq_len=max_seq_len, cf_delta_tol=cf_delta_tol
    )

    return {
        "schema_version": "herb_pro_v2_no_training_gate_v2",
        "gate_pass": bool(gate1_ok and fork_diag["counterfactual_delta_ok"]),
        "canonical_serving_mode": "independent",
        "prompt_comparator_pin": prompt_pin,
        "gate1_zero_residual_before_parity": {
            "pass": bool(gate1_ok),
            "n_rows": len(gate_rows),
            "n_questions_k_le_26": total_qs,
            "n_questions_gt_26_multi_tok_skipped": gt26_skipped,
            "exact_top1_matches": exact_top1_matches,
            "max_prob_diff": round(max_prob_diff, 8),
            "mean_prob_diff": round(sum(prob_diffs) / max(1, len(prob_diffs)), 8),
            "prob_tol": float(prob_tol),
        },
        "gate2_batched_prefix_fork_diagnostic": fork_diag,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", type=str, default=DEFAULT_QWEN4_MODEL_ID)
    p.add_argument("--clef-ckpt", type=Path, default=None)
    p.add_argument("--mode", type=str, default="both", choices=["before", "after", "both"])
    p.add_argument(
        "--eval-packing-mode",
        type=str,
        default="packed",
        choices=list(EVAL_PACKING_MODES),
        help=(
            "Multi-question evaluation mode for Clef head: 'packed', 'independent', "
            "'shared_prefix_fork', 'batched_prefix_fork', 'shared_state_isolated', or 'compare'."
        ),
    )
    p.add_argument(
        "--compare-short-long-threshold-chars",
        type=int,
        default=0,
        help="Optional char-length cutoff (>0) for 1q_short vs 1q_long in compare mode; 0 = median split.",
    )
    p.add_argument("--fixed1k", type=Path, required=True)
    p.add_argument("--rwv2-manifest", type=Path, default=None)
    p.add_argument("--suite-dir", type=Path, default=None)
    p.add_argument("--decision-index-src", type=Path, default=None)
    p.add_argument("--max-rows", type=int, default=0, help="Optional cap (>0) for smoke tests; 0 = full fixed-1k (1000 rows).")
    p.add_argument("--max-seq-len", type=int, default=32768)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--skip-latency", action="store_true")
    p.add_argument("--offload-ple-to-cpu", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument(
        "--no-training-gate",
        action="store_true",
        help="Run fail-closed step-0 Before parity (k<=26) & fork diagnostic and exit 0 (pass) or 3 (fail).",
    )
    p.add_argument(
        "--eval-trained-fork-parity",
        action="store_true",
        help="Run trained-checkpoint independent vs experimental batched_prefix_fork parity diagnostic.",
    )
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if (not args.no_training_gate) and args.mode in ("after", "both") and args.clef_ckpt is None:
        raise ValueError("--clef-ckpt is required when --mode is 'after' or 'both'")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    rows = _load_fixed1k_rows(args.fixed1k.expanduser())
    if int(args.max_rows) > 0:
        rows = rows[: int(args.max_rows)]
    rwv2_items: list[Any] = []
    rwv2_unavailable_reason: str | None = None
    if args.rwv2_manifest and args.rwv2_manifest.expanduser().is_file():
        try:
            rwv2_items = load_realworld_v2_as_ood_items(args.rwv2_manifest.expanduser())
        except FileNotFoundError as exc:
            rwv2_unavailable_reason = f"missing_image_files:{exc}"

    from transformers import AutoConfig, AutoProcessor, Qwen4MoeForConditionalGeneration

    bb_cfg = AutoConfig.from_pretrained(args.model_id, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    backbone = Qwen4MoeForConditionalGeneration.from_pretrained(args.model_id, config=bb_cfg, torch_dtype=dtype, device_map=None)
    move_qwen4_backbone_to_device(backbone, device, offload_ple_to_cpu=bool(args.offload_ple_to_cpu))
    backbone.eval()

    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.no_training_gate:
        gate_rep = run_herb_pro_v2_no_training_gate(
            backbone,
            processor,
            rows,
            device=device,
            max_seq_len=int(args.max_seq_len),
            batch_size=int(args.batch_size),
        )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(gate_rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(gate_rep, indent=2), flush=True)
        return 0 if gate_rep["gate_pass"] else 3
    pin_packing = "independent" if args.eval_packing_mode in ("independent", "compare") else str(args.eval_packing_mode)
    prompt_pin = verify_matched_prompt_serializer_pin(
        rows,
        processor=processor,
        after_prompt_style="zero_shot_exact",
        eval_packing_mode=pin_packing,
        max_seq_len=int(args.max_seq_len),
    )
    report: dict[str, Any] = {
        "schema_version": "qwen4_clef_before_after_scorecard_v1",
        "model_id": args.model_id,
        "n_fixed1k_rows": len(rows),
        "n_rwv2_items": len(rwv2_items),
        "rwv2_unavailable_reason": rwv2_unavailable_reason,
        "eval_packing_mode": args.eval_packing_mode,
        "prompt_comparator_pin": prompt_pin,
        "panel_scope": "incomplete_screen_not_official_di" if len(rows) < 109759 else "complete_official_suite",
    }

    if args.mode in ("before", "both"):
        report["before"] = _run_before_fixed1k_and_rwv2(
            backbone, processor, rows, rwv2_items,
            device=device, batch_size=int(args.batch_size), out_dir=out_dir,
            suite_dir=args.suite_dir, di_src_dir=args.decision_index_src,
        )

    if args.mode in ("after", "both"):
        clef_model, raw_cfg = load_qwen4_clef_checkpoint(
            args.clef_ckpt.expanduser(), backbone=backbone, dtype=dtype, device=device
        )
        report["clef_ckpt"] = str(args.clef_ckpt.expanduser())
        report["clef_config"] = raw_cfg
        report["prompt_comparator_pin"] = verify_matched_prompt_serializer_pin(
            rows,
            processor=processor,
            after_prompt_style=str(raw_cfg.get("prompt_style") or "clef_legacy"),
            eval_packing_mode=pin_packing,
            max_state_chars=int(raw_cfg.get("max_state_chars") or 0),
            max_seq_len=int(args.max_seq_len),
        )
        if args.eval_packing_mode == "compare":
            report["after_packing_compare"] = run_qwen4_clef_packing_comparison(
                clef_model,
                processor,
                rows,
                device=device,
                max_seq_len=int(args.max_seq_len),
                batch_size=int(args.batch_size),
                out_dir=out_dir,
                suite_dir=args.suite_dir,
                di_src_dir=args.decision_index_src,
                long_threshold_chars=int(args.compare_short_long_threshold_chars),
            )
            report["paired_control_vs_trained"] = (
                evaluate_unadapted_clef_control_vs_trained(
                    clef_model,
                    processor,
                    rows,
                    device=device,
                    max_seq_len=int(args.max_seq_len),
                    batch_size=int(args.batch_size),
                    eval_packing_mode=pin_packing,
                    prompt_comparator_pin=report["prompt_comparator_pin"],
                )
                if clef_model._has_active_lm_reader()
                else {"status": "skipped", "reason": "no_active_lm_head_or_option_slice"}
            )
        else:
            report["after"] = _run_after_fixed1k_and_rwv2(
                clef_model, processor, rows, rwv2_items,
                device=device, max_seq_len=int(args.max_seq_len), batch_size=int(args.batch_size), out_dir=out_dir,
                suite_dir=args.suite_dir, di_src_dir=args.decision_index_src,
                eval_packing_mode=args.eval_packing_mode,
                prompt_comparator_pin=report["prompt_comparator_pin"],
            )
            report["paired_control_vs_trained"] = report["after"]["fixed1k"]["paired_control_vs_trained"]
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if not args.skip_latency:
            lat_res = measure_b200_clef_latency(
                clef_model, processor, device=device, include_before_baseline=True
            )
            lat_res["param_counts"] = clef_model.param_counts()
            if device.type == "cuda":
                lat_res["peak_vram_mb"] = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 1)
            report["b200_latency_ms"] = lat_res
        if args.eval_trained_fork_parity:
            report["trained_fork_parity_diagnostic"] = evaluate_trained_fork_parity(
                clef_model, processor, device=device, max_seq_len=int(args.max_seq_len)
            )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary_keys = ("schema_version", "n_fixed1k_rows", "eval_packing_mode", "panel_scope", "b200_latency_ms")
    print(json.dumps({k: v for k, v in report.items() if k in summary_keys}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
