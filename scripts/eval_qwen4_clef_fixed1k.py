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
import gzip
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
    apply_eg2_modality_type_calibrator,
    infer_eg2_item_modality,
    move_model_inputs,
    ordered_option_pairs,
)
from testforge.modeling.herb_qwen4_clef import (  # noqa: E402
    DEFAULT_QWEN4_MODEL_ID,
    HerbQwen4Clef,
    load_qwen4_clef_checkpoint,
    prepare_qwen4_decision_batch,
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
) -> dict[str, Any]:
    """Compute sub-question `Brier`, `ECE`, `soft_nll`, and `mean_conf` against `expected`."""
    probs_all: list[list[float]] = []
    targets_all: list[list[float]] = []
    qtypes_all: list[int] = []

    for row in rows:
        rid = str((row.get("_evaluation") or {}).get("run_id") or row.get("id"))
        pred_map = preds_by_rid.get(rid) or {}
        qs = row.get("questions") or {}
        exp_map = row.get("expected") or {}
        for key, qspec in qs.items():
            if key not in exp_map or key not in pred_map:
                continue
            payload, score_remap = format_systemone_question(qspec)
            kind = str(payload["type"]).lower()
            ans = pred_map[key]
            gold = exp_map[key]
            pmap = ans.get("probabilities") or {}
            if kind == "noul":
                p_t = float(ans.get("noul", pmap.get("true", 0.5)))
                p_f = max(0.0, min(1.0, 1.0 - p_t))
                probs_all.append([p_f, p_t])
                g_bool = bool(gold) if isinstance(gold, bool) else str(gold).strip().lower() in ("true", "yes", "1")
                targets_all.append([0.0, 1.0] if g_bool else [1.0, 0.0])
                qtypes_all.append(KIND_TO_TYPE_ID["noul"])
            elif kind == "score":
                levels = list(payload["criteria"])
                key_order = list(score_remap) if score_remap is not None else [str(i) for i in range(len(levels))]
                if isinstance(pmap, Mapping) and all(k in pmap for k in key_order):
                    vec = [max(0.0, float(pmap[k])) for k in key_order]
                elif isinstance(pmap, Mapping) and all(str(v) in pmap for v in levels):
                    vec = [max(0.0, float(pmap[str(v)])) for v in levels]
                else:
                    k_keys = [str(i) for i in range(len(levels))]
                    vec = [max(0.0, float(pmap.get(k, 0.0))) for k in k_keys]
                tot = sum(vec)
                vec = [v / tot for v in vec] if tot > 1e-12 else [1.0 / len(levels)] * len(levels)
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
                        continue
                t_vec = [1.0 if i == g_idx else 0.0 for i in range(len(levels))]
                probs_all.append(vec)
                targets_all.append(t_vec)
                qtypes_all.append(KIND_TO_TYPE_ID["score"])
            else:
                crit = payload.get("criteria") or {}
                c_keys = [str(k) for k in crit.keys()]
                if len(c_keys) < 2:
                    continue
                vec = [max(0.0, float(pmap.get(k, 0.0))) for k in c_keys]
                tot = sum(vec)
                vec = [v / tot for v in vec] if tot > 1e-12 else [1.0 / len(c_keys)] * len(c_keys)
                g_str = str(gold)
                if g_str not in c_keys:
                    continue
                t_vec = [1.0 if k == g_str else 0.0 for k in c_keys]
                probs_all.append(vec)
                targets_all.append(t_vec)
                qtypes_all.append(KIND_TO_TYPE_ID["choice"])

    if not probs_all:
        return {"n_subquestions": 0, "brier": 0.0, "ece": 0.0, "soft_nll": 0.0, "mean_conf": 0.0}
    ev = evaluate_predictions(probs_all, targets_all, qtypes_all)
    return {
        "n_subquestions": int(ev["n_rows"]),
        "accuracy": round(float(ev["accuracy"]), 5),
        "brier": round(float(ev["brier"]), 5),
        "ece": round(float(ev["ece"]), 5),
        "soft_nll": round(float(ev["soft_nll"]), 5),
        "mean_conf": round(float(ev["mean_conf"]), 5),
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
) -> tuple[list[list[dict[str, float]]], list[float]]:
    """Score single-question or multi-question Clef rows and return `(probs_per_q, per_row_ms)`."""
    model.eval()
    bs = max(1, int(batch_size))
    out_per_row: list[list[dict[str, float]]] = [[] for _ in packed_rows]
    lat_ms: list[float] = []
    cfg = getattr(model, "config", None)

    def _run_sub(sub_indices: Sequence[int]) -> None:
        sub_rows = [packed_rows[i] for i in sub_indices]
        batch = prepare_qwen4_decision_batch(
            processor,
            sub_rows,
            max_state_chars=0,
            max_seq_len=max_seq_len,
            on_overflow="error",
        )
        seq_len = int(batch["model_inputs"]["input_ids"].shape[1])
        if len(sub_rows) > 1 and (len(sub_rows) * seq_len) > 24576:
            mid = max(1, len(sub_indices) // 2)
            _run_sub(sub_indices[:mid])
            _run_sub(sub_indices[mid:])
            return

        dev_in = move_model_inputs(batch["model_inputs"], device)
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
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        per_row_dt = dt_ms / float(max(1, len(sub_indices)))
        for _ in sub_indices:
            lat_ms.append(per_row_dt)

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
            out_per_row[orig_i].append({str(ok): float(pv) for ok, pv in zip(keys, probs)})

    for start in range(0, len(packed_rows), bs):
        _run_sub(list(range(start, min(len(packed_rows), start + bs))))
    return out_per_row, lat_ms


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
) -> dict[str, Any]:
    """Evaluate trained Clef head (`0` generated tokens, shared-state row passes) on `fixed-1k` & `rwv2`."""
    packed_rows: list[dict[str, Any]] = []
    meta_rows: list[list[tuple[str, str, list[str] | None]]] = []
    for row in rows:
        q_entries: list[dict[str, Any]] = []
        r_meta: list[tuple[str, str, list[str] | None]] = []
        for qid, qspec in row["questions"].items():
            payload, score_remap = format_systemone_question(qspec)
            kind = str(payload["type"]).lower()
            instr = payload.get("instructions", "")
            q_txt = json.dumps(instr, ensure_ascii=False, sort_keys=True) if isinstance(instr, (Mapping, list, tuple)) else str(instr or "")
            if kind == "noul":
                crit = payload.get("criteria")
                opts = {str(k): str(v or "") for k, v in crit.items()} if (isinstance(crit, Mapping) and len(crit) >= 2) else {"false": "No / False", "true": "Yes / True"}
            elif kind == "score":
                opts = {str(i): str(v if v is not None else i) for i, v in enumerate(list(payload["criteria"]))}
            else:
                opts = {str(k): str(v if v is not None else k) for k, v in payload["criteria"].items()}
            q_entries.append({"qid": str(qid), "question": q_txt, "options": opts, "kind": kind, "preserve_option_order": kind == "score"})
            r_meta.append((str(qid), kind, score_remap))
        packed_rows.append({"state": row.get("state"), "questions": q_entries})
        meta_rows.append(r_meta)

    prob_rows, row_lat_ms = predict_qwen4_clef_rows(
        model, processor, packed_rows, device=device, max_seq_len=max_seq_len, batch_size=batch_size
    )

    preds: dict[str, dict[str, Any]] = {}
    for row, r_meta, q_probs in zip(rows, meta_rows, prob_rows):
        rid = str(row["_evaluation"]["run_id"])
        ans_map: dict[str, Any] = {}
        for (qid, kind, score_remap), pmap in zip(r_meta, q_probs):
            if kind == "noul":
                p_t, p_f = _resolve_noul_probabilities(pmap)
                ans_map[qid] = {"type": "noul", "value": bool(p_t >= p_f), "noul": p_t, "probabilities": {"true": p_t, "false": p_f}}
            elif kind == "score":
                keys = list(pmap.keys())
                best_k = max(keys, key=lambda k: pmap[k])
                try:
                    exp_v = sum(float(k) * float(pmap[k]) for k in keys)
                except ValueError:
                    exp_v = sum(float(i) * float(pmap[k]) for i, k in enumerate(keys))
                ans = _remap_answer({"type": "score", "score": best_k, "expected": float(exp_v), "probabilities": pmap}, score_remap)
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
    slice_metrics = score_dataset_slice(rows, slice_preds)
    sub_cal = compute_subquestion_calibration_metrics(rows, preds)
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

    return {
        "mode": "after_clef_head",
        "fixed1k": {
            "macro_row_score": slice_metrics["macro_row_score"],
            "micro_field_accuracy": slice_metrics["micro_field_accuracy"],
            "headline_slices": _extract_di_benchmark_slices(slice_metrics),
            "per_dataset": slice_metrics["per_dataset"],
            "subquestion_calibration": sub_cal,
            "decision_index_screen": di_res,
            "row_lat_ms_p50": _percentile_ms(row_lat_ms, 0.50),
            "row_lat_ms_p95": _percentile_ms(row_lat_ms, 0.95),
        },
        "realworld_multimodal_v2": rwv2_res,
    }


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

    def _bench_clef(row_obj: Mapping[str, Any]) -> dict[str, Any]:
        b = prepare_qwen4_decision_batch(processor, [row_obj], max_state_chars=0, max_seq_len=8192)
        dev_in = move_model_inputs(b["model_inputs"], device)
        qt = b["q_types"].to(device=device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(2):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _ = model(model_inputs=dev_in, question_spans=b["question_spans"], option_spans=b["option_spans"], q_types=qt, row_indices=b["row_indices"])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times: list[float] = []
        for _ in range(max(1, int(reps))):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ts = time.perf_counter()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _ = model(model_inputs=dev_in, question_spans=b["question_spans"], option_spans=b["option_spans"], q_types=qt, row_indices=b["row_indices"])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - ts) * 1000.0)
        peak_mb = (torch.cuda.max_memory_allocated(device) / (1024.0**2)) if device.type == "cuda" else 0.0
        return {
            "actual_tokens": int(dev_in["input_ids"].shape[1]),
            "n_questions": len(b["question_spans"]),
            "p50_ms": _percentile_ms(times, 0.50),
            "p95_ms": _percentile_ms(times, 0.95),
            "peak_vram_mb": round(peak_mb, 1),
        }

    out: dict[str, Any] = {
        "clef_1q": _bench_clef(row_1q),
        "clef_1p9q_single_pass": _bench_clef(row_1p9q),
    }

    if include_before_baseline:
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


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", type=str, default=DEFAULT_QWEN4_MODEL_ID)
    p.add_argument("--clef-ckpt", type=Path, default=None)
    p.add_argument("--mode", type=str, default="both", choices=["before", "after", "both"])
    p.add_argument("--fixed1k", type=Path, required=True)
    p.add_argument("--rwv2-manifest", type=Path, default=None)
    p.add_argument("--suite-dir", type=Path, default=None)
    p.add_argument("--decision-index-src", type=Path, default=None)
    p.add_argument("--max-rows", type=int, default=0, help="Optional cap (>0) for smoke tests; 0 = full fixed-1k (1000 rows).")
    p.add_argument("--max-seq-len", type=int, default=32768)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--skip-latency", action="store_true")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.mode in ("after", "both") and args.clef_ckpt is None:
        raise ValueError("--clef-ckpt is required when --mode is 'after' or 'both'")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    rows = _load_fixed1k_rows(args.fixed1k.expanduser())
    if int(args.max_rows) > 0:
        rows = rows[: int(args.max_rows)]
    rwv2_items = load_realworld_v2_as_ood_items(args.rwv2_manifest.expanduser()) if (args.rwv2_manifest and args.rwv2_manifest.expanduser().is_file()) else []

    from transformers import AutoConfig, AutoProcessor, Qwen4MoeForConditionalGeneration

    bb_cfg = AutoConfig.from_pretrained(args.model_id, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    backbone = Qwen4MoeForConditionalGeneration.from_pretrained(args.model_id, config=bb_cfg, torch_dtype=dtype, device_map=None)
    backbone.to(device)
    backbone.eval()

    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "schema_version": "qwen4_clef_before_after_scorecard_v1",
        "model_id": args.model_id,
        "n_fixed1k_rows": len(rows),
        "n_rwv2_items": len(rwv2_items),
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
        report["after"] = _run_after_fixed1k_and_rwv2(
            clef_model, processor, rows, rwv2_items,
            device=device, max_seq_len=int(args.max_seq_len), batch_size=int(args.batch_size), out_dir=out_dir,
            suite_dir=args.suite_dir, di_src_dir=args.decision_index_src,
        )
        if not args.skip_latency:
            report["b200_latency_ms"] = measure_b200_clef_latency(
                clef_model, processor, device=device, include_before_baseline=True
            )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k in ("schema_version", "n_fixed1k_rows", "panel_scope", "b200_latency_ms")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
