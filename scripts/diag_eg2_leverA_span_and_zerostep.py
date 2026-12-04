"""Diagnostic: zero-step sw=512 vs sw=2048 output delta and 2K/8K/16K decisive-span survival + backward check.

Uses a purely synthetic, non-sealed dev fixture (no sealed or holdout sets touched).
Intended to run directly against an EG2 checkpoint (e.g. ``c1_v4_final_12648``) on ``codex-banana``.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from scripts.train_eg2_text_kd import configure_eg2_text_only_trainable, configure_leverA_architecture
from testforge.modeling.herb_embeddinggemma2 import (
    load_eg2_checkpoint,
    prepare_eg2_decision_batch,
)


_FILLER_LINE = (
    "LOG_RECORD_ENTRY: subsystem=telemetry status=nominal checksum=ok "
    "region=standby_pool queue_depth=0 latency_bucket=normal."
)
_DISTRACTOR_CODES = ("BRAVO_3820_X", "CHARLIE_5104_M", "DELTA_9263_Q")
_GOLD_CODES = {
    ("2k", "beginning"): "ALPHA_2011_B",
    ("2k", "middle"): "ALPHA_2022_M",
    ("2k", "end"): "ALPHA_2033_E",
    ("8k", "beginning"): "ALPHA_8011_B",
    ("8k", "middle"): "ALPHA_8022_M",
    ("8k", "end"): "ALPHA_8033_E",
    ("16k", "beginning"): "ALPHA_16011_B",
    ("16k", "middle"): "ALPHA_16022_M",
    ("16k", "end"): "ALPHA_16033_E",
    ("short", "control_a"): "ALPHA_101_A",
    ("short", "control_b"): "ALPHA_102_B",
    ("short", "control_c"): "ALPHA_103_C",
}


def _build_state_text(n_before: int, decisive_line: str, n_after: int) -> str:
    lines: list[str] = ["BEGIN_SYNTHETIC_DEV_LOG"]
    for i in range(n_before):
        lines.append(f"[{i:04d}] {_FILLER_LINE}")
    lines.append(decisive_line)
    for j in range(n_after):
        lines.append(f"[{n_before + j:04d}] {_FILLER_LINE}")
    lines.append("END_SYNTHETIC_DEV_LOG")
    return "\n".join(lines)


def _find_subsequence(haystack: Sequence[int], needle: Sequence[int]) -> int | None:
    if not needle or len(needle) > len(haystack):
        return None
    n = len(needle)
    first = needle[0]
    for idx in range(len(haystack) - n + 1):
        if haystack[idx] == first and list(haystack[idx : idx + n]) == list(needle):
            return idx
    return None


def _calibrate_filler_count(
    processor: Any,
    *,
    decisive_line: str,
    question: str,
    options: Mapping[str, str],
    target_tokens: int,
    max_seq_len: int,
) -> int:
    probe_small = _build_state_text(2, decisive_line, 2)
    b0 = prepare_eg2_decision_batch(
        processor,
        [{"state": probe_small, "question": question, "options": dict(options), "kind": "choice"}],
        max_seq_len=max_seq_len,
    )
    tok0 = int(b0["model_inputs"]["attention_mask"][0].sum().item())
    if target_tokens <= tok0 + 40:
        return 4

    probe_step = _build_state_text(12, decisive_line, 12)
    b1 = prepare_eg2_decision_batch(
        processor,
        [{"state": probe_step, "question": question, "options": dict(options), "kind": "choice"}],
        max_seq_len=max_seq_len,
    )
    tok1 = int(b1["model_inputs"]["attention_mask"][0].sum().item())
    per_rec = max(1.0, (tok1 - tok0) / 20.0)
    total_recs = max(6, int(round(4 + (target_tokens - tok0) / per_rec)))

    # Refine in <=4 quick passes so actual tokenized length lands inside target band and <= max_seq_len
    for _ in range(4):
        b_cur = prepare_eg2_decision_batch(
            processor,
            [
                {
                    "state": _build_state_text(total_recs // 2, decisive_line, total_recs - (total_recs // 2)),
                    "question": question,
                    "options": dict(options),
                    "kind": "choice",
                }
            ],
            max_seq_len=max_seq_len,
        )
        cur_tok = int(b_cur["model_inputs"]["attention_mask"][0].sum().item())
        diff = target_tokens - cur_tok
        if -120 <= diff <= 60:
            break
        total_recs = max(6, total_recs + int(round(diff / per_rec)))
    return total_recs


def build_2k_8k_16k_dev_fixture(
    processor: Any,
    *,
    max_seq_len: int = 16384,
) -> list[dict[str, Any]]:
    """Construct 3 short controls + 9 labeled 2K/8K/16K (beginning/middle/end) synthetic dev items."""
    items: list[dict[str, Any]] = []
    configs: list[tuple[str, str, int]] = [
        ("short", "control_a", 180),
        ("short", "control_b", 180),
        ("short", "control_c", 180),
        ("2k", "beginning", 1980),
        ("2k", "middle", 1980),
        ("2k", "end", 1980),
        ("8k", "beginning", 8050),
        ("8k", "middle", 8050),
        ("8k", "end", 8050),
        ("16k", "beginning", 16050),
        ("16k", "middle", 16050),
        ("16k", "end", 16050),
    ]

    for tier, placement, target_tok in configs:
        item_id = f"{tier}_{placement}"
        gold_code = _GOLD_CODES[(tier, placement)]
        decisive_line = f"DECISIVE_EVIDENCE_LINE [{item_id}]: canonical_routing_token={gold_code}"
        question = f"Which canonical_routing_token is recorded in DECISIVE_EVIDENCE_LINE [{item_id}]?"
        options = {
            "opt_a": gold_code,
            "opt_b": _DISTRACTOR_CODES[0],
            "opt_c": _DISTRACTOR_CODES[1],
            "opt_d": _DISTRACTOR_CODES[2],
        }
        if tier == "short":
            n_before, n_after = 2, 2
        else:
            total_recs = _calibrate_filler_count(
                processor,
                decisive_line=decisive_line,
                question=question,
                options=options,
                target_tokens=target_tok,
                max_seq_len=max_seq_len,
            )
            if placement == "beginning":
                n_before = 2
                n_after = max(2, total_recs - 2)
            elif placement == "middle":
                n_before = total_recs // 2
                n_after = max(2, total_recs - n_before)
            else:
                n_after = 2
                n_before = max(2, total_recs - 2)

        state = _build_state_text(n_before, decisive_line, n_after)
        items.append(
            {
                "id": item_id,
                "tier": tier,
                "placement": placement,
                "is_long_fixture": tier != "short",
                "target_tokens": target_tok,
                "state": state,
                "question": question,
                "options": options,
                "kind": "choice",
                "gold_key": "opt_a",
                "gold_code": gold_code,
                "decisive_line": decisive_line,
            }
        )
    return items


def check_decisive_span_survival(
    processor: Any,
    item: Mapping[str, Any],
    batch: Mapping[str, Any],
) -> dict[str, Any]:
    tokenizer = getattr(processor, "tokenizer", processor)
    input_ids = batch["model_inputs"]["input_ids"][0]
    attn_mask = batch["model_inputs"]["attention_mask"][0].bool()
    real_ids = input_ids[attn_mask].tolist()
    decoded = tokenizer.decode(real_ids, skip_special_tokens=False)

    gold_code = str(item["gold_code"])
    decisive_line = str(item["decisive_line"])
    # Check both exact full line survival in decoded model input AND token-ID survival in state prefix
    q_start = int(batch["question_spans"][0][0])
    state_prefix_ids = real_ids[:q_start] if q_start > 0 else real_ids
    state_decoded = tokenizer.decode(state_prefix_ids, skip_special_tokens=False)

    code_tok_ids = tokenizer(gold_code, add_special_tokens=False)["input_ids"]
    tok_pos = _find_subsequence(state_prefix_ids, code_tok_ids)
    # Fallback without first token in case leading '=' fused with prefix
    if tok_pos is None and len(code_tok_ids) >= 2:
        tok_pos = _find_subsequence(state_prefix_ids, code_tok_ids[1:])

    survived = bool(decisive_line in state_decoded and gold_code in state_decoded and tok_pos is not None)
    tok_frac = round(float(tok_pos) / max(1, len(state_prefix_ids)), 4) if tok_pos is not None else None

    return {
        "id": item["id"],
        "tier": item["tier"],
        "placement": item["placement"],
        "actual_input_tokens": len(real_ids),
        "padded_seq_len": int(input_ids.shape[0]),
        "state_prefix_tokens": len(state_prefix_ids),
        "raw_state_chars": len(str(item["state"])),
        "decisive_span_survived": survived,
        "decisive_token_start": tok_pos,
        "decisive_token_frac_of_state": tok_frac,
        "expected_gold_key": item["gold_key"],
    }


def _move_model_inputs(model_inputs: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in model_inputs.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device=device)
        else:
            out[k] = v
    return out


def _eval_zero_step_outputs(
    model: Any,
    batches: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    *,
    device: torch.device,
) -> list[dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for item, batch in batches:
            mi = _move_model_inputs(batch["model_inputs"], device)
            out = model(
                mode="decisions",
                model_inputs=mi,
                question_spans=batch["question_spans"],
                option_spans=batch["option_spans"],
                q_types=batch["q_types"],
            )
            logits = out["logits"][0].float().cpu()
            probs = F.softmax(logits, dim=-1)
            opt_keys = list(batch["opt_keys"][0])
            pred_idx = int(torch.argmax(probs).item())
            gold_idx = opt_keys.index(item["gold_key"])
            rows.append(
                {
                    "id": item["id"],
                    "tier": item["tier"],
                    "placement": item["placement"],
                    "actual_input_tokens": int(batch["model_inputs"]["attention_mask"][0].sum().item()),
                    "logits": logits,
                    "probs": probs,
                    "pred_key": opt_keys[pred_idx],
                    "gold_key": item["gold_key"],
                    "p_gold": float(probs[gold_idx].item()),
                    "correct": opt_keys[pred_idx] == item["gold_key"],
                }
            )
    return rows


def run_diagnostic(
    *,
    ckpt_dir: Path,
    proc_path: Path,
    device_str: str = "cuda",
    max_seq_len: int = 16384,
    window_override: int = 2048,
) -> dict[str, Any]:
    device = torch.device(device_str)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    t_load0 = time.perf_counter()
    model, processor = load_eg2_checkpoint(
        str(ckpt_dir),
        fallback_backbone_path=str(proc_path),
        dtype=dtype,
        device=device,
    )
    load_sec = round(time.perf_counter() - t_load0, 3)

    lm = model.backbone.language_model
    base_sliding_window = int(getattr(lm.config, "sliding_window", 0) or 0)
    unchanged_info = configure_leverA_architecture(model)

    items = build_2k_8k_16k_dev_fixture(processor, max_seq_len=max_seq_len)
    batches: list[tuple[dict[str, Any], dict[str, Any]]] = []
    span_checks: list[dict[str, Any]] = []
    for item in items:
        b = prepare_eg2_decision_batch(processor, [item], max_seq_len=max_seq_len)
        batches.append((item, b))
        span_checks.append(check_decisive_span_survival(processor, item, b))

    long_span_checks = [c for c, (it, _) in zip(span_checks, batches) if it["is_long_fixture"]]
    lost_spans = [c for c in span_checks if not c["decisive_span_survived"]]
    flag_stop = len(lost_spans) > 0

    report: dict[str, Any] = {
        "schema_version": "eg2_leverA_span_and_zerostep_diag_v1",
        "scope_note": "Zero sealed/holdout sets touched; synthetic non-sealed dev fixture only.",
        "ckpt_dir": str(ckpt_dir),
        "processor_path": str(proc_path),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "load_sec": load_sec,
        "max_seq_len": max_seq_len,
        "base_sliding_window": base_sliding_window,
        "unchanged_configure_info": unchanged_info,
        "flag_stop": flag_stop,
        "lost_decisive_spans": lost_spans,
        "span_survival_checks": span_checks,
    }
    if flag_stop:
        return report

    # (a) Zero-step unchanged-load (sw=base) vs window-only (sw=2048) output comparison
    base_rows = _eval_zero_step_outputs(model, batches, device=device)

    sw_info = configure_leverA_architecture(model, sliding_window=window_override)
    new_sliding_window = int(getattr(lm.config, "sliding_window", 0) or 0)
    sw_rows = _eval_zero_step_outputs(model, batches, device=device)

    per_item_delta: list[dict[str, Any]] = []
    for r0, r1 in zip(base_rows, sw_rows):
        logit_diff = (r1["logits"] - r0["logits"]).abs()
        prob_diff = (r1["probs"] - r0["probs"]).abs()
        per_item_delta.append(
            {
                "id": r0["id"],
                "tier": r0["tier"],
                "placement": r0["placement"],
                "actual_input_tokens": r0["actual_input_tokens"],
                "max_abs_logit_diff": round(float(logit_diff.max().item()), 6),
                "mean_abs_logit_diff": round(float(logit_diff.mean().item()), 6),
                "max_abs_prob_diff": round(float(prob_diff.max().item()), 6),
                "top1_unchanged": r0["pred_key"],
                "top1_sw2048": r1["pred_key"],
                "top1_flipped": r0["pred_key"] != r1["pred_key"],
                "p_gold_unchanged": round(r0["p_gold"], 6),
                "p_gold_sw2048": round(r1["p_gold"], 6),
                "correct_unchanged": r0["correct"],
                "correct_sw2048": r1["correct"],
            }
        )

    def _agg_bucket(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(sub),
            "max_abs_logit_diff": round(max(x["max_abs_logit_diff"] for x in sub), 6),
            "mean_abs_logit_diff": round(sum(x["mean_abs_logit_diff"] for x in sub) / len(sub), 6),
            "max_abs_prob_diff": round(max(x["max_abs_prob_diff"] for x in sub), 6),
            "top1_flips": sum(1 for x in sub if x["top1_flipped"]),
            "acc_unchanged": round(sum(1 for x in sub if x["correct_unchanged"]) / len(sub), 4),
            "acc_sw2048": round(sum(1 for x in sub if x["correct_sw2048"]) / len(sub), 4),
        }

    by_tier = {}
    for t in ("short", "2k", "8k", "16k"):
        sub = [x for x in per_item_delta if x["tier"] == t]
        if sub:
            by_tier[t] = _agg_bucket(sub)

    report["zero_step_comparison"] = {
        "base_sliding_window": base_sliding_window,
        "override_sliding_window": new_sliding_window,
        "sw_configure_info": sw_info,
        "by_tier": by_tier,
        "long_fixture_overall": _agg_bucket([x for x in per_item_delta if x["tier"] != "short"]),
        "per_item": per_item_delta,
    }

    # (b) Backward pass + peak VRAM + step time across 2K/8K/16K (beginning/middle/end)
    trainable_counts = configure_eg2_text_only_trainable(model)
    model.train()
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    bwd_rows: list[dict[str, Any]] = []
    for (item, batch), span_meta in zip(batches, span_checks):
        if not item["is_long_fixture"]:
            continue
        model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        mi = _move_model_inputs(batch["model_inputs"], device)
        out = model(
            mode="decisions",
            model_inputs=mi,
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=batch["q_types"],
        )
        logits = out["logits"].float()
        opt_keys = list(batch["opt_keys"][0])
        gold_idx = torch.tensor([opt_keys.index(item["gold_key"])], device=device, dtype=torch.long)
        loss = F.cross_entropy(logits, gold_idx)
        loss.backward()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_alloc_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2)
            peak_res_mb = round(float(torch.cuda.max_memory_reserved(device)) / (1024.0 * 1024.0), 2)
        else:
            peak_alloc_mb = 0.0
            peak_res_mb = 0.0
        step_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        grads_finite = True
        nonzero_grad_tensors = 0
        for p in trainable_params:
            if p.grad is not None:
                if not bool(torch.isfinite(p.grad).all().item()):
                    grads_finite = False
                if float(p.grad.abs().max().item()) > 0.0:
                    nonzero_grad_tensors += 1

        bwd_rows.append(
            {
                "id": item["id"],
                "tier": item["tier"],
                "placement": item["placement"],
                "actual_input_tokens": span_meta["actual_input_tokens"],
                "decisive_span_survived": span_meta["decisive_span_survived"],
                "decisive_token_frac_of_state": span_meta["decisive_token_frac_of_state"],
                "logits_finite": bool(torch.isfinite(logits).all().item()),
                "loss": round(float(loss.item()), 6),
                "backward_completed": True,
                "grads_finite": grads_finite,
                "nonzero_grad_tensors": nonzero_grad_tensors,
                "peak_vram_allocated_mb": peak_alloc_mb,
                "peak_vram_reserved_mb": peak_res_mb,
                "step_time_ms": step_ms,
            }
        )

    bwd_by_tier: dict[str, Any] = {}
    for t in ("2k", "8k", "16k"):
        sub = [x for x in bwd_rows if x["tier"] == t]
        bwd_by_tier[t] = {
            "n": len(sub),
            "min_tokens": min(x["actual_input_tokens"] for x in sub),
            "max_tokens": max(x["actual_input_tokens"] for x in sub),
            "spans_survived": sum(1 for x in sub if x["decisive_span_survived"]),
            "backward_completed": sum(1 for x in sub if x["backward_completed"]),
            "all_grads_finite": all(x["grads_finite"] for x in sub),
            "max_peak_vram_allocated_mb": max(x["peak_vram_allocated_mb"] for x in sub),
            "max_peak_vram_reserved_mb": max(x["peak_vram_reserved_mb"] for x in sub),
            "mean_step_time_ms": round(sum(x["step_time_ms"] for x in sub) / len(sub), 2),
        }

    report["dev_fixture_2k_8k_16k_backward"] = {
        "trainable_counts": trainable_counts,
        "n_long_items": len(long_span_checks),
        "all_decisive_spans_survived": all(c["decisive_span_survived"] for c in long_span_checks),
        "all_backward_completed": all(x["backward_completed"] for x in bwd_rows),
        "all_grads_finite": all(x["grads_finite"] for x in bwd_rows),
        "by_tier": bwd_by_tier,
        "per_item": bwd_rows,
    }
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--processor-path", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--max-seq-len", type=int, default=16384)
    ap.add_argument("--window-override", type=int, default=2048)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)

    rep = run_diagnostic(
        ckpt_dir=args.ckpt_dir,
        proc_path=args.processor_path,
        device_str=args.device,
        max_seq_len=args.max_seq_len,
        window_override=args.window_override,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "flag_stop": rep["flag_stop"],
                "zero_step_by_tier": rep.get("zero_step_comparison", {}).get("by_tier"),
                "backward_by_tier": rep.get("dev_fixture_2k_8k_16k_backward", {}).get("by_tier"),
            },
            indent=2,
        )
    )
    return 2 if rep["flag_stop"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
