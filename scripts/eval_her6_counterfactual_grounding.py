#!/usr/bin/env python3
"""HER-6 Counterfactual-Pair Grounding Dev Gate (2K / 8K / 16K x beginning / middle / end).

Pairs every synthetic non-sealed dev fixture with an opposite decisive fact while holding
the options mapping and surrounding filler text fixed, enforcing Evangeline's grounding rule:
  - Base prediction == `gold_base`
  - Counterfactual prediction == `gold_cf` (`gold_cf != gold_base`)
  - Prediction flips (`pred_base != pred_cf`)

Evaluates multiple EG2 checkpoints (e.g., `arm_2g_modulewise` and `c1_v4_final_12648`) on
`codex-banana` (`$0`, zero sealed/holdout sets touched) and emits per-depth (`short`, `2k`,
`8k`, `16k`) and per-placement (`beginning`, `middle`, `end`) paired-flip accuracy breakdowns.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from diag_eg2_leverA_span_and_zerostep import (  # noqa: E402
    _build_state_text,
    _calibrate_filler_count,
    check_decisive_span_survival,
)
from testforge.eval.di_herb_eg2_engine import resolve_eg2_processor, resolve_eg2_processor_source  # noqa: E402
from testforge.modeling.herb_embeddinggemma2 import (  # noqa: E402
    apply_eg2_modality_type_calibrator,
    infer_eg2_item_modality,
    load_eg2_checkpoint,
    move_model_inputs,
    prepare_eg2_decision_batch,
)

_SLOT_PAIRS: tuple[tuple[str, str], ...] = (
    ("opt_a", "opt_b"),
    ("opt_b", "opt_c"),
    ("opt_c", "opt_d"),
    ("opt_d", "opt_a"),
)
_CELL_TARGETS: tuple[tuple[str, str, int], ...] = (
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
)
_CALLSIGNS = ("ALPHA", "BRAVO", "CHARLIE", "DELTA")
_TAG_BY_KEY = {"opt_a": "A", "opt_b": "B", "opt_c": "C", "opt_d": "D"}


def build_counterfactual_2k_8k_16k_pairs(
    processor: Any,
    *,
    max_seq_len: int = 16384,
    pairs_per_cell: int = 4,
    cell_targets: Sequence[tuple[str, str, int]] = _CELL_TARGETS,
) -> list[dict[str, Any]]:
    """Build paired synthetic `(base, counterfactual)` fixtures holding options & filler fixed."""
    if pairs_per_cell <= 0:
        raise ValueError(f"pairs_per_cell must be >= 1, got {pairs_per_cell}")

    pairs: list[dict[str, Any]] = []
    # Cache calibrated filler line counts per (tier, placement)
    rec_cache: dict[tuple[str, str], int] = {}

    for cell_idx, (tier, placement, target_tok) in enumerate(cell_targets):
        cell_id = f"{tier}_{placement}"
        for rep_i in range(pairs_per_cell):
            base_gold, cf_gold = _SLOT_PAIRS[rep_i % len(_SLOT_PAIRS)]
            seed_num = (cell_idx + 1) * 100 + rep_i
            options = {
                k: f"{_CALLSIGNS[oi]}_{seed_num}_{_TAG_BY_KEY[k]}"
                for oi, k in enumerate(("opt_a", "opt_b", "opt_c", "opt_d"))
            }
            pair_id = f"{cell_id}__p{rep_i}"
            question = f"Which canonical_routing_token is recorded in DECISIVE_EVIDENCE_LINE [{pair_id}]?"
            base_line = f"DECISIVE_EVIDENCE_LINE [{pair_id}]: canonical_routing_token={options[base_gold]}"
            cf_line = f"DECISIVE_EVIDENCE_LINE [{pair_id}]: canonical_routing_token={options[cf_gold]}"

            if tier == "short":
                n_before, n_after = 2, 2
            else:
                if (tier, placement) not in rec_cache:
                    rec_cache[(tier, placement)] = _calibrate_filler_count(
                        processor,
                        decisive_line=base_line,
                        question=question,
                        options=options,
                        target_tokens=target_tok,
                        max_seq_len=max_seq_len,
                    )
                total_recs = rec_cache[(tier, placement)]
                if placement == "beginning":
                    n_before = 2
                    n_after = max(2, total_recs - 2)
                elif placement == "middle":
                    n_before = total_recs // 2
                    n_after = max(2, total_recs - n_before)
                else:
                    n_after = 2
                    n_before = max(2, total_recs - 2)

            base_state = _build_state_text(n_before, base_line, n_after)
            cf_state = _build_state_text(n_before, cf_line, n_after)
            # Invariant check: filler prefix/suffix around DECISIVE_EVIDENCE_LINE & options stay bit-identical
            b_pre, b_post = base_state.split(base_line, 1)
            c_pre, c_post = cf_state.split(cf_line, 1)
            if b_pre != c_pre or b_post != c_post:
                raise AssertionError(f"Filler text drifted inside counterfactual pair {pair_id}")

            base_item = {
                "id": f"{pair_id}__base",
                "pair_id": pair_id,
                "tier": tier,
                "placement": placement,
                "is_long_fixture": tier != "short",
                "state": base_state,
                "question": question,
                "options": dict(options),
                "kind": "choice",
                "gold_key": base_gold,
                "gold_code": options[base_gold],
                "decisive_line": base_line,
            }
            cf_item = {
                "id": f"{pair_id}__cf",
                "pair_id": pair_id,
                "tier": tier,
                "placement": placement,
                "is_long_fixture": tier != "short",
                "state": cf_state,
                "question": question,
                "options": dict(options),
                "kind": "choice",
                "gold_key": cf_gold,
                "gold_code": options[cf_gold],
                "decisive_line": cf_line,
            }
            pairs.append(
                {
                    "pair_id": pair_id,
                    "tier": tier,
                    "placement": placement,
                    "is_long_fixture": tier != "short",
                    "target_tokens": target_tok,
                    "options": dict(options),
                    "base": base_item,
                    "counterfactual": cf_item,
                }
            )
    return pairs


def score_counterfactual_pair(
    base_res: Mapping[str, Any],
    cf_res: Mapping[str, Any],
) -> dict[str, Any]:
    """Score one `(base, counterfactual)` pair using Evangeline's strict both-correct-plus-flip rule."""
    gold_base = str(base_res["gold_key"])
    gold_cf = str(cf_res["gold_key"])
    if gold_base == gold_cf:
        raise ValueError(f"Counterfactual pair must flip gold_key, both={gold_base!r}")

    pred_base = str(base_res["pred_key"])
    pred_cf = str(cf_res["pred_key"])
    base_correct = pred_base == gold_base
    cf_correct = pred_cf == gold_cf
    any_flip = pred_base != pred_cf
    expected_flip = any_flip and cf_correct
    pair_grounded = base_correct and cf_correct and any_flip

    p_cf_on_base = float(base_res["probs_by_key"][gold_cf])
    p_cf_on_cf = float(cf_res["probs_by_key"][gold_cf])
    return {
        "gold_base": gold_base,
        "gold_cf": gold_cf,
        "pred_base": pred_base,
        "pred_cf": pred_cf,
        "base_correct": bool(base_correct),
        "cf_correct": bool(cf_correct),
        "any_flip": bool(any_flip),
        "expected_flip": bool(expected_flip),
        "pair_grounded": bool(pair_grounded),
        "p_gold_base": round(float(base_res["probs_by_key"][gold_base]), 6),
        "p_gold_cf": round(p_cf_on_cf, 6),
        "cf_gold_prob_shift": round(p_cf_on_cf - p_cf_on_base, 6),
    }


def summarize_counterfactual_pairs(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate exact paired-flip accuracy & diagnostic breakdown for a list of scored pairs."""
    n = len(rows)
    if n == 0:
        return {"n_pairs": 0}
    return {
        "n_pairs": n,
        "paired_flip_accuracy": round(sum(1 for r in rows if r["pair_grounded"]) / n, 5),
        "paired_grounded_count": sum(1 for r in rows if r["pair_grounded"]),
        "base_acc": round(sum(1 for r in rows if r["base_correct"]) / n, 5),
        "cf_target_acc": round(sum(1 for r in rows if r["cf_correct"]) / n, 5),
        "cf_any_flip_rate": round(sum(1 for r in rows if r["any_flip"]) / n, 5),
        "cf_mean_gold_shift": round(sum(float(r["cf_gold_prob_shift"]) for r in rows) / n, 5),
        "min_tokens": min(int(r["base_tokens"]) for r in rows),
        "max_tokens": max(max(int(r["base_tokens"]), int(r["cf_tokens"])) for r in rows),
    }


@torch.inference_mode()
def evaluate_checkpoint_counterfactual_pairs(
    *,
    label: str,
    ckpt_dir: Path,
    processor_path: str,
    device_str: str = "cuda",
    max_seq_len: int = 16384,
    pairs_per_cell: int = 4,
    use_raw_config_bak: bool = False,
) -> dict[str, Any]:
    """Evaluate one EG2 checkpoint on the counterfactual-pair 2K/8K/16K dev grounding gate."""
    t0 = time.perf_counter()
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    ckpt_dir = Path(ckpt_dir).expanduser().resolve()

    fallback_proc = resolve_eg2_processor_source(str(ckpt_dir), processor_path=processor_path)
    model, processor = load_eg2_checkpoint(ckpt_dir, fallback_backbone_path=fallback_proc, dtype=dtype, device=device)
    if processor_path.strip():
        processor = resolve_eg2_processor(
            str(ckpt_dir), processor_path=processor_path, backbone_model_id=model.config.backbone_name_or_path
        )
    if use_raw_config_bak:
        from testforge.modeling.herb_embeddinggemma2 import HerbEmbeddingGemma2Config

        raw_bak = ckpt_dir / "herb_eg2_config.json.raw_bak"
        if raw_bak.is_file():
            model.config = HerbEmbeddingGemma2Config.from_dict(json.loads(raw_bak.read_text(encoding="utf-8")))
    model.eval()

    pairs = build_counterfactual_2k_8k_16k_pairs(processor, max_seq_len=max_seq_len, pairs_per_cell=pairs_per_cell)

    def _run_one(item: Mapping[str, Any]) -> dict[str, Any]:
        b = prepare_eg2_decision_batch(processor, [item], max_seq_len=max_seq_len)
        span_info = check_decisive_span_survival(processor, item, b)
        if not span_info["decisive_span_survived"]:
            raise RuntimeError(f"Decisive span lost on {item['id']}: {span_info}")
        mi = move_model_inputs(b["model_inputs"], device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(
                mode="decisions",
                model_inputs=mi,
                question_spans=b["question_spans"],
                option_spans=b["option_spans"],
                q_types=b["q_types"].to(device=device),
            )
        logits_raw = out["logits"].detach().float().cpu()
        opt_mask = out["opt_mask"].detach().cpu()
        logits_cal = apply_eg2_modality_type_calibrator(
            logits_raw,
            b["q_types"],
            opt_mask,
            model.config,
            [infer_eg2_item_modality(item)],
        )
        opt_keys = list(b["opt_keys"][0])
        k = len(opt_keys)
        probs_raw = F.softmax(logits_raw[0, :k], dim=-1).tolist()
        probs_cal = F.softmax(logits_cal[0, :k], dim=-1).tolist()
        pred_idx = max(range(k), key=lambda i: probs_cal[i])
        return {
            "gold_key": item["gold_key"],
            "pred_key": opt_keys[pred_idx],
            "probs_by_key": {str(ok): float(pv) for ok, pv in zip(opt_keys, probs_cal)},
            "raw_probs_by_key": {str(ok): float(pv) for ok, pv in zip(opt_keys, probs_raw)},
            "actual_input_tokens": span_info["actual_input_tokens"],
            "decisive_token_frac_of_state": span_info["decisive_token_frac_of_state"],
        }

    scored_pairs: list[dict[str, Any]] = []
    for p in pairs:
        rb = _run_one(p["base"])
        rc = _run_one(p["counterfactual"])
        sp = score_counterfactual_pair(rb, rc)
        scored_pairs.append(
            {
                "pair_id": p["pair_id"],
                "tier": p["tier"],
                "placement": p["placement"],
                "is_long_fixture": p["is_long_fixture"],
                "base_tokens": rb["actual_input_tokens"],
                "cf_tokens": rc["actual_input_tokens"],
                "base_decisive_frac": rb["decisive_token_frac_of_state"],
                "cf_decisive_frac": rc["decisive_token_frac_of_state"],
                **sp,
            }
        )

    long_rows = [r for r in scored_pairs if r["is_long_fixture"]]
    by_depth = {
        t: summarize_counterfactual_pairs([r for r in scored_pairs if r["tier"] == t])
        for t in ("short", "2k", "8k", "16k")
    }
    by_placement = {
        pl: summarize_counterfactual_pairs([r for r in long_rows if r["placement"] == pl])
        for pl in ("beginning", "middle", "end")
    }
    by_depth_and_placement = {
        f"{t}_{pl}": summarize_counterfactual_pairs([r for r in long_rows if r["tier"] == t and r["placement"] == pl])
        for t in ("2k", "8k", "16k")
        for pl in ("beginning", "middle", "end")
    }

    return {
        "label": label,
        "ckpt_dir": str(ckpt_dir),
        "use_raw_config_bak": bool(use_raw_config_bak),
        "cal_a": list(model.config.cal_a),
        "cal_b": list(model.config.cal_b),
        "sliding_window": int(getattr(getattr(model.backbone, "language_model", None).config, "sliding_window", 0) or 0),
        "pairs_per_cell": pairs_per_cell,
        "long_overall": summarize_counterfactual_pairs(long_rows),
        "all_overall": summarize_counterfactual_pairs(scored_pairs),
        "by_depth": by_depth,
        "by_placement_long": by_placement,
        "by_depth_and_placement": by_depth_and_placement,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "pairs": scored_pairs,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--arm",
        action="append",
        required=True,
        help="Checkpoint spec formatted as `<label>=<ckpt_dir>` (repeatable).",
    )
    ap.add_argument("--processor-path", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--max-seq-len", type=int, default=16384)
    ap.add_argument("--pairs-per-cell", type=int, default=4)
    ap.add_argument("--use-raw-config-bak", action="store_true")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)

    results: dict[str, Any] = {}
    for spec in args.arm:
        if "=" not in spec:
            raise ValueError(f"--arm must be `<label>=<ckpt_dir>`, got {spec!r}")
        lbl, p_str = spec.split("=", 1)
        results[lbl] = evaluate_checkpoint_counterfactual_pairs(
            label=lbl,
            ckpt_dir=Path(p_str),
            processor_path=args.processor_path,
            device_str=args.device,
            max_seq_len=args.max_seq_len,
            pairs_per_cell=args.pairs_per_cell,
            use_raw_config_bak=args.use_raw_config_bak,
        )

    payload = {
        "schema_version": "her6_counterfactual_pair_grounding_gate_v1",
        "scope_note": "Synthetic non-sealed 2K/8K/16K (beginning/middle/end) counterfactual-pair dev gate; zero sealed sets touched.",
        "grounding_rule": "paired_flip_accuracy requires base_correct AND cf_target_correct AND (pred_base != pred_cf) with fixed options & filler text.",
        "pairs_per_cell": args.pairs_per_cell,
        "arms": results,
    }
    out_p = args.out_json.expanduser()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    concise = {
        lbl: {
            "long_overall": arm["long_overall"],
            "by_depth": arm["by_depth"],
            "by_placement_long": arm["by_placement_long"],
        }
        for lbl, arm in results.items()
    }
    print(json.dumps(concise, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
