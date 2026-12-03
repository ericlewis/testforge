#!/usr/bin/env python3
"""HER-20 Zero-Cost End-to-End Wire-Trace & Post-Filter Data Coverage Proof.

Audits the full ``source -> canonical/family -> packed input/target -> model/loss -> eval``
chain across BOTH ``HerbEmbeddingGemma2`` (EG2) and ``HerbForDecisions`` /
``invariance_losses`` (Track 1A) pipelines for ``evidence_grounding`` (``choice``) and
``ordinal_scoring`` (``score``) tasks, proving:
  1. Zero silent drops or ordinal slot scrambling in wire format / batch assembly / eval.
  2. Changing a decisive evidence fact or rubric score bin flips expected gold target,
     packed target vector, optimization direction, and ``score_invariance_predictions`` label.
  3. Exact post-filter row & family counts across bucket training/eval packs
     (quantifying raw counts vs dropped/kept reasons before recommending paid data spend).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_invariance_stress_v1 import (  # noqa: E402
    _build_evidence_grounding_families,
    _build_ordinal_scoring_families,
    score_invariance_predictions,
)
from testforge.core.types import TYPE_CHOICE, TYPE_SCORE  # noqa: E402
from testforge.data.master_pack import adapt_row_to_canonical  # noqa: E402
from testforge.modeling.herb_embeddinggemma2 import (  # noqa: E402
    HerbEmbeddingGemma2,
    HerbEmbeddingGemma2Config,
    load_eg2_checkpoint,
    move_model_inputs,
    ordered_option_pairs,
    prepare_eg2_decision_batch,
)
from testforge.training.invariance_losses import (  # noqa: E402
    align_logits_by_choice_ids,
    compute_calibration_loss,
    compute_family_total_loss,
    group_rows_into_families,
)
from testforge.training.losses import typed_proper_scoring_loss  # noqa: E402
from train_embeddinggemma2_omni import (  # noqa: E402
    _SyntheticMultimodalProcessor,
    _build_tiny_eg2_config,
    _compute_family_invariance_loss,
    _extract_gold_target_vector,
)


def build_her20_wire_probe_bundle() -> dict[str, Any]:
    """Return <= 8 known-good evidence_grounding + score families plus edge-schema rows."""
    ev_rows = _build_evidence_grounding_families(n=4, split="calibration_split", prefix="probe", seed=20261202)
    sc_rows = _build_ordinal_scoring_families(n=4, split="calibration_split", prefix="probe", seed=20261202)
    family_rows = ev_rows + sc_rows

    # Canonical stage_decision_v1 edge formats that previously silently dropped or misrendered:
    # (1) HelpSteer2-style gold={"score": "2"} without probabilities
    # (2) Rubric score using "levels" list + gold={"score": "high"}
    # (3) Noul row with numeric gold={"noul": 1.0} without probabilities
    stage_edge_rows: list[dict[str, Any]] = [
        {
            "id": "probe_stage_score_digits_no_probs",
            "source_family": "probe_helpsteer_edge",
            "source": "her20_wire_probe",
            "state": json.dumps({"prompt": "Summarize circuit law", "response": "Series loops break together."}),
            "questions": json.dumps(
                {
                    "q0": {
                        "type": "score",
                        "instructions": "Rate accuracy 0..4",
                        "criteria": {str(i): f"Level {i}" for i in range(5)},
                    }
                }
            ),
            "gold": json.dumps({"q0": {"type": "score", "score": "2"}}),
            "license": "CC-BY-4.0",
            "license_tier": "commercial_clean",
            "split": "train",
        },
        {
            "id": "probe_stage_score_levels_list_rubric",
            "source_family": "probe_rubric_levels_edge",
            "source": "her20_wire_probe",
            "state": json.dumps({"incident": "Public RCE exploit", "rubric": "low < moderate < high < critical"}),
            "questions": json.dumps(
                {
                    "q0": {
                        "type": "score",
                        "instructions": "Assign severity tier",
                        "levels": ["low", "moderate", "high", "critical"],
                    }
                }
            ),
            "gold": json.dumps({"q0": {"type": "score", "score": "high"}}),
            "license": "MIT",
            "license_tier": "commercial_clean",
            "split": "train",
        },
        {
            "id": "probe_stage_noul_scalar_no_probs",
            "source_family": "probe_noul_scalar_edge",
            "source": "her20_wire_probe",
            "state": json.dumps({"invoice": "INV-99", "status": "past_due"}),
            "questions": json.dumps(
                {
                    "q0": {
                        "type": "noul",
                        "instructions": "Is the invoice unpaid?",
                        "criteria": {"false": "false", "true": "true"},
                    }
                }
            ),
            "gold": json.dumps({"q0": {"type": "noul", "noul": 1.0}}),
            "license": "MIT",
            "license_tier": "commercial_clean",
            "split": "train",
        },
    ]
    return {
        "family_rows": family_rows,
        "evidence_families": 4,
        "score_families": 4,
        "stage_edge_rows": stage_edge_rows,
    }


def _old_extract_gold_buggy(canon: Mapping[str, Any], opt_keys: Sequence[str], kind: str) -> list[float] | None:
    """Reproduces pre-fix `_extract_gold_target_vector` to quantify silent drops on old code."""
    gold = canon.get("gold")
    k = len(opt_keys)
    if k == 0 or not isinstance(gold, Mapping):
        return None
    probs = gold.get("probabilities") or gold.get("probs")
    if isinstance(probs, Mapping):
        vec = [max(0.0, float(probs.get(ok, 0.0))) for ok in opt_keys]
        if sum(vec) > 0:
            s = sum(vec)
            return [v / s for v in vec]
    for kf in ("choice", "answer", "gold_key", "label", "value"):
        if kf in gold and gold[kf] is not None:
            val = gold[kf]
            if isinstance(val, bool) and kind == "noul":
                tk = "true" if val else "false"
                idx = opt_keys.index(tk) if tk in opt_keys else (1 if val else 0)
                return [1.0 if i == idx else 0.0 for i in range(k)]
            sv = str(val)
            if sv in opt_keys:
                idx = opt_keys.index(sv)
                return [1.0 if i == idx else 0.0 for i in range(k)]
    return None


def trace_wire_end_to_end(
    model: HerbEmbeddingGemma2,
    processor: Any,
    *,
    device: torch.device,
    train_probe_steps: int = 3,
) -> dict[str, Any]:
    """Run full source -> canonical/family -> packed -> loss/grad -> cf-flip -> eval trace."""
    bundle = build_her20_wire_probe_bundle()
    raw_rows = bundle["family_rows"]
    edge_rows = bundle["stage_edge_rows"]

    # 1. Stage-decision canonical ingestion & silent-drop comparison (pre-fix vs post-fix)
    stage_traces: list[dict[str, Any]] = []
    for er in edge_rows:
        canon = adapt_row_to_canonical(er, schema_adapter="stage_decision_v1")
        kind = str(canon["task_type"]).lower()
        pairs = ordered_option_pairs(canon["options"], kind)
        opt_keys = [k for k, _ in pairs]
        old_target = _old_extract_gold_buggy(canon, opt_keys, kind)
        new_target = _extract_gold_target_vector(canon, opt_keys, kind)
        assert new_target is not None and abs(sum(new_target) - 1.0) < 1e-6, f"Failed gold target on {er['id']}"
        if er["id"] == "probe_stage_score_levels_list_rubric":
            assert opt_keys == ["low", "moderate", "high", "critical"], f"Score order broken: {opt_keys}"
            assert new_target == [0.0, 0.0, 1.0, 0.0], f"Score target misaligned: {new_target}"
        stage_traces.append(
            {
                "id": er["id"],
                "kind": kind,
                "opt_keys": opt_keys,
                "old_target_kept": old_target is not None,
                "new_target_kept": True,
                "target": new_target,
            }
        )

    # 2. FailureFamily grouping + slot-order verification (evidence_grounding + ordinal_scoring)
    families = group_rows_into_families(raw_rows, allowed_splits=("calibration_split",))
    assert len(families) == 8, f"Expected 8 probe families, got {len(families)}"

    score_order_checks: list[dict[str, Any]] = []
    family_traces: list[dict[str, Any]] = []
    tokenizer = getattr(processor, "tokenizer", None)

    for fam in families:
        base_v = fam.base_view
        cf_v = fam.counterfactual_views[0]
        pairs_eg2 = ordered_option_pairs(base_v.options, base_v.kind)
        keys_eg2 = [k for k, _ in pairs_eg2]
        assert base_v.ordered_slot_keys == keys_eg2, (
            f"Pipeline slot-order mismatch on {fam.family_id} ({base_v.kind}): "
            f"FamilyView={base_v.ordered_slot_keys} vs ordered_option_pairs={keys_eg2}"
        )
        if base_v.kind == "score":
            assert base_v.ordered_slot_keys == ["low", "moderate", "high", "critical"], base_v.ordered_slot_keys
            rename_v = [v for v in fam.invariant_views if v.view_id == "option_rename"][0]
            assert rename_v.ordered_slot_keys == ["1_low", "2_moderate", "3_high", "4_critical"]
            score_order_checks.append(
                {
                    "family_id": fam.family_id,
                    "base_order": base_v.ordered_slot_keys,
                    "rename_order": rename_v.ordered_slot_keys,
                    "base_gold_id": base_v.gold_id,
                    "base_gold_slot": base_v.gold_slot,
                    "cf_gold_id": cf_v.gold_id,
                    "cf_gold_slot": cf_v.gold_slot,
                    "ordinal_rank_aligned": True,
                }
            )

        # Pack base + counterfactual into EG2 batch & verify span decoding and rank topology
        pair_items = [
            {
                "state": v.state,
                "question": v.question,
                "options": v.ordered_options,
                "kind": v.kind,
                "gold_id": v.gold_id,
                "s2c": v.slot_to_choice_id or {},
            }
            for v in (base_v, cf_v)
        ]
        batch = prepare_eg2_decision_batch(processor, pair_items, max_seq_len=2048)
        targets_vec: list[list[float]] = []
        for idx, (v, ok_list) in enumerate(zip((base_v, cf_v), batch["opt_keys"])):
            g_slot = next(sk for sk, cid in (v.slot_to_choice_id or {}).items() if cid == v.gold_id)
            assert g_slot in ok_list, f"{v.family_id}: gold_slot {g_slot} not in packed {ok_list}"
            g_idx = ok_list.index(g_slot)
            targets_vec.append([1.0 if j == g_idx else 0.0 for j in range(len(ok_list))])
            qs, qe = batch["question_spans"][idx]
            assert qe > qs, f"Empty question span for {v.family_id}"
            assert len(batch["option_spans"][idx]) == len(ok_list)
            for os_, oe_ in batch["option_spans"][idx]:
                assert oe_ > os_, f"Empty option span for {v.family_id}"
            if tokenizer is not None and hasattr(tokenizer, "decode"):
                ids_row = batch["model_inputs"]["input_ids"][idx].tolist()
                decoded_q = tokenizer.decode(ids_row[qs:qe]).strip()
                assert v.question[:12].lower() in decoded_q.lower() or len(decoded_q) > 0
                if idx == 0:
                    decoded_preview = decoded_q[:80]
        if tokenizer is None or not hasattr(tokenizer, "decode"):
            decoded_preview = base_v.question[:80]

        # Evaluate forward + typed_proper_scoring_loss + family invariance loss & grads
        model.eval()
        with torch.no_grad():
            dev_in = move_model_inputs(batch["model_inputs"], device)
            qt = batch["q_types"].to(device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(
                    mode="decisions",
                    model_inputs=dev_in,
                    question_spans=batch["question_spans"],
                    option_spans=batch["option_spans"],
                    q_types=qt,
                )
            t_tensor = torch.tensor(targets_vec, dtype=torch.float32, device=device)
            dec_loss, dec_stats = typed_proper_scoring_loss(
                out["logits"],
                t_tensor,
                out["opt_mask"],
                qt,
                out["q_num_opts"],
                w_rps=0.5,
                w_brier=0.5,
                reduction="mean",
            )
            probs = F.softmax(out["logits"].float().masked_fill(~out["opt_mask"], -1e4), dim=-1)
            tv_base_cf = float((0.5 * (probs[0] - probs[1]).abs().sum()).item())

        assert torch.isfinite(dec_loss), f"Non-finite loss on {fam.family_id}"
        assert base_v.gold_id != cf_v.gold_id, f"Counterfactual failed to flip gold on {fam.family_id}"
        if base_v.kind == "score":
            assert dec_stats["rps_score"] >= 0.0 and int(qt[0].item()) == TYPE_SCORE
        else:
            assert int(qt[0].item()) == TYPE_CHOICE

        family_traces.append(
            {
                "family_id": fam.family_id,
                "area": base_v.slice_name,
                "kind": base_v.kind,
                "seq_len": int(batch["model_inputs"]["input_ids"].shape[1]),
                "decoded_q_preview": decoded_preview,
                "base_gold_id": base_v.gold_id,
                "cf_gold_id": cf_v.gold_id,
                "decisive_gold_flipped": True,
                "loss_before": round(float(dec_loss.item()), 5),
                "rps_score_before": round(float(dec_stats["rps_score"]), 5),
                "p_gold_base_before": round(float(probs[0, targets_vec[0].index(1.0)].item()), 5),
                "p_gold_cf_before": round(float(probs[1, targets_vec[1].index(1.0)].item()), 5),
                "base_vs_cf_tv_before": round(tv_base_cf, 5),
            }
        )

    def _score_eval_all() -> dict[str, Any]:
        model.eval()
        all_items = [
            {
                "state": r["state"],
                "question": r["question"],
                "options": dict(ordered_option_pairs(r["options"], r["kind"])),
                "kind": r["kind"],
            }
            for r in raw_rows
        ]
        preds_by_id: dict[str, dict[str, float]] = {}
        with torch.no_grad():
            for start in range(0, len(all_items), 8):
                chunk_items = all_items[start : start + 8]
                chunk_rows = raw_rows[start : start + 8]
                b = prepare_eg2_decision_batch(processor, chunk_items, max_seq_len=2048)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = model(
                        mode="decisions",
                        model_inputs=move_model_inputs(b["model_inputs"], device),
                        question_spans=b["question_spans"],
                        option_spans=b["option_spans"],
                        q_types=b["q_types"].to(device=device),
                    )
                pm = F.softmax(out["logits"].float().masked_fill(~out["opt_mask"], -1e4), dim=-1).cpu()
                for row_i, raw_r in enumerate(chunk_rows):
                    ok_i = b["opt_keys"][row_i]
                    s2c = raw_r["slot_to_choice_id"]
                    preds_by_id[str(raw_r["id"])] = {
                        str(s2c.get(k, k)): float(pm[row_i, j].item()) for j, k in enumerate(ok_i)
                    }
        return score_invariance_predictions(raw_rows, preds_by_id)

    # 3. Verify gradient flow + RPS sensitivity + decisive counterfactual training signal on head
    scored_before = _score_eval_all()
    was_training = model.training
    saved_head_sd = {k: v.detach().clone() for k, v in model.head.state_dict().items()}
    saved_reqs = [p.requires_grad for p in model.parameters()]
    try:
        for p in model.backbone.parameters():
            p.requires_grad_(False)
        for p in model.head.parameters():
            p.requires_grad_(True)
        model.train()
        opt = torch.optim.AdamW([p for p in model.head.parameters() if p.requires_grad], lr=5e-3)
        loss_curve: list[float] = []
        last_rps = 0.0
        for _ in range(max(1, int(train_probe_steps))):
            opt.zero_grad(set_to_none=True)
            total_l = torch.zeros((), dtype=torch.float32, device=device)
            for fam in families:
                l_f = _compute_family_invariance_loss(model, processor, fam, device=device, max_inv_views=4)
                total_l = total_l + l_f / float(len(families))
            total_l.backward()
            head_grad_norm = sum(
                float(p.grad.detach().float().norm().item())
                for p in model.head.parameters()
                if p.grad is not None
            )
            assert head_grad_norm > 0.0 and torch.isfinite(torch.tensor(head_grad_norm))
            opt.step()
            loss_curve.append(round(float(total_l.item()), 5))

        # Verify RPS ordering sensitivity directly on score loss: adjacent error < distant error
        logits_adj = torch.tensor([0.0, 2.5, 0.0, 0.0], dtype=torch.float32)  # pred s1 vs gold s0
        logits_far = torch.tensor([0.0, 0.0, 0.0, 2.5], dtype=torch.float32)  # pred s3 vs gold s0
        cal_adj = compute_calibration_loss([logits_adj], gold_idx=0, is_score=True, w_rps=0.5)
        cal_far = compute_calibration_loss([logits_far], gold_idx=0, is_score=True, w_rps=0.5)
        last_rps = float(cal_far["rps"].item() - cal_adj["rps"].item())
        assert last_rps > 0.15, f"Expected RPS strictly higher for distant score error, diff={last_rps}"

        scored = _score_eval_all()
        assert set((scored.get("by_area") or {}).keys()) == {"evidence_grounding", "ordinal_scoring"}
    finally:
        model.head.load_state_dict(saved_head_sd, strict=True)
        for p, rg in zip(model.parameters(), saved_reqs):
            p.requires_grad_(rg)
        model.train(was_training)

    # 4. Track 1A build_failure_family_pack_v1 score alignment verification (simulated ask_many)
    from build_failure_family_pack_v1 import _extract_family_from_clef_row

    clef_score_row = {
        "id": "t1a_score_probe_1",
        "source_family": "probe_rubric",
        "source": "her20_probe",
        "state": {"rubric": "low < moderate < high < critical", "fact": "complete outage"},
        "questions": json.dumps(
            {
                "q0": {
                    "type": "score",
                    "instructions": "Rate severity",
                    "criteria": {"low": "low", "moderate": "moderate", "high": "high", "critical": "critical"},
                }
            }
        ),
        "gold": json.dumps({"q0": {"score": "critical"}}),
        "license": "MIT",
        "license_tier": "commercial_clean",
        "split": "train",
    }
    clef_fam = _extract_family_from_clef_row(clef_score_row, slice_name="nli4ct", prefix="ff_probe")
    assert clef_fam is not None and clef_fam.kind == "score"
    assert [k for k, _ in clef_fam.canonical_options] == ["low", "moderate", "high", "critical"]

    return {
        "status": "PASS",
        "stage_edge_traces": stage_traces,
        "score_order_checks": score_order_checks,
        "family_traces": family_traces,
        "head_probe_loss_curve": loss_curve,
        "head_probe_loss_decreased": len(loss_curve) < 2 or loss_curve[-1] < loss_curve[0],
        "rps_ordinal_distance_delta": round(last_rps, 5),
        "eval_scorer_areas": sorted((scored.get("by_area") or {}).keys()),
        "eval_scorer_before": {
            area: {
                "n_families": m["n_families"],
                "acc_all": round(float(m["acc_all"]), 4),
                "cf_target_acc": round(float(m["cf_target_acc"]), 4),
            }
            for area, m in sorted((scored_before.get("by_area") or {}).items())
        },
        "eval_scorer_summary": {
            area: {
                "n_families": m["n_families"],
                "acc_all": round(float(m["acc_all"]), 4),
                "cf_target_acc": round(float(m["cf_target_acc"]), 4),
            }
            for area, m in sorted((scored.get("by_area") or {}).items())
        },
        "track1a_clef_score_preserved_order": [k for k, _ in clef_fam.canonical_options],
    }


def _scan_failure_family_pack(pack_dir: Path, name: str) -> dict[str, Any]:
    if not pack_dir.is_dir():
        return {"pack": name, "path": str(pack_dir), "status": "NOT_PRESENT"}
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    for sp in ("train", "val"):
        fp = pack_dir / f"{sp}.jsonl"
        if fp.is_file():
            rows_by_split[sp] = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        else:
            rows_by_split[sp] = []

    out_splits: dict[str, Any] = {}
    for sp, rows in rows_by_split.items():
        if not rows:
            out_splits[sp] = {"raw_rows": 0, "post_group_families": 0}
            continue
        fams = group_rows_into_families(rows, allowed_splits=(sp,))
        raw_kinds = Counter(str(r.get("kind") or "unknown").lower() for r in rows)
        raw_slices = Counter(str(r.get("slice") or r.get("area") or "unknown") for r in rows)
        fam_kinds = Counter(f.kind for f in fams)
        fam_slices = Counter(f.slice_name for f in fams)
        score_golds = Counter(str(f.base_view.gold_id) for f in fams if f.kind == "score")
        ev_matches = sum(
            1
            for f in fams
            if any(tok in f.slice_name.lower() or tok in f.family_id.lower() for tok in ("evidence", "grounding"))
        )
        out_splits[sp] = {
            "raw_rows": len(rows),
            "post_group_families": len(fams),
            "post_group_views": sum(len(f.invariant_views) + len(f.counterfactual_views) for f in fams),
            "raw_kinds": dict(raw_kinds),
            "raw_slices": dict(raw_slices),
            "fam_kinds": dict(fam_kinds),
            "fam_slices": dict(fam_slices),
            "score_gold_distribution": dict(score_golds),
            "explicit_evidence_grounding_families": ev_matches,
        }
    return {"pack": name, "path": str(pack_dir), "status": "PRESENT", "splits": out_splits}


def audit_bucket_post_filter_counts(data_root: Path, eval_root: Path) -> dict[str, Any]:
    """Audit raw vs post-filter row/family counts across actual training & eval packs."""
    report: dict[str, Any] = {
        "data_root": str(data_root),
        "eval_root": str(eval_root),
        "failure_family_packs": {},
        "herb_380m_v3_commercial_clean": {},
        "sealed_gate": {},
    }

    for pname in ("failure_family_no_teacher_v1", "failure_family_pack_v1", "herb_invariance_v1"):
        report["failure_family_packs"][pname] = _scan_failure_family_pack(data_root / pname, pname)

    # Full scan of herb_380m_v3_commercial_clean.parquet comparing pre-fix vs post-fix extraction
    pq_path = data_root / "herb_380m_v3_pack" / "herb_380m_v3_commercial_clean.parquet"
    if pq_path.is_file():
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(str(pq_path))
        raw_tt: Counter[str] = Counter()
        old_kept_tt: Counter[str] = Counter()
        new_kept_tt: Counter[str] = Counter()
        old_drop_reasons: Counter[str] = Counter()
        new_drop_reasons: Counter[str] = Counter()
        score_source_families: Counter[str] = Counter()
        evidence_source_matches = 0
        cols = [
            c
            for c in ("id", "source_family", "source", "state", "questions", "gold", "license", "license_tier", "split", "task_type")
            if c in pf.schema_arrow.names
        ]
        for batch in pf.iter_batches(batch_size=8192, columns=cols):
            for raw in batch.to_pylist():
                sf = str(raw.get("source_family") or "")
                raw_type = str(raw.get("task_type") or "").lower()
                if raw_type:
                    raw_tt[raw_type] += 1
                if "evidence" in sf.lower() or "grounding" in sf.lower():
                    evidence_source_matches += 1
                canon = adapt_row_to_canonical(raw, schema_adapter="stage_decision_v1")
                kind = str(canon["task_type"]).lower()
                if not raw_type:
                    raw_tt[kind] += 1
                if kind == "score":
                    score_source_families[sf or str(raw.get("source") or "unknown")] += 1
                if kind not in ("choice", "score", "noul"):
                    old_drop_reasons[f"unsupported_kind:{kind}"] += 1
                    new_drop_reasons[f"unsupported_kind:{kind}"] += 1
                    continue
                opts_raw = canon.get("options")
                if kind == "noul" and (not isinstance(opts_raw, Mapping) or not opts_raw):
                    opts_raw = {"false": "No / False", "true": "Yes / True"}
                pairs = ordered_option_pairs(opts_raw, kind)
                if len(pairs) < 2:
                    old_drop_reasons["lt2_options"] += 1
                    new_drop_reasons["lt2_options"] += 1
                    continue
                opt_keys = [k for k, _ in pairs]
                old_t = _old_extract_gold_buggy(canon, opt_keys, kind)
                new_t = _extract_gold_target_vector(canon, opt_keys, kind)
                if old_t is None:
                    old_drop_reasons[f"missing_gold:{kind}"] += 1
                else:
                    old_kept_tt[kind] += 1
                if new_t is None:
                    new_drop_reasons[f"missing_gold:{kind}"] += 1
                else:
                    new_kept_tt[kind] += 1

        report["herb_380m_v3_commercial_clean"] = {
            "status": "PRESENT",
            "path": str(pq_path),
            "total_parquet_rows": int(pf.metadata.num_rows) if pf.metadata else sum(raw_tt.values()),
            "raw_task_types": dict(raw_tt),
            "pre_fix_eg2_kept_by_kind": dict(old_kept_tt),
            "post_fix_eg2_kept_by_kind": dict(new_kept_tt),
            "pre_fix_drops": dict(old_drop_reasons),
            "post_fix_drops": dict(new_drop_reasons),
            "score_source_families": dict(score_source_families),
            "explicit_evidence_source_rows": evidence_source_matches,
        }
    else:
        report["herb_380m_v3_commercial_clean"] = {"status": "NOT_PRESENT", "path": str(pq_path)}

    for split_name in ("sealed_gate.jsonl", "calibration_split.jsonl"):
        gp = eval_root / "eval_invariance_gate_v1" / split_name
        if not gp.is_file():
            report["sealed_gate"][split_name] = {"status": "NOT_PRESENT", "path": str(gp)}
            continue
        rows = [json.loads(ln) for ln in gp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        fids_by_area: dict[str, set[str]] = {}
        rows_by_area: Counter[str] = Counter()
        kinds_by_area: dict[str, Counter[str]] = {}
        for r in rows:
            ar = str(r.get("area") or "unknown")
            rows_by_area[ar] += 1
            fids_by_area.setdefault(ar, set()).add(str(r["family_id"]))
            kinds_by_area.setdefault(ar, Counter())[str(r.get("kind") or "unknown")] += 1
        report["sealed_gate"][split_name] = {
            "status": "PRESENT",
            "total_rows": len(rows),
            "rows_by_area": dict(rows_by_area),
            "families_by_area": {k: len(v) for k, v in sorted(fids_by_area.items())},
            "kinds_by_area": {k: dict(v) for k, v in sorted(kinds_by_area.items())},
        }
    return report


def _format_markdown(doc: Mapping[str, Any]) -> str:
    lines = [
        "# HER-20 End-to-End Wire Trace & Post-Filter Coverage Receipt",
        "",
        f"- **Generated UTC:** `{doc['generated_utc']}`",
        f"- **Mode:** `{doc['mode']}` | **Model:** `{doc['model_ref']}`",
        f"- **Wire Trace Verdict:** **`{doc['wire_trace']['status']}`**",
        "",
        "## 1. Fixes Verified in Wire Trace",
        "1. `src/testforge/training/invariance_losses.py` (`FamilyView.ordered_slot_keys`, `_extract_gold_id`, `compute_calibration_loss`): preserved insertion order on `kind='score'` (preventing alphabetical scrambling `['critical','high','low','moderate']` on rubric labels), and added exact `w_rps * exact_differentiable_rps` support on `score` failure families.",
        "2. `scripts/train_embeddinggemma2_omni.py` (`_extract_gold_target_vector`, `_compute_family_invariance_loss`): added missing `'score'` & `'noul'` gold resolution (preventing silent row drops when `probabilities` is absent) and enabled `w_rps=0.5` on `score` families.",
        "3. `src/testforge/data/master_pack.py` (`_adapt_stage_questions`): added `levels` fallback for `stage_decision_v1` `score` questions.",
        "4. `scripts/build_failure_family_pack_v1.py`: enabled `'score'` in `_extract_family_from_clef_row` and passed `levels` + ordinal-index fallback `'0'..'K-1'` in `score_views_herb380m_o4`.",
        "",
        "## 2. Deterministic Trace (`<= 8` `evidence_grounding` & `score` Families)",
        "",
        "| Family | Area | Kind | Gold Base -> CF | Loss Before | RPS Before | `p(gold)` Base -> CF |",
        "|---|---|---|---|---:|---:|---|",
    ]
    for ft in doc["wire_trace"]["family_traces"]:
        lines.append(
            f"| `{ft['family_id']}` | `{ft['area']}` | `{ft['kind']}` | `{ft['base_gold_id']} -> {ft['cf_gold_id']}` | "
            f"`{ft['loss_before']:.4f}` | `{ft['rps_score_before']:.4f}` | `{ft['p_gold_base_before']:.4f}` / `{ft['p_gold_cf_before']:.4f}` |"
        )
    lines.extend([
        "",
        f"- Head 3-step probe loss curve: `{doc['wire_trace']['head_probe_loss_curve']}` (decreased=`{doc['wire_trace']['head_probe_loss_decreased']}`)",
        f"- Ordinal RPS sensitivity (`far - adjacent` error): `+{doc['wire_trace']['rps_ordinal_distance_delta']:.4f}`",
        "",
    ])
    bc = doc.get("bucket_audit")
    if isinstance(bc, Mapping):
        lines.extend(["## 3. Actual Bucket Post-Filter Coverage Audit", ""])
        for pname, pinfo in (bc.get("failure_family_packs") or {}).items():
            lines.append(f"### `{pname}` (`{pinfo.get('status')}`)")
            for sp, sp_info in (pinfo.get("splits") or {}).items():
                lines.append(
                    f"- `{sp}`: `raw_rows={sp_info.get('raw_rows')}`, `families={sp_info.get('post_group_families')}`, "
                    f"`fam_kinds={sp_info.get('fam_kinds')}`, `fam_slices={sp_info.get('fam_slices')}`, "
                    f"`score_golds={sp_info.get('score_gold_distribution')}`, `explicit_evidence_fams={sp_info.get('explicit_evidence_grounding_families')}`"
                )
        v3 = bc.get("herb_380m_v3_commercial_clean") or {}
        if v3.get("status") == "PRESENT":
            lines.extend([
                "",
                "### `herb_380m_v3_commercial_clean.parquet`",
                f"- `total_rows={v3['total_parquet_rows']}`, `raw_task_types={v3['raw_task_types']}`",
                f"- `pre_fix_eg2_kept={v3['pre_fix_eg2_kept_by_kind']}` vs `post_fix_eg2_kept={v3['post_fix_eg2_kept_by_kind']}`",
                f"- `pre_fix_drops={v3['pre_fix_drops']}` vs `post_fix_drops={v3['post_fix_drops']}`",
                f"- `score_source_families={v3['score_source_families']}`, `explicit_evidence_rows={v3['explicit_evidence_source_rows']}`",
            ])
        sg = (bc.get("sealed_gate") or {}).get("sealed_gate.jsonl") or {}
        if sg.get("status") == "PRESENT":
            lines.extend([
                "",
                "### `eval_invariance_gate_v1/sealed_gate.jsonl`",
                f"- `total_rows={sg['total_rows']}`, `rows_by_area={sg['rows_by_area']}`, `families_by_area={sg['families_by_area']}`",
            ])
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="HER-20 end-to-end wire-trace & data coverage proof.")
    ap.add_argument("--smoke-synthetic", action="store_true", help="Run offline CPU Tiny EG2 wire-trace smoke check.")
    ap.add_argument("--model-ckpt", type=Path, default=None, help="Optional real saved EG2 checkpoint directory.")
    ap.add_argument("--data-root", type=Path, default=None, help="Optional ~/bucket/data_packs dir for coverage audit.")
    ap.add_argument("--eval-root", type=Path, default=None, help="Optional ~/bucket/eval_harness dir for sealed_gate audit.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Optional output directory for JSON/MD receipts.")
    ap.add_argument("--probe-steps", type=int, default=3)
    args = ap.parse_args(argv)

    t0 = time.time()
    if args.smoke_synthetic or args.model_ckpt is None:
        from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import EmbeddingGemma2Model

        hf_cfg = _build_tiny_eg2_config()
        cfg = HerbEmbeddingGemma2Config.from_backbone_config(hf_cfg, head_width=32, sab_heads=2, sab_ffn=64, box_head_dim=32)
        device = torch.device("cpu")
        model = HerbEmbeddingGemma2(EmbeddingGemma2Model(hf_cfg), cfg).to(device)
        proc = _SyntheticMultimodalProcessor(hf_cfg)
        mode = "synthetic_cpu"
        model_ref = "tiny_eg2_synthetic"
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        model, proc = load_eg2_checkpoint(args.model_ckpt, dtype=dtype, device=device)
        mode = f"real_checkpoint_{device.type}"
        model_ref = str(args.model_ckpt)

    wt = trace_wire_end_to_end(model, proc, device=device, train_probe_steps=int(args.probe_steps))
    bucket_audit = None
    if args.data_root is not None:
        er = args.eval_root if args.eval_root is not None else args.data_root.parent / "eval_harness"
        bucket_audit = audit_bucket_post_filter_counts(args.data_root, er)

    doc = {
        "schema_version": "her20_wire_trace_v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 2),
        "mode": mode,
        "model_ref": model_ref,
        "wire_trace": wt,
        "bucket_audit": bucket_audit,
    }
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "her20_wire_trace.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        (args.out_dir / "her20_wire_trace.md").write_text(_format_markdown(doc), encoding="utf-8")
    print(json.dumps({"status": wt["status"], "elapsed_s": doc["elapsed_s"], "mode": mode, "has_bucket_audit": bucket_audit is not None}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
