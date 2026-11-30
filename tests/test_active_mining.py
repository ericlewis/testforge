"""Offline unit tests for clean calibrated active mining and DI 0.3 deficit-aware proposer briefs.

Pure `unittest` + stdlib + `numpy` (zero network calls, zero GPU, zero ResourceWarnings).
"""

from __future__ import annotations

import gzip
import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any, Mapping, Sequence
from unittest.mock import patch

from testforge.core.types import DecisionQuestion, OptionSpec
from testforge.data.firewall import SixGramFirewall
from testforge.flywheel.active_mining import (
    ActiveMiningConfig,
    DI03_AREAS,
    DOMAIN_TOPICS,
    build_deficit_proposer_briefs,
    classify_domain_topic,
    compute_area_deficit_weights,
    estimate_item_length,
    is_clean_teacher_label,
    mine_clean_hard_slices,
    score_items_fast,
    teacher_label_metrics,
)
from testforge.flywheel.autoresearch_data import CallableHerbScorer, EvalItem, _kl_divergence
from testforge.training.train_from_scratch import parse_tern_parquet_row


def _make_stage2_row(
    row_id: str,
    *,
    source: str,
    workflow: str = "decision",
    state: Any = None,
    probs: Sequence[float] = (0.10, 0.90),
    kind: str = "noul",
) -> dict[str, Any]:
    if state is None:
        state = (
            f"Scenario {row_id} from {source}: independent compliance ledger verified "
            f"under protocol batch {row_id} with distinct entity markers alpha-{row_id}."
        )
    if kind == "noul":
        p_false, p_true = float(probs[0]), float(probs[1])
        questions = {
            "q0": {
                "type": "noul",
                "instructions": f"Does scenario {row_id} satisfy the threshold?",
                "criteria": {"false": "No", "true": "Yes"},
            }
        }
        gold = {"q0": {"type": "noul", "noul": p_true, "probabilities": {"false": p_false, "true": p_true}}}
        tp = {"q0": {"probabilities": {"false": p_false, "true": p_true}}}
    else:
        opt_ids = [f"opt_{i}" for i in range(len(probs))]
        questions = {
            "q0": {
                "type": "choice",
                "instructions": f"Select the valid clause for {row_id}.",
                "criteria": {oid: f"Choice {oid} description" for oid in opt_ids},
            }
        }
        pmap = {oid: float(p) for oid, p in zip(opt_ids, probs)}
        gold = {"q0": {"type": "choice", "probabilities": pmap}}
        tp = {"q0": {"probabilities": pmap}}
    return {
        "id": row_id,
        "source_family": f"fam/{source}",
        "source": source,
        "workflow": workflow,
        "state": state,
        "questions": json.dumps(questions, ensure_ascii=False),
        "gold": json.dumps(gold, ensure_ascii=False),
        "teacher_probs": json.dumps(tp, ensure_ascii=False),
    }


def _prob_for_target_kl(gold_probs: Sequence[float], target_kl: float) -> list[float]:
    """Constructs a 2-class student prediction `[1-q, q]` yielding approximately `target_kl` vs `[0.10, 0.90]`."""
    # For binary [p0, p1], solve p0*log(p0/q0) + p1*log(p1/q1) ~= target_kl
    p0, p1 = float(gold_probs[0]), float(gold_probs[1])
    if target_kl <= 0.0:
        return [p0, p1]
    # Binary search q1 in (1e-6, p1) so KL([p0, p1] || [1-q1, q1]) == target_kl
    lo, hi = 1e-7, max(1e-7, p1)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        kl = _kl_divergence([p0, p1], [1.0 - mid, mid])
        if kl > target_kl:
            lo = mid
        else:
            hi = mid
    q1 = 0.5 * (lo + hi)
    return [1.0 - q1, q1]


class ActiveMiningTests(unittest.TestCase):
    def test_teacher_label_quality_filter_rejects_ambiguous_and_noisy(self) -> None:
        ok, reason = is_clean_teacher_label([0.85, 0.15], min_confidence=0.72, max_entropy_ratio=0.88)
        self.assertTrue(ok)
        self.assertEqual(reason, "clean")

        # Boundary clean distribution [0.72, 0.28] -> H/ln2 ~= 0.855 <= 0.88
        ok_b, _ = is_clean_teacher_label([0.72, 0.28], min_confidence=0.72, max_entropy_ratio=0.88)
        self.assertTrue(ok_b)

        # Ambiguous near-coinflip [0.58, 0.42]
        ok_low, r_low = is_clean_teacher_label([0.58, 0.42], min_confidence=0.72, max_entropy_ratio=0.88)
        self.assertFalse(ok_low)
        self.assertEqual(r_low, "low_confidence")

        # High entropy multi-class [0.40, 0.30, 0.20, 0.10]
        ok_multi, r_multi = is_clean_teacher_label([0.40, 0.30, 0.20, 0.10], min_confidence=0.72, max_entropy_ratio=0.88)
        self.assertFalse(ok_multi)
        self.assertEqual(r_multi, "low_confidence")

        # High raw entropy multi-class even with max_prob >= 0.72 (e.g. 28-way pub_rel / noisy tail)
        noisy_28 = [0.73] + [0.27 / 27] * 27
        ok_28, r_28 = is_clean_teacher_label(noisy_28, min_confidence=0.72, max_entropy=0.75, max_entropy_ratio=0.88)
        self.assertFalse(ok_28)
        self.assertEqual(r_28, "high_entropy")

        # Clean multi-class [0.80, 0.10, 0.05, 0.05] -> H ~= 0.708 <= 0.75
        ok_4c, _ = is_clean_teacher_label([0.80, 0.10, 0.05, 0.05], min_confidence=0.72, max_entropy=0.75)
        self.assertTrue(ok_4c)

        # Confident binary but capped by tight entropy ratio
        ok_ent, r_ent = is_clean_teacher_label([0.73, 0.27], min_confidence=0.72, max_entropy=None, max_entropy_ratio=0.70)
        self.assertFalse(ok_ent)
        self.assertEqual(r_ent, "high_entropy")

        # Invalid zero-sum / NaN
        ok_inv, r_inv = is_clean_teacher_label([0.0, 0.0])
        self.assertFalse(ok_inv)
        self.assertEqual(r_inv, "invalid_probs")
        m = teacher_label_metrics([float("nan"), 1.0])
        self.assertEqual(m["valid"], 0.0)

    def test_firewall_blocks_contaminated_rows_before_scoring(self) -> None:
        fw = SixGramFirewall()
        protected_text = (
            "Confidential quarterly audit memo from Horizon Systems regarding "
            "facility nine decommissioning variance and ledger reconciliation."
        )
        fw.add_protected(protected_text)
        dict_protected = {"vendor": "Orchid Robotics", "clause": "strictly excluded from automated rebate tier seven"}
        fw.add_protected(json.dumps(dict_protected, sort_keys=True))

        rows = [
            # Exact eval match -> must NEVER reach scorer
            _make_stage2_row("leak_exact", source="arts/critique", state=protected_text, probs=[0.10, 0.90]),
            # 6-gram overlap -> must NEVER reach scorer
            _make_stage2_row(
                "leak_6gram",
                source="nli/contract",
                state="Prefix context: quarterly audit memo from Horizon Systems regarding facility nine extra trailing words.",
                probs=[0.10, 0.90],
            ),
            # Structured dict state overlap -> must NEVER reach scorer
            _make_stage2_row("leak_dict", source="tools/api", state=dict_protected, probs=[0.10, 0.90]),
            # Noisy label -> must NEVER reach scorer
            _make_stage2_row("noisy_esci", source="bekko/esci", probs=[0.55, 0.45]),
            # Duplicate state -> second copy dropped before scoring
            _make_stage2_row(
                "clean_a1",
                source="arts/essay",
                state="Completely fresh benign literary analysis about maritime brass instruments in nineteenth century ports.",
                probs=[0.10, 0.90],
            ),
            _make_stage2_row(
                "clean_a1_dup",
                source="arts/essay",
                state="Completely fresh benign literary analysis about maritime brass instruments in nineteenth century ports.",
                probs=[0.10, 0.90],
            ),
            _make_stage2_row("clean_b1", source="nli/legal", probs=[0.10, 0.90]),
        ]

        scored_ids: list[str] = []

        def spy_score(items: Sequence[EvalItem], _ref: str | None) -> dict[str, list[float]]:
            out: dict[str, list[float]] = {}
            for it in items:
                scored_ids.append(it.item_id)
                out[it.item_id] = _prob_for_target_kl(it.gold_probs, 0.45)
            return out

        slices, stats = mine_clean_hard_slices(
            candidate_rows=rows,
            firewall=fw,
            scorer=CallableHerbScorer(spy_score),
            top_k_rows=10,
            seed=7,
        )

        # Verify contaminated, noisy, and duplicate rows were NEVER sent to GPU scorer
        self.assertEqual(len(scored_ids), 2)
        for sid in scored_ids:
            self.assertNotIn("leak_", sid)
            self.assertNotIn("noisy_", sid)
        self.assertEqual(stats["contam_dropped"], 3)
        self.assertEqual(stats["noisy_label_dropped"], 1)
        self.assertEqual(stats["dup_state_dropped"], 1)
        self.assertEqual(stats["selected_rows"], 2)
        self.assertGreaterEqual(len(slices), 1)

    def test_kl_band_per_source_cap_and_balanced_domain_quotas(self) -> None:
        fw = SixGramFirewall()
        rows: list[dict[str, Any]] = []
        target_kl_by_id: dict[str, float] = {}

        # 80 rows from noisy-prone `bekko/esci` (routed to general, NOT lang_nli): 20 noisy, 20 extreme KL, 40 in-band
        for i in range(80):
            rid = f"esci_{i}"
            if i < 20:
                rows.append(_make_stage2_row(rid, source="bekko/esci", probs=[0.52, 0.48]))
            else:
                rows.append(_make_stage2_row(rid, source="bekko/esci", probs=[0.10, 0.90]))
                target_kl_by_id[rid] = 2.40 if i < 40 else 0.70

        # 30 clean `lang_nli` rows across contractnli_b, hover, and tsj_clean
        for i in range(10):
            for pfx in ("contractnli_b", "hover", "tsj_clean"):
                rid = f"{pfx}_{i}"
                rows.append(_make_stage2_row(rid, source=pfx, probs=[0.10, 0.90]))
                target_kl_by_id[rid] = 0.65

        # 30 rows from `pub_rel` (routed to general, capped tightly): valid in-band KL=0.65
        for i in range(30):
            rid = f"pubrel_{i}"
            rows.append(_make_stage2_row(rid, source="pub_rel", probs=[0.10, 0.90]))
            target_kl_by_id[rid] = 0.65

        # 40 rows from `arts/critique` (arts_know): 10 trivial low-KL (0.03), 30 valid in-band (0.55)
        for i in range(40):
            rid = f"arts_{i}"
            rows.append(_make_stage2_row(rid, source="arts/critique", probs=[0.10, 0.90]))
            target_kl_by_id[rid] = 0.03 if i < 10 else 0.55

        # 30 rows from `know/mmlu` (arts_know): in-band (0.50)
        for i in range(30):
            rid = f"mmlu_{i}"
            rows.append(_make_stage2_row(rid, source="know/mmlu", probs=[0.10, 0.90]))
            target_kl_by_id[rid] = 0.50

        # 40 rows from `tools/bfcl` and `tools/amber` (tools_retr): in-band (0.48)
        for i in range(20):
            rid1, rid2 = f"bfcl_{i}", f"amber_{i}"
            rows.append(_make_stage2_row(rid1, source="tools/bfcl", probs=[0.10, 0.90]))
            rows.append(_make_stage2_row(rid2, source="tools/amber", probs=[0.10, 0.90]))
            target_kl_by_id[rid1] = 0.48
            target_kl_by_id[rid2] = 0.46

        # 40 rows from two general sources (general): in-band (0.40)
        for i in range(20):
            rid1, rid2 = f"genA_{i}", f"genB_{i}"
            rows.append(_make_stage2_row(rid1, source="general/alpha", probs=[0.10, 0.90]))
            rows.append(_make_stage2_row(rid2, source="general/beta", probs=[0.10, 0.90]))
            target_kl_by_id[rid1] = 0.40
            target_kl_by_id[rid2] = 0.38

        def mock_score(items: Sequence[EvalItem], _ref: str | None) -> dict[str, list[float]]:
            preds: dict[str, list[float]] = {}
            for it in items:
                orig_id = it.item_id.rsplit("_", 1)[-1] if "_" in it.item_id else it.item_id
                # Item ids look like `mine_<seq>_<qi>_<rid>`, reconstruct rid after `<qi>_`
                parts = it.item_id.split("_", 3)
                rid = parts[3] if len(parts) == 4 else orig_id
                preds[it.item_id] = _prob_for_target_kl(it.gold_probs, target_kl_by_id[rid])
            return preds

        cfg = ActiveMiningConfig(
            candidate_pool_size=400,
            top_k_rows=80,
            min_teacher_confidence=0.72,
            max_teacher_entropy_ratio=0.88,
            kl_min=0.12,
            kl_max=1.25,
            max_per_source=12,
            max_pool_per_source=100,
            seed=11,
        )
        slices, stats = mine_clean_hard_slices(
            candidate_rows=rows,
            firewall=fw,
            scorer=CallableHerbScorer(mock_score),
            config=cfg,
            wave_idx=3,
        )

        # 1. Exactly 80 rows selected, balanced 20 per domain
        self.assertEqual(stats["selected_rows"], 80)
        self.assertEqual(stats["domain_counts"], {"arts_know": 20, "lang_nli": 20, "tools_retr": 20, "general": 20})

        # 2. Per-source cap strictly enforced (<= 12 per source)
        self.assertLessEqual(stats["max_source_count"], 12)
        for src, cnt in stats["top_sources"]:
            self.assertLessEqual(cnt, 12, f"Source {src} exceeded max_per_source cap: {cnt}")

        # 3. KL band strictly enforced: no trivial (<=0.12) and no extreme outliers (>1.25)
        self.assertEqual(stats["kl_too_low_dropped"], 10)
        self.assertEqual(stats["kl_outlier_dropped"], 20)
        self.assertGreaterEqual(stats["min_selected_kl"], 0.12 - 1e-4)
        self.assertLessEqual(stats["max_selected_kl"], 1.25 + 1e-4)

        # 4. Selected DataSlice rows parse cleanly with parse_tern_parquet_row
        self.assertEqual(len(slices), 4)
        for ds in slices:
            self.assertIn(ds.topic, DOMAIN_TOPICS)
            for row in ds.rows:
                admitted, q_cnt = parse_tern_parquet_row(row)
                self.assertEqual(len(admitted), 1)
                self.assertEqual(q_cnt, 0)

    def test_pass2_domain_redistribution_when_one_domain_is_scarce(self) -> None:
        fw = SixGramFirewall()
        rows: list[dict[str, Any]] = []
        # Only 2 rows in tools_retr, 25 rows each in arts_know and lang_nli
        for i in range(2):
            rows.append(_make_stage2_row(f"tr_{i}", source="tools/api", probs=[0.05, 0.95]))
        for i in range(25):
            rows.append(_make_stage2_row(f"ak_{i}", source=f"arts/s{i % 3}", probs=[0.05, 0.95]))
            rows.append(_make_stage2_row(f"ln_{i}", source=f"nli/s{i % 3}", probs=[0.05, 0.95]))

        def score_mid(items: Sequence[EvalItem], _ref: str | None) -> dict[str, list[float]]:
            return {it.item_id: _prob_for_target_kl(it.gold_probs, 0.50) for it in items}

        _slices, stats = mine_clean_hard_slices(
            candidate_rows=rows,
            firewall=fw,
            scorer=CallableHerbScorer(score_mid),
            top_k_rows=32,
            max_per_source=15,
            kl_min=0.12,
            kl_max=1.25,
        )
        self.assertEqual(stats["selected_rows"], 32)
        self.assertEqual(stats["domain_counts"]["tools_retr"], 2)
        self.assertGreater(stats["domain_counts"]["arts_know"], 8)
        self.assertGreater(stats["domain_counts"]["lang_nli"], 8)

    def test_jsonl_gz_streaming_and_length_sorted_scoring_without_resource_warnings(self) -> None:
        fw = SixGramFirewall()
        rows = [
            _make_stage2_row("long", source="arts/long", state="word " * 120, probs=[0.10, 0.90]),
            _make_stage2_row("short", source="nli/short", state="short clean state.", probs=[0.10, 0.90]),
            _make_stage2_row("med", source="tools/med", state="medium state " * 25, probs=[0.10, 0.90]),
        ]
        seen_order_lengths: list[int] = []

        def spy_len_scorer(items: Sequence[EvalItem], _ref: str | None) -> dict[str, list[float]]:
            for it in items:
                seen_order_lengths.append(estimate_item_length(it))
            return {it.item_id: _prob_for_target_kl(it.gold_probs, 0.40) for it in items}

        with tempfile.TemporaryDirectory() as tmp:
            gz_path = Path(tmp) / "stage2_sample.jsonl.gz"
            with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")

            slices, stats = mine_clean_hard_slices(
                stage2_pq=gz_path,
                firewall=fw,
                scorer=CallableHerbScorer(spy_len_scorer),
                top_k_rows=10,
                seed=5,
            )

        self.assertEqual(stats["selected_rows"], 3)
        self.assertEqual(sum(len(s.rows) for s in slices), 3)
        # Verify scorer received items in non-decreasing length order
        self.assertEqual(seen_order_lengths, sorted(seen_order_lengths))

    def test_score_items_fast_multi_gpu_subprocess_sharding(self) -> None:
        items: list[EvalItem] = []
        for i in range(10):
            q = DecisionQuestion(
                qid="q0",
                kind="noul",
                prompt=f"Check item {i}?",
                options=[OptionSpec("false", "false", "No"), OptionSpec("true", "true", "Yes")],
                target_probs=[0.1, 0.9],
                gold_index=1,
            )
            items.append(
                EvalItem(
                    item_id=f"it_{i}",
                    family_id=f"fam_{i}",
                    topic="lang_nli",
                    kind="noul",
                    state=f"State text {'x' * (i * 10)}",
                    state_text=f"State text {'x' * (i * 10)}",
                    question=q,
                    gold_probs=[0.1, 0.9],
                    gold_index=1,
                )
            )

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt"
            ckpt.mkdir()
            (ckpt / "model.safetensors").write_bytes(b"stub")

            seen_gpus: list[str] = []

            def fake_subproc_run(cmd, env=None, capture_output=True, text=True, check=False):
                seen_gpus.append(str((env or {}).get("CUDA_VISIBLE_DEVICES")))
                in_p = Path(cmd[cmd.index("--in-jsonl") + 1])
                out_p = Path(cmd[cmd.index("--out-jsonl") + 1])
                with in_p.open("r", encoding="utf-8") as fin, out_p.open("w", encoding="utf-8") as fout:
                    for line in fin:
                        if line.strip():
                            obj = json.loads(line)
                            fout.write(json.dumps({"item_id": obj["item_id"], "probs": [0.25, 0.75]}) + "\n")

                class _Proc:
                    returncode = 0
                    stdout = ""
                    stderr = ""

                return _Proc()

            with patch("testforge.flywheel.active_mining.subprocess.run", side_effect=fake_subproc_run):
                preds = score_items_fast(items, model_ref=str(ckpt), num_gpus=2)

        self.assertEqual(len(preds), 10)
        self.assertEqual(sorted(seen_gpus), ["0", "1"])
        for it in items:
            self.assertEqual(preds[it.item_id], [0.25, 0.75])

    def test_deficit_proposer_weights_lagging_and_regressing_areas_without_overfitting(self) -> None:
        # Realistic DI 0.3 baseline from prompt: arts=0.317 lags Amber 0.3753; language dropped from 0.454 -> 0.432
        cur_areas = {"knowledge": 0.141, "language": 0.432, "retrieval": 0.655, "tools": 0.617, "arts": 0.317}
        prev_areas = {"knowledge": 0.141, "language": 0.454, "retrieval": 0.655, "tools": 0.617, "arts": 0.317}

        info = compute_area_deficit_weights(
            cur_areas,
            prev_area_scores=prev_areas,
            min_area_weight=0.08,
            max_area_weight=0.42,
        )
        w = info["weights"]
        self.assertAlmostEqual(sum(w.values()), 1.0, places=5)
        # Lagging `arts` + regressing `language` must outweigh ahead `retrieval`/`tools`
        self.assertGreater(w["arts"], w["retrieval"])
        self.assertGreater(w["arts"], w["tools"])
        self.assertGreater(w["language"], w["retrieval"])
        self.assertGreater(w["language"], w["tools"])

        # Scale invariance: 0..100 percentages must match 0..1 decimals
        cur_pct = {k: v * 100.0 for k, v in cur_areas.items()}
        prev_pct = {k: v * 100.0 for k, v in prev_areas.items()}
        info_pct = compute_area_deficit_weights(cur_pct, prev_area_scores=prev_pct)
        for a in DI03_AREAS:
            self.assertAlmostEqual(info["weights"][a], info_pct["weights"][a], places=5)

        # Extreme deficit test: anti-overfitting clamp `[0.08, 0.42]` prevents 100% collapse
        extreme = compute_area_deficit_weights(
            {"knowledge": 1.0, "language": 1.0, "retrieval": 1.0, "tools": 1.0, "arts": 0.0},
            min_area_weight=0.08,
            max_area_weight=0.42,
        )
        for a in DI03_AREAS:
            self.assertGreaterEqual(extreme["weights"][a], 0.08 - 1e-6)
            self.assertLessEqual(extreme["weights"][a], 0.42 + 1e-6)

        briefs = build_deficit_proposer_briefs(
            area_scores=cur_areas,
            prev_area_scores=prev_areas,
            triage_brief="Top miss: negation_or_exclusion (44% KL)",
            strategy_guidance="[sharpen] focus on late-clause overrides",
            max_workers=12,
            wave_idx=7,
            round_idx=1,
            episodes_per_slice=10,
        )
        self.assertEqual(len(briefs), 12)
        area_counts = {a: sum(1 for b in briefs if b.area == a) for a in DI03_AREAS}
        # Every area retains >= 1 slot (no starvation/overfitting), while arts + language get the majority
        for a in DI03_AREAS:
            self.assertGreaterEqual(area_counts[a], 1)
        self.assertGreater(area_counts["arts"] + area_counts["language"], area_counts["tools"] + area_counts["retrieval"])

        prompts = [b.prompt for b in briefs]
        self.assertEqual(len(set(prompts)), 12)
        for b in briefs:
            self.assertIn("negation_or_exclusion", b.prompt)
            self.assertIn("[sharpen]", b.prompt)
            self.assertIn(f"topic='{b.topic}'", b.prompt)
            self.assertIn(f"worker={b.worker_idx}", b.prompt)

        # Cold-start empty area_scores falls back cleanly to uniform weights
        cold = build_deficit_proposer_briefs(area_scores=None, max_workers=5)
        self.assertEqual(len(cold), 5)
        self.assertEqual({b.area for b in cold}, set(DI03_AREAS))

    def test_classify_domain_topic_matches_expected_buckets(self) -> None:
        self.assertEqual(classify_domain_topic("tools/bfcl", ""), "tools_retr")
        self.assertEqual(classify_domain_topic("arts/limerick", ""), "arts_know")
        self.assertEqual(classify_domain_topic("contractnli_b", "nli"), "lang_nli")
        self.assertEqual(classify_domain_topic("bekko/esci", "nli"), "general")
        self.assertEqual(classify_domain_topic("pub_rel", "nli"), "general")
        self.assertEqual(classify_domain_topic("bekko/helpsteer3", "arts"), "general")
        self.assertEqual(classify_domain_topic("misc/daily", "qa"), "general")
        self.assertTrue(math.isfinite(teacher_label_metrics([0.8, 0.2])["entropy"]))


if __name__ == "__main__":
    unittest.main()
