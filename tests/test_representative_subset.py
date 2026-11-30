"""Unit tests for DI 0.3 representative subset construction and validation."""

from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path

from testforge.eval.representative_subset import (
    DI03_AREA_WEIGHTS,
    DI03_AREAS,
    allocate_strata_counts,
    analyze_suite_strata,
    build_representative_subset,
    compute_benchmark_weights,
    evaluate_proxy_vs_full,
    stage_proxy_eval_dir,
    write_jsonl_gz,
)


def _make_synthetic_suite(rows_per_track: int = 30) -> list[dict]:
    """Builds a synthetic multi-area DI 0.3-shaped suite covering multiple benchmarks & tracks."""
    specs = [
        # (catalog_id, area_dataset, tracks)
        (1, "BFCL", ["BFCL-simple", "BFCL-multiple"]),
        (25, "GPQA", ["GPQA-main"]),
        (57, "MMLU-Pro", ["biology", "physics", "health"]),
        (11, "ContractNLI", ["ContractNLI"]),
        (40, "iSarcasmEval", ["A-En", "C-Ar"]),
        (4, "BANKING77", ["BANKING77"]),
        (20, "BPoMP", ["BPoMP"]),
        (24, "MMLU-not-in-index", ["MMLU"]),  # not_in_index benchmark
    ]
    rows: list[dict] = []
    idx = 0
    for cid, dataset, tracks in specs:
        for tr in tracks:
            for k in range(rows_per_track):
                idx += 1
                rows.append(
                    {
                        "id": f"row_{cid}_{tr}_{k}",
                        "state": f"Sample context for {dataset} {tr} item {k}",
                        "_evaluation": {
                            "run_id": f"{cid}:{dataset}:{tr}:{k}",
                            "catalog_id": cid,
                            "dataset": dataset,
                            "track": tr,
                            "proxy_tokens": 1200 if cid in (1, 11) else 250,
                        },
                    }
                )
    return rows


class TestRepresentativeSubset(unittest.TestCase):
    def test_benchmark_weights_sum_to_one_and_exclude_not_in_index(self) -> None:
        w = compute_benchmark_weights()
        total_w = sum(w.values())
        self.assertAlmostEqual(total_w, sum(DI03_AREA_WEIGHTS.values()), places=5)
        for cid in (6, 10, 24, 26, 27, 34):
            self.assertEqual(w[cid], 0.0)
        # Gold benchmarks inside an area carry 1.2x weight vs non-gold benchmarks
        self.assertAlmostEqual(w[25] / w[30], 1.2, places=6)
        self.assertEqual(sum(len(v) for v in DI03_AREAS.values()), 37)

    def test_stratified_and_neyman_cover_all_strata_without_duplicates(self) -> None:
        rows = _make_synthetic_suite(rows_per_track=25)
        for method in ("stratified", "neyman"):
            sigma = {1: 0.4, 25: 1.5, 57: 1.8, 11: 0.9, 40: 2.0, 4: 0.5, 20: 0.3}
            sub, meta = build_representative_subset(
                rows,
                target_n=120,
                method=method,
                benchmark_sigma=sigma,
                seed=7,
            )
            self.assertEqual(len(sub), 120)
            self.assertEqual(meta["actual_n"], 120)
            self.assertEqual(meta["strata_covered"], meta["total_strata"])
            uids = {r["_evaluation"]["run_id"] for r in sub}
            self.assertEqual(len(uids), 120)
            # Every stratum gets at least 1 row, including `not_in_index` cid=24, which gets exact floor=1
            self.assertEqual(meta["per_catalog_counts"]["24"], 1)

    def test_neyman_shifts_budget_toward_high_sigma_and_cheaper_tokens(self) -> None:
        rows = _make_synthetic_suite(rows_per_track=60)
        summary = analyze_suite_strata(rows)
        q_strat = allocate_strata_counts(summary, target_n=200, method="stratified")
        sigma = {1: 0.1, 25: 3.0, 57: 2.5, 11: 0.2, 40: 2.8, 4: 0.3, 20: 0.1}
        q_ney = allocate_strata_counts(summary, target_n=200, method="neyman", benchmark_sigma=sigma)
        # cid=40 (high sigma=2.8, cheap tokens=250) should receive strictly more rows than under stratified
        ney_40 = sum(v for (cid, _t), v in q_ney.items() if cid == 40)
        strat_40 = sum(v for (cid, _t), v in q_strat.items() if cid == 40)
        self.assertGreater(ney_40, strat_40)

    def test_baseline_quantile_matching_matches_stratum_difficulty(self) -> None:
        # 100 rows in one stratum with 30% accuracy; uniform random draw could drift, quantile draw hits ~0.30 exactly
        rows = [
            {
                "id": f"r_{i}",
                "state": f"state {i}",
                "_evaluation": {"run_id": f"25:GPQA:main:{i}", "catalog_id": 25, "dataset": "GPQA", "track": "main", "proxy_tokens": 200},
            }
            for i in range(100)
        ]
        scores = {f"25:GPQA:main:{i}": (1.0 if i < 30 else 0.0) for i in range(100)}
        sub, _meta = build_representative_subset(
            rows,
            target_n=20,
            method="stratified",
            baseline_row_scores=scores,
            seed=42,
        )
        mean_acc = sum(scores[r["_evaluation"]["run_id"]] for r in sub) / len(sub)
        self.assertAlmostEqual(mean_acc, 0.30, places=5)

    def test_evaluate_proxy_vs_full_computes_rank_bias_and_false_promotions(self) -> None:
        full_scores = {
            "base": {"balanced_skill": 42.96, "areas": {"knowledge": 0.141, "language": 0.454, "retrieval": 0.655, "tools": 0.617, "arts": 0.317}},
            "m1_worse": {"balanced_skill": 42.85, "areas": {"knowledge": 0.140, "language": 0.452, "retrieval": 0.660, "tools": 0.615, "arts": 0.315}},
            "m2_better": {"balanced_skill": 43.10, "areas": {"knowledge": 0.146, "language": 0.458, "retrieval": 0.656, "tools": 0.619, "arts": 0.320}},
            "m3_best": {"balanced_skill": 43.20, "areas": {"knowledge": 0.150, "language": 0.460, "retrieval": 0.658, "tools": 0.621, "arts": 0.322}},
        }
        # Proxy falsely promotes m1_worse (+0.15 vs base while full is -0.11)
        proxy_scores = {
            "base": {"balanced_skill": 42.75, "areas": {"knowledge": 0.199, "language": 0.401, "retrieval": 0.620, "tools": 0.611, "arts": 0.366}},
            "m1_worse": {"balanced_skill": 42.90, "areas": {"knowledge": 0.199, "language": 0.400, "retrieval": 0.635, "tools": 0.611, "arts": 0.366}},
            "m2_better": {"balanced_skill": 43.05, "areas": {"knowledge": 0.205, "language": 0.405, "retrieval": 0.622, "tools": 0.614, "arts": 0.368}},
            "m3_best": {"balanced_skill": 43.25, "areas": {"knowledge": 0.210, "language": 0.408, "retrieval": 0.625, "tools": 0.616, "arts": 0.370}},
        }
        rep = evaluate_proxy_vs_full(proxy_scores, full_scores, baseline_name="base", promo_threshold=0.05)
        self.assertEqual(rep["n_models"], 4)
        self.assertEqual(rep["n_promoted_by_proxy"], 3)
        self.assertEqual(rep["false_promotions"], 1)
        self.assertAlmostEqual(rep["false_promotion_rate"], 1 / 3, places=3)
        self.assertIn("knowledge", rep["areas"])

    def test_stage_proxy_eval_dir_symlinks_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_eval = root / "eval"
            (base_eval / "kit").mkdir(parents=True)
            (base_eval / "kit" / "dummy.py").write_text("# ok\n", encoding="utf-8")
            write_jsonl_gz([{"id": "old"}], base_eval / "fixed-1k.jsonl.gz")

            custom_gz = write_jsonl_gz([{"id": "rep1"}, {"id": "rep2"}], root / "rep-4k.jsonl.gz")
            staged = stage_proxy_eval_dir(base_eval, custom_gz, root / "staged_eval")
            self.assertTrue((staged / "kit" / "dummy.py").is_file())
            with gzip.open(staged / "fixed-1k.jsonl.gz", "rt", encoding="utf-8") as fh:
                loaded = [json.loads(line) for line in fh if line.strip()]
            self.assertEqual([r["id"] for r in loaded], ["rep1", "rep2"])


if __name__ == "__main__":
    unittest.main()
