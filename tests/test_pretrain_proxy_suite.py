"""Unit & integration tests for the DGX Spark Pretraining Proxy Eval & IsoFLOP Suite."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

try:
    import pytest
except ImportError:  # pragma: no cover - allow running on Spark venvs without pytest
    class _PytestStub:
        class mark:
            @staticmethod
            def skipif(cond, reason=""):
                def _dec(fn):
                    return fn
                return _dec
    pytest = _PytestStub()  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from testforge.eval.pretrain_proxy_suite import (  # noqa: E402
    PROXY_TIERS,
    ProxyIsoFLOPProbeModel,
    audit_candidate_mixture,
    build_empirical_calibration_bridge,
    build_proxy_param_groups,
    build_proxy_router_cases,
    estimate_tier_param_counts,
    evaluate_di_fixed1k_proxy,
    evaluate_downstream_proxy_battery,
    fit_isoflop_scaling_law,
    make_mlm_and_span_corrupt_batch,
    predict_di_from_proxy_metrics,
    rank_candidate_mixtures,
    run_isoflop_probe,
)
from testforge.eval.span_eval_bench import resolve_target_text  # noqa: E402
from testforge.training.losses import audit_zero_wd_names  # noqa: E402


def test_foundation_tier_param_counts_match_blueprint():
    for name, spec in PROXY_TIERS.items():
        est = estimate_tier_param_counts(spec)
        bb_m = round(est["backbone_params"] / 1e6, 2)
        tot_m = round(est["total_params"] / 1e6, 2)
        assert abs(bb_m - spec.expected_backbone_m) <= 0.05, f"{name} bb={bb_m} vs {spec.expected_backbone_m}"
        assert abs(tot_m - spec.expected_total_m) <= 0.10, f"{name} tot={tot_m} vs {spec.expected_total_m}"

    # Verify instantiated PyTorch module matches analytical backbone count for 50M proxy tier
    if torch is not None:
        model = ProxyIsoFLOPProbeModel(PROXY_TIERS["herb_50m_proxy"])
        actual_bb = sum(p.numel() for p in model.backbone.parameters())
        est_50m = estimate_tier_param_counts(PROXY_TIERS["herb_50m_proxy"])
        assert actual_bb == est_50m["backbone_params"]
        assert model.head.rank_gate.ndim == 0
        groups = build_proxy_param_groups(model)
        assert audit_zero_wd_names(groups) == []


@pytest.mark.skipif(torch is None, reason="PyTorch required for forward/backward probe test")
def test_mlm_span_corrupt_and_cpu_isoflop_probe_step():
    ids = torch.randint(50, 49000, (2, 32), dtype=torch.long)
    mlm_x, mlm_y = make_mlm_and_span_corrupt_batch(ids, span_corrupt=False, seed=1)
    sp_x, sp_y = make_mlm_and_span_corrupt_batch(ids, span_corrupt=True, seed=1)
    assert (mlm_y != -100).sum() > 0
    assert (sp_y != -100).sum() > 0
    assert (mlm_x != ids).any() and (sp_x != ids).any()

    # Tiny override tier via 50M proxy with short seq_len for sub-second CPU test
    res = run_isoflop_probe(
        "herb_50m_proxy",
        steps=3,
        warmup_steps=1,
        batch_size=2,
        seq_len=64,
        use_bf16=False,
        device="cpu",
    )
    assert res["zero_wd_violations"] == 0
    assert res["tokens_processed"] == 3 * 2 * 2 * 64
    assert res["val_mlm_loss"] > 0.0
    assert res["val_span_corrupt_loss"] > 0.0
    assert res["val_sys1_loss"] > 0.0


def test_isoflop_scaling_fit_monotonicity():
    points = [
        {"params": 56.64e6, "tokens": 1.0e9, "loss": 2.52},
        {"params": 151.03e6, "tokens": 3.0e9, "loss": 2.11},
        {"params": 377.54e6, "tokens": 7.5e9, "loss": 1.82},
        {"params": 151.03e6, "tokens": 15.0e9, "loss": 1.93},
    ]
    fit = fit_isoflop_scaling_law(points)
    assert fit["fit"]["rmse"] < 0.15
    envs = fit["isoflop_envelopes"]
    assert len(envs) == 4
    # Larger compute budgets must achieve strictly lower predicted optimal loss
    losses = [e["optimal_predicted_loss"] for e in envs]
    assert losses == sorted(losses, reverse=True)


def test_mixture_firewall_and_cluster_g_anti_collapse_gates():
    good_comm = {
        "name": "commercial_clean_broad_v1",
        "license_tier": "commercial_clean",
        "shards": [
            {"id": "fw", "rel_path": "pretrain/fineweb.parquet", "weight": 0.45, "is_broad_domain": True, "domains": ["knowledge", "language", "science"], "license_tier": "commercial_clean"},
            {"id": "cl", "rel_path": "stage2_ready/clairic.parquet", "weight": 0.30, "is_broad_domain": True, "domains": ["qa", "tools"], "license_tier": "commercial_clean"},
            {"id": "eo", "rel_path": "data_packs/entity_other_v1/train.jsonl", "weight": 0.25, "protected_replay": True, "license_tier": "commercial_clean"},
        ],
    }
    assert audit_candidate_mixture(good_comm)["passed"] is True

    # Cluster G failure #1: flat sqrt(N) over 48 micro-shards drowns broad core
    diluted = {
        "name": "flat_sqrtN_micro_diluted",
        "license_tier": "all",
        "shards": [
            {"id": "s1", "rel_path": "stage1/v19.parquet", "weight": 0.25, "is_broad_domain": True, "domains": ["knowledge", "language", "tools", "arts"]},
            *[{"id": f"m{i}", "rel_path": f"stage3_ready/m{i}.parquet", "weight": 0.75 / 40.0} for i in range(40)],
        ],
    }
    res_dil = audit_candidate_mixture(diluted)
    assert res_dil["passed"] is False
    assert "micro_shard_dilution" in res_dil["failure_modes"]

    # Cluster G failure #2: narrow commercial_clean synthetic templates collapse arcC=0
    narrow = {
        "name": "narrow_commercial_template",
        "license_tier": "commercial_clean",
        "shards": [
            {"id": "eo", "rel_path": "data_packs/entity_other_v1/train.jsonl", "weight": 0.5, "license_tier": "commercial_clean"},
            {"id": "neg", "rel_path": "stage3_ready/negation_noul_v1.parquet", "weight": 0.5, "license_tier": "commercial_clean"},
        ],
    }
    res_nar = audit_candidate_mixture(narrow)
    assert res_nar["passed"] is False
    assert "narrow_template_collapse" in res_nar["failure_modes"]

    # Firewall violation: tainted cluster_e shard
    tainted = {
        "name": "tainted",
        "license_tier": "all",
        "shards": [
            {"id": "s1", "rel_path": "stage1/v19.parquet", "weight": 0.7, "is_broad_domain": True, "domains": ["a", "b", "c", "d"]},
            {"id": "bad", "rel_path": "data_packs/vela3_gold_gated_32k_cluster_e.parquet", "weight": 0.3},
        ],
    }
    res_bad = audit_candidate_mixture(tainted)
    assert res_bad["passed"] is False
    assert "eval_firewall_violation" in res_bad["failure_modes"]


def test_downstream_proxy_battery_oracle_and_collapse_detection():
    def _oracle(suite, items):
        out = {}
        if suite == "di_fixed1k":
            for r in items:
                rid = str(r["_evaluation"]["run_id"])
                gold = r["expected"]["q"]["label"]
                out[rid] = {"answers": {"q": {"choice": gold, "probabilities": {gold: 0.95}}}}
        elif suite == "router":
            for c in items:
                out[c["case_id"]] = {"pred": c["gold"]}
        elif suite == "span":
            for c in items:
                txt = resolve_target_text(c["state"], c["target"])
                out[c["case_id"]] = {
                    "case_id": c["case_id"],
                    "target_char_len": len(txt),
                    "present_prob": 0.98 if c["present"] else 0.02,
                    "spans": [{**sp, "confidence": 0.96} for sp in c["gold_spans"]],
                }
        elif suite == "negation":
            for r in items:
                v = float(json.loads(r["gold"])["q"]["noul"]) >= 0.5
                out[r["id"]] = {"type": "noul", "value": v, "probabilities": {"true": 0.9 if v else 0.1, "false": 0.1 if v else 0.9}}
        elif suite == "entity_other":
            for c in items:
                g = c["gold_label"]
                out[c["id"]] = {"choice": g, "probabilities": {opt: (0.95 if opt == g else 0.025) for opt in c["options"]}}
        return out

    battery = evaluate_downstream_proxy_battery(_oracle)
    assert battery["di_fixed1k"]["balanced_skill"] == 100.0
    assert battery["di_fixed1k"]["anti_collapse_pass"] is True
    assert battery["router"]["macro_accuracy"] == 1.0
    assert battery["span"]["exact_f1"] == 1.0
    assert battery["negation"]["overall_acc"] == 1.0
    assert battery["entity_other"]["accuracy"] == 1.0
    assert battery["composite_downstream_score"] == 100.0

    # Verify anti-collapse flag triggers when ARC-C == 0 (also tests str/None expected schema)
    di_rows = [
        {"_evaluation": {"run_id": "27:0", "catalog_id": 27}, "expected": {"q": "a", "skip": None}},
        {"_evaluation": {"run_id": "1:0", "catalog_id": 1}, "expected": {"q": {"label": "a"}}},
    ]
    bad_preds = {
        "27:0": {"answers": {"q": {"choice": "wrong"}}},
        "1:0": {"answers": {"q": {"choice": "wrong"}}},
    }
    bad_di = evaluate_di_fixed1k_proxy(bad_preds, di_rows)
    assert bad_di["arcC"] == 0.0
    assert bad_di["anti_collapse_pass"] is False


def test_empirical_calibration_bridge_and_mixture_ranking():
    obs = [
        {"run_id": "r1", "di_fixed1k": 41.75, "train_loss": 0.85, "perm_kl": 0.042, "broad_coverage_score": 0.85},
        {"run_id": "r2", "di_fixed1k": 36.19, "train_loss": 1.12, "perm_kl": 0.048, "broad_coverage_score": 0.72},
        {"run_id": "r3", "di_fixed1k": 35.15, "train_loss": 1.10, "perm_kl": 0.071, "broad_coverage_score": 0.72},
        {"run_id": "r4", "di_fixed1k": 11.33, "train_loss": 0.22, "perm_kl": 0.055, "broad_coverage_score": 0.15},
    ]
    bridge = build_empirical_calibration_bridge(obs)
    assert bridge["spearman_rho"] >= 0.8
    pred_good = predict_di_from_proxy_metrics(bridge, broad_coverage_score=0.78, proxy_sys1_loss=0.90)
    pred_bad = predict_di_from_proxy_metrics(bridge, broad_coverage_score=0.15, proxy_sys1_loss=0.22)
    assert pred_good > pred_bad + 15.0

    # End-to-end local-verify CLI smoke test (offline, no FUSE dependency)
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "bench_pretrain_proxy_spark.py"),
            "--mode",
            "local-verify",
            "--bucket-root",
            str(repo_root / "_nonexistent_bucket"),
        ],
        cwd=str(repo_root),
        env={"PYTHONPATH": str(repo_root / "src"), "HOME": str(Path.home()), "PATH": ""},
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["candidate_mixture_ranking"][0]["verdict"] == "GO"
    assert payload["candidate_mixture_ranking"][-1]["verdict"] == "REJECT"
