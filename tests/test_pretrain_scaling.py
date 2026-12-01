"""Unit tests for System One pretraining scaling laws, topology, streaming, and proxy calibration."""

from __future__ import annotations

import math
import unittest

from testforge.training.pretrain_scaling import (
    HARDWARE_PROFILES,
    HERB_FOUNDATION_TIERS,
    ChinchillaPowerLaw,
    build_spark_proxy_ladder_spec,
    compare_chinchilla_vs_overtrained,
    fit_chinchilla_power_law,
    fit_loss_to_di03_bridge,
    plan_budget_tier_allocation,
    plan_checkpoint_streaming,
    plan_distributed_topology,
    predict_di03_from_proxy,
    summarize_tier_table,
    to_json_summary,
)


class TestPretrainScaling(unittest.TestCase):
    def test_locked_tier_parameter_counts_match_architecture_spec(self) -> None:
        expected_bb_millions = {
            "herb_50m_proxy": 56.64,
            "herb_150m": 151.03,
            "herb_380m": 377.54,
            "herb_500m": 499.45,
        }
        for name, exp_m in expected_bb_millions.items():
            counts = HERB_FOUNDATION_TIERS[name].parameter_counts()
            got_m = round(counts["backbone_params"] / 1e6, 2)
            self.assertEqual(got_m, exp_m, f"Mismatch for {name}: got {got_m}M vs {exp_m}M")
            self.assertGreater(counts["total_params"], counts["backbone_params"])

    def test_hybrid_attention_flops_and_activation_checkpointing_ratio(self) -> None:
        tier = HERB_FOUNDATION_TIERS["herb_380m"]
        flops_std = tier.training_flops_per_token(seq_len=4096, activation_checkpointing=False)
        flops_ckpt = tier.training_flops_per_token(seq_len=4096, activation_checkpointing=True)
        self.assertAlmostEqual(flops_ckpt / flops_std, 4.0 / 3.0, places=6)

        flops_32k = tier.training_flops_per_token(seq_len=32768, activation_checkpointing=False)
        self.assertGreater(flops_32k, flops_std)

    def test_chinchilla_optimal_and_overtraining_monotonicity(self) -> None:
        law = ChinchillaPowerLaw()
        budget_flops = 6.0 * 327_210_000.0 * 20.0 * 327_210_000.0
        opt = law.chinchilla_optimal_allocation(budget_flops)
        self.assertAlmostEqual(
            6.0 * opt["optimal_params"] * opt["optimal_tokens"] / budget_flops,
            1.0,
            places=6,
        )
        self.assertGreater(opt["tokens_per_param"], 5.0)
        self.assertLess(opt["tokens_per_param"], 40.0)

        rows = compare_chinchilla_vs_overtrained(HERB_FOUNDATION_TIERS["herb_380m"], law=law)
        losses = [r["predicted_loss"] for r in rows]
        self.assertEqual(losses, sorted(losses, reverse=True))
        self.assertEqual(rows[0]["regime"], "chinchilla_optimal")
        self.assertEqual(rows[-1]["regime"], "inference_amortized_overtrained")

    def test_fit_chinchilla_power_law_recovers_synthetic_curve(self) -> None:
        true_law = ChinchillaPowerLaw(irreducible=1.50, a_coef=300.0, alpha=0.34, b_coef=350.0, beta=0.28)
        obs = []
        for n in (3.0e7, 1.1e8, 3.3e8):
            for d in (1.0e9, 5.0e9, 2.0e10):
                obs.append((n, d, true_law.predict_loss(n, d)))
        fitted = fit_chinchilla_power_law(obs)
        for n, d, y in obs:
            pred = fitted.predict_loss(n, d)
            self.assertLess(abs(pred - y), 0.02)

    def test_distributed_topology_selects_ddp_vs_fsdp2_appropriately(self) -> None:
        # 380M at 4k on 8x RTX PRO 6000 (96 GB) fits comfortably in DDP
        ddp_plan = plan_distributed_topology(
            HERB_FOUNDATION_TIERS["herb_380m"],
            HARDWARE_PROFILES["rtx_pro_6000_8x"],
            num_gpus=8,
            seq_len=4096,
            micro_batch_seqs=8,
        )
        self.assertEqual(ddp_plan["recommended_strategy"], "ddp")
        self.assertTrue(ddp_plan["fits_in_vram"])
        self.assertGreater(ddp_plan["tokens_per_sec"], 100_000.0)

        # 500M at 16k on 8x L40S (48 GB) with micro_batch=4 no-ckpt pressures DDP -> triggers FSDP2
        fsdp_plan = plan_distributed_topology(
            HERB_FOUNDATION_TIERS["herb_500m"],
            HARDWARE_PROFILES["l40s_8x"],
            num_gpus=8,
            seq_len=16384,
            micro_batch_seqs=4,
            activation_checkpointing=False,
        )
        self.assertEqual(fsdp_plan["recommended_strategy"], "fsdp2_zero2")
        self.assertLess(
            fsdp_plan["fsdp2_memory"]["static_gb"],
            fsdp_plan["ddp_memory"]["static_gb"],
        )

    def test_checkpoint_streaming_enforces_no_hub_nat_and_shm_budget(self) -> None:
        stream = plan_checkpoint_streaming(
            HERB_FOUNDATION_TIERS["herb_380m"],
            dph_usd=12.80,
            tokens_per_sec=900_000.0,
            checkpoint_interval_steps=1000,
            shm_budget_gb=128.0,
            dataset_stage_gb=48.0,
        )
        self.assertFalse(stream["relay_via_testforge_hub"])
        self.assertTrue(stream["shm_fits"])
        self.assertIn("sync_bucket_to_r2.py", stream["r2_mirror_cmd"])
        self.assertLess(stream["upload_duty_pct"], 100.0)

    def test_budget_tiers_250_1000_5000_scale_monotonically(self) -> None:
        allocs = [
            plan_budget_tier_allocation(
                b,
                tier=HERB_FOUNDATION_TIERS["herb_380m"],
                gpu=HARDWARE_PROFILES["rtx_pro_6000_8x"],
                dph_usd=12.80,
            )
            for b in (250.0, 1000.0, 5000.0)
        ]
        self.assertTrue(allocs[0]["total_tokens_b"] < allocs[1]["total_tokens_b"] < allocs[2]["total_tokens_b"])
        self.assertTrue(
            allocs[0]["predicted_pretrain_loss"]
            > allocs[1]["predicted_pretrain_loss"]
            > allocs[2]["predicted_pretrain_loss"]
        )
        for a in allocs:
            self.assertAlmostEqual(a["train_budget_usd"] + a["eval_and_ckpt_reserve_usd"], a["budget_usd"], places=2)

    def test_proxy_loss_to_di03_bridge_and_spark_ladder(self) -> None:
        pts = [(2.60, 26.0), (2.25, 34.5), (1.95, 42.8), (1.72, 50.4)]
        bridge = fit_loss_to_di03_bridge(pts)
        self.assertLess(bridge["slope"], 0.0)
        self.assertGreater(bridge["r2"], 0.95)
        self.assertLess(bridge["spearman_rho"], -0.99)

        pred_50 = predict_di03_from_proxy(bridge, 1.72)
        self.assertGreater(pred_50, 48.0)
        self.assertLessEqual(pred_50, 100.0)
        self.assertEqual(predict_di03_from_proxy(bridge, 100.0), 0.0)

        ladder = build_spark_proxy_ladder_spec()
        self.assertEqual(len(ladder), 4)
        self.assertTrue(all(r["cost_usd_hr"] == 0.0 for r in ladder))

    def test_summary_helpers_return_consistent_tiers(self) -> None:
        table = summarize_tier_table()
        self.assertEqual([r["tier"] for r in table], ["herb_50m_proxy", "herb_150m", "herb_380m", "herb_500m"])
        summary = to_json_summary()
        self.assertIn("$1000", summary["sample_8x_rtx_pro_6000_budget_matrix"])


if __name__ == "__main__":
    unittest.main()
