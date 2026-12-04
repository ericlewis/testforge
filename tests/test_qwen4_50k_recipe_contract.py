"""Lightweight zero-torch contract tests for Track 4 `qwen4_50k_kd_wave1` recipe & docs."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from testforge.eval.eval_firewall import EvalFirewallIndex, bytes_sha256, text_fingerprint  # noqa: E402
from testforge.training.qwen4_kd_recipe import (  # noqa: E402
    ARM2G_OMNI_BASELINES,
    HERB150M_PROD_BASELINES,
    estimate_single_gpu_vast_cost,
    filter_excluded_training_rows,
    validate_qwen4_50k_recipe,
)
from train_herb150m_qwen4_kd import _extract_balanced_skill, run_fixed1k_parity_gate  # noqa: E402

RECIPE_YAML_PATH = REPO_ROOT / "configs" / "recipes" / "qwen4_50k_kd_wave1.yaml"
PLAYBOOK_MD_PATH = REPO_ROOT / "docs" / "QWEN4_50K_KD_RECIPES.md"
DOCS_INDEX_PATH = REPO_ROOT / "docs" / "INDEX.md"


class Qwen450kRecipeContractTests(unittest.TestCase):
    def test_recipe_yaml_passes_all_guardrails(self) -> None:
        recipe = yaml.safe_load(RECIPE_YAML_PATH.read_text(encoding="utf-8"))
        self.assertEqual(validate_qwen4_50k_recipe(recipe), [])

    def test_mutated_guardrail_violations_fail_closed(self) -> None:
        recipe = yaml.safe_load(RECIPE_YAML_PATH.read_text(encoding="utf-8"))

        bad_model = copy.deepcopy(recipe)
        bad_model["tracks"]["herb_150m_text_highk_reasoning"]["notes"] = "compare vs herb-380m"
        self.assertTrue(any("delisted" in e for e in validate_qwen4_50k_recipe(bad_model)))

        bad_cot = copy.deepcopy(recipe)
        bad_cot["teacher_pack"]["brief_cot_policy"]["forbid_cot_trace_in_student_input"] = False
        self.assertTrue(any("forbid_cot_trace_in_student_input" in e for e in validate_qwen4_50k_recipe(bad_cot)))

        bad_gate = copy.deepcopy(recipe)
        bad_gate["tracks"]["herb_150m_text_highk_reasoning"]["parity_gate"]["fixed1k_min_di"] = 41.0
        self.assertTrue(any("fixed1k_min_di" in e for e in validate_qwen4_50k_recipe(bad_gate)))

        bad_cal = copy.deepcopy(recipe)
        bad_cal["tracks"]["eg2_omni_arm2g_vqa_multi_image"]["modality_aware_calibration"]["vision_cal_a"] = [0.1, 0.0, 0.0]
        self.assertTrue(any("vision_cal_a" in e for e in validate_qwen4_50k_recipe(bad_cal)))

    def test_doc_index_and_cost_estimates_match_baselines(self) -> None:
        recipe = yaml.safe_load(RECIPE_YAML_PATH.read_text(encoding="utf-8"))
        doc_txt = PLAYBOOK_MD_PATH.read_text(encoding="utf-8")
        index_txt = DOCS_INDEX_PATH.read_text(encoding="utf-8")

        self.assertIn("QWEN4_50K_KD_RECIPES.md", index_txt)
        self.assertNotIn("herb-380m", doc_txt.lower())
        self.assertIn(str(HERB150M_PROD_BASELINES["official_di03_o1"]), doc_txt)
        self.assertIn(str(HERB150M_PROD_BASELINES["fixed1k_di03_o1"]), doc_txt)
        self.assertIn(f"{ARM2G_OMNI_BASELINES['photo_box_gated_acc50'] * 100:.2f}%", doc_txt)
        self.assertIn(f"{ARM2G_OMNI_BASELINES['audio_sealed_real_acc'] * 100:.2f}%", doc_txt)
        self.assertIn(f"{ARM2G_OMNI_BASELINES['multi_image_box_raw_acc50'] * 100:.2f}%", doc_txt)
        self.assertIn(f"{ARM2G_OMNI_BASELINES['realworld_vqa_real_acc'] * 100:.2f}%", doc_txt)

        est = estimate_single_gpu_vast_cost()
        est_l40 = estimate_single_gpu_vast_cost(omni_gpu_tier="l40s_1x")
        self.assertEqual(
            recipe["single_gpu_vast_estimates"]["herb_150m_recommended"]["estimated_cost_usd"],
            est["herb_150m_run"]["estimated_cost_usd"],
        )
        self.assertEqual(
            recipe["single_gpu_vast_estimates"]["eg2_omni_recommended"]["estimated_cost_usd"],
            est["eg2_omni_arm2g_run"]["estimated_cost_usd"],
        )
        self.assertEqual(
            recipe["single_gpu_vast_estimates"]["eg2_omni_budget_alt"]["estimated_cost_usd"],
            est_l40["eg2_omni_arm2g_run"]["estimated_cost_usd"],
        )

    def test_evaluator_top_level_balanced_skill_and_fail_closed_gate(self) -> None:
        self.assertEqual(_extract_balanced_skill({"balanced_skill": 0.0, "decision_index": 55.0}), 0.0)
        self.assertEqual(_extract_balanced_skill({"decision_index": 43.2}), 43.2)
        self.assertEqual(_extract_balanced_skill({"scores": {"balanced_skill": 42.75}}), 42.75)
        self.assertIsNone(_extract_balanced_skill({"requests": 1000}))

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            model_dir = tmp / "ckpt"
            model_dir.mkdir()

            def _fake_eval_summary(score_payload: dict):
                def _runner(cmd, **kwargs):
                    out_p = Path(cmd[cmd.index("--out-dir") + 1])
                    out_p.mkdir(parents=True, exist_ok=True)
                    (out_p / "summary.json").write_text(json.dumps(score_payload), encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

                return _runner

            with mock.patch("train_herb150m_qwen4_kd.subprocess.run", side_effect=_fake_eval_summary({"mode": "fixed1k", "balanced_skill": 42.95})):
                pass_res = run_fixed1k_parity_gate(
                    model_dir,
                    out_dir=tmp / "eval_pass",
                    eval_dir=tmp,
                    kit_dir=tmp,
                )
            self.assertTrue(pass_res["passes_non_regression"])
            self.assertAlmostEqual(pass_res["measured_fixed1k_di"], 42.95)

            with mock.patch("train_herb150m_qwen4_kd.subprocess.run", side_effect=_fake_eval_summary({"mode": "fixed1k", "balanced_skill": 0.0})):
                zero_res = run_fixed1k_parity_gate(
                    model_dir,
                    out_dir=tmp / "eval_zero",
                    eval_dir=tmp,
                    kit_dir=tmp,
                )
            self.assertFalse(zero_res["passes_non_regression"])
            self.assertEqual(zero_res["measured_fixed1k_di"], 0.0)

            with mock.patch("train_herb150m_qwen4_kd.subprocess.run", side_effect=_fake_eval_summary({"mode": "fixed1k", "requests": 1000})):
                with self.assertRaises(RuntimeError):
                    run_fixed1k_parity_gate(
                        model_dir,
                        out_dir=tmp / "eval_missing_metric",
                        eval_dir=tmp,
                        kit_dir=tmp,
                    )

    def test_filter_excluded_training_rows_and_eval_identity_guardrails(self) -> None:
        sealed_state = {"context": "Unique sealed gate statement that must never enter KD or replay."}
        sealed_img = b"\x89PNG\r\n\x1a\nSEALED_IMG_BYTES_XYZ"
        fw_idx = EvalFirewallIndex(
            case_ids={"sealed_case_007"},
            text_hashes={text_fingerprint(sealed_state)},
            image_hashes={bytes_sha256(sealed_img)},
        )
        rows = [
            {"id": "ok_1", "source": "unit_test", "split": "train", "state": "safe train item"},
            {"id": "ok_2", "source": "chartqa_train", "split": "train", "state": "safe vqa train item"},
            {"id": "drop_src_1", "source": "fixed1k", "split": "train", "state": "leak fixed1k"},
            {"id": "drop_src_2", "source": "sealed_gate", "split": "train", "state": "leak sealed gate"},
            {"id": "drop_src_3", "source": "cert_suite_v2", "split": "train", "state": "leak cert"},
            {"id": "drop_src_4", "source": "polyguard-itw", "split": "train", "state": "blocked dataset"},
            {"id": "drop_split_1", "source": "unit_test", "split": "eval", "state": "eval split leak"},
            {"id": "drop_split_2", "source": "unit_test", "split": "test", "state": "test split leak"},
            {"id": "drop_split_3", "source": "unit_test", "split": "fixed1k", "state": "fixed1k split leak"},
            {"id": "drop_role", "source": "unit_test", "split": "train", "role": "eval_only", "state": "role leak"},
            {"id": "sealed_case_007", "source": "unit_test", "split": "train", "state": "id leak"},
            {"id": "drop_txt_hash", "source": "unit_test", "split": "train", "state": sealed_state},
            {"id": "drop_img_hash", "source": "chartqa_train", "split": "train", "image_bytes": sealed_img},
        ]
        admitted, audit = filter_excluded_training_rows(rows, blocked_eval_index=fw_idx)
        self.assertEqual([r["id"] for r in admitted], ["ok_1", "ok_2"])
        self.assertEqual(audit["admitted"], 2)
        self.assertEqual(audit["dropped"], 11)
        self.assertEqual(
            audit["by_source"]["unit_test"],
            {
                "admitted": 1,
                "dropped": 6,
                "dropped_by_reason": {
                    "blocked_eval_hash": 1,
                    "blocked_eval_id": 1,
                    "blocked_role": 1,
                    "blocked_split": 3,
                },
            },
        )
        self.assertEqual(
            audit["by_source"]["chartqa_train"],
            {"admitted": 1, "dropped": 1, "dropped_by_reason": {"blocked_eval_hash": 1}},
        )
        for bad_src in ("fixed1k", "sealed_gate", "cert_suite_v2", "polyguard-itw"):
            self.assertEqual(audit["by_source"][bad_src]["admitted"], 0)
            self.assertEqual(audit["by_source"][bad_src]["dropped"], 1)
