"""Lightweight zero-torch contract tests for Track 4 `qwen4_50k_kd_wave1` recipe & docs."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path

import yaml

from testforge.training.qwen4_kd_recipe import (
    ARM2G_OMNI_BASELINES,
    HERB150M_PROD_BASELINES,
    estimate_single_gpu_vast_cost,
    validate_qwen4_50k_recipe,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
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
