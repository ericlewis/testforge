"""Lightweight zero-torch contract tests for Track 4 `qwen4_50k_kd_wave1` recipe & docs."""

from __future__ import annotations

import copy
import gzip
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
    build_holdout_identity_probe,
    build_mandatory_holdout_probe_from_args,
    build_preflight_audit_report,
    estimate_single_gpu_vast_cost,
    file_sha256,
    filter_excluded_training_rows,
    validate_qwen4_50k_recipe,
)
from train_herb150m_qwen4_kd import (  # noqa: E402
    _extract_balanced_skill,
    build_arg_parser as build_herb150m_arg_parser,
    run_fixed1k_parity_gate,
)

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
                "admitted_before_cap": 1,
                "admitted_after_cap": 1,
                "admitted": 1,
                "dropped_by_cap": 0,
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
            {
                "admitted_before_cap": 1,
                "admitted_after_cap": 1,
                "admitted": 1,
                "dropped_by_cap": 0,
                "dropped": 1,
                "dropped_by_reason": {"blocked_eval_hash": 1},
            },
        )
        for bad_src in ("fixed1k", "sealed_gate", "cert_suite_v2", "polyguard-itw"):
            self.assertEqual(audit["by_source"][bad_src]["admitted"], 0)
            self.assertEqual(audit["by_source"][bad_src]["dropped"], 1)

    def test_jsonl_gz_canonical_nested_identities_path_image_and_capping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fx_gz = tmp / "fixed-1k.jsonl.gz"
            img_path = tmp / "sealed_scene.png"
            sealed_img_bytes = b"\x89PNG\r\n\x1a\nCANONICAL_SEALED_SCENE_PNG_123"
            img_path.write_bytes(sealed_img_bytes)

            holdout_rows = [
                {
                    "id": "fx1k_0",
                    "state": {"zeta": 2, "alpha": "Exact holdout canonical text payload"},
                    "questions": {
                        "q0": {
                            "type": "choice",
                            "instructions": "Select exact sealed answer.",
                            "criteria": {"A": "One", "B": "Two"},
                        }
                    },
                },
                {
                    "id": "fx1k_img_0",
                    "state": "Visual holdout scene description",
                    "question": "What object is centered?",
                    "image_path": str(img_path),
                },
            ]
            with gzip.open(fx_gz, "wt", encoding="utf-8") as fh:
                for r in holdout_rows:
                    fh.write(json.dumps(r) + "\n")

            probe = build_holdout_identity_probe({"fixed1k": fx_gz})
            self.assertIsNotNone(probe)
            assert probe is not None
            self.assertGreater(probe["registries"]["fixed1k"]["total_identities_added"], 0)

            bad_ext = tmp / "bad_manifest.txt"
            bad_ext.write_text("dummy\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                build_holdout_identity_probe({"bad": bad_ext})

            empty_gz = tmp / "empty_manifest.jsonl.gz"
            with gzip.open(empty_gz, "wt", encoding="utf-8") as fh:
                fh.write("")
            with self.assertRaises(ValueError):
                build_holdout_identity_probe({"empty": empty_gz})

            with self.assertRaises(FileNotFoundError):
                build_holdout_identity_probe({"missing": tmp / "nonexistent.jsonl.gz"})

            # Default entry-point args MUST resolve real configured holdout paths (never silent probe=None)
            default_args = build_herb150m_arg_parser().parse_args([])
            self.assertEqual(default_args.eval_firewall.name, "eval_firewall_v1.json")
            self.assertEqual(default_args.fixed1k.name, "fixed-1k.jsonl.gz")
            self.assertEqual(default_args.sealed_gate.name, "sealed_gate.jsonl")
            import testforge.training.qwen4_kd_recipe as q4r

            with mock.patch.dict(
                q4r.DEFAULT_HOLDOUT_MANIFEST_PATHS,
                {
                    "eval_firewall": tmp / "missing_fw.json",
                    "fixed1k": tmp / "missing_fx.jsonl.gz",
                    "sealed_gate": tmp / "missing_sg.jsonl",
                    "cert_suite_v2_needle_32k": tmp / "missing_cert.jsonl",
                },
            ):
                missing_default_args = build_herb150m_arg_parser().parse_args([])
                with self.assertRaises(FileNotFoundError):
                    build_mandatory_holdout_probe_from_args(missing_default_args)

            # Equivalent/changed-ID nested state+questions row + embedded image matching path-backed holdout image
            embedded_dup_path_row = {
                "id": "changed_id_vqa",
                "source": "vqa_clean",
                "split": "train",
                "image_bytes": sealed_img_bytes,
                "state": "safe vqa prompt",
            }
            path_from_other_dir = tmp / "copied_scene.png"
            path_from_other_dir.write_bytes(sealed_img_bytes)
            cand_rows = [
                {
                    "id": "rebranded_id_999",
                    "source": "src_a",
                    "split": "train",
                    "state": '{"alpha": "Exact holdout canonical text payload", "zeta": 2}',
                    "questions": json.dumps(
                        {"q_alt": {"type": "choice", "instructions": "Select  exact   sealed answer.", "criteria": {"B": "Two", "A": "One"}}}
                    ),
                },
                embedded_dup_path_row,
                {
                    "id": "changed_id_path_vqa",
                    "source": "vqa_clean",
                    "split": "train",
                    "image_path": str(path_from_other_dir),
                    "state": "other clean text",
                },
                {"id": "ok_a1", "source": "src_a", "split": "train", "state": "safe train row a1"},
                {"id": "ok_a2", "source": "src_a", "split": "train", "state": "safe train row a2"},
                {"id": "ok_b1", "source": "src_b", "split": "train", "state": "safe train row b1"},
                {"id": "ok_b2", "source": "src_b", "split": "train", "state": "safe train row b2"},
            ]
            admitted, audit = filter_excluded_training_rows(cand_rows, blocked_eval_index=probe, max_rows=2, seed=42)
            self.assertEqual(len(admitted), 2)
            self.assertEqual(audit["dropped"], 3)
            self.assertEqual(audit["admitted_before_cap"], 4)
            self.assertEqual(audit["admitted_after_cap"], 2)
            self.assertEqual(audit["dropped_by_cap"], 2)
            self.assertEqual(sum(audit["admitted_before_cap_by_source"].values()), 4)
            self.assertEqual(sum(audit["admitted_after_cap_by_source"].values()), 2)
            self.assertEqual(sum(audit["dropped_by_cap_by_source"].values()), 2)
            self.assertEqual(audit["by_source"]["src_a"]["dropped"], 1)
            self.assertEqual(audit["by_source"]["vqa_clean"]["dropped"], 2)

            # Release-gate preflight report contract: pinned sha256 registry_digests + fail-closed gate_pass
            cand_file = tmp / "cand.jsonl"
            cand_file.write_text('{"id":"ok"}\n', encoding="utf-8")
            pass_rep = build_preflight_audit_report(
                entry_point="unit_test",
                input_files=[cand_file],
                firewall_registries=probe["registries"],
                stream_audits={"kd": audit},
            )
            self.assertTrue(pass_rep["gate_pass"])
            self.assertEqual(pass_rep["gate_failure_reasons"], [])
            fx_digest = file_sha256(fx_gz)
            self.assertEqual(len(fx_digest), 64)
            self.assertEqual(pass_rep["registry_digests"]["fixed1k"], fx_digest)
            self.assertEqual(pass_rep["firewall_registries"]["fixed1k"]["sha256"], fx_digest)
            self.assertEqual(pass_rep["input_files_sha256"][str(cand_file)], file_sha256(cand_file))

            unprotected_rep = build_preflight_audit_report(
                entry_point="unit_test",
                input_files=[cand_file],
                firewall_registries={"unprotected_override": True},
                stream_audits={"kd": audit},
                allow_unprotected_no_firewall=True,
            )
            self.assertFalse(unprotected_rep["gate_pass"])
            self.assertIn("unprotected_no_firewall_override_forbidden", unprotected_rep["gate_failure_reasons"])

            missing_sha_rep = build_preflight_audit_report(
                entry_point="unit_test",
                input_files=[cand_file],
                firewall_registries={"fixed1k": {"total_identities_added": 5}},
                stream_audits={"kd": audit},
            )
            self.assertFalse(missing_sha_rep["gate_pass"])
            self.assertIn("fixed1k:missing_or_invalid_sha256", missing_sha_rep["gate_failure_reasons"])
