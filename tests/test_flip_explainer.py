"""HER-57 Level 1 Mechanistic Flip Explainer & HER-58 Pre-Inheritance Acceptance Tests."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import explain_flip_diff as cli_mod  # noqa: E402
from testforge.diagnostics.flip_explainer import (  # noqa: E402
    FLIP_CAUSES,
    SCHEMA_VERSION,
    VERIFICATION_STATUSES,
    CallableDecisionHeadBackend,
    HerbEG2MechanisticBackend,
    LayerOutputSnapshot,
    ModelTraceOutput,
    compute_image_pixel_sha256,
    explain_flip_diff,
    preprocess_visual_replay_images,
    scalar_to_utf16_offset,
)


def _layer_trace_for_margin(final_margin: float, *, diverge_at: int = 14) -> list[LayerOutputSnapshot]:
    layers: list[LayerOutputSnapshot] = []
    for li in range(24):
        frac = 0.0 if li < diverge_at else (li - diverge_at + 1) / float(24 - diverge_at)
        margin_l = 0.25 + (final_margin - 0.25) * frac
        logits = {"approve": margin_l, "deny": 0.0, "escalate": -1.5}
        h_vec = [1.0, 0.2 + 0.9 * frac if final_margin < 0 else 0.2]
        layers.append(LayerOutputSnapshot(layer=li, logits_by_id=logits, hidden_vec=h_vec))
    return layers


class FlipExplainerAcceptanceTests(unittest.TestCase):
    def test_true_semantic_edit_with_non_bmp_utf16_offsets_and_24_layer_trace(self) -> None:
        # Non-BMP emoji before edited clause tests UTF-16 surrogate pair (+1 vs scalar offset)
        baseline = {
            "state": {
                "source": "Refunds are issued within 14 business days.",
                "claim": "👋 Contact Maya Lin — refunds arrive in 14 days.",
            },
            "questions": {
                "route_decision": {
                    "type": "choice",
                    "instructions": "Does the claim comply with policy?",
                    "criteria": {
                        "approve": "Complies with refund policy.",
                        "deny": "Violates refund policy.",
                        "escalate": "Needs manual legal review.",
                    },
                }
            },
        }
        perturbed = copy.deepcopy(baseline)
        perturbed["state"]["claim"] = "👋 Contact Maya Lin — refunds arrive in 90 days."

        def _semantic_head(
            payload: Mapping[str, Any],
            *,
            qid: str,
            primitive: str,
            capture_layers: bool = True,
        ) -> ModelTraceOutput:
            claim = str((payload.get("state") or {}).get("claim", ""))
            violates = "90 days" in claim
            logits = (
                {"approve": -0.49, "deny": 2.61, "escalate": -0.93}
                if violates
                else {"approve": 2.84, "deny": -0.57, "escalate": -0.69}
            )
            layers = _layer_trace_for_margin(-3.10 if violates else 3.41, diverge_at=14) if capture_layers else []
            return ModelTraceOutput(logits_by_id=logits, layer_outputs=layers)

        backend = CallableDecisionHeadBackend(_semantic_head, model_name="herb-semantic-24l")

        # 1) Diagnostic-only pass (run_causal_replay=False -> observed_input_edit)
        diag_only = explain_flip_diff(
            baseline,
            perturbed,
            backend=backend,
            qid="route_decision",
            primitive="choice",
            run_causal_replay=False,
        )
        self.assertEqual(diag_only["schema_version"], SCHEMA_VERSION)
        self.assertEqual(diag_only["verification_status"], "observed_input_edit")
        self.assertIsNone(diag_only["causal_verification"])
        self.assertFalse(diag_only["diagnostic_nomination"]["causal_by_construction"])

        # 2) Full CausalVerificationReplay pass -> model_sensitivity_verified
        receipt = explain_flip_diff(
            baseline,
            perturbed,
            backend=backend,
            qid="route_decision",
            primitive="choice",
            run_causal_replay=True,
        )
        self.assertEqual(receipt["primitive"], "choice")
        self.assertTrue(receipt["flipped"])
        self.assertEqual(receipt["baseline"]["decision"], "approve")
        self.assertEqual(receipt["perturbed"]["decision"], "deny")
        self.assertEqual(len(receipt["layer_logit_trace"]), 24)
        self.assertEqual(receipt["divergence_layer"], 18)
        self.assertEqual(receipt["sign_flip_layer"], 14)
        self.assertGreaterEqual(receipt["max_delta_layer"], 14)

        # Verify exact Unicode scalar + UTF-16 offset alignment across non-BMP '👋'
        self.assertGreaterEqual(len(receipt["token_deltas"]), 1)
        top_tok = receipt["token_deltas"][0]
        raw_claim = perturbed["state"]["claim"]
        self.assertEqual(top_tok["source_side"], "perturbed")
        self.assertEqual(raw_claim[top_tok["start"] : top_tok["end"]], top_tok["text"])
        self.assertIn("90", top_tok["text"])
        self.assertEqual(top_tok["utf16_start"], top_tok["start"] + 1)
        self.assertEqual(top_tok["utf16_end"], top_tok["end"] + 1)
        self.assertEqual(top_tok["utf16_start"], scalar_to_utf16_offset(raw_claim, top_tok["start"]))

        # Verify full CausalVerificationReplay + semantic_id alignment
        self.assertEqual(receipt["verification_status"], "model_sensitivity_verified")
        self.assertEqual(receipt["cause"], "decisive_evidence")
        cv = receipt["causal_verification"]
        self.assertIsNotNone(cv)
        self.assertEqual(cv["decision_head_id"], "route_decision:choice")
        self.assertEqual(cv["control_kind"], "heuristic_surface_control")
        self.assertFalse(cv["control_validated_semantic"])
        self.assertTrue(cv["verified_head_transfer"])
        self.assertTrue(cv["reproduces_flip"])
        self.assertTrue(cv["reverses_flip"])
        self.assertGreater(cv["specificity_margin"], 0.70)

        sem = cv["semantic_prob_deltas"]
        self.assertEqual(set(sem.keys()), {"approve", "deny", "escalate"})
        self.assertLess(sem["approve"]["delta_p_edit"], -0.70)
        self.assertGreater(sem["deny"]["delta_p_edit"], 0.70)
        self.assertAlmostEqual(sem["approve"]["delta_p_matched_control"], 0.0, places=5)
        self.assertTrue(sem["approve"]["reverses_flip"])

    def test_order_sham_rejected_as_cause_unverified_with_semantic_alignment(self) -> None:
        baseline = {
            "state": {"claim": "Refund issued in 10 business days."},
            "questions": {
                "route_decision": {
                    "type": "choice",
                    "instructions": "Evaluate compliance.",
                    "criteria": {
                        "approve": "Complies with 14-day policy.",
                        "deny": "Violates 14-day policy.",
                    },
                }
            },
        }
        perturbed = {
            "state": {"claim": "Refund issued in 10 business days."},
            "questions": {
                "route_decision": {
                    "type": "choice",
                    "instructions": "Evaluate compliance.",
                    # Identical semantic options, purely swapped order
                    "criteria": {
                        "deny": "Violates 14-day policy.",
                        "approve": "Complies with 14-day policy.",
                    },
                }
            },
        }

        def _slot_biased_head(
            payload: Mapping[str, Any],
            *,
            qid: str,
            primitive: str,
            capture_layers: bool = True,
        ) -> ModelTraceOutput:
            # Simulates positional order bias: slot 0 always receives higher logit
            crit = payload["questions"][qid]["criteria"]
            keys = list(crit.keys())
            logits = {keys[0]: 2.4, keys[1]: -0.9}
            return ModelTraceOutput(logits_by_id=logits)

        receipt = explain_flip_diff(
            baseline,
            perturbed,
            backend=CallableDecisionHeadBackend(_slot_biased_head, model_name="herb-slot-biased"),
            qid="route_decision",
            primitive="choice",
            run_causal_replay=True,
        )
        self.assertTrue(receipt["flipped"])
        self.assertEqual(receipt["baseline"]["decision"], "approve")
        self.assertEqual(receipt["perturbed"]["decision"], "deny")
        self.assertEqual(receipt["cause"], "option_order_bias")
        self.assertEqual(receipt["verification_status"], "cause_unverified")
        cv = receipt["causal_verification"]
        self.assertFalse(cv["verified_head_transfer"])
        self.assertIn("order_sham_non_causal", cv["failure_reasons"])
        self.assertEqual(set(cv["semantic_prob_deltas"].keys()), {"approve", "deny"})

    def test_label_sham_rejected_as_cause_unverified_with_semantic_id_mapping(self) -> None:
        baseline = {
            "state": {"claim": "Receipt attached for $45 hotel charge."},
            "questions": {
                "expense_gate": {
                    "type": "choice",
                    "instructions": "Classify expense eligibility.",
                    "criteria": {
                        "A": "Eligible hotel lodging charge.",
                        "B": "Ineligible alcohol or gift card.",
                    },
                }
            },
        }
        perturbed = {
            "state": {"claim": "Receipt attached for $45 hotel charge."},
            "questions": {
                "expense_gate": {
                    "type": "choice",
                    "instructions": "Classify expense eligibility.",
                    # Sham label rename with identical option meanings
                    "criteria": {
                        "opt_alpha": "Eligible hotel lodging charge.",
                        "opt_beta": "Ineligible alcohol or gift card.",
                    },
                }
            },
        }

        def _label_prior_biased_head(
            payload: Mapping[str, Any],
            *,
            qid: str,
            primitive: str,
            capture_layers: bool = True,
        ) -> ModelTraceOutput:
            crit = payload["questions"][qid]["criteria"]
            if "A" in crit:
                return ModelTraceOutput(logits_by_id={"A": 2.3, "B": -0.7})
            # Prior flips purely when renamed to opt_alpha / opt_beta
            return ModelTraceOutput(logits_by_id={"opt_alpha": -0.6, "opt_beta": 2.1})

        receipt = explain_flip_diff(
            baseline,
            perturbed,
            backend=CallableDecisionHeadBackend(_label_prior_biased_head, model_name="herb-label-biased"),
            qid="expense_gate",
            primitive="choice",
            run_causal_replay=True,
        )
        self.assertTrue(receipt["flipped"])
        self.assertEqual(receipt["baseline"]["decision"], "A")
        self.assertEqual(receipt["perturbed"]["decision"], "B")
        self.assertEqual(receipt["cause"], "label_prior_shift")
        self.assertEqual(receipt["verification_status"], "cause_unverified")
        cv = receipt["causal_verification"]
        self.assertFalse(cv["verified_head_transfer"])
        self.assertIn("label_sham_prior_shift", cv["failure_reasons"])
        # Probabilities remain aligned to canonical baseline semantic IDs ("A", "B")
        self.assertEqual(set(cv["semantic_prob_deltas"].keys()), {"A", "B"})

    def test_unverified_image_mask_decoy_never_verifies_choice_flip(self) -> None:
        # Baseline & perturbed share identical text; perturbed changes a visual decoy mask
        baseline = {
            "state": {"doc": "Inspect <scene_image>."},
            "images": ["img_base"],
            "questions": {
                "safety_choice": {
                    "type": "choice",
                    "instructions": "Is the chemical hazard label safe?",
                    "criteria": {"safe": "No hazard present.", "hazard": "Hazard warning visible."},
                }
            },
        }
        perturbed = copy.deepcopy(baseline)
        perturbed["images"] = ["img_decoy_patch"]

        def _mask_decoy_head(
            payload: Mapping[str, Any],
            *,
            qid: str,
            primitive: str,
            capture_layers: bool = True,
        ) -> ModelTraceOutput:
            imgs = payload.get("images") or []
            is_full_perturbed = (imgs == ["img_decoy_patch"]) and payload.get("replay_op") != "edit_image_region"
            # Huge SpatialBoxHeadV3 mask shift in perturbed image, YET replaying ONLY that masked region
            # onto baseline ("edit_image_region") fails to flip the choice head!
            mask_a = [[0.1, 0.1], [0.1, 0.1]]
            mask_b = [[0.1, 4.8], [0.1, 0.2]]
            has_decoy = imgs == ["img_decoy_patch"] or payload.get("replay_op") == "edit_image_region"
            logits = (
                {"safe": -1.2, "hazard": 2.4}
                if is_full_perturbed
                else {"safe": 2.5, "hazard": -1.1}
            )
            return ModelTraceOutput(
                logits_by_id=logits,
                box={"top": 0.1, "left": 0.2, "bottom": 0.4, "right": 0.5},
                box_confidence=0.92,
                mask_logits=mask_b if has_decoy else mask_a,
            )

        receipt = explain_flip_diff(
            baseline,
            perturbed,
            backend=CallableDecisionHeadBackend(_mask_decoy_head, model_name="herb-eg2-decoy"),
            qid="safety_choice",
            primitive="choice",
            run_causal_replay=True,
        )
        self.assertTrue(receipt["flipped"])
        self.assertIsNotNone(receipt["delta_mask_stats"])
        self.assertTrue(receipt["delta_mask_stats"]["diagnostic_only"])
        self.assertEqual(receipt["delta_mask_stats"]["peak_delta_cell"], [0, 1])
        self.assertGreater(receipt["delta_mask_stats"]["max_abs_delta_logit"], 4.0)
        # Critical Evangeline HER-57 invariant: mask shift alone NEVER verifies choice flip!
        self.assertEqual(receipt["verification_status"], "cause_unverified")
        cv = receipt["causal_verification"]
        self.assertFalse(cv["verified_head_transfer"])
        self.assertIn("mask_decoy_no_head_transfer", cv["failure_reasons"])

    def test_true_visual_box_flip_verified_and_cli_mock_smoke(self) -> None:
        # 8x8 RGB grids differing cleanly in top-left quadrant vs bottom-right target box
        img_a = [[[20, 20, 20] for _ in range(8)] for _ in range(8)]
        img_b = [[[20, 20, 20] for _ in range(8)] for _ in range(8)]
        for y in range(4, 8):
            for x in range(4, 8):
                img_b[y][x] = [240, 20, 20]  # red block in bottom-right [0.5..1.0, 0.5..1.0]

        baseline = {
            "state": "<scene_image>",
            "images": [img_a],
            "questions": {"locate": {"type": "box", "instructions": "Locate package."}},
        }
        perturbed = {
            "state": "<scene_image>",
            "images": [img_b],
            "questions": {"locate": {"type": "box", "instructions": "Locate package."}},
        }

        def _true_visual_box_head(
            payload: Mapping[str, Any],
            *,
            qid: str,
            primitive: str,
            capture_layers: bool = True,
        ) -> ModelTraceOutput:
            # Consume replay_op/replay_region_box/replay_source_images via shared pixel helper
            prep = preprocess_visual_replay_images(payload)
            if payload.get("replay_op") and prep["transform_applied"] is False:
                return ModelTraceOutput(
                    logits_by_id={"present": 0.0},
                    input_pixel_hashes=prep["input_pixel_hashes"],
                    visual_transform_applied=False,
                    visual_transform_error=prep["error"],
                )
            cur_grid = prep["images"][0]
            # Check pixel signature in bottom-right region [4:8, 4:8]
            br_red = sum(cur_grid[y][x][0] for y in range(4, 8) for x in range(4, 8)) / 16.0
            shifted = br_red > 150.0
            if shifted:
                return ModelTraceOutput(
                    logits_by_id={"present": 2.4},
                    box={"top": 0.55, "left": 0.55, "bottom": 0.85, "right": 0.85},
                    box_confidence=0.91,
                    mask_logits=[[0.0, 0.0], [0.0, 3.6]],
                    input_pixel_hashes=prep["input_pixel_hashes"],
                    visual_transform_applied=prep["transform_applied"],
                )
            return ModelTraceOutput(
                logits_by_id={"present": 2.6},
                box={"top": 0.10, "left": 0.10, "bottom": 0.40, "right": 0.40},
                box_confidence=0.93,
                mask_logits=[[3.5, 0.0], [0.0, 0.0]],
                input_pixel_hashes=prep["input_pixel_hashes"],
                visual_transform_applied=prep["transform_applied"],
            )

        receipt = explain_flip_diff(
            baseline,
            perturbed,
            backend=CallableDecisionHeadBackend(_true_visual_box_head, model_name="herb-box-head"),
            qid="locate",
            primitive="box",
            run_causal_replay=True,
        )
        self.assertTrue(receipt["flipped"])
        self.assertEqual(receipt["verification_status"], "model_sensitivity_verified")
        self.assertEqual(receipt["cause"], "visual_change")
        cv = receipt["causal_verification"]
        self.assertEqual(cv["control_kind"], "area_matched_image_region_control")
        vh = cv["visual_input_hashes"]
        self.assertNotEqual(vh["edit_replay"], vh["baseline"])
        self.assertNotEqual(vh["restore_replay"], vh["perturbed"])
        self.assertNotEqual(vh["matched_control"], vh["baseline"])
        self.assertNotEqual(vh["matched_control"], vh["edit_replay"])
        self.assertIsNotNone(receipt["spatial_delta_box"])
        self.assertEqual(receipt["spatial_delta_box"]["iou"], 0.0)
        self.assertIn(receipt["verification_status"], VERIFICATION_STATUSES)
        self.assertIn(receipt["cause"], FLIP_CAUSES)

        # CLI --mock-mode smoke test writing real JSON receipt
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            b_path = tdir / "base.json"
            p_path = tdir / "pert.json"
            o_path = tdir / "out.json"
            base_cli = {
                "state": {"claim": "Refund arrives in 14 days."},
                "questions": {
                    "q1": {"type": "choice", "criteria": {"approve": "OK", "deny": "Bad"}}
                },
            }
            pert_cli = copy.deepcopy(base_cli)
            pert_cli["state"]["claim"] = "Refund arrives in 90 days."
            b_path.write_text(json.dumps(base_cli), encoding="utf-8")
            p_path.write_text(json.dumps(pert_cli), encoding="utf-8")

            rc = cli_mod.main(
                [
                    "--mock-mode",
                    "--baseline-json",
                    str(b_path),
                    "--perturbed-json",
                    str(p_path),
                    "--qid",
                    "q1",
                    "--output-json",
                    str(o_path),
                ]
            )
            self.assertEqual(rc, 0)
            cli_out = json.loads(o_path.read_text(encoding="utf-8"))
        self.assertEqual(cli_out["schema_version"], SCHEMA_VERSION)
        self.assertTrue(cli_out["flipped"])
        self.assertEqual(cli_out["verification_status"], "model_sensitivity_verified")
        self.assertEqual(len(cli_out["layer_logit_trace"]), 24)

    def test_matched_control_nonspecific_drift_and_noul_support(self) -> None:
        baseline = {
            "state": {"note": "Order #102 settled normally."},
            "questions": {
                "is_valid": {
                    "type": "noul",
                    "criteria": {"true": "Order settled properly.", "false": "Order failed."},
                }
            },
        }
        perturbed = {
            "state": {"note": "Order #102 settled improperly."},
            "questions": baseline["questions"],
        }

        # Fragile head that flips on ANY added text (both edited span and heuristic surface control)
        def _fragile_head(
            payload: Mapping[str, Any],
            *,
            qid: str,
            primitive: str,
            capture_layers: bool = True,
        ) -> ModelTraceOutput:
            note = str((payload.get("state") or {}).get("note", ""))
            flips = ("improperly" in note) or ("[heuristic_surface_control" in note) or ("[" in note)
            return ModelTraceOutput(logits_by_id={"true": -2.0 if flips else 2.2, "false": 2.0 if flips else -2.2})

        receipt = explain_flip_diff(
            baseline,
            perturbed,
            backend=CallableDecisionHeadBackend(_fragile_head, model_name="herb-fragile-noul"),
            qid="is_valid",
            primitive="noul",
            run_causal_replay=True,
        )
        self.assertTrue(receipt["flipped"])
        self.assertEqual(receipt["primitive"], "noul")
        self.assertEqual(receipt["verification_status"], "cause_unverified")
        self.assertEqual(receipt["causal_verification"]["control_kind"], "heuristic_surface_control")
        self.assertFalse(receipt["causal_verification"]["control_validated_semantic"])
        self.assertIn("matched_control_nonspecific_drift", receipt["causal_verification"]["failure_reasons"])
        self.assertEqual(receipt["cause"], "spurious_paraphrase")

    def test_herb_eg2_backend_visual_replay_pixel_hashing_and_fail_closed_unchanged_pixels(self) -> None:
        import numpy as np

        backend_stub = HerbEG2MechanisticBackend.__new__(HerbEG2MechanisticBackend)
        base_arr = np.full((8, 8, 3), 25, dtype=np.uint8)
        pert_arr = base_arr.copy()
        pert_arr[4:8, 4:8] = [230, 30, 30]

        base_hash = compute_image_pixel_sha256(base_arr)
        pert_hash = compute_image_pixel_sha256(pert_arr)
        self.assertIsNotNone(base_hash)
        self.assertNotEqual(base_hash, pert_hash)

        edit_payload = {
            "images": [base_arr],
            "replay_op": "edit_image_region",
            "replay_region_box": {"top": 0.5, "left": 0.5, "bottom": 1.0, "right": 1.0},
            "replay_source_images": [pert_arr],
        }
        restore_payload = {
            "images": [pert_arr],
            "replay_op": "restore_image_region",
            "replay_region_box": {"top": 0.5, "left": 0.5, "bottom": 1.0, "right": 1.0},
            "replay_source_images": [base_arr],
        }
        ctrl_payload = {
            "images": [base_arr],
            "replay_op": "matched_control_image_region",
            "replay_region_box": {"top": 0.0, "left": 0.0, "bottom": 0.5, "right": 0.5},
        }

        res_edit = backend_stub.preprocess_payload_images(edit_payload)
        res_restore = backend_stub.preprocess_payload_images(restore_payload)
        res_ctrl = backend_stub.preprocess_payload_images(ctrl_payload)

        self.assertTrue(res_edit["transform_applied"])
        self.assertTrue(res_restore["transform_applied"])
        self.assertTrue(res_ctrl["transform_applied"])
        # Patching [4:8, 4:8] from pert_arr onto base_arr yields pert_hash; restoring yields base_hash
        self.assertEqual(res_edit["input_pixel_hashes"][0], pert_hash)
        self.assertEqual(res_restore["input_pixel_hashes"][0], base_hash)
        self.assertNotEqual(res_ctrl["input_pixel_hashes"][0], base_hash)
        self.assertNotEqual(res_ctrl["input_pixel_hashes"][0], pert_hash)
        # Background pixels outside [0:4, 0:4] in control remained untouched
        self.assertEqual(res_ctrl["images"][0][6, 6].tolist(), [25, 25, 25])

        # Fail-closed test 1: unchanged pixels inside nominated box -> visual_replay_input_unchanged_or_unsupported
        identical_img_b = base_arr.copy()
        unchanged_receipt = explain_flip_diff(
            {
                "state": "<scene_image>",
                "images": [base_arr],
                "questions": {"q": {"type": "box", "instructions": "Locate."}},
            },
            {
                "state": "<scene_image>",
                "images": [identical_img_b],
                "questions": {"q": {"type": "box", "instructions": "Locate."}},
            },
            backend=CallableDecisionHeadBackend(
                lambda p, *, qid, primitive, capture_layers=True: (
                    lambda prep: ModelTraceOutput(
                        logits_by_id={"present": 2.0},
                        box={"top": 0.5, "left": 0.5, "bottom": 0.8, "right": 0.8}
                        if (p.get("images") and (p["images"][0] is identical_img_b))
                        else {"top": 0.1, "left": 0.1, "bottom": 0.3, "right": 0.3},
                        box_confidence=0.9,
                        mask_logits=[[0.0, 0.0], [0.0, 3.0]]
                        if (p.get("images") and (p["images"][0] is identical_img_b))
                        else [[2.0, 0.0], [0.0, 0.0]],
                        input_pixel_hashes=prep["input_pixel_hashes"],
                        visual_transform_applied=prep["transform_applied"],
                        visual_transform_error=prep["error"],
                    )
                )(backend_stub.preprocess_payload_images(p)),
                model_name="herb-unchanged-pixels",
            ),
            qid="q",
            primitive="box",
            run_causal_replay=True,
        )
        self.assertEqual(unchanged_receipt["verification_status"], "cause_unverified")
        self.assertFalse(unchanged_receipt["causal_verification"]["verified_head_transfer"])
        self.assertIn(
            "visual_replay_input_unchanged_or_unsupported",
            unchanged_receipt["causal_verification"]["failure_reasons"],
        )

        # Fail-closed test 2: opaque unsupported image object -> transform_applied=False -> cause_unverified
        unsupported_prep = backend_stub.preprocess_payload_images(
            {
                "images": ["opaque_non_raster_id"],
                "replay_op": "edit_image_region",
                "replay_region_box": {"top": 0.0, "left": 0.0, "bottom": 0.5, "right": 0.5},
                "replay_source_images": ["other_id"],
            }
        )
        self.assertFalse(unsupported_prep["transform_applied"])
        self.assertEqual(unsupported_prep["error"], "visual_replay_input_unchanged_or_unsupported")

    def test_pil_rgb_image_preprocessor_handoff_edit_restore_and_disjoint_control(self) -> None:
        import pytest

        Image = pytest.importorskip("PIL.Image")

        backend_stub = HerbEG2MechanisticBackend.__new__(HerbEG2MechanisticBackend)
        base_img = Image.new("RGB", (8, 8), color=(20, 40, 60))
        pert_img = base_img.copy()
        for y in range(4, 8):
            for x in range(4, 8):
                pert_img.putpixel((x, y), (220, 30, 50))
        # Also test multi-region difference outside nominated box to prove only peak box moves in edit_replay
        pert_full_img = pert_img.copy()
        pert_full_img.putpixel((1, 1), (99, 88, 77))

        base_hash = compute_image_pixel_sha256(base_img)
        pert_hash = compute_image_pixel_sha256(pert_img)
        self.assertIsNotNone(base_hash)
        self.assertNotEqual(base_hash, pert_hash)

        edit_res = backend_stub.preprocess_payload_images(
            {
                "images": [base_img],
                "replay_op": "edit_image_region",
                "replay_region_box": {"top": 0.5, "left": 0.5, "bottom": 1.0, "right": 1.0},
                "replay_source_images": [pert_full_img],
            }
        )
        self.assertTrue(edit_res["transform_applied"])
        edited_out = edit_res["images"][0]
        self.assertIsInstance(edited_out, Image.Image)
        self.assertEqual(edited_out.mode, "RGB")
        self.assertEqual(edited_out.size, (8, 8))
        # Edited pixels inside [4:8, 4:8] match pert_full_img, while untouched (1, 1) retains base pixel
        self.assertEqual(edited_out.getpixel((6, 6)), (220, 30, 50))
        self.assertEqual(edited_out.getpixel((1, 1)), (20, 40, 60))
        self.assertEqual(edit_res["input_pixel_hashes"][0], pert_hash)

        restore_res = backend_stub.preprocess_payload_images(
            {
                "images": [edited_out],
                "replay_op": "restore_image_region",
                "replay_region_box": {"top": 0.5, "left": 0.5, "bottom": 1.0, "right": 1.0},
                "replay_source_images": [base_img],
            }
        )
        self.assertTrue(restore_res["transform_applied"])
        restored_out = restore_res["images"][0]
        self.assertIsInstance(restored_out, Image.Image)
        self.assertEqual(restore_res["input_pixel_hashes"][0], base_hash)
        self.assertEqual(restored_out.tobytes(), base_img.tobytes())

        ctrl_res = backend_stub.preprocess_payload_images(
            {
                "images": [base_img],
                "replay_op": "matched_control_image_region",
                "replay_region_box": {"top": 0.0, "left": 0.0, "bottom": 0.5, "right": 0.5},
            }
        )
        self.assertTrue(ctrl_res["transform_applied"])
        ctrl_out = ctrl_res["images"][0]
        self.assertIsInstance(ctrl_out, Image.Image)
        # Disjoint control modifies [0:4, 0:4] while leaving nominated [4:8, 4:8] exact baseline pixels
        self.assertNotEqual(ctrl_out.getpixel((1, 1)), base_img.getpixel((1, 1)))
        self.assertEqual(ctrl_out.getpixel((6, 6)), (20, 40, 60))
        self.assertNotEqual(ctrl_res["input_pixel_hashes"][0], base_hash)
        self.assertNotEqual(ctrl_res["input_pixel_hashes"][0], edit_res["input_pixel_hashes"][0])


if __name__ == "__main__":
    unittest.main()
