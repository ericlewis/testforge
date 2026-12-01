"""Unit tests for the TypeSafe `/v1/systemone` Payload 1 + Payload 2 parity suite."""

from __future__ import annotations

import base64
import importlib.util
import sys
import unittest
from pathlib import Path


def _load_mod():
    p = Path(__file__).resolve().parents[1] / "scripts" / "verify_typesafe_parity.py"
    spec = importlib.util.spec_from_file_location("verify_typesafe_parity", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["verify_typesafe_parity"] = mod
    spec.loader.exec_module(mod)
    return mod


class TypeSafeParityPayloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_mod()

    def test_payload1_nested_criteria_structure(self) -> None:
        p = self.mod.build_payload1_sky_color("jev-latest")
        self.assertEqual(p["model"], "jev-latest")
        self.assertIsInstance(p["state"], dict)
        sky = p["questions"]["sky_color"]
        self.assertEqual(sky["type"], "choice")
        self.assertIsInstance(sky["criteria"]["blue"], dict)
        self.assertIsInstance(p["questions"]["is_clear"]["criteria"]["true"], dict)
        self.assertIsInstance(p["questions"]["visibility"]["criteria"][0], dict)

        res = self.mod.evaluate_payload1_response(
            {
                "status": 200,
                "ms": 25.0,
                "x_herb_upstream": "herb-150m",
                "body": {
                    "answers": {
                        "sky_color": {"choice": "blue", "probabilities": {"blue": 0.92, "gray": 0.05, "orange": 0.02, "black": 0.01}},
                        "is_clear": {"noul": 0.97},
                        "visibility": {"score": 2.0},
                    }
                },
            }
        )
        self.assertTrue(res["passed"])
        self.assertTrue(res["simplex_ok"])

    def test_payload2_multi_image_assets_and_gt_scoring(self) -> None:
        payload, gt_box = self.mod.build_payload2_multi_image_box("herb-omni")
        self.assertEqual(payload["state"], "<shelf_liquids>")
        self.assertEqual(payload["questions"]["locate_water"]["instructions"], "Where is <water_molecule>?")
        for k in ("shelf_liquids", "water_molecule"):
            raw = base64.b64decode(payload["assets"][k]["data_base64"])
            self.assertTrue(raw.startswith(b"\x89PNG"))
        self.assertEqual(len(gt_box), 4)
        self.assertLess(gt_box[0], gt_box[2])
        self.assertLess(gt_box[1], gt_box[3])

        scored_dict = self.mod.evaluate_payload2_response(
            {
                "status": 200,
                "ms": 40.0,
                "x_herb_upstream": "herb-omni",
                "body": {
                    "answers": {
                        "locate_water": {
                            "box": {"top": gt_box[0], "left": gt_box[1], "bottom": gt_box[2], "right": gt_box[3]},
                            "confidence": 0.95,
                        },
                        "has_water_bottle": {"noul": 0.91},
                    }
                },
            },
            gt_box,
        )
        self.assertTrue(scored_dict["acc50"])
        self.assertEqual(scored_dict["iou"], 1.0)

        scored = self.mod.evaluate_payload2_response(
            {
                "status": 200,
                "ms": 40.0,
                "x_herb_upstream": "herb-omni",
                "body": {
                    "answers": {
                        "locate_water": {"box": gt_box, "confidence": 0.95},
                        "has_water_bottle": {"noul": 0.91},
                    }
                },
            },
            gt_box,
        )
        self.assertTrue(scored["http_ok"])
        self.assertTrue(scored["acc50"])
        self.assertTrue(scored["point_in_gt"])
        self.assertEqual(scored["iou"], 1.0)


if __name__ == "__main__":
    unittest.main()
