"""Unit tests for scripts/eval_omni_realworld_demo.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_omni_realworld_demo as demo


def test_build_realworld_demo_probes_default_and_custom_photo(tmp_path: Path) -> None:
    base_probes = demo.build_realworld_demo_probes()
    cats = {p.subtask for p in base_probes}
    assert cats == {"defect", "color", "count", "ocr"}
    assert len(base_probes) == 11

    # Passing a real photo (e.g. bennys-cracked-screen.jpg) prepends 3 real-photo triage probes
    fake_benny = tmp_path / "bennys-cracked-screen.jpg"
    Image.new("RGB", (320, 240), (80, 90, 100)).save(fake_benny, format="JPEG")
    with_photo = demo.build_realworld_demo_probes(cracked_screen_image=str(fake_benny))
    assert len(with_photo) == 14
    assert with_photo[0].item_id == "benny_cracked_screen_is_damaged"
    assert with_photo[2].kind == "choice"


def test_evaluate_realworld_demo_distinguishes_blind_vs_grounded_and_renders_diff() -> None:
    probes = demo.build_realworld_demo_probes()

    # Blind baseline always outputs constant class 0 regardless of real vs blank image
    def blind_scorer(item, img):
        return [0.9] + [0.1 / max(1, len(item.option_keys) - 1)] * (len(item.option_keys) - 1)

    # Grounded candidate detects blank gray (128,128,128) vs real image
    def grounded_scorer(item, img):
        px = img.getpixel((0, 0))
        is_blank = px == (128, 128, 128) and img.getpixel((img.width // 2, img.height // 2)) == (128, 128, 128)
        if is_blank:
            return [0.55] + [0.45 / max(1, len(item.option_keys) - 1)] * (len(item.option_keys) - 1)
        g_idx = item.option_keys.index(item.gold_label)
        probs = [0.02 / max(1, len(item.option_keys) - 1)] * len(item.option_keys)
        probs[g_idx] = 0.98
        return probs

    base_res = demo.evaluate_realworld_demo(probes, blind_scorer, label="v2.1.1-baseline")
    cand_res = demo.evaluate_realworld_demo(probes, grounded_scorer, label="wave25-infonce")

    assert base_res["verdict"] == "NO-GO"
    assert base_res["flip_rate"] == 0.0
    assert cand_res["verdict"] == "GO"
    assert cand_res["real_acc"] == 1.0
    assert cand_res["real_minus_blank_lift_pp"] > 40.0
    assert cand_res["flip_rate"] > 0.5

    md = demo.render_demo_markdown(cand_res, baseline_res=base_res)
    assert "Before (Real / Blank)" in md
    assert "wave25-infonce" in md
    assert "defect_phone_cracked_yes" in md


def test_http_scorer_parses_noul_and_choice_responses() -> None:
    probes = demo.build_realworld_demo_probes()

    def fake_post(url, payload, *, api_key=None):
        q = payload["questions"]["q"]
        if q["type"] == "noul":
            return 200, {"answers": {"q": {"noul": 0.91}}}, {}, 12.3
        keys = list(q["criteria"].keys())
        probs = {k: (0.85 if i == 0 else 0.15 / max(1, len(keys) - 1)) for i, k in enumerate(keys)}
        return 200, {"answers": {"q": {"probabilities": probs}}}, {}, 14.1

    scorer = demo.make_http_scorer("https://herb.ericlewis.ai/v1/systemone", post_fn=fake_post)
    noul_item = next(p for p in probes if p.kind == "noul")
    choice_item = next(p for p in probes if p.kind == "choice")

    p_noul = scorer(noul_item, noul_item.image)
    assert abs(p_noul[1] - 0.91) < 1e-6
    assert abs(sum(p_noul) - 1.0) < 1e-6

    p_choice = scorer(choice_item, choice_item.image)
    assert len(p_choice) == len(choice_item.option_keys)
    assert abs(sum(p_choice) - 1.0) < 1e-6
