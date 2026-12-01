"""Unit tests for Founder #327 Wave 2 Omni v3 Real-World Vision Trainer."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from train_omni_v3_wave2 import (  # noqa: E402
    CANONICAL_BUCKETS,
    build_wave2_stream_probs,
    compute_projector_vicreg_variance_loss,
    configure_vision_projector_anti_collapse,
    format_natural_vision_prompt,
    has_literal_placeholder_leak,
    load_wave2_vision_pack,
    normalize_wave2_record,
    sanitize_natural_question,
)


def test_sanitize_natural_question_removes_all_placeholder_leaks() -> None:
    samples = [
        "What color is `photo`?",
        "How severe is the damage to the screen in `photo`?",
        "Does the `image` show a cracked phone screen?",
        "Inspect <image> and verify whether <asset_key> shows water damage.",
        "Is this `img_1` blurry?",
    ]
    for raw in samples:
        clean = sanitize_natural_question(raw)
        assert not has_literal_placeholder_leak(clean), f"Placeholder leaked: {clean!r}"
        assert "the the" not in clean.lower()
        assert "this the" not in clean.lower()


def test_format_natural_vision_prompt_keeps_splice_in_state_only() -> None:
    rng = random.Random(42)
    for kind in ("choice", "noul"):
        for _ in range(25):
            state, q = format_natural_vision_prompt(
                "Does `photo` show a cracked display?", kind=kind, rng=rng, varied_phrasing=True
            )
            assert "<image>" in state.values()
            assert not has_literal_placeholder_leak(q)
            assert "<image>" not in q


def test_load_wave2_vision_pack_all_four_pillars(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\n")

    rows = [
        {
            "id": "vqa1",
            "task_bucket": "vqa_mcq",
            "type": "choice",
            "question": "What fruit is on the table in `photo`?",
            "options": ["apple", "banana", "orange"],
            "answer": "apple",
            "image_path": "sample.png",
        },
        {
            "id": "noul1",
            "task_bucket": "binary_noul",
            "type": "noul",
            "question": "Is there a cat sitting on the sofa?",
            "label": True,
            "image_path": "sample.png",
        },
        {
            "id": "claim1",
            "task_bucket": "claim_verify",
            "type": "noul",
            "question": "The bicycle parked outside is painted bright red.",
            "label": "false",
            "image_path": "sample.png",
        },
        {
            "id": "def1",
            "task_bucket": "defect_attribute",
            "type": "choice",
            "question": "How severe is the screen crack on the smartphone?",
            "options": {"none": "No crack", "minor": "Hairline crack", "severe": "Shattered"},
            "gold_key": "severe",
            "image_path": "sample.png",
        },
    ]
    (tmp_path / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    # Ensure eval files are strictly ignored!
    (tmp_path / "eval_sealed.jsonl").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")

    buckets = load_wave2_vision_pack(tmp_path)
    for b in CANONICAL_BUCKETS:
        assert len(buckets[b]) == 1, f"Expected 1 item in {b}, got {len(buckets[b])}"
    assert buckets["vqa_mcq"][0]["gold_idx"] == 0
    assert not has_literal_placeholder_leak(buckets["vqa_mcq"][0]["question"])
    assert buckets["binary_noul"][0]["kind"] == "noul"
    assert buckets["binary_noul"][0]["gold_idx"] == 1
    assert buckets["claim_verify"][0]["gold_idx"] == 0
    assert buckets["defect_attribute"][0]["high_res"] is True
    assert buckets["defect_attribute"][0]["gold_idx"] == 2


def test_normalize_wave2_record_omni_v2_parquet_schema() -> None:
    rec = {
        "uid": "w2_001",
        "source": "vqav2_train",
        "benchmark": "VQAv2",
        "split": "train",
        "question_type": "choice",
        "image_path": "",
        "image_bytes": b"\x89PNG\r\n\x1a\n",
        "state": '{"image": "[image]"}',
        "question": "What color is the car parked on the street?",
        "options_json": json.dumps({"opt_0": "red", "opt_1": "blue", "opt_2": "white", "opt_3": "green"}),
        "gold_key": "opt_1",
    }
    norm = normalize_wave2_record(rec)
    assert norm is not None
    assert norm["kind"] == "choice"
    assert norm["gold_idx"] == 1
    assert norm["image_bytes"] == b"\x89PNG\r\n\x1a\n"

    rec_noul = {
        "uid": "w2_002",
        "source": "claim_verify_real",
        "question_type": "noul",
        "image_bytes": b"\x89PNG\r\n\x1a\n",
        "question": "Does the image show a cracked phone screen?",
        "gold_key": "true",
    }
    norm_n = normalize_wave2_record(rec_noul)
    assert norm_n is not None
    assert norm_n["kind"] == "noul"
    assert norm_n["bucket"] == "claim_verify"
    assert norm_n["gold_idx"] == 1


def test_normalize_wave2_record_rejects_missing_image() -> None:
    assert normalize_wave2_record({"question": "What color?", "options": ["a", "b"], "answer": "a"}) is None


def test_build_wave2_stream_probs_sums_to_one() -> None:
    buckets = {b: [1] for b in CANONICAL_BUCKETS}
    probs = build_wave2_stream_probs(buckets, include_audio=True, include_av=True, include_box=True, noul_boost=1.4)
    assert abs(sum(p for _, p in probs) - 1.0) < 1e-9
    names = {n for n, _ in probs}
    assert set(CANONICAL_BUCKETS).issubset(names)
    assert {"audio", "av", "box"}.issubset(names)


def test_configure_vision_projector_anti_collapse_raises_scale_and_clamp() -> None:
    import torch
    from testforge.modeling.herb_omni_v3 import NaFlexPixelShuffleProjector

    proj = NaFlexPixelShuffleProjector(in_dim=32, hidden_dim=32, out_dim=16, scale=2, max_tokens=16)
    with torch.no_grad():
        proj.fc2.weight.zero_()
        proj.out_scale.fill_(0.02)

    info = configure_vision_projector_anti_collapse(proj, init_scale=0.06, max_scale=0.30, reinit_weights=True)
    assert abs(info["actual_out_scale"] - 0.06) < 1e-6
    assert proj.fc2.weight.abs().max().item() > 0.0

    # Verify widened clamp allows out_scale=0.25 (> legacy 0.15 cap) to scale tokens proportionally
    x = torch.randn(1, 16, 32)
    shapes = torch.tensor([[4, 4]], dtype=torch.long)
    with torch.no_grad():
        proj.out_scale.fill_(0.15)
        out_015 = proj.forward_with_grids(x, shapes)[0].tokens.clone()
        proj.out_scale.fill_(0.25)
        out_025 = proj.forward_with_grids(x, shapes)[0].tokens.clone()
    ratio = (out_025.norm() / out_015.norm()).item()
    assert abs(ratio - (0.25 / 0.15)) < 1e-3, f"Expected ~1.667 ratio, got {ratio}"


def test_normalize_wave2_record_ic_bucket_names() -> None:
    base = {
        "image_bytes": b"\x89PNG\r\n\x1a\n",
        "question": "Is the screen cracked?",
        "options_json": json.dumps({"opt_0": "yes", "opt_1": "no"}),
        "gold_key": "opt_0",
    }
    r_a = normalize_wave2_record({**base, "bucket": "A_general_vqa", "question_type": "choice"})
    r_b = normalize_wave2_record({**base, "bucket": "B_binary_noul", "question_type": "noul", "gold_key": "true"})
    r_c = normalize_wave2_record({**base, "bucket": "C_fine_grained_defect", "question_type": "choice"})
    r_d = normalize_wave2_record({**base, "bucket": "D_highres_detail", "question_type": "choice"})
    assert r_a is not None and r_a["bucket"] == "vqa_mcq" and r_a["high_res"] is False
    assert r_b is not None and r_b["bucket"] == "binary_noul" and r_b["kind"] == "noul"
    assert r_c is not None and r_c["bucket"] == "defect_attribute" and r_c["high_res"] is True
    assert r_d is not None and r_d["bucket"] == "defect_attribute" and r_d["high_res"] is True


def test_vicreg_variance_loss_penalizes_spatial_and_inter_image_collapse() -> None:
    import torch

    # Collapsed tokens: all 16 content patches identical -> spatial_std ~ 0 -> strong penalty + nonzero grad
    collapsed = torch.ones((18, 32), dtype=torch.float32) * 0.06
    collapsed[1:-1] += torch.linspace(-1e-5, 1e-5, 16)[:, None]
    collapsed.requires_grad_(True)
    loss_c, mean_c = compute_projector_vicreg_variance_loss(collapsed, prev_image_mean=None, target_std=0.03)
    assert loss_c.item() > 0.0003
    loss_c.backward()
    assert collapsed.grad is not None and collapsed.grad[1:-1].abs().sum().item() > 0.0

    # Identical consecutive image means incur inter-image contrast penalty even if spatially diverse
    g = torch.Generator().manual_seed(42)
    diverse_a = torch.randn((18, 32), generator=g) * 0.12
    loss_a, mean_a = compute_projector_vicreg_variance_loss(diverse_a, prev_image_mean=None, target_std=0.03)
    assert loss_a.item() == 0.0

    same_mean_b = (diverse_a + 1e-4).clone().detach().requires_grad_(True)
    loss_same, _ = compute_projector_vicreg_variance_loss(same_mean_b, prev_image_mean=mean_a, target_std=0.03)
    assert loss_same.item() > 0.0003
    loss_same.backward()
    assert same_mean_b.grad is not None and same_mean_b.grad[1:-1].abs().sum().item() > 0.0

    # Distinct consecutive images with high spatial & inter-image variance -> exact 0.0 loss
    diverse_b = torch.randn((18, 32), generator=g) * 0.12 + 0.15
    loss_ok, _ = compute_projector_vicreg_variance_loss(diverse_b, prev_image_mean=mean_a, target_std=0.03)
    assert loss_ok.item() == 0.0


