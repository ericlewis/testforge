"""Unit tests for module-wise EG2 grafting, TIES sign resolution, and durable manifests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from scripts.eval_cert_v2_eg2 import score_box_records_at_threshold
from scripts.soup_eg2_modulewise import build_modulewise_soup, classify_eg2_tensor


def _write_synthetic_eg2_ckpt(
    root: Path,
    *,
    fill_lm: float,
    fill_vis: float,
    fill_aud: float,
    fill_head: float,
    fill_box: float,
    dtype: torch.dtype = torch.bfloat16,
    cal_a: list[float] | None = None,
) -> Path:
    (root / "backbone").mkdir(parents=True, exist_ok=True)
    (root / "backbone" / "config.json").write_text(json.dumps({"model_type": "gemma3_text"}), encoding="utf-8")
    (root / "herb_eg2_config.json").write_text(
        json.dumps({"has_box_head": True, "cal_a": cal_a or [0.2, 0.3, 0.4], "cal_b": [0.1, 0.0, 0.0]}),
        encoding="utf-8",
    )
    bb = {
        "language_model.layers.0.weight": torch.full((4, 4), fill_lm, dtype=dtype),
        "vision_tower.patch_embed.weight": torch.full((4, 4), fill_vis, dtype=dtype),
        "audio_tower.conv.weight": torch.full((4, 4), fill_aud, dtype=dtype),
        "embed_vision.proj.weight": torch.full((4, 4), fill_vis + 1.0, dtype=dtype),
        "embed_audio.proj.weight": torch.full((4, 4), fill_aud + 1.0, dtype=dtype),
    }
    heads = {
        "head.out_proj.weight": torch.full((4, 4), fill_head, dtype=dtype),
        "span_head.q_proj.weight": torch.full((4, 4), fill_head, dtype=dtype),
        "logit_scale": torch.tensor(fill_head, dtype=torch.float32),
        "box_head.mlp.weight": torch.full((4, 4), fill_box, dtype=dtype),
    }
    save_file(bb, str(root / "backbone" / "model.safetensors"))
    save_file(heads, str(root / "herb_eg2_heads.safetensors"))
    return root


def test_classify_eg2_tensor_partitions_strictly() -> None:
    assert classify_eg2_tensor("backbone/model.safetensors", "vision_tower.x") == "modality_exclusive"
    assert classify_eg2_tensor("backbone/model.safetensors", "backbone.embed_audio.w") == "modality_exclusive"
    assert classify_eg2_tensor("backbone/model.safetensors", "multi_modal_projector.w") == "modality_exclusive"
    assert classify_eg2_tensor("backbone/model.safetensors", "language_model.layers.0.w") == "shared_lm"
    assert classify_eg2_tensor("herb_eg2_heads.safetensors", "box_head.mlp.w") == "modality_exclusive"
    assert classify_eg2_tensor("herb_eg2_heads.safetensors", "head.proj.w") == "shared_head"
    assert classify_eg2_tensor("herb_eg2_heads.safetensors", "logit_scale") == "shared_head"
    with pytest.raises(ValueError, match="Unclassified tensor"):
        classify_eg2_tensor("backbone/model.safetensors", "unexpected_proj.w")


def test_lm_only_vs_lm_plus_head_graft_preserves_mm_towers_and_digests(tmp_path: Path) -> None:
    text_dir = _write_synthetic_eg2_ckpt(
        tmp_path / "text",
        fill_lm=2.0,
        fill_vis=-5.0,
        fill_aud=-6.0,
        fill_head=9.0,
        fill_box=-7.0,
        dtype=torch.bfloat16,
    )
    mm_dir = _write_synthetic_eg2_ckpt(
        tmp_path / "mm",
        fill_lm=4.0,
        fill_vis=10.0,
        fill_aud=20.0,
        fill_head=1.0,
        fill_box=30.0,
        dtype=torch.float32,
    )

    out_lm_only = tmp_path / "out_lm_only"
    man_lm_only = build_modulewise_soup(
        text_ckpts=[text_dir],
        text_weights=[1.0],
        mm_ckpt=mm_dir,
        out_dir=out_lm_only,
        mode="alpha_lm",
        alpha_mm_lm=0.25,
        head_mode="mm_keep",
        text_uris=["hf://buckets/ericlewis/tern-decisions-master-v20-bucket/text"],
        mm_uri="hf://buckets/ericlewis/tern-decisions-master-v20-bucket/mm",
        require_durable_uris=True,
    )
    assert man_lm_only["arm_type"] == "lm_only_graft"
    bb = load_file(str(out_lm_only / "backbone" / "model.safetensors"))
    hd = load_file(str(out_lm_only / "herb_eg2_heads.safetensors"))
    assert bb["language_model.layers.0.weight"].dtype == torch.bfloat16
    assert torch.allclose(bb["language_model.layers.0.weight"].float(), torch.full((4, 4), 2.5))
    # Modality-exclusive & shared_head must stay 100% MM.
    assert torch.allclose(bb["vision_tower.patch_embed.weight"].float(), torch.full((4, 4), 10.0))
    assert torch.allclose(bb["audio_tower.conv.weight"].float(), torch.full((4, 4), 20.0))
    assert torch.allclose(hd["box_head.mlp.weight"].float(), torch.full((4, 4), 30.0))
    assert torch.allclose(hd["head.out_proj.weight"].float(), torch.full((4, 4), 1.0))

    # Distinct arm: lm_plus_head_graft blends shared_head too.
    out_plus_head = tmp_path / "out_plus_head"
    man_plus_head = build_modulewise_soup(
        text_ckpts=[text_dir],
        text_weights=[1.0],
        mm_ckpt=mm_dir,
        out_dir=out_plus_head,
        mode="alpha_lm",
        alpha_mm_lm=0.25,
        head_mode="match_lm",
        text_uris=["hf://buckets/ericlewis/tern-decisions-master-v20-bucket/text"],
        mm_uri="hf://buckets/ericlewis/tern-decisions-master-v20-bucket/mm",
        require_durable_uris=True,
    )
    assert man_plus_head["arm_type"] == "lm_plus_head_graft"
    hd2 = load_file(str(out_plus_head / "herb_eg2_heads.safetensors"))
    assert torch.allclose(hd2["head.out_proj.weight"].float(), torch.full((4, 4), 7.0))
    assert torch.allclose(hd2["box_head.mlp.weight"].float(), torch.full((4, 4), 30.0))
    assert "backbone/model.safetensors" in man_plus_head["output_sha256"]


def test_ties_lm_sign_conflict_resolution_and_durable_uri_guard(tmp_path: Path) -> None:
    base_dir = _write_synthetic_eg2_ckpt(tmp_path / "base", fill_lm=1.0, fill_vis=0.0, fill_aud=0.0, fill_head=0.0, fill_box=0.0)
    text_dir = _write_synthetic_eg2_ckpt(tmp_path / "text", fill_lm=3.0, fill_vis=0.0, fill_aud=0.0, fill_head=0.0, fill_box=0.0)
    mm_dir = _write_synthetic_eg2_ckpt(tmp_path / "mm", fill_lm=-1.0, fill_vis=5.0, fill_aud=5.0, fill_head=2.0, fill_box=5.0)

    # Disallow local paths when require_durable_uris=True.
    with pytest.raises(ValueError, match="durable hf:// URI"):
        build_modulewise_soup(
            text_ckpts=[text_dir],
            text_weights=[1.0],
            mm_ckpt=mm_dir,
            base_ckpt=base_dir,
            out_dir=tmp_path / "bad_out",
            mode="ties_lm",
            require_durable_uris=True,
        )

    out_ties = tmp_path / "out_ties"
    man = build_modulewise_soup(
        text_ckpts=[text_dir],
        text_weights=[1.0],
        mm_ckpt=mm_dir,
        base_ckpt=base_dir,
        out_dir=out_ties,
        mode="ties_lm",
        head_mode="mm_keep",
        ties_lambda_text=1.0,
        ties_lambda_mm=0.25,
        ties_trim_density=1.0,
        text_uris=["hf://buckets/test/t"],
        mm_uri="hf://buckets/test/m",
        base_uri="hf://buckets/test/b",
        require_durable_uris=True,
    )
    # delta_text = +2.0 (w=1.0), delta_mm = -2.0 (w=0.25) -> elected sign +, conflicting mm zeroed!
    bb = load_file(str(out_ties / "backbone" / "model.safetensors"))
    assert torch.allclose(bb["language_model.layers.0.weight"].float(), torch.full((4, 4), 3.0))
    assert man["ties"]["sign_conflict_elements"] == 16


def test_score_box_records_at_threshold_reports_recall_and_absent_fp() -> None:
    recs = [
        {"present": True, "iou": 0.72, "conf_logit": 0.4},
        {"present": True, "iou": 0.35, "conf_logit": 0.8},
        {"present": True, "iou": 0.65, "conf_logit": -0.2},
        {"present": False, "iou": 0.0, "conf_logit": 0.35},
        {"present": False, "iou": 0.0, "conf_logit": -0.5},
    ]
    res = score_box_records_at_threshold(recs, threshold_logit=0.3)
    assert res["n_present"] == 3 and res["n_absent"] == 2
    assert res["present_recall_iou50_k"] == 1
    assert res["present_accept_k"] == 2
    assert res["absent_fp_k"] == 1
    assert res["absent_fp_rate"] == 0.5


def test_audio_mode_decouples_audio_from_vision_box_and_head(tmp_path: Path) -> None:
    text_dir = _write_synthetic_eg2_ckpt(
        tmp_path / "text",
        fill_lm=2.0,
        fill_vis=-5.0,
        fill_aud=8.0,
        fill_head=9.0,
        fill_box=-7.0,
    )
    mm_dir = _write_synthetic_eg2_ckpt(
        tmp_path / "mm",
        fill_lm=4.0,
        fill_vis=10.0,
        fill_aud=20.0,
        fill_head=1.0,
        fill_box=30.0,
    )
    out = tmp_path / "out_aud"
    man = build_modulewise_soup(
        text_ckpts=[text_dir],
        text_weights=[1.0],
        mm_ckpt=mm_dir,
        out_dir=out,
        mode="alpha_lm",
        alpha_mm_lm=0.25,
        head_mode="text_keep",
        audio_mode="alpha",
        alpha_mm_audio=0.25,
        text_uris=["hf://buckets/test/t"],
        mm_uri="hf://buckets/test/m",
        require_durable_uris=True,
    )
    bb = load_file(str(out / "backbone" / "model.safetensors"))
    hd = load_file(str(out / "herb_eg2_heads.safetensors"))
    assert man["audio_mode"] == "alpha" and man["alpha_mm_audio"] == 0.25
    assert torch.allclose(bb["vision_tower.patch_embed.weight"].float(), torch.full((4, 4), 10.0))
    assert torch.allclose(hd["box_head.mlp.weight"].float(), torch.full((4, 4), 30.0))
    assert torch.allclose(hd["head.out_proj.weight"].float(), torch.full((4, 4), 9.0))
    assert torch.allclose(bb["audio_tower.conv.weight"].float(), torch.full((4, 4), 11.0))
    assert torch.allclose(bb["embed_audio.proj.weight"].float(), torch.full((4, 4), 12.0))


def test_build_modulewise_soup_rejects_overlapping_input_and_output_dirs(tmp_path: Path) -> None:
    base_dir = _write_synthetic_eg2_ckpt(tmp_path / "base", fill_lm=1.0, fill_vis=0.0, fill_aud=0.0, fill_head=0.0, fill_box=0.0)
    text_dir = _write_synthetic_eg2_ckpt(tmp_path / "text", fill_lm=2.0, fill_vis=0.0, fill_aud=0.0, fill_head=0.0, fill_box=0.0)
    mm_wrap = tmp_path / "container"
    mm_dir = _write_synthetic_eg2_ckpt(mm_wrap / "mm", fill_lm=4.0, fill_vis=1.0, fill_aud=1.0, fill_head=1.0, fill_box=1.0)

    for bad_out in (text_dir, mm_dir, base_dir, text_dir / "nested_out", mm_wrap):
        with pytest.raises(ValueError, match="overlaps"):
            build_modulewise_soup(
                text_ckpts=[text_dir],
                text_weights=[1.0],
                mm_ckpt=mm_dir,
                base_ckpt=base_dir,
                out_dir=bad_out,
                mode="alpha_lm",
                alpha_mm_lm=0.25,
            )

    assert (text_dir / "backbone" / "model.safetensors").is_file()
    assert (mm_dir / "herb_eg2_heads.safetensors").is_file()
    assert (base_dir / "herb_eg2_config.json").is_file()


def test_build_modulewise_soup_stages_in_temp_dir_and_preserves_out_on_failure(tmp_path: Path) -> None:
    text_dir = _write_synthetic_eg2_ckpt(tmp_path / "text", fill_lm=2.0, fill_vis=0.0, fill_aud=0.0, fill_head=0.0, fill_box=0.0)
    mm_dir = _write_synthetic_eg2_ckpt(tmp_path / "mm", fill_lm=4.0, fill_vis=1.0, fill_aud=1.0, fill_head=1.0, fill_box=1.0)

    out_dir = tmp_path / "existing_out"
    man_v1 = build_modulewise_soup(
        text_ckpts=[text_dir],
        text_weights=[1.0],
        mm_ckpt=mm_dir,
        out_dir=out_dir,
        mode="alpha_lm",
        alpha_mm_lm=0.25,
    )
    assert out_dir.is_symlink()
    v1_target = out_dir.resolve()
    assert v1_target.parent == tmp_path
    assert (v1_target / "soup_manifest.json").is_file()
    assert "herb_eg2_heads.safetensors" in man_v1["output_sha256"]

    # Introduce a mismatched tensor shape in mm_dir so a subsequent publish aborts halfway through.
    bad_heads = load_file(str(mm_dir / "herb_eg2_heads.safetensors"))
    bad_heads["box_head.mlp.weight"] = torch.zeros((2, 2), dtype=torch.bfloat16)
    save_file(bad_heads, str(mm_dir / "herb_eg2_heads.safetensors"))

    with pytest.raises(ValueError, match="Shape mismatch"):
        build_modulewise_soup(
            text_ckpts=[text_dir],
            text_weights=[1.0],
            mm_ckpt=mm_dir,
            out_dir=out_dir,
            mode="alpha_lm",
            alpha_mm_lm=0.25,
        )

    assert out_dir.is_symlink()
    assert out_dir.resolve() == v1_target
    assert (out_dir / "soup_manifest.json").is_file()
    leftovers = [p.name for p in tmp_path.iterdir() if ".staging." in p.name or ".ptr." in p.name or ".backup." in p.name]
    assert leftovers == []

    # Fix mm_dir shape and confirm atomic pointer publish swaps to a new immutable version dir.
    good_heads = load_file(str(text_dir / "herb_eg2_heads.safetensors"))
    save_file(good_heads, str(mm_dir / "herb_eg2_heads.safetensors"))
    man_v2 = build_modulewise_soup(
        text_ckpts=[text_dir],
        text_weights=[1.0],
        mm_ckpt=mm_dir,
        out_dir=out_dir,
        mode="alpha_lm",
        alpha_mm_lm=0.25,
    )
    assert out_dir.is_symlink()
    v2_target = out_dir.resolve()
    assert v2_target != v1_target
    assert v1_target.is_dir() and (v1_target / "soup_manifest.json").is_file()
    assert v2_target.is_dir() and (v2_target / "soup_manifest.json").is_file()
    assert "herb_eg2_heads.safetensors" in man_v2["output_sha256"]
    leftovers_after = [p.name for p in tmp_path.iterdir() if ".staging." in p.name or ".ptr." in p.name or ".backup." in p.name]
    assert leftovers_after == []


def test_build_modulewise_soup_rejects_non_directory_and_publishes_atomic_pointer(tmp_path: Path) -> None:
    text_dir = _write_synthetic_eg2_ckpt(tmp_path / "text", fill_lm=2.0, fill_vis=0.0, fill_aud=0.0, fill_head=0.0, fill_box=0.0)
    mm_dir = _write_synthetic_eg2_ckpt(tmp_path / "mm", fill_lm=4.0, fill_vis=1.0, fill_aud=1.0, fill_head=1.0, fill_box=1.0)

    # 1. Existing regular file destination must be rejected BEFORE staging/moving anything.
    file_dest = tmp_path / "regular_file.ckpt"
    file_dest.write_text("do not touch\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        build_modulewise_soup(
            text_ckpts=[text_dir],
            text_weights=[1.0],
            mm_ckpt=mm_dir,
            out_dir=file_dest,
            mode="alpha_lm",
            alpha_mm_lm=0.25,
        )
    assert file_dest.is_file() and not file_dest.is_symlink()
    assert file_dest.read_text(encoding="utf-8") == "do not touch\n"
    assert [p.name for p in tmp_path.iterdir() if ".v." in p.name or ".staging." in p.name or ".ptr." in p.name] == []

    # 2. Broken symlink destination must also be rejected untouched.
    broken_dest = tmp_path / "broken_pointer"
    broken_dest.symlink_to(tmp_path / "missing_target")
    with pytest.raises(ValueError, match="not a directory"):
        build_modulewise_soup(
            text_ckpts=[text_dir],
            text_weights=[1.0],
            mm_ckpt=mm_dir,
            out_dir=broken_dest,
            mode="alpha_lm",
            alpha_mm_lm=0.25,
        )
    assert broken_dest.is_symlink() and not broken_dest.exists()

    # 3. Concrete existing non-symlink directory must be rejected untouched (no two-rename window).
    concrete_dir = tmp_path / "concrete_dir"
    concrete_dir.mkdir(parents=True)
    sentinel = concrete_dir / "keep.txt"
    sentinel.write_text("intact\n", encoding="utf-8")
    with pytest.raises(ValueError, match="concrete directory"):
        build_modulewise_soup(
            text_ckpts=[text_dir],
            text_weights=[1.0],
            mm_ckpt=mm_dir,
            out_dir=concrete_dir,
            mode="alpha_lm",
            alpha_mm_lm=0.25,
        )
    assert concrete_dir.is_dir() and not concrete_dir.is_symlink()
    assert sentinel.read_text(encoding="utf-8") == "intact\n"

    # 4. Atomic pointer publish creates sibling immutable dirs and swaps symlink without missing window.
    ptr_dest = tmp_path / "soup_ptr"
    build_modulewise_soup(
        text_ckpts=[text_dir],
        text_weights=[1.0],
        mm_ckpt=mm_dir,
        out_dir=ptr_dest,
        mode="alpha_lm",
        alpha_mm_lm=0.0,
    )
    first_rev = ptr_dest.resolve()
    assert ptr_dest.is_symlink() and ptr_dest.is_dir()
    assert torch.allclose(load_file(str(ptr_dest / "backbone" / "model.safetensors"))["language_model.layers.0.weight"].float(), torch.full((4, 4), 2.0))

    build_modulewise_soup(
        text_ckpts=[text_dir],
        text_weights=[1.0],
        mm_ckpt=mm_dir,
        out_dir=ptr_dest,
        mode="alpha_lm",
        alpha_mm_lm=1.0,
    )
    second_rev = ptr_dest.resolve()
    assert ptr_dest.is_symlink() and second_rev != first_rev
    assert torch.allclose(load_file(str(first_rev / "backbone" / "model.safetensors"))["language_model.layers.0.weight"].float(), torch.full((4, 4), 2.0))
    assert torch.allclose(load_file(str(ptr_dest / "backbone" / "model.safetensors"))["language_model.layers.0.weight"].float(), torch.full((4, 4), 4.0))
