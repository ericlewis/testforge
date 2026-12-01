"""Unit tests for `scripts/build_omniv3_vision_wave2_pack.py`."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

import build_omniv3_vision_wave2_pack as mod


def _make_rgb_image(w: int, h: int, color: tuple[int, int, int] = (120, 140, 160)) -> Image.Image:
    return Image.new("RGB", (w, h), color=color)


def test_schema_parity_with_omni_v2() -> None:
    expected_v2_cols = [
        ("uid", pa.string()),
        ("source", pa.string()),
        ("benchmark", pa.string()),
        ("split", pa.string()),
        ("question_type", pa.string()),
        ("audio_path", pa.string()),
        ("image_path", pa.string()),
        ("duration_s", pa.float64()),
        ("state", pa.string()),
        ("question", pa.string()),
        ("options_json", pa.string()),
        ("gold_key", pa.string()),
        ("transcript", pa.string()),
    ]
    for name, typ in expected_v2_cols:
        field = mod.OMNI_V3_VISION_SCHEMA.field(name)
        assert field.type == typ, f"Mismatch for {name}: {field.type} != {typ}"
    assert mod.OMNI_V3_VISION_SCHEMA.field("image_bytes").type == pa.binary()
    assert mod.OMNI_V3_VISION_SCHEMA.field("image_width").type == pa.int32()
    assert mod.OMNI_V3_VISION_SCHEMA.field("image_height").type == pa.int32()


def test_license_and_zero_leakage_guards() -> None:
    mod.validate_license_and_split("aokvqa_train", "Apache-2.0", "train")
    mod.validate_license_and_split("cauldron_vqav2", "CC-BY-4.0", "train")
    mod.validate_license_and_split("cauldron_visual7w", "MIT", "train")

    for bad_lic in ("CC-BY-SA-4.0", "CC-BY-NC-4.0", "ODC-BY", "Proprietary"):
        with pytest.raises(ValueError):
            mod.validate_license_and_split("some_source", bad_lic, "train")

    for bad_split in ("val", "validation", "test", "testdev", "mme_eval", "mmstar"):
        with pytest.raises(ValueError):
            mod.validate_license_and_split("aokvqa", "Apache-2.0", bad_split)

    for bad_src in ("chartqa_test", "ocrbench_v1", "gqa-verify", "multi_image_box_sealed_v1"):
        with pytest.raises(ValueError):
            mod.validate_license_and_split(bad_src, "MIT", "train")


def test_zero_literal_placeholders() -> None:
    rng = random.Random(42)
    for raw_q in ("What color is the bus?", "How many chairs are there?", "Is the sky dark?"):
        q = mod.format_natural_question(raw_q, rng)
        mod.check_clean_phrasing(q)
        assert "`photo`" not in q
        assert "<asset_key>" not in q

    for bad_text in (
        "Look at `photo` and answer",
        "Inspect <asset_key> carefully",
        "Compare <scene_image> and <ref_exemplar>",
        "Describe <image> in detail",
    ):
        with pytest.raises(ValueError):
            mod.check_clean_phrasing(bad_text)


def test_highres_dimension_bounds() -> None:
    small = _make_rgb_image(320, 480)
    assert mod.encode_image_jpeg(small, min_side_floor=512, max_side_cap=1024) is None

    valid_hr = _make_rgb_image(1600, 1200)
    res = mod.encode_image_jpeg(valid_hr, min_side_floor=512, max_side_cap=1024)
    assert res is not None
    ib, w, h = res
    assert len(ib) > 0
    assert min(w, h) >= 512
    assert max(w, h) <= 1024


def test_defect_overlay_changes_pixels_and_sharded_writer(tmp_path: Path) -> None:
    rng = random.Random(7)
    base = _make_rgb_image(640, 512, (140, 140, 140))
    for dt in ("crack", "scratch", "stain", "glare"):
        damaged = mod.apply_programmatic_defect(base, dt, "moderate", rng)
        diff = np.abs(np.asarray(damaged, dtype=np.int16) - np.asarray(base, dtype=np.int16)).sum()
        assert diff > 0, f"Defect {dt} did not alter pixels"

    writer = mod.ShardedParquetWriter(tmp_path, max_shard_bytes=1024 * 1024, flush_batch_rows=2)
    enc = mod.encode_image_jpeg(base, min_side_floor=512, max_side_cap=1024)
    assert enc is not None
    ib, w, h = enc

    for i in range(4):
        is_true = (i % 2 == 0)
        row = mod.make_vision_row(
            uid=f"test_{i}",
            source="vizwiz_train",
            benchmark="VizWiz",
            split="train",
            question_type="noul",
            task_name="binary_vision_claim_verify",
            bucket="B_binary_noul",
            license_name="CC-BY-4.0",
            question="Does the image support this statement? \"A gray surface.\"",
            options_json=mod._NOUL_OPTIONS_CLAIM,
            gold_key="true" if is_true else "false",
            image_bytes=ib,
            width=w,
            height=h,
        )
        writer.add(row)
    shards = writer.close()
    assert len(shards) >= 1
    tbl = pq.read_table(shards[0])
    assert tbl.schema.equals(mod.OMNI_V3_VISION_SCHEMA)
    golds = tbl["gold_key"].to_pylist()
    assert golds.count("true") == golds.count("false")
    state_obj = json.loads(tbl["state"].to_pylist()[0])
    assert state_obj["image"] == "[image]"
