"""Tests for Pod 4A real photographic box grounding & vision VQA/OCR packs (`#1041` / `#1057`)."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image, ImageDraw

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_real_box_grounding_v1_pack as rbg  # noqa: E402
import build_real_vision_vqa_ocr_v1_pack as rvv  # noqa: E402
from build_omniv3_vision_wave3_pack import OMNI_V3_WAVE3_SCHEMA, make_wave3_row  # noqa: E402
from testforge.data.firewall import SixGramFirewall  # noqa: E402
from testforge.eval import eval_firewall as ef  # noqa: E402


def _make_rgb_bytes(
    seed: int,
    *,
    size: tuple[int, int] = (320, 240),
    fmt: str = "PNG",
    compress_level: int = 6,
) -> bytes:
    rng = random.Random(seed)
    im = Image.new("RGB", size, (rng.randint(20, 220), rng.randint(20, 220), rng.randint(20, 220)))
    draw = ImageDraw.Draw(im)
    for _ in range(6):
        x0 = rng.randint(0, size[0] - 40)
        y0 = rng.randint(0, size[1] - 40)
        draw.rectangle(
            [x0, y0, x0 + rng.randint(20, 60), y0 + rng.randint(20, 60)],
            fill=(rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)),
        )
    buf = io.BytesIO()
    if fmt.upper() == "PNG":
        im.save(buf, format="PNG", compress_level=compress_level)
    else:
        im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _write_jsonl(path: Path, rows: list[dict[str, Any]], *, gzipped: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if gzipped else Path.open
    with opener(path, "wt", encoding="utf-8") as fh:  # type: ignore[arg-type]
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _write_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), str(path))


def test_real_box_crop_math_and_negative_overlap() -> None:
    # Exact [y1, x1, y2, x2] normalized in [0, 1]
    norm = rbg.clamp_and_normalize_box(32.0, 24.0, 160.0, 120.0, 320, 240)
    assert norm == [0.1, 0.1, 0.5, 0.5]

    # Reject zero dimensions, tiny sliver, and > 0.85 oversized box
    assert rbg.clamp_and_normalize_box(0, 0, 50, 50, 0, 240) is None
    assert rbg.clamp_and_normalize_box(0, 0, 4, 4, 320, 240) is None
    assert rbg.clamp_and_normalize_box(0, 0, 315, 235, 320, 240) is None

    rng = random.Random(123)
    bx1, by1, bx2, by2 = 60.0, 50.0, 120.0, 100.0
    hits = 0
    for _ in range(30):
        res = rbg.sample_multiscale_containing_crop(320, 240, bx1, by1, bx2, by2, rng)
        if res is None:
            continue
        cx1, cy1, cx2, cy2, gt = res
        assert cx1 <= bx1 and cy1 <= by1 and cx2 >= bx2 and cy2 >= by2
        expected = rbg.clamp_and_normalize_box(bx1 - cx1, by1 - cy1, bx2 - cx1, by2 - cy1, cx2 - cx1, cy2 - cy1)
        assert gt == expected
        hits += 1
    assert hits >= 5

    # Disjoint negative crop has zero overlap with avoided box
    avoid = [(10.0, 10.0, 80.0, 70.0)]
    neg_hits = 0
    for _ in range(20):
        crop = rbg.sample_disjoint_negative_crop(320, 240, avoid, rng)
        if crop is None:
            continue
        cx1, cy1, cx2, cy2 = crop
        assert not (min(cx2, 80.0) > max(cx1, 10.0) + 2.0 and min(cy2, 70.0) > max(cy1, 10.0) + 2.0)
        neg_hits += 1
    assert neg_hits >= 5


def test_real_box_grounding_license_and_sealed_firewall_dropping(tmp_path: Path) -> None:
    bucket_root = tmp_path / "bucket"
    sealed_harness = bucket_root / "eval_harness" / "span_eval_sealed_v1"
    sealed_harness.mkdir(parents=True)
    sealed_text = "Confidential medical chart text from sealed text suite alpha."
    _write_jsonl(
        sealed_harness / "manifest_sealed_v1.jsonl",
        [{"case_id": "sealed_txt_1", "state": sealed_text}],
    )
    fw_idx = ef.build_firewall_index(bucket_root)
    fw_path = bucket_root / "eval_harness" / "eval_firewall_v1.json"
    fw_idx.save(fw_path)

    # Sealed multi-image box dir + OOD image denylist
    sealed_box_dir = bucket_root / "eval_harness" / "multi_image_box_sealed_v1"
    (sealed_box_dir / "images").mkdir(parents=True)
    sealed_raw_png = _make_rgb_bytes(9001, compress_level=1)
    # Different PNG compression level -> different raw SHA-256, identical RGB pixel SHA-256
    im_tmp = Image.open(io.BytesIO(sealed_raw_png)).convert("RGB")
    buf_recomp = io.BytesIO()
    im_tmp.save(buf_recomp, format="PNG", compress_level=9)
    sealed_recomp_png = buf_recomp.getvalue()
    assert ef.bytes_sha256(sealed_raw_png) != ef.bytes_sha256(sealed_recomp_png)

    (sealed_box_dir / "images" / "sealed_scene_0.png").write_bytes(sealed_raw_png)
    sealed_box_desc = "crimson velvet armchair near corner lamp"
    _write_jsonl(
        sealed_box_dir / "manifest_sealed_v1.jsonl",
        [{"case_id": "sealed_box_0", "description": sealed_box_desc}],
    )

    ood_img_bytes = _make_rgb_bytes(9002)
    ood_denylist_path = tmp_path / "ood_denylist.json"
    ood_denylist_path.write_text(json.dumps([ef.bytes_sha256(ood_img_bytes)]), encoding="utf-8")

    # 6-gram eval suites (>= 25 docs)
    eval_6g_phrase = "industrial turbine blade inspection gauge reading twelve"
    fixed1k_path = bucket_root / "eval_harness" / "eval" / "fixed-1k.jsonl.gz"
    _write_jsonl(
        fixed1k_path,
        [{"id": "fx0", "state": f"Checklist note: {eval_6g_phrase} today."}]
        + [{"id": f"fx{i}", "state": f"Benign fixed benchmark doc number {i}."} for i in range(1, 20)],
        gzipped=True,
    )
    eval_cal_dir = bucket_root / "eval_cal"
    _write_parquet(
        eval_cal_dir / "v11_val_balanced.parquet",
        [{"id": f"v{i}", "state": f"Validation doc item {i}."} for i in range(15)],
    )

    fixtures = tmp_path / "fixtures"
    ref_rows: list[dict[str, Any]] = []
    # Clean photographic rows across distinct descriptions & objects in top-left quadrant
    clean_labels = [
        "navy wool coat",
        "brass kettle",
        "emerald bicycle",
        "wooden stool",
        "ceramic pitcher",
        "silver laptop",
        "leather satchel",
        "ceramic vase",
        "yellow umbrella",
        "stone sculpture",
    ]
    for idx, label in enumerate(clean_labels):
        ref_rows.append(
            {
                "image": {"bytes": _make_rgb_bytes(100 + idx)},
                "image_id": 1000 + idx,
                "ann_id": 2000 + idx,
                "img_width": 320,
                "img_height": 240,
                "bbox": [20.0, 20.0, 64.0, 52.0],
                "text": label,
            }
        )

    # Inject 5 contamination cases that MUST be dropped
    ref_rows.extend(
        [
            {
                "image": {"bytes": sealed_raw_png},
                "image_id": 9901,
                "ann_id": 9901,
                "img_width": 320,
                "img_height": 240,
                "bbox": [20.0, 20.0, 64.0, 52.0],
                "text": "raw sealed image leak",
            },
            {
                "image": {"bytes": sealed_recomp_png},
                "image_id": 9902,
                "ann_id": 9902,
                "img_width": 320,
                "img_height": 240,
                "bbox": [20.0, 20.0, 64.0, 52.0],
                "text": "recompressed rgb pixel leak",
            },
            {
                "image": {"bytes": ood_img_bytes},
                "image_id": 9903,
                "ann_id": 9903,
                "img_width": 320,
                "img_height": 240,
                "bbox": [20.0, 20.0, 64.0, 52.0],
                "text": "ood denylist leak",
            },
            {
                "image": {"bytes": _make_rgb_bytes(9904)},
                "image_id": 9904,
                "ann_id": 9904,
                "img_width": 320,
                "img_height": 240,
                "bbox": [20.0, 20.0, 64.0, 52.0],
                "text": sealed_box_desc,
            },
            {
                "image": {"bytes": _make_rgb_bytes(9905)},
                "image_id": 9905,
                "ann_id": 9905,
                "img_width": 320,
                "img_height": 240,
                "bbox": [20.0, 20.0, 64.0, 52.0],
                "text": eval_6g_phrase,
            },
        ]
    )
    _write_parquet(fixtures / "hao05__refcocoplus_train" / "train-00000.parquet", ref_rows)

    out_dir = bucket_root / "data_packs" / "real_box_grounding_v1"

    # Strict commercial_clean license check
    for bad_lic in ("ODC-BY", "CC-BY-SA-4.0", "CC-BY-NC-4.0"):
        with pytest.raises(ValueError, match="Disallowed source license"):
            rbg.build_real_box_grounding_v1_pack(
                out_dir=out_dir,
                firewall_path=fw_path,
                num_shards=1,
                pairs_per_shard=10,
                local_fixtures_dir=fixtures,
                source_license=bad_lic,
            )

    # Fail-closed missing firewall check
    with pytest.raises(FileNotFoundError):
        rbg.build_real_box_grounding_v1_pack(
            out_dir=out_dir,
            firewall_path=tmp_path / "missing_fw.json",
            num_shards=1,
            pairs_per_shard=10,
            local_fixtures_dir=fixtures,
        )

    rc = rbg.main(
        [
            "--out-dir",
            str(out_dir),
            "--firewall",
            str(fw_path),
            "--fixed1k-path",
            str(fixed1k_path),
            "--eval-cal-dir",
            str(eval_cal_dir),
            "--sealed-box-dir",
            str(sealed_box_dir),
            "--extra-image-denylist-json",
            str(ood_denylist_path),
            "--local-fixtures-dir",
            str(fixtures),
            "--bucket-root",
            str(bucket_root),
            "--num-shards",
            "1",
            "--pairs-per-shard",
            "36",
            "--seed",
            "20261201",
        ]
    )
    assert rc == 0

    receipt = json.loads((out_dir / "eval_firewall_receipt.json").read_text(encoding="utf-8"))
    assert receipt["verdict"] == "GO"
    assert receipt["total_violations"] == 0
    assert receipt["residual_violations"] == 0
    assert receipt["sealed_image_collisions"] == 3
    assert receipt["eval_firewall_collisions_dropped"] == 1
    assert receipt["six_gram_collisions_dropped"] == 1

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["license_tier"] == "commercial_clean"
    assert manifest["firewall_status"] == "PASS"
    assert "shard_00.jsonl" in manifest["shard_files"]

    records = [json.loads(line) for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) >= 28
    regimes: set[str] = set()
    for rec in records:
        assert rec["split"] == "train"
        assert rec["license_tier"] == "commercial_clean"
        assert rec["description"] != sealed_box_desc
        assert rec["description"] != eval_6g_phrase
        regimes.add(rec["regime"])
        # Verify JPEGs exist at relative paths for Vast /dev/shm portability
        with Image.open(out_dir / rec["scene_rel"]) as sc_im, Image.open(out_dir / rec["exemplar_rel"]) as ex_im:
            assert sc_im.size[0] > 0 and ex_im.size[0] > 0
        if rec["present"]:
            box = rec["gt_box"]
            assert isinstance(box, list) and len(box) == 4
            y1, x1, y2, x2 = box
            assert 0.0 <= y1 < y2 <= 1.0
            assert 0.0 <= x1 < x2 <= 1.0
        else:
            assert rec["gt_box"] is None

    assert regimes == {"full_scene", "multiscale_crop", "same_scene_hard_neg", "cross_scene_neg"}


def _write_png_file(path: Path, raw_bytes: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw_bytes)
    return path


def test_real_vision_commercial_clean_gate_and_infonce_caption_invariant(tmp_path: Path) -> None:
    for ok_lic in ("Apache-2.0", "MIT", "CC-BY-4.0", "CC0-1.0"):
        rvv.assert_commercial_clean_vision_source("HuggingFaceM4/A-OKVQA", ok_lic, split="train")

    blocked_cases = [
        ("allenai/pixmo-points", "ODC-BY", "train"),
        ("karpo_kd_pack", "Apache-2.0", "train"),
        ("lmms-lab/MME", "Apache-2.0", "train"),
        ("HuggingFaceM4/A-OKVQA", "CC-BY-SA-4.0", "train"),
        ("HuggingFaceM4/A-OKVQA", "CC-BY-NC-4.0", "train"),
        ("HuggingFaceM4/A-OKVQA", "Apache-2.0", "val"),
        ("HuggingFaceM4/A-OKVQA", "Apache-2.0", "validation"),
        ("HuggingFaceM4/A-OKVQA", "Apache-2.0", "test"),
        ("HuggingFaceM4/A-OKVQA", "Apache-2.0", "dev"),
    ]
    for repo, lic, sp in blocked_cases:
        with pytest.raises(ValueError):
            rvv.assert_commercial_clean_vision_source(repo, lic, split=sp)

    # Fail-closed missing & empty firewall checks
    with pytest.raises(FileNotFoundError):
        rvv._load_fail_closed_eval_firewall(tmp_path / "missing_fw.json")
    empty_fw = tmp_path / "empty_fw.json"
    empty_fw.write_text(json.dumps({"text_hashes": [], "case_ids": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="empty index"):
        rvv._load_fail_closed_eval_firewall(empty_fw)

    # Direct _validate_admit_vision_row checks for negative_noul_caption_leak, pixel SHA, text, and 6-gram
    sealed_text = "Confidential diagnostic ultrasound chart sealed alpha."
    fw_idx = ef.EvalFirewallIndex(
        text_hashes={ef.text_fingerprint(sealed_text)},
        case_ids={"sealed_case_vis_1"},
    )
    six_fw = SixGramFirewall(n=6, max_eval_df_frac=0.05)
    six_phrase = "hydraulic pressure manifold valve exceeded threshold"
    six_fw.add_protected(f"Eval stem: {six_phrase} during run.")

    sealed_png = _make_rgb_bytes(7701, size=(512, 512), compress_level=1)
    ood_pixel_hashes = {rvv.compute_image_pixel_sha256(sealed_png)}
    # Recompress same RGB pixels -> different raw bytes SHA, identical pixel SHA
    im_recomp = Image.open(io.BytesIO(sealed_png)).convert("RGB")
    buf = io.BytesIO()
    im_recomp.save(buf, format="PNG", compress_level=9)
    recomp_png = buf.getvalue()
    assert ef.bytes_sha256(recomp_png) != ef.bytes_sha256(sealed_png)

    clean_png = _make_rgb_bytes(7702, size=(512, 512))
    drops: Counter[str] = Counter()
    seen_sigs: set[str] = set()
    seen_uids: set[str] = set()

    # 1. Negative noul carrying non-None infonce_caption MUST be rejected
    bad_neg = make_wave3_row(
        uid="neg_cap_leak",
        source="aokvqa_train_r1",
        benchmark="A-OKVQA",
        split="train",
        question_type="noul",
        task_name="visual_reasoning_verify",
        bucket="claim_verify",
        license_name="Apache-2.0",
        question="Does the photo show a bright red lighthouse?",
        options_json=json.dumps({"false": "No", "true": "Yes"}),
        gold_key="false",
        image_bytes=clean_png,
        width=512,
        height=512,
        infonce_caption=None,
    )
    bad_neg["infonce_caption"] = "Should never be populated on false noul"
    assert (
        rvv._validate_admit_vision_row(
            bad_neg,
            fw_index=fw_idx,
            six_fw=six_fw,
            ood_raw_hashes=set(),
            ood_pixel_hashes=ood_pixel_hashes,
            seen_row_sigs=seen_sigs,
            seen_uids=seen_uids,
            drop_stats=drops,
        )
        is None
    )
    assert drops["negative_noul_caption_leak"] == 1

    # 2. Pixel-identical recompressed sealed image MUST be rejected
    bad_img = dict(bad_neg, uid="pix_leak", gold_key="true", infonce_caption="Safe positive caption", image_bytes=recomp_png)
    assert (
        rvv._validate_admit_vision_row(
            bad_img,
            fw_index=fw_idx,
            six_fw=six_fw,
            ood_raw_hashes=set(),
            ood_pixel_hashes=ood_pixel_hashes,
            seen_row_sigs=seen_sigs,
            seen_uids=seen_uids,
            drop_stats=drops,
        )
        is None
    )
    assert drops["sealed_image_pixel_collision"] == 1

    # 3. 6-gram overlap inside options_json MUST be rejected
    bad_6g = dict(
        bad_neg,
        uid="six_opt_leak",
        question_type="choice",
        gold_key="a",
        options_json=json.dumps({"a": f"The {six_phrase} abruptly.", "b": "Safe other choice."}),
        infonce_caption="Safe positive caption.",
    )
    assert (
        rvv._validate_admit_vision_row(
            bad_6g,
            fw_index=fw_idx,
            six_fw=six_fw,
            ood_raw_hashes=set(),
            ood_pixel_hashes=ood_pixel_hashes,
            seen_row_sigs=seen_sigs,
            seen_uids=seen_uids,
            drop_stats=drops,
        )
        is None
    )
    assert drops["six_gram_collision"] == 1


def test_real_vision_vqa_ocr_v1_end_to_end_schema_and_balance(tmp_path: Path) -> None:
    bucket_root = tmp_path / "bucket"
    sealed_dir = bucket_root / "eval_harness" / "span_eval_sealed_v1"
    sealed_dir.mkdir(parents=True)
    sealed_q = "What confidential routing number appears on sealed bank slip seventy-nine?"
    _write_jsonl(
        sealed_dir / "manifest_sealed_v1.jsonl",
        [{"case_id": "sealed_vis_case_01", "state": sealed_q}],
    )
    fw_idx = ef.build_firewall_index(bucket_root)
    fw_path = bucket_root / "eval_harness" / "eval_firewall_v1.json"
    fw_idx.save(fw_path)

    # Sealed image dir with 1 sealed PNG
    sealed_box_imgs = bucket_root / "eval_harness" / "multi_image_box_sealed_v1" / "images"
    sealed_png_bytes = _make_rgb_bytes(8801, size=(512, 512), compress_level=1)
    _write_png_file(sealed_box_imgs / "sealed_eval_01.png", sealed_png_bytes)

    # 6-gram eval suites (>= 25 docs)
    six_phrase = "titanium alloy fastener torque specification forty two"
    fixed1k_path = bucket_root / "eval_harness" / "eval" / "fixed-1k.jsonl.gz"
    _write_jsonl(
        fixed1k_path,
        [{"id": "fx0", "state": f"Eval check: {six_phrase} verified."}]
        + [{"id": f"fx{i}", "state": f"Distinct fixed eval stem {i}."} for i in range(1, 20)],
        gzipped=True,
    )
    eval_cal_dir = bucket_root / "eval_cal"
    _write_parquet(
        eval_cal_dir / "v11_val_balanced.parquet",
        [{"id": f"v{i}", "state": f"Validation doc item {i}."} for i in range(15)],
    )

    fixtures = tmp_path / "fixtures"
    img_dir = tmp_path / "imgs"

    def _img_obj(seed: int) -> dict[str, str]:
        p = _write_png_file(img_dir / f"img_{seed}.png", _make_rgb_bytes(seed, size=(512, 512)))
        return {"path": str(p)}

    # 1. A-OKVQA (Apache-2.0): clean + 6-gram leak + firewall text leak
    aok_rows = []
    for i in range(6):
        aok_rows.append(
            {
                "question": f"What sport equipment is visible on court {i}?",
                "choices": ["tennis racket", "bowling ball", "hockey puck", "cricket bat"],
                "correct_choice_idx": 0,
                "rationales": [f"A yellow ball and strung tennis racket rest on court {i}."],
                "image": _img_obj(100 + i),
            }
        )
    aok_rows.append(
        {
            "question": f"What is the {six_phrase} here?",
            "choices": ["alpha", "beta", "gamma", "delta"],
            "correct_choice_idx": 0,
            "rationales": ["Torque reading note."],
            "image": _img_obj(199),
        }
    )
    _write_jsonl(fixtures / "HuggingFaceM4__A-OKVQA" / "train.jsonl", aok_rows)

    # 2. DocVQA (MIT): train rows + val/test non-train splits that MUST be excluded
    doc_rows = [
        {
            "data_split": "train",
            "question": f"What invoice total is printed on receipt {i}?",
            "answers": [f"${120 + i}.50"],
            "image": _img_obj(200 + i),
        }
        for i in range(5)
    ] + [
        {
            "data_split": "val",
            "question": "What val split receipt total is printed?",
            "answers": ["$999.00"],
            "image": _img_obj(298),
        },
        {
            "data_split": "test",
            "question": "What test split receipt total is printed?",
            "answers": ["$888.00"],
            "image": _img_obj(299),
        },
    ]
    _write_jsonl(fixtures / "pixparse__docvqa-single-page-questions" / "train.jsonl", doc_rows)

    # 3. TextVQA (CC-BY-4.0): clean + sealed image leak + prior Wave 2 duplicate
    dup_img = _img_obj(300)
    prior_wave2_dir = tmp_path / "prior_wave2"
    prior_wave2_dir.mkdir(parents=True)
    # Match exact question that format_natural_question or build_real_vision emits? Note prior dedup uses (raw_jpeg_sha, question_fp);
    # Test pixel-identical sealed image leak in TextVQA (triggers sealed_image_pixel_collision in _encode_safe)
    sealed_recomp_path = img_dir / "sealed_recomp.png"
    buf_s = io.BytesIO()
    Image.open(io.BytesIO(sealed_png_bytes)).convert("RGB").save(buf_s, format="PNG", compress_level=9)
    _write_png_file(sealed_recomp_path, buf_s.getvalue())

    txt_rows = [
        {
            "question": f"What street sign number is painted on shopfront {i}?",
            "answers": [f"Suite {40 + i}"],
            "image": dup_img if i == 0 else _img_obj(300 + i),
        }
        for i in range(5)
    ] + [
        {
            "question": "What number is on this sealed door?",
            "answers": ["404"],
            "image": {"path": str(sealed_recomp_path)},
        }
    ]
    _write_jsonl(fixtures / "Multimodal-Fatima__TextVQA_train" / "train.jsonl", txt_rows)

    # 4. ChartQA (MIT)
    chart_rows = [
        {
            "query": f"What value did series A reach in quarter {i + 1}?",
            "label": [f"{25 + i * 5}%"],
            "image": _img_obj(400 + i),
        }
        for i in range(5)
    ]
    _write_jsonl(fixtures / "HuggingFaceM4__ChartQA" / "train.jsonl", chart_rows)

    # 5. TallyQA (MIT via the_cauldron)
    tally_rows = [
        {
            "images": [_img_obj(500 + i)],
            "texts": [{"user": f"How many bicycles are parked near rack {i}?", "assistant": str(2 + (i % 4))}],
        }
        for i in range(5)
    ]
    _write_jsonl(fixtures / "HuggingFaceM4__the_cauldron" / "tallyqa.jsonl", tally_rows)

    # 6. TextCaps (>= 10 captions so caption_pool >= 8 emits choice + noul pairs)
    cap_rows = [
        {
            "images": [_img_obj(600 + i)],
            "texts": [{"user": "Describe the image.", "assistant": f"A bright blue delivery van parked outside bakery storefront number {i + 10}."}],
        }
        for i in range(12)
    ]
    _write_jsonl(fixtures / "HuggingFaceM4__the_cauldron" / "textcaps.jsonl", cap_rows)

    out_dir = bucket_root / "data_packs" / "real_vision_vqa_ocr_v1"
    rc = rvv.main(
        [
            "--out-dir",
            str(out_dir),
            "--firewall",
            str(fw_path),
            "--fixed1k-path",
            str(fixed1k_path),
            "--eval-cal-dir",
            str(eval_cal_dir),
            "--sealed-box-images-dir",
            str(sealed_box_imgs),
            "--prior-pack-dirs",
            str(prior_wave2_dir),
            "--local-fixtures-dir",
            str(fixtures),
            "--target-aokvqa",
            "8",
            "--target-docvqa",
            "6",
            "--target-textvqa",
            "6",
            "--target-chartqa",
            "6",
            "--target-tallyqa",
            "6",
            "--target-captions",
            "12",
            "--seed",
            "20261204",
        ]
    )
    assert rc == 0

    shard0 = out_dir / "real_vision_vqa_ocr_0000.parquet"
    assert shard0.is_file()
    table = pq.read_table(str(shard0))
    assert table.schema.equals(OMNI_V3_WAVE3_SCHEMA)

    receipt = json.loads((out_dir / "eval_firewall_receipt.json").read_text(encoding="utf-8"))
    assert receipt["verdict"] == "GO"
    assert receipt["total_violations"] == 0
    assert receipt["six_gram_collisions"] == 0
    assert receipt["sealed_image_collisions"] == 0
    assert receipt["negative_noul_caption_leaks"] == 0
    assert receipt["dropped_counts"].get("non_train_split_excluded", 0) == 2
    assert receipt["dropped_counts"].get("sealed_image_pixel_collision", 0) >= 1

    nb = receipt["noul_label_balance"]
    assert nb["total"] > 0
    assert nb["true_count"] == nb["false_count"]
    assert nb["true_frac"] == 0.5

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["eval_firewall_verdict"] == "GO"
    assert manifest["eval_firewall_total_violations"] == 0
    assert manifest["infonce_positive_rows"] > 0

    rows = table.to_pylist()
    assert len(rows) == manifest["total_rows"]
    for r in rows:
        assert r["license_tier"] == "commercial_clean"
        assert r["split"] == "train"
        assert r["license"] in ("Apache-2.0", "MIT", "CC-BY-4.0", "CC0-1.0")
        qt = r["question_type"]
        gk = str(r["gold_key"]).lower()
        if qt == "noul" and gk != "true":
            assert r["infonce_caption"] is None
            assert r["transcript"] is None
        else:
            assert isinstance(r["infonce_caption"], str) and len(r["infonce_caption"]) >= 6
