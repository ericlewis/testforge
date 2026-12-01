"""Unit tests for Omni v3 Wave 3 commercial-clean vision pack & Clairic teacher pipeline (`#712`)."""

from __future__ import annotations

import io
import json
import random
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_omniv3_vision_wave3_pack import (  # noqa: E402
    OMNI_V3_WAVE3_SCHEMA,
    ShardedWave3Writer,
    finalize_wave3_manifest_and_firewall,
    make_wave3_row,
    perturb_count_hard_negative,
    perturb_ocr_hard_negative,
    row_passes_firewall,
)
from generate_clairic_vision_wave3 import (  # noqa: E402
    convert_clairic_output_to_wave3_rows,
    parse_clairic_multi_pair_output,
)
from testforge.eval.eval_firewall import EvalFirewallIndex, bytes_sha256, text_fingerprint  # noqa: E402
from testforge.modeling.omniv3_infonce import extract_positive_infonce_caption  # noqa: E402


def _make_jpeg_bytes(color: tuple[int, int, int] = (200, 30, 30), size: tuple[int, int] = (64, 64)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def test_extract_positive_infonce_caption_wave3_priority_and_negative_guard() -> None:
    # Wave 3 explicit caption is preferred for positive rows
    cap_pos = extract_positive_infonce_caption(
        kind="noul",
        question='Look closely at the photo: is the claim accurate? "A red STOP sign."',
        options={"false": "No", "true": "Yes"},
        gold_key="true",
        infonce_caption="Close-up of a red octagonal STOP sign at a street corner.",
    )
    assert cap_pos == "Close-up of a red octagonal STOP sign at a street corner."

    # Negative noul MUST NEVER emit an InfoNCE caption, even if accidentally passed
    cap_neg = extract_positive_infonce_caption(
        kind="noul",
        question='Look closely at the photo: is the claim accurate? "A blue YIELD sign."',
        options={"false": "No", "true": "Yes"},
        gold_key="false",
        infonce_caption="Should be ignored for false noul",
    )
    assert cap_neg is None

    # Choice row prefers explicit caption when provided
    cap_c = extract_positive_infonce_caption(
        kind="choice",
        question="What does the sign say?",
        options={"a": "STOP", "b": "GO"},
        gold_key="a",
        infonce_caption="Street photo showing a red STOP sign.",
    )
    assert cap_c == "Street photo showing a red STOP sign."


def test_make_wave3_row_enforces_commercial_clean_and_no_negative_caption() -> None:
    ib = _make_jpeg_bytes()
    row_pos = make_wave3_row(
        uid="w3_test_1",
        source="textvqa_train_w3",
        benchmark="TextVQA-Wave3",
        split="train",
        question_type="noul",
        task_name="scene_text_ocr_verify",
        bucket="D_highres_ocr",
        license_name="CC-BY-4.0",
        question='Read the text in `photo`: does it say "STOP"?',
        options_json=json.dumps({"false": "No", "true": "Yes"}),
        gold_key="true",
        image_bytes=ib,
        width=64,
        height=64,
        infonce_caption="A red STOP sign stands on a corner.",
    )
    assert "`photo`" not in row_pos["question"]
    assert row_pos["license_tier"] == "commercial_clean"
    assert row_pos["infonce_caption"] == "A red STOP sign stands on a corner."

    row_neg = make_wave3_row(
        uid="w3_test_2",
        source="textvqa_train_w3",
        benchmark="TextVQA-Wave3",
        split="train",
        question_type="noul",
        task_name="scene_text_ocr_verify",
        bucket="D_highres_ocr",
        license_name="CC-BY-4.0",
        question='Read the text in the photo: does it say "YIELD"?',
        options_json=json.dumps({"false": "No", "true": "Yes"}),
        gold_key="false",
        image_bytes=ib,
        width=64,
        height=64,
        infonce_caption="Must be stripped for false noul",
    )
    assert row_neg["infonce_caption"] is None
    assert row_neg["transcript"] is None

    # Forbidden license blocked
    with pytest.raises(ValueError, match="commercial_clean"):
        make_wave3_row(
            uid="w3_bad_lic",
            source="textvqa_train_w3",
            benchmark="TextVQA-Wave3",
            split="train",
            question_type="choice",
            task_name="ocr",
            bucket="D_highres_ocr",
            license_name="CC-BY-SA-4.0",
            question="What does the sign say?",
            options_json=json.dumps({"a": "STOP", "b": "GO"}),
            gold_key="a",
            image_bytes=ib,
            width=64,
            height=64,
        )

    # Forbidden eval split blocked
    with pytest.raises(ValueError, match="Blocked source/split"):
        make_wave3_row(
            uid="w3_bad_split",
            source="HuggingFaceM4/ChartQA",
            benchmark="ChartQA",
            split="test",
            question_type="choice",
            task_name="chart",
            bucket="D_highres_ocr",
            license_name="MIT",
            question="What is the bar height?",
            options_json=json.dumps({"a": "10", "b": "20"}),
            gold_key="a",
            image_bytes=ib,
            width=64,
            height=64,
        )


def test_clairic_multi_pair_parser_and_wave3_conversion(tmp_path: Path) -> None:
    raw_out = """<think>Checking invoice stamp and total.</think>
```json
{
  "caption": "Scanned invoice stamped UNPAID in red ink with total due $24.50.",
  "pairs": [
    {
      "positive_claim": "The invoice is stamped UNPAID in red ink.",
      "negative_claim": "The invoice is stamped PAID in green ink."
    },
    {
      "positive_claim": "The total amount due on the invoice is $24.50.",
      "negative_claim": "The total amount due on the invoice is $42.50."
    }
  ]
}
```"""
    parsed = parse_clairic_multi_pair_output(raw_out)
    assert len(parsed) == 2

    ib = _make_jpeg_bytes((240, 240, 240))
    rows = convert_clairic_output_to_wave3_rows(
        image_id="inv_001",
        domain="ocr_doc",
        raw_output=raw_out,
        image_bytes=ib,
        width=64,
        height=64,
        firewall_index=EvalFirewallIndex(),
    )
    assert len(rows) == 4
    assert sum(1 for r in rows if r["gold_key"] == "true") == 2
    assert sum(1 for r in rows if r["gold_key"] == "false") == 2
    assert all(r["license"] == "Apache-2.0" and r["license_tier"] == "commercial_clean" for r in rows)
    assert all(r["teacher_model"] == "Cloudflare/clairic-flash" for r in rows)
    assert all(r["infonce_caption"] is not None for r in rows if r["gold_key"] == "true")
    assert all(r["infonce_caption"] is None for r in rows if r["gold_key"] == "false")

    # Write shard & verify fail-closed + finalize + eval_firewall_v1 GO verdict
    writer = ShardedWave3Writer(tmp_path, prefix="vision_wave3_clairic", max_shard_mb=10)
    for r in rows:
        writer.add(r)
    writer.close()
    with pytest.raises(FileNotFoundError, match="Fail-closed"):
        finalize_wave3_manifest_and_firewall(tmp_path, firewall_path=tmp_path / "missing_fw.json")
    fw_file = tmp_path / "fw.json"
    EvalFirewallIndex(text_hashes={text_fingerprint("sealed eval sentinel sentence for test")}).save(fw_file)
    res = finalize_wave3_manifest_and_firewall(tmp_path, firewall_path=fw_file)
    assert res["firewall_receipt"]["verdict"] == "GO"
    assert res["firewall_receipt"]["total_violations"] == 0
    assert res["firewall_receipt"]["firewall_text_hash_count"] == 1
    assert len(res["firewall_receipt"]["firewall_sha256"]) == 64
    assert res["manifest"]["total_rows"] == 4
    assert res["manifest"]["noul_gold_counts"] == {"true": 2, "false": 2}
    assert res["manifest"]["schema_columns"] == OMNI_V3_WAVE3_SCHEMA.names


def test_firewall_blocks_sealed_text_and_image_collisions() -> None:
    ib = _make_jpeg_bytes((12, 34, 56))
    q_sealed = "Does this sealed invoice show a total of $999.99?"
    fw = EvalFirewallIndex(
        text_hashes={text_fingerprint(q_sealed)},
        image_hashes={bytes_sha256(ib)},
    )
    row_txt = make_wave3_row(
        uid="w3_leak_txt",
        source="docvqa_train_w3",
        benchmark="DocVQA-Wave3",
        split="train",
        question_type="noul",
        task_name="ocr",
        bucket="D_highres_ocr",
        license_name="MIT",
        question=q_sealed,
        options_json=json.dumps({"false": "No", "true": "Yes"}),
        gold_key="true",
        image_bytes=_make_jpeg_bytes((1, 2, 3)),
        width=64,
        height=64,
    )
    ok1, reason1 = row_passes_firewall(row_txt, fw)
    assert not ok1 and "sealed_text_collision" in reason1

    row_img = make_wave3_row(
        uid="w3_leak_img",
        source="docvqa_train_w3",
        benchmark="DocVQA-Wave3",
        split="train",
        question_type="noul",
        task_name="ocr",
        bucket="D_highres_ocr",
        license_name="MIT",
        question="Is the header visible on this receipt?",
        options_json=json.dumps({"false": "No", "true": "Yes"}),
        gold_key="true",
        image_bytes=ib,
        width=64,
        height=64,
    )
    ok2, reason2 = row_passes_firewall(row_img, fw)
    assert not ok2 and reason2 == "sealed_image_collision"


def test_hard_negative_perturbers_never_equal_gold() -> None:
    rng = random.Random(42)
    for n in range(0, 12):
        bad = perturb_count_hard_negative(n, rng)
        assert bad >= 0 and bad != n
    for ans in ("$24.50", "2024", "STOP", "17"):
        bad = perturb_ocr_hard_negative(ans, ["YIELD", "PAID", "UNPAID", "$19.00"], rng)
        assert bad.lower() != ans.lower()


def test_load_wave2_vision_pack_supports_multi_dir_wave3_and_infonce_caption(tmp_path: Path) -> None:
    from train_omni_v3_wave2 import load_wave2_vision_pack

    d1 = tmp_path / "wave2"
    d2 = tmp_path / "wave3"
    ib = _make_jpeg_bytes((10, 200, 10))
    w1 = ShardedWave3Writer(d1, prefix="vision_wave2_train", max_shard_mb=10)
    w1.add(
        make_wave3_row(
            uid="w2_1",
            source="textvqa_train_w3",
            benchmark="TextVQA",
            split="train",
            question_type="choice",
            task_name="ocr",
            bucket="A_general_vqa",
            license_name="CC-BY-4.0",
            question="What word is written on the sign?",
            options_json=json.dumps({"a": "STOP", "b": "GO"}),
            gold_key="a",
            image_bytes=ib,
            width=64,
            height=64,
            infonce_caption="A street sign reading STOP.",
        )
    )
    w1.close()

    w2 = ShardedWave3Writer(d2, prefix="vision_wave3_clairic", max_shard_mb=10)
    w2.add(
        make_wave3_row(
            uid="w3_1",
            source="clairic_flash_teacher_w3",
            benchmark="ClairicFlash",
            split="train",
            question_type="noul",
            task_name="verify",
            bucket="D_highres_ocr",
            license_name="Apache-2.0",
            question='Does the image show "UNPAID"?',
            options_json=json.dumps({"false": "No", "true": "Yes"}),
            gold_key="false",
            image_bytes=ib,
            width=64,
            height=64,
            infonce_caption="Should be stripped",
            teacher_model="Cloudflare/clairic-flash",
        )
    )
    w2.close()

    buckets = load_wave2_vision_pack(f"{d1},{d2}", max_per_bucket=100, seed=1)
    all_rows = [r for rows in buckets.values() for r in rows]
    assert len(all_rows) == 2
    by_id = {r["id"]: r for r in all_rows}
    assert by_id["w2_1"]["infonce_caption"] == "A street sign reading STOP."
    assert by_id["w3_1"]["infonce_caption"] is None


def test_wave3_launcher_stage3_cli_flags_match_stage3_box_parser() -> None:
    import ast
    import re

    launcher = (REPO_ROOT / "scripts" / "launch_omniv3_wave3_8gpu.sh").read_text(encoding="utf-8")
    m = re.search(r'"\$STAGE3_BOX"(.+?)>\s*"\$OUT_DIR/', launcher, flags=re.S)
    assert m is not None, "Could not locate $STAGE3_BOX invocation in launch_omniv3_wave3_8gpu.sh"
    raw_block = m.group(1).replace("\\\n", " ")
    flags = re.findall(r"(--[a-z0-9-]+)", raw_block)
    assert "--w25-ckpt" in flags
    assert "--lora-rank" in flags and "--lora-alpha" in flags and "--default-image-tokens" in flags
    assert "--stage2-ckpt" not in flags and "--vision-pack-dir" not in flags

    tree = ast.parse((REPO_ROOT / "scripts" / "train_omni_v3_stage3_box.py").read_text(encoding="utf-8"))
    known: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                    known.add(arg.value)
    assert "--w25-ckpt" in known
    unknown = [f for f in flags if f not in known]
    assert unknown == [], f"Unknown Stage-3 box CLI flags in launcher: {unknown}"


