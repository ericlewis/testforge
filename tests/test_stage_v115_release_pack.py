"""CPU unit tests for `scripts/stage_v115_release_pack.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import stage_v115_release_pack as stager  # noqa: E402


def _make_fake_bundle(
    root: Path,
    *,
    weights: bytes = b"v114-weights",
    head: bytes = b"v114-head",
    cal_a: list[float] | None = None,
    release_date: str = "2026-12-01",
    dtype: str = "float32",
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(
        json.dumps({"model_type": "ultrabert", "hidden_size": 768, "dtype": dtype}),
        encoding="utf-8",
    )
    (root / "decision_config.json").write_text(
        json.dumps(
            {
                "head_type": "hybrid_sab",
                "max_position_window": 16384,
                "release_date": release_date,
                "cal_a": cal_a or [0.4, 0.4, 0.7],
                "cal_b": [0.0, 0.0, 0.0],
            }
        ),
        encoding="utf-8",
    )
    (root / "model.safetensors").write_bytes(weights)
    (root / "joint_head.safetensors").write_bytes(head)
    stager.write_sha256sums(root)


def test_stage_bf16_bundle_non_destructive_and_sha256_verified(tmp_path: Path) -> None:
    src = tmp_path / "src_v115"
    dst = tmp_path / "out_v115" / "bf16"
    _make_fake_bundle(src, weights=b"v115-new-weights")

    info = stager.stage_v115_bf16_bundle(
        src,
        dst,
        max_position_window=32768,
        release_date="2026-12-01",
        release_version="v1.1.5",
        cast_weights=False,
    )
    assert info["sha256_verified"] is True
    assert info["file_count"] == 4
    assert info["max_position_window"] == 32768
    assert info["release_version"] == "v1.1.5"

    # Source untouched
    orig_dc = json.loads((src / "decision_config.json").read_text(encoding="utf-8"))
    assert orig_dc["max_position_window"] == 16384
    assert "release_version" not in orig_dc

    # Tampering breaks verify_sha256sums
    (dst / "model.safetensors").write_bytes(b"corrupted")
    check = stager.verify_sha256sums(dst)
    assert check["ok"] is False
    assert any("model.safetensors" in m for m in check["mismatches"])


def test_refuses_in_place_staging(tmp_path: Path) -> None:
    src = tmp_path / "same"
    _make_fake_bundle(src)
    with pytest.raises(ValueError, match="in-place"):
        stager.stage_v115_bf16_bundle(src, src, cast_weights=False)


def test_provenance_diff_vs_v114_tracks_weight_and_config_changes(tmp_path: Path) -> None:
    inc = tmp_path / "v114_bf16"
    cand_src = tmp_path / "v115_src"
    cand_dst = tmp_path / "v115_pack" / "bf16"
    _make_fake_bundle(inc, weights=b"v114-enc", head=b"shared-head", dtype="bfloat16")
    _make_fake_bundle(cand_src, weights=b"v115-enc-updated", head=b"shared-head", cal_a=[0.42, 0.41, 0.69])

    stager.stage_v115_bf16_bundle(cand_src, cand_dst, cast_weights=False)
    diff = stager.compute_bundle_provenance_diff(inc, cand_dst)

    assert diff["incumbent_found"] is True
    assert diff["incumbent_revision"] == stager.INCUMBENT_V114_HUB_REVISIONS["bf16"]
    assert diff["weights_modified"] is True
    assert "model.safetensors" in diff["files_changed"]
    assert "joint_head.safetensors" in diff["files_unchanged"]
    assert "cal_a" in diff["decision_config_diff"]["changed_keys"]
    assert "release_version" in diff["decision_config_diff"]["changed_keys"]
    assert diff["weight_size_deltas"]["model.safetensors"]["delta_bytes"] == len(b"v115-enc-updated") - len(b"v114-enc")


def test_cli_stages_local_pack_and_blocks_hub_push(tmp_path: Path) -> None:
    inc = tmp_path / "v114_bf16"
    src = tmp_path / "v115_src"
    out = tmp_path / "v115_pack"
    gate = tmp_path / "gate.json"
    merge = tmp_path / "merge.json"
    _make_fake_bundle(inc, weights=b"v114-enc", dtype="bfloat16")
    _make_fake_bundle(src, weights=b"v115-enc")
    gate.write_text(json.dumps({"verdict": "GO", "passed": True}), encoding="utf-8")
    merge.write_text(json.dumps({"preset": "v115_asymcb_r5_08_s6", "donors": ["H1", "H2a", "H2b", "R5"]}), encoding="utf-8")

    # Verify CLI has no --push flag (HF Hub push blocked by design)
    parser = stager.build_parser()
    assert "--push" not in parser._option_string_actions

    rc = stager.main(
        [
            "--src-dir",
            str(src),
            "--out-dir",
            str(out),
            "--incumbent-v114-dir",
            str(inc),
            "--skip-quants",
            "--no-cast-weights",
            "--gate-report",
            str(gate),
            "--merge-manifest",
            str(merge),
        ]
    )
    assert rc == 0
    manifest_path = out / "v115_release_pack_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["pushed_to_hub"] is False
    assert manifest["hub_push_blocked_by_design"] is True
    assert manifest["all_sha256_verified"] is True
    assert manifest["gate_report"]["verdict"] == "GO"
    assert manifest["merge_manifest"]["preset"] == "v115_asymcb_r5_08_s6"
    assert manifest["provenance_diff_vs_v114"]["weights_modified"] is True
