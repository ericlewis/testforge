"""CPU unit tests for scripts/stage_v114_release_pack.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "stage_v114_release_pack.py"
    spec = importlib.util.spec_from_file_location("stage_v114_release_pack", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_patch_decision_config_preserves_calibration():
    mod = _load_module()
    orig = {
        "backbone_id": "ericlewis/herb-150m",
        "max_seq_len": 16384,
        "cal_a": [0.267, -0.137, 0.341],
        "cal_b": [-0.044, 0.313, 0.0],
    }
    patched = mod.patch_decision_config(orig, max_position_window=32768, release_date="2026-12-01")
    assert patched["max_position_window"] == 32768
    assert patched["release_date"] == "2026-12-01"
    assert patched["cal_a"] == orig["cal_a"]
    assert patched["cal_b"] == orig["cal_b"]
    assert "max_position_window" not in orig


def test_write_sha256sums_hashes_all_files(tmp_path: Path):
    mod = _load_module()
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    sums = mod.write_sha256sums(tmp_path)
    assert set(sums.keys()) == {"a.txt", "b.json"}
    lines = (tmp_path / "SHA256SUMS").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert lines[0].endswith("  a.txt")
    assert lines[1].endswith("  b.json")
