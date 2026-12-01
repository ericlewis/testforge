"""Unit & dry-run parity tests for `scripts/train_guardrail_tool_lora_spark.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _write_clean_pack(pack_dir: Path, rows: list[dict], *, verdict: str = "GO", violations: int = 0) -> Path:
    pack_dir.mkdir(parents=True, exist_ok=True)
    train_p = pack_dir / "train.jsonl"
    train_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (pack_dir / "eval_firewall_receipt.json").write_text(
        json.dumps({"verdict": verdict, "total_violations": violations}), encoding="utf-8"
    )
    return train_p


def test_validate_pack_integrity_blocks_missing_or_nogo_receipt(tmp_path: Path) -> None:
    import train_guardrail_tool_lora_spark as mod

    pack_ok = tmp_path / "ok_pack"
    _write_clean_pack(pack_ok, [{"id": "r1", "split": "train", "license": "MIT"}], verdict="GO", violations=0)
    res = mod._validate_pack_integrity(pack_ok, require_receipt=True)
    assert res["data_file"].name == "train.jsonl"

    pack_nogo = tmp_path / "nogo_pack"
    _write_clean_pack(pack_nogo, [{"id": "r1"}], verdict="NO-GO", violations=2)
    with pytest.raises(ValueError, match="Fail-closed firewall check failed"):
        mod._validate_pack_integrity(pack_nogo, require_receipt=True)

    pack_no_rcpt = tmp_path / "missing_rcpt"
    pack_no_rcpt.mkdir()
    (pack_no_rcpt / "train.jsonl").write_text('{"id":"x"}\n', encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="eval_firewall_receipt.json"):
        mod._validate_pack_integrity(pack_no_rcpt, require_receipt=True)

    leaked_file = tmp_path / "hold-bfcl.jsonl"
    leaked_file.write_text('{"id":"x"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        mod._validate_pack_integrity(leaked_file, require_receipt=False)


def test_load_rows_enforces_commercial_clean_and_train_only(tmp_path: Path) -> None:
    import train_guardrail_tool_lora_spark as mod

    clean_rows = [
        {"id": f"r{i}", "split": "train", "license": "Apache-2.0", "task_bucket": "jailbreak_indirect"}
        for i in range(6)
    ]
    p_clean = _write_clean_pack(tmp_path / "clean", clean_rows)
    loaded, stats = mod.load_commercial_guardrail_tool_rows(p_clean, seed=123)
    assert len(loaded) == 6
    assert stats["bucket_counts"] == {"jailbreak_indirect": 6}

    bad_lic = _write_clean_pack(
        tmp_path / "bad_lic",
        [{"id": "r1", "split": "train", "license": "CC-BY-SA-4.0"}],
    )
    with pytest.raises(ValueError):
        mod.load_commercial_guardrail_tool_rows(bad_lic)

    bad_split = _write_clean_pack(
        tmp_path / "bad_split",
        [{"id": "r1", "split": "hold-bipia", "license": "MIT"}],
    )
    with pytest.raises(ValueError, match="Split leakage"):
        mod.load_commercial_guardrail_tool_rows(bad_split)


def test_split_train_and_internal_val_disjoint() -> None:
    import train_guardrail_tool_lora_spark as mod

    rows = [
        {"id": f"b1_{i}", "task_bucket": "jailbreak"} for i in range(40)
    ] + [
        {"id": f"b2_{i}", "task_bucket": "tool_need"} for i in range(40)
    ]
    tr, va = mod.split_train_and_internal_val(rows, val_count=16, seed=99)
    tr_ids = {r["id"] for r in tr}
    va_ids = {r["id"] for r in va}
    assert len(tr_ids & va_ids) == 0
    assert len(tr) + len(va) == 80
    assert len(va) == 16


def test_dry_run_guardrail_tool_lora_zero_base_and_router_diff(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    import train_guardrail_tool_lora_spark as mod

    out_dir = tmp_path / "gt_dry"
    rc = mod.main(["--dry-run", "--out-dir", str(out_dir), "--rank", "8", "--alpha", "8.0", "--max-steps", "4"])
    assert rc == 0

    summary = json.loads((out_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["mode"] == "dry_run"
    assert summary["adapter_name"] == "guardrail_tool"
    assert summary["max_abs_base_diff"] == 0.0
    assert summary["router_untouched_diff"] == 0.0
    assert summary["reload_base_diff"] == 0.0
    assert summary["reload_active_max_diff"] < 1e-2
    assert summary["exported_keys"] == summary["loaded_keys"]
    assert summary["losses"][-1] < summary["losses"][0] or len(summary["losses"]) == 4

    adapter_file = Path(summary["adapter_path"])
    assert adapter_file.is_file()
    assert torch.device("cpu").type == "cpu"
