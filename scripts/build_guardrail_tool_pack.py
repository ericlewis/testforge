#!/usr/bin/env python3
"""CLI builder for the commercial-clean, zero-leakage `guardrail_tool_v2` data pack.

Outputs (`--out-dir`, default `~/bucket/data_packs/guardrail_tool_v2`):
  - `train.jsonl` (`parse_tern_parquet_row`-compatible `noul` + `choice` + multi-question `When2Call` records)
  - `manifest.json` (`typed_decisions_master_v1`-compatible metadata)
  - `eval_firewall_receipt.json` (`verdict: "GO"`, `total_violations: 0`)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from testforge.data.guardrail_tool_pack import build_guardrail_tool_pack  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build commercial-clean guardrail_tool_v2 training pack")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("~/bucket/data_packs/guardrail_tool_v2").expanduser(),
    )
    ap.add_argument("--target-rows", type=int, default=46_000)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--snapshot-dir", type=Path, default=None)
    ap.add_argument("--when2call-snapshot-dir", type=Path, default=None)
    ap.add_argument(
        "--firewall",
        type=Path,
        default=Path("~/bucket/eval_harness/eval_firewall_v1.json").expanduser(),
    )
    ap.add_argument(
        "--fixed1k",
        type=Path,
        default=Path("~/bucket/eval_harness/eval/fixed-1k.jsonl.gz").expanduser(),
    )
    ap.add_argument(
        "--eval-cal-dir",
        type=Path,
        default=Path("~/bucket/eval_cal").expanduser(),
    )
    ap.add_argument("--no-download", action="store_true", help="Do not call hf_hub_download for missing slices")
    ap.add_argument("--offline-smoke", action="store_true", help="Fast pure-offline synthetic smoke build for tests")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    receipt = build_guardrail_tool_pack(
        out_dir=args.out_dir.expanduser(),
        target_rows=args.target_rows,
        seed=args.seed,
        snapshot_dir=args.snapshot_dir.expanduser() if args.snapshot_dir else None,
        when2call_snapshot_dir=args.when2call_snapshot_dir.expanduser() if args.when2call_snapshot_dir else None,
        firewall_path=args.firewall.expanduser() if args.firewall else None,
        fixed1k_path=args.fixed1k.expanduser() if args.fixed1k else None,
        eval_cal_dir=args.eval_cal_dir.expanduser() if args.eval_cal_dir else None,
        allow_download=not args.no_download,
        offline_smoke=args.offline_smoke,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
