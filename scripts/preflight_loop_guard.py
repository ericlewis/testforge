#!/usr/bin/env python3
"""Zero-GPU pre-flight & post-run invariants enforcing Loop Engineering principles #5/#7/#9.

Checks:
  --check-dataset <jsonl>:
      1) Toxic sources (`v41_causal_cladder`, `stage13_cladder_prob`) == 0
      2) Pure-gold protected families (`wave8_1_email_hygiene`, `cfcolor`,
         `synthetic_color_v37`) with non-empty gold do not carry `teacher_probs`
         overwriting ground truth.
  --check-calib <calib.json>:
      1) `zero_bias` invariant (`abs(b) == 0.0` for `noul` and `yesno`)
      2) Strictly positive finite temperatures (`T > 0`) for present keys.
  --check-di-run <dir> [--revision <sha40>] [--skip-results-scan]:
      1) `scores.json` reports `complete == True` and `completed > 0`
      2) `environment.json` enforces `on_overflow == "error"`
      3) `results.jsonl(.gz)` (or `benchmark-summary.json` when `--skip-results-scan`)
         has zero `error` rows.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping

TOXIC_SOURCES = frozenset({"v41_causal_cladder", "stage13_cladder_prob"})
TOXIC_ID_PREFIXES = ("stage13_cladder", "v41_causal_cladder")
PURE_GOLD_PROTECTED_MARKERS = ("wave8_1_email_hygiene", "cfcolor", "synthetic_color_v37")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


def _haystack(row: Mapping[str, Any]) -> str:
    return (
        f"{row.get('source') or ''} "
        f"{row.get('source_family') or ''} "
        f"{row.get('id') or ''}"
    ).lower()


def is_toxic_row(row: Mapping[str, Any]) -> bool:
    """Return True if a training row belongs to a known-toxic contamination source."""
    src = str(row.get("source") or "")
    sf = str(row.get("source_family") or "")
    rid = str(row.get("id") or "")
    return src in TOXIC_SOURCES or sf in TOXIC_SOURCES or rid.startswith(TOXIC_ID_PREFIXES)


def has_nonempty_gold(row: Mapping[str, Any]) -> bool:
    """Return True when the row has at least one populated gold/expected target."""
    for key in ("gold", "expected"):
        val = row.get(key)
        if val is None or val == "" or val == {} or val == []:
            continue
        if isinstance(val, Mapping):
            if any(v is not None and v != "" for v in val.values()):
                return True
        else:
            return True
    return False


def has_nonempty_teacher_probs(row: Mapping[str, Any]) -> bool:
    """Return True when the row carries non-empty soft teacher probabilities."""
    tp = row.get("teacher_probs")
    return isinstance(tp, Mapping) and len(tp) > 0


def check_dataset_jsonl(path: Path) -> tuple[bool, dict[str, Any]]:
    """Validate toxic exclusion and pure-gold CE protection in a training JSONL(.gz)."""
    opener = gzip.open if path.suffix == ".gz" else open
    total = 0
    toxic_rows = 0
    protected_gold_overwrites = 0
    sample_violations: list[str] = []

    with opener(path, "rt", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            total += 1
            if is_toxic_row(row):
                toxic_rows += 1
                if len(sample_violations) < 5:
                    sample_violations.append(f"line={idx}:toxic:{row.get('id') or row.get('source')}")
            h = _haystack(row)
            if any(m in h for m in PURE_GOLD_PROTECTED_MARKERS):
                if has_nonempty_gold(row) and has_nonempty_teacher_probs(row):
                    protected_gold_overwrites += 1
                    if len(sample_violations) < 5:
                        sample_violations.append(f"line={idx}:teacher_overwrite:{row.get('id') or row.get('source')}")

    ok = toxic_rows == 0 and protected_gold_overwrites == 0 and total > 0
    return ok, {
        "check": "dataset",
        "path": str(path),
        "total_rows": total,
        "toxic_rows": toxic_rows,
        "protected_gold_overwrites": protected_gold_overwrites,
        "sample_violations": sample_violations,
        "ok": ok,
    }


def check_calib_json(path: Path) -> tuple[bool, dict[str, Any]]:
    """Validate pure-temperature `calib.json` (`abs(b) == 0.0` on binary/noul types)."""
    cal = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if not isinstance(cal, Mapping) or not cal:
        errors.append("calib.json must be a non-empty JSON object")
    else:
        for k in ("choice", "noul", "yesno"):
            if k not in cal:
                continue
            entry = cal[k]
            if not isinstance(entry, Mapping):
                errors.append(f"{k}: entry must be a mapping")
                continue
            t_val = entry.get("T")
            if t_val is None or not isinstance(t_val, (int, float)) or not math.isfinite(float(t_val)) or float(t_val) <= 0.0:
                errors.append(f"{k}: invalid temperature T={t_val!r}")
            if k in ("noul", "yesno") and "b" in entry:
                b_val = float(entry["b"])
                if not math.isfinite(b_val) or abs(b_val) != 0.0:
                    errors.append(f"{k}: non-zero bias b={b_val!r} violates zero_bias invariant")
            if k == "choice" and "buckets" in entry:
                buckets = entry["buckets"]
                if not isinstance(buckets, Mapping):
                    errors.append("choice.buckets: must be a mapping")
                else:
                    for bname, bt in buckets.items():
                        if (
                            bt is None
                            or isinstance(bt, bool)
                            or not isinstance(bt, (int, float))
                            or not math.isfinite(float(bt))
                            or float(bt) <= 0.0
                        ):
                            errors.append(f"choice.buckets[{bname!r}]: invalid temperature T={bt!r}")
    ok = len(errors) == 0
    return ok, {"check": "calib", "path": str(path), "cal": cal, "errors": errors, "ok": ok}


def check_di_run_dir(
    run_dir: Path,
    *,
    revision: str | None = None,
    skip_results_scan: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """Validate an Official Decision Index run directory before publishing or claiming success."""
    errors: list[str] = []
    if revision is not None and not HEX40_RE.match(revision):
        errors.append(f"revision must be 40-char lowercase hex, got {revision!r}")

    scores_path = run_dir / "scores.json"
    if not scores_path.is_file():
        errors.append(f"missing {scores_path}")
        return False, {"check": "di_run", "path": str(run_dir), "errors": errors, "ok": False}

    scores = json.loads(scores_path.read_text(encoding="utf-8"))
    if scores.get("complete") is not True:
        errors.append(f"scores.json complete={scores.get('complete')!r} != True")
    completed = int(scores.get("completed", 0))
    if completed <= 0:
        errors.append(f"scores.json completed={completed} <= 0")

    env_path = run_dir / "environment.json"
    if env_path.is_file():
        env = json.loads(env_path.read_text(encoding="utf-8"))
        prov = env.get("provenance") or env.get("engine_provenance") or {}
        if isinstance(prov, Mapping) and prov.get("on_overflow") not in (None, "error"):
            errors.append(f"environment.json on_overflow={prov.get('on_overflow')!r} != 'error'")
    else:
        errors.append(f"missing {env_path}")

    ok_rows = 0
    unsup_rows = 0
    error_rows = 0
    res_gz = run_dir / "results.jsonl.gz"
    res_raw = run_dir / "results.jsonl"
    res_path = res_gz if res_gz.is_file() else (res_raw if res_raw.is_file() else None)
    if not skip_results_scan:
        if res_path is None:
            errors.append(f"missing results.jsonl.gz / results.jsonl in {run_dir}")
        else:
            opener = gzip.open if res_path.suffix == ".gz" else open
            with opener(res_path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    st = json.loads(line).get("status")
                    if st == "ok":
                        ok_rows += 1
                    elif st == "unsupported":
                        unsup_rows += 1
                    elif st == "error":
                        error_rows += 1
            if error_rows > 0:
                errors.append(f"found {error_rows} error rows in {res_path.name}")
    else:
        bs_path = run_dir / "benchmark-summary.json"
        if bs_path.is_file():
            bs = json.loads(bs_path.read_text(encoding="utf-8"))
            counts = bs.get("counts", {})
            ok_rows = int(counts.get("ok", 0))
            unsup_rows = int(counts.get("unsupported", 0))
            error_rows = int(counts.get("errors", 0))
            if error_rows > 0:
                errors.append(f"benchmark-summary counts.errors={error_rows} > 0")

    ok = len(errors) == 0
    return ok, {
        "check": "di_run",
        "path": str(run_dir),
        "completed": completed,
        "ok_rows": ok_rows,
        "unsupported_rows": unsup_rows,
        "error_rows": error_rows,
        "errors": errors,
        "ok": ok,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-dataset", type=Path, default=None)
    ap.add_argument("--check-calib", type=Path, default=None)
    ap.add_argument("--check-di-run", type=Path, default=None)
    ap.add_argument("--revision", type=str, default=None)
    ap.add_argument("--skip-results-scan", action="store_true")
    args = ap.parse_args(argv)

    if not any((args.check_dataset, args.check_calib, args.check_di_run)):
        ap.error("Provide at least one of --check-dataset, --check-calib, --check-di-run")

    results: list[dict[str, Any]] = []
    all_ok = True
    if args.check_dataset is not None:
        ok, rep = check_dataset_jsonl(args.check_dataset)
        results.append(rep)
        all_ok = all_ok and ok
    if args.check_calib is not None:
        ok, rep = check_calib_json(args.check_calib)
        results.append(rep)
        all_ok = all_ok and ok
    if args.check_di_run is not None:
        ok, rep = check_di_run_dir(
            args.check_di_run,
            revision=args.revision,
            skip_results_scan=args.skip_results_scan,
        )
        results.append(rep)
        all_ok = all_ok and ok

    print(json.dumps({"ok": all_ok, "checks": results}, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
