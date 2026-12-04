#!/usr/bin/env python3
"""Summarize Decision Index 0.3 official score with explicit English vs Non-English breakout.

Founder scope policy (`2026-12-03`):
- Always report the official overall `DI 0.3` headline (`decision_index`, `raw_index`, `areas`)
  for apples-to-apples historical comparison against `herb-150m` (`43.03`), `herb-380m`, & `herb-omni-v3`.
- Also break out `English` vs `Non-English` sub-scores across row-level language/locale metadata
  (e.g. `iSarcasmEval` `En` vs `Ar`, `Amazon ESCI` `us` vs `es`/`jp`). Non-English misses are
  strictly informational and never gate English/multimodal promotion.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

NON_ENGLISH_LANG_CODES = frozenset({"ar", "es", "jp", "ja", "zh", "fr", "de", "it", "pt", "ru", "ko", "hi", "tr", "nl", "pl", "vi", "th"})


def classify_row_language(row: Mapping[str, Any]) -> str:
    """Return `'non_english'` if explicit metadata flags a non-English locale/language, else `'english'`."""
    md = row.get("metadata")
    if isinstance(md, Mapping):
        for key in ("lang", "language", "locale"):
            raw = md.get(key)
            if raw is None:
                continue
            val = str(raw).strip().lower()
            if not val:
                continue
            if val in ("en", "en-us", "en_us", "en-gb", "us", "english"):
                return "english"
            if val in NON_ENGLISH_LANG_CODES or not val.startswith("en"):
                return "non_english"
    return "english"


def _iter_jsonl_gz(path: Path) -> Iterable[dict[str, Any]]:
    if not path.is_file():
        return
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _extract_scores_total(scores_obj: dict[str, Any]) -> int | None:
    raw_total = scores_obj.get("total")
    if raw_total is not None and not isinstance(raw_total, bool):
        return int(raw_total)
    suite_meta = scores_obj.get("suite")
    if isinstance(suite_meta, dict):
        for key in ("scoreable", "requests", "total"):
            val = suite_meta.get(key)
            if val is not None and not isinstance(val, bool):
                return int(val)
    return None


def _is_incomplete_scores(scores_obj: dict[str, Any]) -> bool:
    if bool(scores_obj.get("screen")):
        return True
    if scores_obj.get("complete") is not True:
        return True
    completed = scores_obj.get("completed")
    total = _extract_scores_total(scores_obj)
    if isinstance(completed, bool) or completed is None or total is None:
        return True
    try:
        completed_n = int(completed)
        total_n = int(total)
    except (TypeError, ValueError):
        return True
    return total_n <= 0 or completed_n != total_n


def build_english_breakout_report(
    *,
    suite_dir: Path,
    results_path: Path,
    scores_json_path: Path | None = None,
    edition: str = "0.3",
) -> dict[str, Any]:
    """Compute official DI 0.3 summary + English vs Non-English slice metrics."""
    from decision_index.scoring import added, index02
    from decision_index.scoring.report import benchmark_summary, load_results
    from decision_index.suite.io import Suite

    suite = Suite(suite_dir, edition)
    results = load_results(results_path)
    scores_obj = json.loads(scores_json_path.read_text(encoding="utf-8")) if (scores_json_path and scores_json_path.is_file()) else None

    en_rows: list[dict[str, Any]] = []
    non_en_rows: list[dict[str, Any]] = []
    for r in suite.rows(apply_exclusions=True):
        if classify_row_language(r) == "non_english":
            non_en_rows.append(r)
        else:
            en_rows.append(r)

    def _score_subset(subset_rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
        spec = index02.spec(edition)
        added_ids = {int(n) for n in spec["added"]}
        base, extra = [], collections.defaultdict(list)
        for r in subset_rows:
            cid = int(r["_evaluation"]["catalog_id"])
            (extra[cid] if cid in added_ids else base).append(r)
        metrics = {int(n): (m["name"], m["key"]) for n, m in spec.get("metrics", {}).items()}
        rep = benchmark_summary(suite, results, label, rows=base, metrics=metrics) if base else {"benchmarks": [], "counts": {}}
        by_cid: dict[int, dict[str, Any]] = {}
        for b in rep["benchmarks"]:
            cid = int(b["catalog_id"])
            if b.get("score") is not None:
                by_cid[cid] = {
                    "catalog_id": cid,
                    "dataset": b.get("dataset"),
                    "requests": b.get("requests"),
                    "answered": b.get("answered"),
                    "raw_score": float(b["score"]),
                }
        for cid, er in sorted(extra.items()):
            ar = added.report(cid, er, results)
            if ar.get("score") is not None:
                by_cid[cid] = {
                    "catalog_id": cid,
                    "dataset": ar.get("dataset"),
                    "requests": ar.get("requests"),
                    "answered": ar.get("answered"),
                    "raw_score": float(ar["score"]),
                }

        # Approximate official index skill on the subset using catalog weights & random chance
        raw_vals = [v["raw_score"] for v in by_cid.values()]
        skill_vals: list[float] = []
        weights: list[float] = []
        bw = index02.bench_weights(list(by_cid.keys()), spec) if by_cid else {}
        for cid, info in by_cid.items():
            key_str = str(cid)
            raw_sc = float(info["raw_score"])
            if key_str in spec.get("loss_rules", {}):
                val = index02.loss_value(raw_sc, 1, 1, spec["loss_rules"][key_str])
                sk = float(val["skill"])
            elif key_str in spec.get("chance", {}):
                ch = float(index02.chance_of(cid, spec))
                val = index02.display_value(raw_sc, 1, 1, ch)
                sk = float(val["skill"])
            else:
                sk = raw_sc
            w = float(bw.get(cid, 1.0))
            skill_vals.append(sk * w)
            weights.append(w)
            info["skill"] = round(sk * 100.0, 2)
            info["raw_pct"] = round(info["raw_score"] * 100.0, 2)
        mean_raw = (sum(raw_vals) / float(len(raw_vals))) * 100.0 if raw_vals else 0.0
        weighted_skill = (sum(skill_vals) / float(sum(weights))) * 100.0 if sum(weights) > 0 else 0.0
        return {
            "n_rows": len(subset_rows),
            "n_benchmarks": len(by_cid),
            "mean_raw_pct": round(mean_raw, 2),
            "weighted_skill_pct": round(weighted_skill, 2),
            "benchmarks": by_cid,
        }

    en_summary = _score_subset(en_rows, "english")
    non_en_summary = _score_subset(non_en_rows, "non_english")

    out: dict[str, Any] = {"edition": edition}
    if scores_obj is not None:
        score_payload = {
            "decision_index": scores_obj.get("decision_index"),
            "raw_index": scores_obj.get("raw_index"),
            "completed": scores_obj.get("completed"),
            "complete": scores_obj.get("complete"),
            "counts": scores_obj.get("counts"),
            "areas": scores_obj.get("areas"),
            "latency_ms": scores_obj.get("latency_ms"),
        }
        if _is_incomplete_scores(scores_obj):
            out["panel_scope"] = "incomplete_screen_not_official_di"
            out["screen_summary"] = score_payload
        else:
            out["panel_scope"] = "complete_official_suite"
            out["official"] = score_payload
    else:
        out["panel_scope"] = "no_scores_json"

    out["english"] = {k: v for k, v in en_summary.items() if k != "benchmarks"}
    out["non_english"] = non_en_summary
    out["mixed_language_splits_english"] = {
        str(cid): en_summary["benchmarks"][cid]
        for cid in (37, 40)
        if cid in en_summary["benchmarks"]
    }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite-dir", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--scores-json", type=Path, default=None)
    ap.add_argument("--edition", type=str, default="0.3")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)

    rep = build_english_breakout_report(
        suite_dir=args.suite_dir,
        results_path=args.results,
        scores_json_path=args.scores_json,
        edition=args.edition,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    summary_block = rep.get("official") or rep.get("screen_summary") or {}
    summary_key = "official" if "official" in rep else "screen_summary"
    print(
        json.dumps(
            {
                "panel_scope": rep.get("panel_scope"),
                summary_key: summary_block.get("decision_index"),
                "english": rep["english"],
                "non_english_n": rep["non_english"]["n_rows"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
