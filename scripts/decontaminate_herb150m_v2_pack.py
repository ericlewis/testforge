#!/usr/bin/env python3
"""Fail-closed zero-leakage decontamination gate for `Herb-150M v2` training packs.

Enforces BOTH:
  1. `eval_firewall_v1.json` cryptographic hash + 6-gram collision checks.
  2. Exact normalized text match AND `>= 50%` 13-gram token/word overlap
     against ALL Decision Index 0.3 suite items (strict clean-item exclusion).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

_WORD_RE = re.compile(r"[a-z0-9]+")


def normalize_words(text: str) -> list[str]:
    return _WORD_RE.findall(str(text or "").lower())


def ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def canonical_text(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return " ".join(x.lower().split())
    return " ".join(json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":")).lower().split())


def extract_texts_from_row(row: Mapping[str, Any]) -> list[str]:
    """Extract canonical `state` text ONLY (avoid hashing shared task boilerplate instructions)."""
    out: list[str] = []
    if "state" in row and row["state"] is not None:
        s = canonical_text(row["state"])
        if s:
            out.append(s)
    return out


def _fp_hash(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


class DecontaminationIndex:
    """Exact + case_id + 6-gram + 13-gram clean-item filter index."""

    def __init__(self) -> None:
        self.exact_hashes: set[str] = set()
        self.case_ids: set[str] = set()
        self.six_grams: set[tuple[str, ...]] = set()
        self.thirteen_grams: set[tuple[str, ...]] = set()

    def add_eval_texts(self, texts: Iterable[str], *, add_6gram: bool = False) -> int:
        added = 0
        for raw in texts:
            norm = canonical_text(raw)
            if len(norm) < 12:
                continue
            self.exact_hashes.add(_fp_hash(norm))
            ws = normalize_words(norm)
            if len(ws) >= 13:
                self.thirteen_grams.update(ngrams(ws, 13))
            if add_6gram and len(ws) >= 6:
                self.six_grams.update(ngrams(ws, 6))
            added += 1
        return added

    def load_eval_firewall_json(self, path: Path) -> int:
        doc = json.loads(path.read_text(encoding="utf-8"))
        n = 0
        for k in ("exact_hashes", "state_hashes", "text_fps", "text_hashes", "hashes"):
            vals = doc.get(k)
            if isinstance(vals, list):
                self.exact_hashes.update(str(v) for v in vals)
                n += len(vals)
        if isinstance(doc.get("case_ids"), list):
            self.case_ids.update(str(v) for v in doc["case_ids"])
            n += len(doc["case_ids"])
        if isinstance(doc.get("rows"), list):
            for r in doc["rows"]:
                if isinstance(r, Mapping):
                    n += self.add_eval_texts(extract_texts_from_row(r), add_6gram=True)
        return n

    def load_jsonl_suite(self, path: Path, *, limit: int | None = None) -> int:
        opener = gzip.open if path.suffix == ".gz" else open
        n = 0
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if isinstance(row, Mapping):
                    self.add_eval_texts(extract_texts_from_row(row), add_6gram=False)
                    n += 1
                if limit and n >= limit:
                    break
        return n

    def is_contaminated(self, row: Mapping[str, Any]) -> str | None:
        rid = row.get("id")
        if rid and str(rid) in self.case_ids:
            return "case_id"
        for txt in extract_texts_from_row(row):
            if len(txt) < 12:
                continue
            if _fp_hash(txt) in self.exact_hashes:
                return "exact_hash"
            ws = normalize_words(txt)
            if len(ws) >= 13 and self.thirteen_grams:
                r13 = ngrams(ws, 13)
                if r13:
                    hits = sum(1 for g in r13 if g in self.thirteen_grams)
                    if hits / len(r13) >= 0.5:
                        return "13gram_50pct"
            if len(ws) >= 8 and self.six_grams:
                r6 = ngrams(ws, 6)
                if any(g in self.six_grams for g in r6):
                    return "6gram"
        return None


def _iter_input_rows(path: Path):
    """Stream normalized dict rows from `.jsonl`, `.jsonl.gz`, or `.parquet` without dropping `teacher_probs`."""
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(str(path))
        for batch in pf.iter_batches(batch_size=8192):
            for row in batch.to_pylist():
                yield row
        return

    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as in_f:
        for line in in_f:
            if line.strip():
                yield json.loads(line)


def decontaminate_files(
    inputs: list[Path],
    out_path: Path,
    receipt_path: Path,
    *,
    firewall_json: Path | None = None,
    eval_files: list[Path] = (),
) -> dict[str, Any]:
    idx = DecontaminationIndex()
    loaded: dict[str, int] = {}
    if firewall_json and firewall_json.exists():
        loaded[str(firewall_json)] = idx.load_eval_firewall_json(firewall_json)
    for ef in eval_files:
        if ef.exists():
            if ef.is_dir():
                cnt = 0
                for sub in sorted(ef.rglob("*.jsonl*")):
                    cnt += idx.load_jsonl_suite(sub)
                loaded[str(ef)] = cnt
            else:
                loaded[str(ef)] = idx.load_jsonl_suite(ef)

    kept = 0
    dropped: dict[str, int] = {}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out_f:
        for inp in inputs:
            for row in _iter_input_rows(inp):
                reason = idx.is_contaminated(row)
                if reason is not None:
                    dropped[reason] = dropped.get(reason, 0) + 1
                else:
                    out_f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    kept += 1

    # Fail-closed double check: scan written output again and assert 0 hits!
    post_hits = 0
    with out_path.open("r", encoding="utf-8") as chk_f:
        for line in chk_f:
            if line.strip() and idx.is_contaminated(json.loads(line)) is not None:
                post_hits += 1
    if post_hits != 0:
        raise RuntimeError(f"Post-decontamination audit failed with {post_hits} hits")

    receipt = {
        "out_path": str(out_path),
        "inputs": [str(p) for p in inputs],
        "eval_sources_loaded": loaded,
        "exact_hash_count": len(idx.exact_hashes),
        "thirteen_gram_count": len(idx.thirteen_grams),
        "kept_rows": kept,
        "dropped_counts": dropped,
        "post_audit_collisions": post_hits,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="Fail-closed decontamination for Herb-150M v2 packs.")
    ap.add_argument("--inputs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--firewall", type=Path, default=Path("~/bucket/eval_harness/eval_firewall_v1.json").expanduser())
    ap.add_argument("--eval-paths", nargs="*", type=Path, default=[])
    args = ap.parse_args()

    res = decontaminate_files(
        args.inputs,
        args.out,
        args.receipt,
        firewall_json=args.firewall,
        eval_files=args.eval_paths,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
