"""Exact normalized-hash + template-stripped word 6-gram contamination firewall with boilerplate DF filter."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

_WORD_RE = re.compile(r"[a-z0-9]+")
_JSON_KEY_RE = re.compile(r'"(?:option_id|label|description|state|question|prompt|id)"\s*:')


def strip_template_boilerplate(text: str) -> str:
    """Strips JSON wrapper keys and collapses whitespace before tokenization."""
    cleaned = _JSON_KEY_RE.sub(" ", text)
    return " ".join(_WORD_RE.findall(cleaned.lower()))


class SixGramFirewall:
    """
    Contamination firewall enforcing:
      1. Exact normalized state-hash matching against all eval splits.
      2. Template-stripped word 6-gram overlap against all eval splits.
      3. Boilerplate document-frequency filtering (`max_eval_df_frac=0.05`) so common
         English/template 6-grams present across >5% of eval docs don't cause false drops.
      4. Optional exact training-set deduplication (`dedup_train_exact`).
    """

    def __init__(self, n: int = 6, max_eval_df_frac: float = 0.05):
        self.n = int(n)
        self.max_eval_df_frac = float(max_eval_df_frac)
        self._protected_hashes: set[str] = set()
        self._ngram_doc_counts: Counter[tuple[str, ...]] = Counter()
        self._protected_docs: int = 0
        self._active_ngrams: set[tuple[str, ...]] | None = None
        self._seen_train_hashes: set[str] = set()

    @staticmethod
    def norm_hash(text: str) -> str:
        norm = strip_template_boilerplate(text)
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()

    def _extract_ngrams(self, text: str) -> set[tuple[str, ...]]:
        toks = strip_template_boilerplate(text).split()
        if len(toks) < self.n:
            return set()
        return {tuple(toks[i : i + self.n]) for i in range(len(toks) - self.n + 1)}

    def add_protected(self, text: str) -> None:
        if not text or not text.strip():
            return
        self._protected_hashes.add(self.norm_hash(text))
        self._protected_docs += 1
        for ng in self._extract_ngrams(text):
            self._ngram_doc_counts[ng] += 1
        self._active_ngrams = None  # invalidate cached DF-filtered set

    def _get_active_ngrams(self) -> set[tuple[str, ...]]:
        if self._active_ngrams is not None:
            return self._active_ngrams
        if self._protected_docs == 0:
            self._active_ngrams = set()
            return self._active_ngrams
        # Apply DF ceiling only when enough protected docs exist (>= 20) so small unit tests work directly
        if self._protected_docs < 20 or self.max_eval_df_frac >= 1.0:
            self._active_ngrams = set(self._ngram_doc_counts.keys())
        else:
            max_df = max(1, int(math.floor(self._protected_docs * self.max_eval_df_frac)))
            self._active_ngrams = {
                ng for ng, cnt in self._ngram_doc_counts.items() if cnt <= max_df
            }
        return self._active_ngrams

    def load_jsonl(self, path: str | Path, fields: tuple[str, ...] = ("state", "text", "content")) -> int:
        added = 0
        with Path(path).open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                for k in fields:
                    v = obj.get(k)
                    if isinstance(v, str) and v.strip():
                        self.add_protected(v)
                        added += 1
                        break
                    if isinstance(v, dict):
                        self.add_protected(json.dumps(v, sort_keys=True))
                        added += 1
                        break
        return added

    def check_contaminated(
        self,
        text_or_record: str | dict[str, Any],
        *,
        dedup_train: bool = False,
    ) -> tuple[bool, str]:
        if isinstance(text_or_record, dict):
            text = str(
                text_or_record.get("state")
                or text_or_record.get("text")
                or text_or_record.get("content")
                or ""
            )
        else:
            text = str(text_or_record)

        h = self.norm_hash(text)
        if h in self._protected_hashes:
            return True, "exact_eval_hash"

        active_ngrams = self._get_active_ngrams()
        if active_ngrams:
            for ng in self._extract_ngrams(text):
                if ng in active_ngrams:
                    return True, "eval_6gram_overlap"

        if dedup_train:
            if h in self._seen_train_hashes:
                return True, "duplicate_train_hash"
            self._seen_train_hashes.add(h)

        return False, "clean"

    def is_contaminated(self, text_or_record: str | dict[str, Any]) -> bool:
        contaminated, _ = self.check_contaminated(text_or_record, dedup_train=False)
        return contaminated

    def filter_rows(
        self,
        rows: Iterable[dict[str, Any]],
        *,
        dedup_train_exact: bool = True,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        clean: list[dict[str, Any]] = []
        stats = {"seen": 0, "kept": 0, "exact_eval_hash": 0, "eval_6gram_overlap": 0, "duplicate_train_hash": 0}
        for row in rows:
            stats["seen"] += 1
            leaked, reason = self.check_contaminated(row, dedup_train=dedup_train_exact)
            if leaked:
                stats[reason] = stats.get(reason, 0) + 1
            else:
                clean.append(row)
                stats["kept"] += 1
        return clean, stats
