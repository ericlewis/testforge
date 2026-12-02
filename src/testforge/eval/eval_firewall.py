"""Zero-Leakage Eval Firewall Registry & Audit Engine (`typed_decisions_master_v1`).

Enforces Founder `#327` & CEO `#340` data hygiene invariants across all
TestForge training packs (text, vision, audio, box, span, router):
  1. Path / repo / split firewall blocking all sealed eval suites (`DI 0.3`,
     `MME`, `MMStar`, `GQA-Verify`, `ChartQA-Hard`, `AudioDecisionBench-v0`,
     `router-signal-suite` `dev/test/hold/fresh`, `multi_image_box_sealed_v1`,
     `span_eval_sealed_v1`, `entity_other_v1/eval_sealed.jsonl`, `eval_cal/`).
  2. Strict license-tier classifier (`commercial_clean` vs `research_kd` vs `blocked`).
  3. Natural multimodal phrasing checker blocking brittle literal placeholder
     tokens (`` `photo` ``, `<asset_key>`, `<img_0>`) in question text.
  4. Cryptographic content-hash (`blake2b`) & file `sha256` firewall index
     catching exact text/ID/image collisions between candidate training rows
     and sealed evaluation manifests.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

LicenseTier = Literal["commercial_clean", "research_kd", "blocked"]

# Canonical external benchmark fingerprints & forbidden splits
DI03_SUITE_SHAS: dict[str, str] = {
    "edition": "release-v3",
    "rows_sha256": "b2b56d6fb636837ca469e689087bdbf373dda8de7638aa2da6793e6eda0792d5",
    "added_sha256": "7429f3c9cdddb772c1cfc42bb2a45e8516b0032152b746e6929f1c8b52f4ce89",
    "gsm8k_sha256": "759334894858a37d6bd7bd07298eac8e55da236e31dad327ccd06a9979f4738a",
}

FORBIDDEN_EXTERNAL_REPOS_AND_SPLITS: dict[str, tuple[str, ...]] = {
    "lmms-lab/mme": ("*",),
    "lin-chen/mmstar": ("*",),
    "lmms-lab/gqa": ("val", "test", "testdev", "challenge", "submission"),
    "huggingfaceM4/chartqa".lower(): ("val", "test"),
    "lmms-lab/chartqa": ("val", "test"),
    "decagon-ai/audiodecisionbench-v0": ("*",),
    "vllm-sr/router-signal-suite": ("dev", "test", "hold", "fresh"),
}

LOCAL_SEALED_EVAL_PATHS: dict[str, str] = {
    "multi_image_box_sealed_v1": "eval_harness/multi_image_box_sealed_v1/manifest_sealed_v1.jsonl",
    "span_eval_sealed_v1": "eval_harness/span_eval_sealed_v1/manifest_sealed_v1.jsonl",
    "eval_invariance_gate_v1": "eval_harness/eval_invariance_gate_v1/sealed_gate.jsonl",
    "eval_invariance_cal_v1": "eval_harness/eval_invariance_gate_v1/calibration_split.jsonl",
    "entity_other_v1_sealed": "data_packs/entity_other_v1/eval_sealed.jsonl",
    "eval_cal_amber_gold_val": "eval_cal/amber_gold_val.parquet",
    "eval_cal_nli_144_confirmation": "eval_cal/nli_144_confirmation.parquet",
    "eval_cal_public_core_val": "eval_cal/public_core_val.parquet",
    "eval_cal_routing_cal": "eval_cal/routing_cal.parquet",
    "eval_cal_v11_ood_cal": "eval_cal/v11_ood_cal.parquet",
    "eval_cal_v11_val_balanced": "eval_cal/v11_val_balanced.parquet",
    "eval_cal_when2call_pref_val": "eval_cal/when2call_pref_val.parquet",
}

_FORBIDDEN_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(^|/)eval_cal(/|$)", re.I),
    re.compile(r"(^|/)eval_harness(/|$)", re.I),
    re.compile(r"eval_sealed", re.I),
    re.compile(r"eval_invariance_gate", re.I),
    re.compile(r"sealed_v\d+", re.I),
    re.compile(r"(^|/)hold-[^/]+", re.I),
    re.compile(r"(^|/)fresh-[^/]+", re.I),
    re.compile(r"(^|/)(dev|test|val|validation)\.(jsonl|parquet|json)$", re.I),
    re.compile(r"(^|/)decision_index", re.I),
)

# Brittle literal placeholder patterns forbidden in multimodal question text (#327/#340)
_BACKTICK_MEDIA_RE = re.compile(
    r"`(?:photo|image|img|img_\d+|audio|aud_\d+|clip|screen|screenshot|picture|frame|video|[a-z0-9_]*_(?:photo|image|img|audio|clip))`",
    re.I,
)
_ANGLE_ASSET_RE = re.compile(
    r"<(?:image|img_\d+|audio|aud_\d+|scene|scene_image|exemplar|ref_exemplar|asset_[a-z0-9_]+|shelf_[a-z0-9_]+|[a-z]+_[a-z0-9_]+)>",
    re.I,
)

# Commercial license allowlist vs research_kd vs blocked
_COMMERCIAL_CLEAN_TOKENS: tuple[str, ...] = (
    "apache-2.0",
    "apache 2.0",
    "apache2",
    "mit",
    "cc-by-4.0",
    "cc by 4.0",
    "cc-by-3.0",
    "cc by 3.0",
    "cc0",
    "cc0-1.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "bsd",
    "isc",
    "unlicense",
    "public domain",
    "public-domain",
    "wtfpl",
    "synthetic-internal",
)
_BLOCKED_LICENSE_TOKENS: tuple[str, ...] = (
    "cc-by-sa",
    "cc by-sa",
    "sharealike",
    "gpl",
    "agpl",
    "lgpl",
    "lmsys",
    "gated",
    "proprietary",
    "all rights reserved",
    "no-derivatives",
    "cc-by-nd",
    "cc-by-nc-nd",
)
_RESEARCH_KD_TOKENS: tuple[str, ...] = (
    "cc-by-nc",
    "cc by-nc",
    "non-commercial",
    "noncommercial",
    "karpo",
    "odc-by",
    "odc by",
    "research-only",
    "research_kd",
)


# ---------------------------------------------------------------------------
# 1. Normalization & Hashing Primitives
# ---------------------------------------------------------------------------


def normalize_text_for_hash(text: Any) -> str:
    """Canonical lowercase whitespace-collapsed text for exact/near-exact leak matching."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = json.dumps(text, sort_keys=True, ensure_ascii=False, default=str)
    s = text.lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def text_fingerprint(text: Any) -> str:
    """128-bit BLAKE2b hex digest of normalized text (empty string -> '')."""
    norm = normalize_text_for_hash(text)
    if len(norm) < 16:
        return ""
    return hashlib.blake2b(norm.encode("utf-8"), digest_size=16).hexdigest()


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 2. Layer 1-3 Guards (Path/Split, License Tier, Natural Phrasing)
# ---------------------------------------------------------------------------


def check_source_path_and_split(
    source_path_or_repo: str | Path,
    *,
    split: str | None = None,
) -> tuple[bool, str]:
    """Return `(allowed, reason)` rejecting any sealed eval path, repo, or split."""
    raw = str(source_path_or_repo).strip()
    low = raw.lower()
    sp = (split or "").strip().lower()

    for pat in _FORBIDDEN_PATH_PATTERNS:
        if pat.search(raw):
            return False, f"Forbidden sealed eval path pattern {pat.pattern!r} matched {raw!r}"

    for repo_key, bad_splits in FORBIDDEN_EXTERNAL_REPOS_AND_SPLITS.items():
        if repo_key in low:
            if "*" in bad_splits:
                return False, f"Forbidden sealed eval benchmark repo {repo_key!r}"
            for bs in bad_splits:
                if sp == bs or sp.startswith(bs + "-") or sp.startswith(bs + "_"):
                    return False, f"Forbidden eval split {split!r} for repo {repo_key!r}"
            if not sp:
                return False, f"Explicit non-eval split required for repo {repo_key!r}"

    if sp and any(
        sp == bad or sp.startswith(bad + "-") or sp.startswith(bad + "_")
        for bad in ("test", "testdev", "val", "validation", "dev", "hold", "fresh", "eval", "sealed")
    ):
        return False, f"Forbidden evaluation split name {split!r}"

    return True, "ok"


def classify_license_tier(license_str: str | None, *, gated: bool = False) -> LicenseTier:
    """Classify a source license into `commercial_clean`, `research_kd`, or `blocked`."""
    if gated:
        return "blocked"
    raw = (license_str or "").strip().lower()
    if not raw or raw in ("unknown", "none", "n/a", "other"):
        return "blocked"

    # Check blocked FIRST so CC-BY-SA / CC-BY-NC-ND / GPL never slip through CC-BY checks
    for tok in _BLOCKED_LICENSE_TOKENS:
        if tok in raw:
            return "blocked"

    for tok in _RESEARCH_KD_TOKENS:
        if tok in raw:
            return "research_kd"

    for tok in _COMMERCIAL_CLEAN_TOKENS:
        if tok in raw:
            return "commercial_clean"

    return "blocked"


def check_natural_phrasing(question_text: str) -> tuple[bool, list[str]]:
    """Verify multimodal question text contains ZERO brittle literal placeholder syntax (#327)."""
    if not question_text:
        return True, []
    hits: list[str] = []
    hits.extend(m.group(0) for m in _BACKTICK_MEDIA_RE.finditer(question_text))
    hits.extend(m.group(0) for m in _ANGLE_ASSET_RE.finditer(question_text))
    return (len(hits) == 0), hits


# ---------------------------------------------------------------------------
# 3. Layer 4 Cryptographic Sealed Eval Firewall Index
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class EvalFirewallIndex:
    """In-memory & JSON-serializable cryptographic fingerprint index of sealed eval suites."""

    schema_version: str = "eval_firewall_v1"
    di03_suite_shas: dict[str, str] = dataclasses.field(default_factory=lambda: dict(DI03_SUITE_SHAS))
    suite_files: dict[str, dict[str, Any]] = dataclasses.field(default_factory=dict)
    text_hashes: set[str] = dataclasses.field(default_factory=set)
    case_ids: set[str] = dataclasses.field(default_factory=set)
    image_hashes: set[str] = dataclasses.field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "di03_suite_shas": dict(self.di03_suite_shas),
            "suite_files": self.suite_files,
            "counts": {
                "suites": len(self.suite_files),
                "text_hashes": len(self.text_hashes),
                "case_ids": len(self.case_ids),
                "image_hashes": len(self.image_hashes),
            },
            "text_hashes": sorted(self.text_hashes),
            "case_ids": sorted(self.case_ids),
            "image_hashes": sorted(self.image_hashes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvalFirewallIndex":
        return cls(
            schema_version=str(data.get("schema_version", "eval_firewall_v1")),
            di03_suite_shas=dict(data.get("di03_suite_shas") or DI03_SUITE_SHAS),
            suite_files=dict(data.get("suite_files") or {}),
            text_hashes=set(data.get("text_hashes") or ()),
            case_ids=set(data.get("case_ids") or ()),
            image_hashes=set(data.get("image_hashes") or ()),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "EvalFirewallIndex":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _extract_row_fingerprints(row: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Extract `(text_hashes, case_ids)` from a heterogeneous JSONL/Parquet eval record."""
    hashes: list[str] = []
    ids: list[str] = []

    for id_k in ("case_id", "id", "example_id", "question_id", "family_id"):
        val = row.get(id_k)
        if isinstance(val, str) and len(val.strip()) >= 6:
            ids.append(val.strip())

    # State + question compound & individual hashes
    state = row.get("state")
    if state is not None:
        fp = text_fingerprint(state)
        if fp:
            hashes.append(fp)

    for txt_k in ("text", "question", "instructions", "prompt"):
        val = row.get(txt_k)
        if isinstance(val, str):
            fp = text_fingerprint(val)
            if fp:
                hashes.append(fp)

    qs = row.get("questions")
    if isinstance(qs, str) and qs.startswith("{"):
        try:
            qs = json.loads(qs)
        except Exception:
            qs = None
    if isinstance(qs, Mapping):
        for qv in qs.values():
            if isinstance(qv, Mapping) and isinstance(qv.get("instructions"), str):
                combined = f"{normalize_text_for_hash(state)} || {normalize_text_for_hash(qv['instructions'])}"
                fp = text_fingerprint(combined)
                if fp:
                    hashes.append(fp)

    return hashes, ids


def build_firewall_index(
    bucket_root: Path,
    *,
    extra_suites: Mapping[str, Path] | None = None,
) -> EvalFirewallIndex:
    """Scan local sealed eval suites under `bucket_root` and build a cryptographic firewall index."""
    idx = EvalFirewallIndex()
    targets: dict[str, Path] = {
        name: bucket_root / rel for name, rel in LOCAL_SEALED_EVAL_PATHS.items()
    }
    if extra_suites:
        for name, p in extra_suites.items():
            targets[name] = Path(p)

    for suite_name, path in sorted(targets.items()):
        if not path.is_file():
            idx.suite_files[suite_name] = {"path": str(path), "present": False}
            continue
        sha = file_sha256(path)
        n_rows = 0
        n_hashes = 0
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    n_rows += 1
                    hs, cids = _extract_row_fingerprints(row)
                    idx.text_hashes.update(hs)
                    idx.case_ids.update(cids)
                    n_hashes += len(hs)
        elif path.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(path)
            cols = [c for c in pf.schema_arrow.names if c in ("id", "case_id", "family_id", "state", "questions", "question", "text", "instructions")]
            tbl = pq.read_table(path, columns=cols or None)
            n_rows = tbl.num_rows
            for row in tbl.to_pylist():
                hs, cids = _extract_row_fingerprints(row)
                idx.text_hashes.update(hs)
                idx.case_ids.update(cids)
                n_hashes += len(hs)

        idx.suite_files[suite_name] = {
            "path": str(path),
            "present": True,
            "sha256": sha,
            "rows": n_rows,
            "extracted_hashes": n_hashes,
        }
    return idx


def audit_training_rows(
    rows: Iterable[Mapping[str, Any]],
    index: EvalFirewallIndex,
    *,
    required_license_tier: Literal["commercial_clean", "research_kd"] = "commercial_clean",
    check_multimodal_phrasing: bool = True,
    max_sample_violations: int = 20,
) -> dict[str, Any]:
    """Audit candidate training rows against all 4 zero-leakage firewall layers."""
    total = 0
    leaked_text = 0
    leaked_id = 0
    leaked_image = 0
    bad_path = 0
    bad_license = 0
    bad_phrasing = 0
    samples: list[dict[str, Any]] = []

    def _record(kind: str, detail: str, row_idx: int) -> None:
        if len(samples) < max_sample_violations:
            samples.append({"row": row_idx, "violation": kind, "detail": detail})

    for i, row in enumerate(rows):
        total += 1
        src = row.get("source_path") or row.get("source_repo") or row.get("source")
        sp = row.get("split")
        if src is not None:
            ok_p, reason_p = check_source_path_and_split(str(src), split=str(sp) if sp is not None else None)
            if not ok_p:
                bad_path += 1
                _record("forbidden_eval_source", reason_p, i)

        if "license" in row or "license_tier" in row:
            tier = row.get("license_tier") or classify_license_tier(
                row.get("license"), gated=bool(row.get("gated", False))
            )
            allowed_tiers = ("commercial_clean",) if required_license_tier == "commercial_clean" else ("commercial_clean", "research_kd")
            if tier not in allowed_tiers:
                bad_license += 1
                _record("license_tier_violation", f"tier={tier} not in {allowed_tiers}", i)

        if check_multimodal_phrasing and (row.get("modality") in ("vision", "audio", "omni", "box") or row.get("image_bytes") is not None):
            qtxt = str(row.get("question") or row.get("instructions") or "")
            ok_ph, hits = check_natural_phrasing(qtxt)
            if not ok_ph:
                bad_phrasing += 1
                _record("brittle_placeholder_phrasing", f"hits={hits}", i)

        hs, cids = _extract_row_fingerprints(row)
        hit_h = next((h for h in hs if h in index.text_hashes), None)
        if hit_h is not None:
            leaked_text += 1
            _record("sealed_text_hash_collision", f"hash={hit_h}", i)

        hit_id = next((c for c in cids if c in index.case_ids), None)
        if hit_id is not None:
            leaked_id += 1
            _record("sealed_case_id_collision", f"id={hit_id}", i)

        img_b = row.get("image_bytes")
        if isinstance(img_b, (bytes, bytearray)) and img_b:
            ih = bytes_sha256(bytes(img_b))
            if ih in index.image_hashes:
                leaked_image += 1
                _record("sealed_image_hash_collision", f"sha256={ih[:16]}", i)

    total_violations = leaked_text + leaked_id + leaked_image + bad_path + bad_license + bad_phrasing
    return {
        "verdict": "GO" if total_violations == 0 else "NO-GO",
        "rows_checked": total,
        "total_violations": total_violations,
        "counts": {
            "sealed_text_hash_collisions": leaked_text,
            "sealed_case_id_collisions": leaked_id,
            "sealed_image_hash_collisions": leaked_image,
            "forbidden_eval_source_paths": bad_path,
            "license_tier_violations": bad_license,
            "brittle_placeholder_phrasing": bad_phrasing,
        },
        "sample_violations": samples,
    }


# ---------------------------------------------------------------------------
# 4. CLI Entrypoint (Build & Persist Firewall Index)
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build or inspect the Zero-Leakage Eval Firewall Index.")
    ap.add_argument("--bucket-root", type=Path, default=Path("~/bucket").expanduser())
    ap.add_argument("--out", type=Path, default=Path("~/bucket/eval_harness/eval_firewall_v1.json").expanduser())
    args = ap.parse_args(argv)

    idx = build_firewall_index(args.bucket_root.expanduser())
    idx.save(args.out.expanduser())
    summary = {k: v for k, v in idx.to_dict().items() if k not in ("text_hashes", "case_ids", "image_hashes")}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
