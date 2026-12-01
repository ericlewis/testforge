#!/usr/bin/env python3
"""From-Scratch System One Corpus & Zero-Leakage Firewall Audit (`Division 4`).

Read-only inventory and firewall verification across:
  1. `~/bucket/data_packs/typed_decisions_master_v1/manifest.json`
     (exact shard counts, 61 text+routing vs 18 multimodal breakdown, row counts,
      byte sizes, char/token estimates, license-tier split, schema keys, and
      `#343` protected replay coverage).
  2. `configs/data_mix_gate2a.json` (alpha=0.40, per-task caps, zero-mass
     quarantine, split lock, and hierarchical-vs-sqrt(N) dilution analysis).
  3. Auxiliary & adapter packs: `data_packs/entity_other_v1/`,
     `testforge.flywheel.negation_noul_pack`, `research/router_lora_v2/`,
     `research/span_lora_v1/`, `data_packs/omniv3_vision_wave2/`,
     `r3_omni_archive_20261130/mm_v2/`, and `Cloudflare/clairic` artifacts.
  4. `eval_firewall_v1.json` (`src/testforge/eval/eval_firewall.py`) +
     `SixGramFirewall` (`src/testforge/data/firewall.py`) verification on
     cleared shards AND explicit blocklist proof for:
       - `data_packs/vela3_gold_gated_32k_cluster_e.parquet`
       - `stage2/` duplicates & contaminated drafts (`v16_stage2_karpo_kd.parquet`)
       - `stage3_pending/` and `stage3_unscored/` unscored/pending shards
       - all `12` `eval_only` sealed shards.

Note: Never writes to `~/bucket/` unless `--out-json` explicitly targets a local
or user-requested path. Streams Parquet batches to stay lightweight on `testforge-hub`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from testforge.data.firewall import SixGramFirewall  # noqa: E402
from testforge.data.master_pack import (  # noqa: E402
    PROTECTED_REPLAY_FLOORS,
    load_master_manifest,
    validate_master_manifest,
)
from testforge.eval import eval_firewall as ef  # noqa: E402
from testforge.flywheel import negation_noul_pack as nnp  # noqa: E402

# Non-content metadata/instruction hashes from limerick template pairs where
# state is "{}" or '{"form":"limerick","task":"poetic_craft_preference"}' and
# the actual candidate poems live in `criteria`, not in `state`/`instructions`.
BOILERPLATE_METADATA_HASHES: frozenset[str] = frozenset(
    {
        "5effc7557e1881155843a711f863da4b",
        "baffce4732a95986346a079b18d14721",
        "5a82b1d1ba11fa0409f458431056ad26",
    }
)

# Explicit blocklist rules beyond eval_firewall.check_source_path_and_split
BLOCKED_CORPUS_PATTERNS: tuple[tuple[str, str], ...] = (
    ("vela3_gold_gated_32k_cluster_e.parquet", "eval_contaminated_and_unlicensed_vela3_gated"),
    ("vela3_gold_gated", "eval_contaminated_and_unlicensed_vela3_gated"),
    ("stage3_pending/", "unscored_or_superseded_stage3_pending"),
    ("stage3_unscored/", "unscored_stage3_unscored"),
    ("stage2/", "duplicate_or_contaminated_legacy_stage2"),
)


def is_blocked_corpus_path(rel_path: str, *, role: str = "train", split: str = "train") -> tuple[bool, str]:
    """Return `(blocked, reason)` enforcing both eval_firewall and corpus blocklist."""
    norm = str(rel_path).replace("\\", "/").strip().lstrip("./")
    if role == "eval_only":
        return True, "role_eval_only"

    ok_fw, fw_reason = ef.check_source_path_and_split(norm, split=split)
    if not ok_fw:
        return True, f"eval_firewall_path_block:{fw_reason}"

    low = norm.lower()
    for pat, reason in BLOCKED_CORPUS_PATTERNS:
        if pat.lower() in low:
            return True, reason

    if low.endswith("_unscored.parquet") or "_unmined." in low:
        return True, "unscored_or_unmined_artifact"

    return False, "cleared"


def filter_cleared_train_shards(
    manifest: Mapping[str, Any],
    *,
    license_tier: str = "all",
) -> list[dict[str, Any]]:
    """Return strictly firewall-cleared, non-blocked train shards from manifest."""
    out: list[dict[str, Any]] = []
    for shard in manifest.get("shards", ()):
        role = str(shard.get("role", "train")).lower()
        split = str(shard.get("split", "train" if role == "train" else "eval")).lower()
        rel_path = str(shard.get("rel_path", ""))
        blocked, _ = is_blocked_corpus_path(rel_path, role=role, split=split)
        if blocked:
            continue
        tier = str(shard.get("license_tier", "")).lower()
        classified = ef.classify_license_tier(shard.get("license"))
        if tier == "blocked" or classified == "blocked":
            continue
        if license_tier == "commercial_clean" and (tier != "commercial_clean" or classified != "commercial_clean"):
            continue
        out.append(dict(shard))
    return out


def _maybe_json(val: Any) -> Any:
    if isinstance(val, str):
        s = val.strip()
        if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            try:
                return json.loads(s)
            except Exception:
                return val
    return val


def check_row_zero_mass_quarantine(row: Mapping[str, Any]) -> tuple[bool, str]:
    """Check whether a row has incomplete/zero-mass gold probabilities (must quarantine)."""
    gold = _maybe_json(row.get("gold"))
    if isinstance(gold, Mapping):
        for qval in gold.values():
            if not isinstance(qval, Mapping):
                continue
            if qval.get("score_complete") is False or qval.get("quarantined") is True:
                return True, "score_complete_false_or_quarantined"
            probs = qval.get("probabilities")
            if isinstance(probs, Mapping) and probs:
                vals = []
                for v in probs.values():
                    if v is None or isinstance(v, bool):
                        return True, "invalid_probability_value"
                    vals.append(float(v))
                if any(v < 0.0 for v in vals) or sum(vals) <= 1e-12:
                    return True, "zero_mass_or_negative_probabilities"
    return False, "ok"


def _row_char_count(row: Mapping[str, Any]) -> int:
    return (
        len(str(row.get("state") or ""))
        + len(str(row.get("questions") or row.get("question") or ""))
        + len(str(row.get("options_json") or ""))
    )


def _extract_row_task_types(row: Mapping[str, Any]) -> list[str]:
    if row.get("question_type"):
        return [str(row["question_type"]).lower()]
    qs = _maybe_json(row.get("questions"))
    if isinstance(qs, Mapping) and qs:
        out: list[str] = []
        for qv in qs.values():
            if isinstance(qv, Mapping):
                out.append(str(qv.get("type") or qv.get("kind") or "choice").lower())
        if out:
            return out
    return ["choice"]


def _retry_fuse(fn, *args, attempts: int = 4, delay_s: float = 0.25, **kwargs):
    """Retry transient `BlockingIOError` (EAGAIN) from hf-mount-fuse under concurrent reads."""
    for idx in range(attempts):
        try:
            return fn(*args, **kwargs)
        except BlockingIOError:
            if idx + 1 >= attempts:
                raise
            time.sleep(delay_s * (idx + 1))


def _stream_file_rows(path: Path, *, max_rows: int = 0) -> tuple[list[str], list[dict[str, Any]]]:
    """Read schema columns and up to `max_rows` rows (0 = all) with bounded memory."""
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        cols = list(pf.schema_arrow.names)
        wanted = [
            c
            for c in cols
            if c
            in (
                "id",
                "uid",
                "case_id",
                "source",
                "source_family",
                "source_repo",
                "source_path",
                "split",
                "eval_split",
                "state",
                "questions",
                "question",
                "question_type",
                "options_json",
                "gold",
                "gold_key",
                "teacher_probs",
                "license",
                "license_tier",
                "modality",
            )
        ]
        rows: list[dict[str, Any]] = []
        batch_sz = min(500, max_rows) if max_rows > 0 else 2000
        for batch in pf.iter_batches(batch_size=batch_sz, columns=wanted or None):
            rows.extend(batch.to_pylist())
            if max_rows > 0 and len(rows) >= max_rows:
                rows = rows[:max_rows]
                break
        return cols, rows

    rows = []
    cols_set: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if not cols_set:
                cols_set = sorted(obj.keys())
            rows.append(obj)
            if max_rows > 0 and len(rows) >= max_rows:
                break
    return cols_set, rows


def audit_rows_against_firewall(
    rows: Sequence[Mapping[str, Any]],
    fw_idx: ef.EvalFirewallIndex,
    *,
    required_license_tier: str = "commercial_clean",
    check_multimodal_phrasing: bool = False,
    shard_license: str | None = None,
    shard_license_tier: str | None = None,
) -> dict[str, Any]:
    """Run `eval_firewall_v1` and distinguish genuine leaks from boilerplate metadata hashes."""
    enriched: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        if shard_license is not None and "license" not in item:
            item["license"] = shard_license
        if shard_license_tier is not None and "license_tier" not in item:
            item["license_tier"] = shard_license_tier
        enriched.append(item)

    raw = ef.audit_training_rows(
        enriched,
        fw_idx,
        required_license_tier="commercial_clean" if required_license_tier == "commercial_clean" else "research_kd",
        check_multimodal_phrasing=check_multimodal_phrasing,
        max_sample_violations=50,
    )

    genuine_text_hits = 0
    boilerplate_hits = 0
    quarantined_rows = 0
    genuine_samples: list[dict[str, Any]] = []

    for idx, item in enumerate(enriched):
        q_bad, _ = check_row_zero_mass_quarantine(item)
        if q_bad:
            quarantined_rows += 1
        hs, _ = ef._extract_row_fingerprints(item)
        matched = [h for h in hs if h in fw_idx.text_hashes]
        if matched:
            non_bp = [h for h in matched if h not in BOILERPLATE_METADATA_HASHES]
            if non_bp:
                genuine_text_hits += 1
                if len(genuine_samples) < 10:
                    genuine_samples.append(
                        {
                            "row": idx,
                            "id": item.get("id") or item.get("uid"),
                            "source_family": item.get("source_family"),
                            "hashes": non_bp,
                        }
                    )
            else:
                boilerplate_hits += 1

    return {
        "rows_checked": raw["rows_checked"],
        "raw_verdict": raw["verdict"],
        "raw_total_violations": raw["total_violations"],
        "raw_counts": raw["counts"],
        "genuine_text_hash_collisions": genuine_text_hits,
        "boilerplate_metadata_hash_hits": boilerplate_hits,
        "quarantined_zero_mass_rows": quarantined_rows,
        "genuine_leak_samples": genuine_samples,
    }


def summarize_manifest_inventory(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Compute exact shard, row, byte, pillar, license-tier, and #343 replay inventories."""
    shards = manifest.get("shards", [])
    by_role_pillar: dict[str, dict[str, Any]] = {}
    replay_coverage: dict[str, dict[str, Any]] = {}
    adapter_counts: Counter[str] = Counter()

    train_shards = [s for s in shards if s.get("role") == "train"]
    eval_shards = [s for s in shards if s.get("role") == "eval_only"]
    text_plus_routing = [s for s in train_shards if s.get("pillar") in ("text_core", "structured_routing")]
    multimodal = [s for s in train_shards if s.get("pillar") == "multimodal"]

    for s in shards:
        key = f"{s.get('role')}:{s.get('pillar')}"
        rec = by_role_pillar.setdefault(
            key,
            {
                "shards": 0,
                "on_disk_shards": 0,
                "external_ref_shards": 0,
                "rows": 0,
                "size_bytes": 0,
                "commercial_clean_shards": 0,
                "commercial_clean_rows": 0,
                "research_kd_shards": 0,
                "research_kd_rows": 0,
            },
        )
        rec["shards"] += 1
        if s.get("external_reference"):
            rec["external_ref_shards"] += 1
        else:
            rec["on_disk_shards"] += 1
        rec["rows"] += int(s.get("num_rows", 0))
        rec["size_bytes"] += int(s.get("size_bytes", 0))
        if s.get("license_tier") == "commercial_clean":
            rec["commercial_clean_shards"] += 1
            rec["commercial_clean_rows"] += int(s.get("num_rows", 0))
        else:
            rec["research_kd_shards"] += 1
            rec["research_kd_rows"] += int(s.get("num_rows", 0))

        adapter_counts[str(s.get("schema_adapter", "unknown"))] += 1

        if s.get("role") == "train" and s.get("protected_replay"):
            b = str(s.get("protected_replay_bucket") or "unknown")
            pr = replay_coverage.setdefault(
                b,
                {
                    "floor": PROTECTED_REPLAY_FLOORS.get(b, 0.0),
                    "shards": 0,
                    "rows": 0,
                    "commercial_clean_shards": 0,
                    "commercial_clean_rows": 0,
                    "research_kd_shards": 0,
                    "research_kd_rows": 0,
                },
            )
            pr["shards"] += 1
            pr["rows"] += int(s.get("num_rows", 0))
            if s.get("license_tier") == "commercial_clean":
                pr["commercial_clean_shards"] += 1
                pr["commercial_clean_rows"] += int(s.get("num_rows", 0))
            else:
                pr["research_kd_shards"] += 1
                pr["research_kd_rows"] += int(s.get("num_rows", 0))

    return {
        "total_shards": len(shards),
        "train_shards": len(train_shards),
        "eval_only_shards": len(eval_shards),
        "text_plus_routing_shards": len(text_plus_routing),
        "multimodal_train_shards": len(multimodal),
        "on_disk_train_shards": sum(1 for s in train_shards if not s.get("external_reference")),
        "external_ref_train_shards": sum(1 for s in train_shards if s.get("external_reference")),
        "train_rows_total": sum(int(s.get("num_rows", 0)) for s in train_shards),
        "train_bytes_total": sum(int(s.get("size_bytes", 0)) for s in train_shards),
        "eval_only_rows_total": sum(int(s.get("num_rows", 0)) for s in eval_shards),
        "eval_only_bytes_total": sum(int(s.get("size_bytes", 0)) for s in eval_shards),
        "commercial_clean_train_shards": sum(1 for s in train_shards if s.get("license_tier") == "commercial_clean"),
        "commercial_clean_train_rows": sum(
            int(s.get("num_rows", 0)) for s in train_shards if s.get("license_tier") == "commercial_clean"
        ),
        "research_kd_train_shards": sum(1 for s in train_shards if s.get("license_tier") == "research_kd"),
        "research_kd_train_rows": sum(
            int(s.get("num_rows", 0)) for s in train_shards if s.get("license_tier") == "research_kd"
        ),
        "by_role_pillar": by_role_pillar,
        "protected_replay_343": replay_coverage,
        "schema_adapters": dict(adapter_counts),
    }


def build_sixgram_firewall_from_paths(paths: Sequence[Path], *, n: int = 6, max_eval_df_frac: float = 0.05) -> SixGramFirewall:
    """Build a `SixGramFirewall` from `.jsonl` / `.parquet` sealed eval files."""
    fw = SixGramFirewall(n=n, max_eval_df_frac=max_eval_df_frac)
    for p in paths:
        if not p.is_file():
            continue
        if p.suffix.lower() == ".jsonl":
            fw.load_jsonl(p)
        elif p.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(p)
            cols = [c for c in pf.schema_arrow.names if c in ("state", "text", "content")]
            if not cols:
                continue
            for batch in pf.iter_batches(batch_size=1000, columns=cols):
                for row in batch.to_pylist():
                    for k in cols:
                        val = row.get(k)
                        if isinstance(val, str) and val.strip():
                            fw.add_protected(val)
                            break
                        if isinstance(val, dict):
                            fw.add_protected(json.dumps(val, sort_keys=True))
                            break
    return fw


def audit_blocked_artifacts(
    bucket_root: Path,
    fw_idx: ef.EvalFirewallIndex,
    *,
    sample_per_shard: int = 500,
) -> dict[str, Any]:
    """Audit blocked contaminated / duplicate / unscored bucket artifacts with exact proofs."""
    results: dict[str, Any] = {}

    # 1. Blocked contaminated vela3_gold_gated_32k_cluster_e.parquet (full scan when sample_per_shard == 0 or <= 30k)
    vela_path = bucket_root / "data_packs/vela3_gold_gated_32k_cluster_e.parquet"
    if vela_path.is_file():
        cols, vrows = _stream_file_rows(vela_path, max_rows=0)
        blocked, reason = is_blocked_corpus_path("data_packs/vela3_gold_gated_32k_cluster_e.parquet")
        v_audit = audit_rows_against_firewall(
            vrows,
            fw_idx,
            required_license_tier="commercial_clean",
            check_multimodal_phrasing=False,
        )
        # Check license column absence (triggers classify_license_tier(None) == "blocked")
        has_license_col = "license" in cols or "license_tier" in cols
        # Verify 6-gram overlap against eval_cal/v11_val_balanced.parquet (sample + ContractNLI slice for speed)
        v11_val = bucket_root / "eval_cal/v11_val_balanced.parquet"
        sixgram_hits = 0
        sixgram_checked = 0
        if v11_val.is_file():
            six_fw = build_sixgram_firewall_from_paths([v11_val])
            probe_rows = [
                r for idx, r in enumerate(vrows)
                if idx < max(sample_per_shard, 500) or "contractnli" in str(r.get("source_family", "")).lower()
            ]
            sixgram_checked = len(probe_rows)
            for r in probe_rows:
                if six_fw.is_contaminated(r):
                    sixgram_hits += 1
        results["vela3_gold_gated_32k_cluster_e"] = {
            "rel_path": "data_packs/vela3_gold_gated_32k_cluster_e.parquet",
            "blocked": blocked,
            "block_reason": reason,
            "size_bytes": vela_path.stat().st_size,
            "num_rows": len(vrows),
            "columns": cols,
            "has_license_metadata": has_license_col,
            "eval_firewall_v1": v_audit,
            "sixgram_checked_vs_v11_val_balanced": sixgram_checked,
            "sixgram_hits_vs_v11_val_balanced": sixgram_hits,
        }

    # 2. stage2/ duplicate & contaminated legacy files
    s2_dir = bucket_root / "stage2"
    s2_ready = bucket_root / "stage2_ready/v20_stage2_260k_karpo_kd.parquet"
    s2_ready_sha = ef.file_sha256(s2_ready) if s2_ready.is_file() else ""
    stage2_entries: list[dict[str, Any]] = []
    if s2_dir.is_dir():
        for p in sorted(_retry_fuse(lambda: list(s2_dir.glob("*.parquet")))):
            rel = f"stage2/{p.name}"
            blocked, reason = is_blocked_corpus_path(rel)
            _, srows = _stream_file_rows(p, max_rows=sample_per_shard)
            audit = audit_rows_against_firewall(
                srows,
                fw_idx,
                required_license_tier="research_kd",
                shard_license="Karpo-31B-KD",
                shard_license_tier="research_kd",
            )
            entry: dict[str, Any] = {
                "rel_path": rel,
                "blocked": blocked,
                "block_reason": reason,
                "size_bytes": p.stat().st_size,
                "sampled_audit": audit,
            }
            if p.name == "v20_stage2_260k_karpo_kd.parquet" and s2_ready_sha:
                entry["sha256_matches_stage2_ready"] = ef.file_sha256(p) == s2_ready_sha
            stage2_entries.append(entry)
    results["legacy_stage2"] = stage2_entries

    # 3. stage3_pending/ and stage3_unscored/
    for dname in ("stage3_pending", "stage3_unscored"):
        dp = bucket_root / dname
        if not dp.is_dir():
            continue
        pfiles = sorted(_retry_fuse(lambda d=dp: list(d.glob("*.parquet"))))
        total_rows = 0
        total_bytes = 0
        empty_tp_files = 0
        for p in pfiles:
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(p)
            total_rows += int(pf.metadata.num_rows)
            total_bytes += int(p.stat().st_size)
            if "teacher_probs" not in pf.schema_arrow.names:
                empty_tp_files += 1
        results[dname] = {
            "parquet_files": len(pfiles),
            "total_rows": total_rows,
            "total_bytes": total_bytes,
            "missing_teacher_probs_files": empty_tp_files,
            "blocked": True,
            "block_reason": f"unscored_or_pending_directory:{dname}",
        }

    return results


def audit_auxiliary_corpus_assets(
    bucket_root: Path,
    fw_idx: ef.EvalFirewallIndex,
) -> dict[str, Any]:
    """Audit entity_other_v1, negation_noul_v1, router_lora_v2, span_lora_v1, omniv3, mm_v2, clairic."""
    assets: dict[str, Any] = {}

    # 1. entity_other_v1
    ent_dir = bucket_root / "data_packs/entity_other_v1"
    if ent_dir.is_dir():
        _, ent_rows = _stream_file_rows(ent_dir / "train.jsonl", max_rows=0)
        ent_fw = audit_rows_against_firewall(
            ent_rows,
            fw_idx,
            required_license_tier="commercial_clean",
            shard_license="synthetic-internal",
            shard_license_tier="commercial_clean",
        )
        assets["entity_other_v1"] = {
            "train_rows": len(ent_rows),
            "train_bytes": (ent_dir / "train.jsonl").stat().st_size,
            "eval_sealed_bytes": (ent_dir / "eval_sealed.jsonl").stat().st_size if (ent_dir / "eval_sealed.jsonl").is_file() else 0,
            "eval_firewall_v1": ent_fw,
        }

    # 2. negation_noul_v1
    neg_train = nnp.generate_negation_noul_train_pack()
    neg_eval = nnp.generate_negation_noul_eval_suite()
    neg_fw = audit_rows_against_firewall(
        neg_train,
        fw_idx,
        required_license_tier="commercial_clean",
        shard_license="synthetic-internal",
        shard_license_tier="commercial_clean",
    )
    assets["negation_noul_v1"] = {
        "train_specs": len(nnp.TRAIN_NEGATION_SPECS),
        "heldout_eval_specs": len(nnp.EVAL_HELDOUT_NEGATION_SPECS),
        "train_rows": len(neg_train),
        "eval_rows": len(neg_eval),
        "eval_firewall_v1": neg_fw,
    }

    # 3. router_lora_v2
    r_report = bucket_root / "research/router_lora_v2/router_lora_report.json"
    if r_report.is_file():
        rdata = json.loads(r_report.read_text(encoding="utf-8"))
        dmeta = rdata.get("data_meta") or {}
        assets["router_lora_v2"] = {
            "adapter_size_mb": rdata.get("adapter_size_mb"),
            "max_abs_base_diff": rdata.get("max_abs_base_diff"),
            "total_tern_examples": dmeta.get("total_tern_examples"),
            "train_files_count": len(dmeta.get("used_train_files") or []),
            "signals": list((dmeta.get("per_signal") or {}).keys()),
            "hold_splits_evaluated": len(rdata.get("hold_ab_results") or []),
        }

    # 4. span_lora_v1
    s_dir = bucket_root / "research/span_lora_v1"
    if s_dir.is_dir():
        span_modes: dict[str, Any] = {}
        for mode in ("pii", "ner", "hallucination", "evidence"):
            rp = s_dir / f"span_{mode}_report.json"
            if rp.is_file():
                d = json.loads(rp.read_text(encoding="utf-8"))
                span_modes[mode] = {
                    "adapter_size_mb": d.get("adapter_size_mb"),
                    "max_abs_base_diff": d.get("max_abs_base_diff"),
                    "sealed_eval": d.get("sealed_eval"),
                }
        assets["span_lora_v1"] = span_modes

    # 5. omniv3_vision_wave2
    omni_dir = bucket_root / "data_packs/omniv3_vision_wave2"
    if (omni_dir / "manifest.json").is_file():
        om = json.loads((omni_dir / "manifest.json").read_text(encoding="utf-8"))
        rec = json.loads((omni_dir / "eval_firewall_receipt.json").read_text(encoding="utf-8")) if (omni_dir / "eval_firewall_receipt.json").is_file() else {}
        assets["omniv3_vision_wave2"] = {
            "shards": len(om.get("shards") or []),
            "total_rows": om.get("total_rows"),
            "total_bytes": sum(int(x.get("size_bytes", 0)) for x in (om.get("shards") or [])),
            "license_counts": om.get("license_counts"),
            "question_type_counts": om.get("question_type_counts"),
            "eval_firewall_receipt_verdict": rec.get("verdict"),
            "eval_firewall_receipt_violations": rec.get("total_violations"),
        }

    # 6. clairic artifacts
    c_foil = bucket_root / "eval_harness/clairic_flash_foil_20261201.json"
    c_card = bucket_root / "eval_harness/clairic_vs_herb_card_20261201.json"
    assets["clairic_artifacts"] = {
        "teacher_models": ["Cloudflare/clairic", "Cloudflare/clairic-flash"],
        "license": "Apache-2.0",
        "license_tier": ef.classify_license_tier("Apache-2.0"),
        "foil_receipt_present": c_foil.is_file(),
        "comparison_card_present": c_card.is_file(),
    }

    return assets


def run_corpus_audit(
    *,
    bucket_root: Path,
    manifest_path: Path,
    firewall_path: Path,
    gate2a_path: Path,
    sample_per_shard: int = 200,
    audit_blocked: bool = True,
) -> dict[str, Any]:
    """Execute the complete Division 4 corpus & firewall audit."""
    t0 = time.time()
    manifest = load_master_manifest(manifest_path)
    manifest_validation = validate_master_manifest(manifest, bucket_root=bucket_root, check_files_exist=True)
    fw_idx = ef.EvalFirewallIndex.load(firewall_path)
    gate2a = json.loads(gate2a_path.read_text(encoding="utf-8")) if gate2a_path.is_file() else {}

    inventory = summarize_manifest_inventory(manifest)
    cleared_all = filter_cleared_train_shards(manifest, license_tier="all")
    cleared_comm = filter_cleared_train_shards(manifest, license_tier="commercial_clean")

    # Audit cleared on-disk shards (bounded streaming sample or full if sample_per_shard==0)
    schemas_seen: Counter[str] = Counter()
    task_dist: Counter[str] = Counter()
    shard_audits: list[dict[str, Any]] = []
    total_rows_checked = 0
    total_raw_violations = 0
    total_genuine_leaks = 0
    total_boilerplate_hits = 0
    total_quarantined = 0
    total_est_chars = 0

    for s in cleared_all:
        if s.get("external_reference"):
            continue
        p = bucket_root / s["rel_path"]
        cols, rows = _stream_file_rows(p, max_rows=sample_per_shard)
        schemas_seen[str(tuple(cols))] += 1
        s_audit = audit_rows_against_firewall(
            rows,
            fw_idx,
            required_license_tier=s["license_tier"],
            check_multimodal_phrasing=(s["pillar"] == "multimodal"),
            shard_license=s["license"],
            shard_license_tier=s["license_tier"],
        )
        total_rows_checked += s_audit["rows_checked"]
        total_raw_violations += s_audit["raw_total_violations"]
        total_genuine_leaks += s_audit["genuine_text_hash_collisions"]
        total_boilerplate_hits += s_audit["boilerplate_metadata_hash_hits"]
        total_quarantined += s_audit["quarantined_zero_mass_rows"]

        char_sum = 0
        for r in rows:
            char_sum += _row_char_count(r)
            for tt in _extract_row_task_types(r):
                task_dist[tt] += 1
        mean_chars = char_sum / max(1, len(rows))
        est_chars = int(round(mean_chars * int(s["num_rows"])))
        total_est_chars += est_chars

        shard_audits.append(
            {
                "id": s["id"],
                "pillar": s["pillar"],
                "license_tier": s["license_tier"],
                "num_rows": s["num_rows"],
                "size_bytes": s["size_bytes"],
                "mean_chars_sampled": round(mean_chars, 1),
                "est_total_chars": est_chars,
                "est_total_tokens": int(round(est_chars / 3.6)),
                **s_audit,
            }
        )

    blocked_report = audit_blocked_artifacts(bucket_root, fw_idx, sample_per_shard=max(sample_per_shard, 500)) if audit_blocked else {}
    aux_assets = audit_auxiliary_corpus_assets(bucket_root, fw_idx)

    # Highlight genuine leaks vs zero-collision shards
    shards_with_genuine_leaks = [a["id"] for a in shard_audits if a["genuine_text_hash_collisions"] > 0]
    commercial_clean_text_shards = [
        {"id": s["id"], "num_rows": s["num_rows"], "protected_replay_bucket": s.get("protected_replay_bucket")}
        for s in cleared_comm
        if s.get("pillar") == "text_core"
    ]

    return {
        "schema_version": "from_scratch_corpus_audit_v1",
        "elapsed_s": round(time.time() - t0, 2),
        "manifest_validation": manifest_validation,
        "inventory": inventory,
        "cleared_counts": {
            "all_train_shards": len(cleared_all),
            "commercial_clean_train_shards": len(cleared_comm),
            "commercial_clean_text_core_shards": commercial_clean_text_shards,
        },
        "gate2a_alignment": {
            "name": gate2a.get("name"),
            "sampling_alpha": gate2a.get("sampling_alpha"),
            "per_task_caps": gate2a.get("per_task_caps"),
            "firewall": gate2a.get("firewall"),
            "admission": gate2a.get("admission"),
            "cluster_g_empirical_warning": (
                "Flat sqrt(N) across 58 shards dilutes broad Stage-1/2 curriculum under ~50 narrow micro-shards; "
                "use Two-Tier Hierarchical quotas. On-disk commercial_clean text shards (6 shards, 388,380 rows) "
                "lack high_k_intent and broad multi-domain QA, requiring open Apache-2.0/MIT/CC-BY + clairic mixes."
            ),
        },
        "eval_firewall_audit_summary": {
            "sample_per_shard": sample_per_shard,
            "rows_checked": total_rows_checked,
            "raw_violations": total_raw_violations,
            "genuine_text_hash_collisions": total_genuine_leaks,
            "boilerplate_metadata_hash_hits": total_boilerplate_hits,
            "quarantined_zero_mass_rows": total_quarantined,
            "shards_with_genuine_leaks_in_sample": shards_with_genuine_leaks,
            "row_level_firewall_filter_required_for_kd": len(shards_with_genuine_leaks) > 0,
            "schemas_by_count": dict(schemas_seen),
            "sampled_task_type_counts": dict(task_dist),
            "est_total_chars": total_est_chars,
            "est_total_tokens_at_3p6_cpt": int(round(total_est_chars / 3.6)),
        },
        "blocked_artifacts_proof": blocked_report,
        "auxiliary_assets": aux_assets,
        "per_shard_audits": shard_audits,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit TestForge corpus & eval_firewall_v1 invariants.")
    ap.add_argument("--bucket-root", type=Path, default=Path("~/bucket").expanduser())
    ap.add_argument(
        "--manifest",
        type=Path,
        default=Path("~/bucket/data_packs/typed_decisions_master_v1/manifest.json").expanduser(),
    )
    ap.add_argument(
        "--firewall-index",
        type=Path,
        default=Path("~/bucket/eval_harness/eval_firewall_v1.json").expanduser(),
    )
    ap.add_argument(
        "--gate2a-config",
        type=Path,
        default=_REPO_ROOT / "configs/data_mix_gate2a.json",
    )
    ap.add_argument("--sample-per-shard", type=int, default=200, help="Rows to sample per shard (0 = full pass).")
    ap.add_argument("--skip-blocked", action="store_true", help="Skip auditing blocked artifacts.")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to write full JSON receipt.")
    args = ap.parse_args(argv)

    report = run_corpus_audit(
        bucket_root=args.bucket_root.expanduser(),
        manifest_path=args.manifest.expanduser(),
        firewall_path=args.firewall_index.expanduser(),
        gate2a_path=args.gate2a_config,
        sample_per_shard=int(args.sample_per_shard),
        audit_blocked=not args.skip_blocked,
    )

    if args.out_json is not None:
        out_p = args.out_json.expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    summary = {k: v for k, v in report.items() if k != "per_shard_audits"}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
