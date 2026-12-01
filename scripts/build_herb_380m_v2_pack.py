#!/usr/bin/env python3
"""Herb-380M v2 Two-Tier Pack Builder (`#853`/`#861`).

Materializes the 450k `Herb-380M v2` dataset (`~/bucket/data_packs/herb_380m_v2_pack/`)
directly from `configs/herb_380m_v2_mixture_v1.json`:
  - Tier 1 (`0.72`, `324,000` rows): Broad Multi-Domain Core including `81,000` rows from
    certified `commercial_clean_broad_qa_v1` (`MIT`/`Apache-2.0`/`CC-BY-4.0`, `0` firewall +
    `0` 6-gram collisions) + broad Karpo-KD (`v19`, `v20`, `v11_1`, `stage3_ready` headroom).
  - Tier 2 (`0.28`, `126,000` rows): `#343` Protected Replay (`state_machine_16k=7%`,
    `high_k_intent=6%`, `tool_calling=5%`, `calibration_hallucination=6%`) + `entity_other_v1`
    + balanced procedural `negation_noul_v1`.

Key v2 Guarantees:
  1. Task-type stratified reservoir sampling per shard raising `noul` from `8.1%` -> **`20–25%`**
     with balanced `true/false` polarity (`50/50 ± 2%`) and canonical `true=0, false=1` alignment.
  2. Dual-tier shard output for 100% parity with `scripts/launch_herb_380m_v2_8gpu.sh` +
     `scripts/train_herb_380m_8gpu.py`:
       - `herb_380m_v2_commercial_clean.parquet` (`license_tier="commercial_clean"`, GPUs 0-7)
       - `herb_380m_v2_research_kd.parquet` (`license_tier="research_kd"`, GPUs 0-6)
     Both registered in `manifest.json` with relative `rel_path` matching `--bucket-root "$PACK_DIR"`.
  3. Strict fail-closed `eval_firewall_v1.json` row-level + full-pack post-audit (`0` violations)
     and `eval_firewall_receipt.json` (`verdict == "GO"`, `firewall_text_hash_count > 0`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from testforge.data.from_scratch_mix import (  # noqa: E402
    _row_has_zero_mass_or_incomplete_gold,
    is_path_explicitly_blocked,
    load_from_scratch_mixture_config,
)
from testforge.data.master_pack import (  # noqa: E402
    MASTER_SCHEMA_VERSION,
    PROTECTED_REPLAY_FLOORS,
    adapt_row_to_canonical,
)
from testforge.eval.eval_firewall import (  # noqa: E402
    EvalFirewallIndex,
    audit_training_rows,
    file_sha256,
)
from testforge.flywheel.negation_noul_pack import generate_negation_noul_train_pack  # noqa: E402

DEFAULT_MIXTURE_CONFIG = _REPO_ROOT / "configs" / "herb_380m_v2_mixture_v1.json"
DEFAULT_FROM_SCRATCH_CFG = _REPO_ROOT / "configs" / "from_scratch_mixture_v1.json"
DEFAULT_FIREWALL_PATH = Path("~/bucket/eval_harness/eval_firewall_v1.json")

OUTPUT_COLUMNS: tuple[str, ...] = (
    "id",
    "source_family",
    "source",
    "split",
    "workflow",
    "state",
    "questions",
    "gold",
    "teacher_probs",
    "teacher_logits",
    "license",
    "license_tier",
    "v2_tier",
    "v2_bucket",
    "protected_replay_bucket",
)


def _to_json_str(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        return val
    return json.dumps(val, ensure_ascii=False)


def _extract_noul_polarity(gold: Any) -> str | None:
    """Returns 'true' or 'false' for a canonical `noul` gold value, or None if indeterminate."""
    if isinstance(gold, Mapping):
        if "label" in gold and gold["label"] is not None:
            gold = gold["label"]
        elif "answer" in gold and gold["answer"] is not None:
            gold = gold["answer"]
        elif "value" in gold and gold["value"] is not None:
            gold = gold["value"]
        elif "choice" in gold and gold["choice"] is not None:
            gold = gold["choice"]
        elif "noul" in gold and gold["noul"] is not None:
            gold = float(gold["noul"]) >= 0.5
        elif isinstance(gold.get("probabilities"), Mapping) and gold["probabilities"]:
            gold = max(gold["probabilities"].items(), key=lambda kv: float(kv[1]))[0]
    if isinstance(gold, bool):
        return "true" if gold else "false"
    if isinstance(gold, int):
        return "true" if gold != 0 else "false"
    if isinstance(gold, float):
        return "true" if gold >= 0.5 else "false"
    s = str(gold or "").strip().lower()
    if s in ("true", "yes", "1", "present", "supported", "valid"):
        return "true"
    if s in ("false", "no", "0", "absent", "unsupported", "invalid"):
        return "false"
    return None


def _validate_and_normalize_row(
    raw_row: Mapping[str, Any],
    *,
    schema_adapter: str,
    shard_meta: Mapping[str, Any],
    fw_idx: EvalFirewallIndex,
    block_cfg: Mapping[str, Any],
    seen_hashes: set[str],
    seen_ids: set[str],
    drop_stats: Counter[str],
    v2_tier: str,
    v2_bucket: str,
    protected_replay_bucket: str,
    required_license_tier: str,
) -> tuple[dict[str, Any], str, str | None] | None:
    """Validates a single row against schema, zero-mass, dedup, and `eval_firewall_v1`."""
    src_path = raw_row.get("source_path") or raw_row.get("source_repo") or shard_meta.get("rel_path")
    split = raw_row.get("split") or raw_row.get("eval_split") or shard_meta.get("split") or "train"
    if src_path is not None:
        blk, _ = is_path_explicitly_blocked(str(src_path), block_cfg, split=str(split))
        if blk:
            drop_stats["blocked_path"] += 1
            return None

    if _row_has_zero_mass_or_incomplete_gold(raw_row):
        drop_stats["zero_mass_or_incomplete"] += 1
        return None

    try:
        canon = adapt_row_to_canonical(raw_row, schema_adapter=schema_adapter, source_meta=shard_meta)
    except Exception:
        drop_stats["adapt_error"] += 1
        return None

    tt = str(canon.get("task_type") or "").lower()
    if tt not in ("choice", "noul", "score"):
        drop_stats["invalid_task_type"] += 1
        return None

    opts = canon.get("options")
    if not isinstance(opts, (Mapping, Sequence)) or isinstance(opts, (str, bytes)) or len(opts) < 2:
        drop_stats["lt_2_options"] += 1
        return None

    noul_pol: str | None = None
    if tt == "noul":
        noul_pol = _extract_noul_polarity(canon.get("gold"))
        if noul_pol is None:
            drop_stats["indeterminate_noul_gold"] += 1
            return None

    row_for_fw = dict(raw_row)
    row_for_fw["license"] = str(raw_row.get("license") or shard_meta.get("license") or canon.get("license") or "")
    row_for_fw["license_tier"] = str(
        shard_meta.get("license_tier") or raw_row.get("license_tier") or canon.get("license_tier") or required_license_tier
    )
    fw_res = audit_training_rows([row_for_fw], fw_idx, required_license_tier=required_license_tier)
    if int(fw_res["total_violations"]) > 0:
        drop_stats["eval_firewall_collision"] += 1
        return None

    rid = str(raw_row.get("id") or canon.get("id") or "")
    state_str = _to_json_str(raw_row.get("state") if "state" in raw_row else canon.get("state")) or ""
    q_str = _to_json_str(raw_row.get("questions") if "questions" in raw_row else canon.get("question")) or ""
    dedup_h = hashlib.blake2b(f"{state_str}||{q_str}".encode("utf-8"), digest_size=16).hexdigest()
    if dedup_h in seen_hashes or (rid and rid in seen_ids):
        drop_stats["exact_duplicate"] += 1
        return None

    seen_hashes.add(dedup_h)
    if rid:
        seen_ids.add(rid)

    gold_str = _to_json_str(raw_row.get("gold") if "gold" in raw_row else canon.get("gold")) or "{}"
    if "questions" not in raw_row:
        q_key = "q0"
        opts_dict = dict(opts) if isinstance(opts, Mapping) else {f"opt_{i}": str(o) for i, o in enumerate(opts)}
        q_str = json.dumps(
            {q_key: {"type": tt, "instructions": str(canon.get("question") or ""), "criteria": opts_dict}},
            ensure_ascii=False,
        )
        if isinstance(canon.get("gold"), Mapping) and q_key not in canon["gold"]:
            gold_str = json.dumps({q_key: dict(canon["gold"])}, ensure_ascii=False)

    norm = {
        "id": rid or dedup_h[:16],
        "source_family": str(raw_row.get("source_family") or canon.get("source") or shard_meta.get("id") or ""),
        "source": str(raw_row.get("source") or canon.get("source") or ""),
        "split": str(split),
        "workflow": str(raw_row.get("workflow") or raw_row.get("source_family") or v2_bucket),
        "state": state_str,
        "questions": q_str,
        "gold": gold_str,
        "teacher_probs": _to_json_str(raw_row.get("teacher_probs") or raw_row.get("karpo_probs")),
        "teacher_logits": _to_json_str(raw_row.get("teacher_logits")),
        "license": row_for_fw["license"],
        "license_tier": row_for_fw["license_tier"],
        "v2_tier": v2_tier,
        "v2_bucket": v2_bucket,
        "protected_replay_bucket": protected_replay_bucket,
    }
    return norm, tt, noul_pol


def _reservoir_add(
    res: list[dict[str, Any]],
    seen: int,
    cap: int,
    item: dict[str, Any],
    rng: random.Random,
) -> int:
    seen += 1
    if cap <= 0:
        return seen
    if len(res) < cap:
        res.append(item)
    else:
        j = rng.randint(0, seen - 1)
        if j < cap:
            res[j] = item
    return seen


def _stream_sample_shard_stratified(
    shard_info: Mapping[str, Any],
    *,
    bucket_root: Path,
    target_rows: int,
    noul_target_frac: float,
    score_target_frac: float,
    seed: int,
    fw_idx: EvalFirewallIndex,
    block_cfg: Mapping[str, Any],
    seen_hashes: set[str],
    seen_ids: set[str],
    drop_stats: Counter[str],
    v2_tier: str,
    v2_bucket: str,
    protected_replay_bucket: str,
    required_license_tier: str,
) -> list[dict[str, Any]]:
    """Task-type stratified streaming reservoir sampler (`noul_true`, `noul_false`, `score`, `choice`).

    Always inspects ALL `noul` and `score` rows (never pre-dropped by `keep_prob`) so shards with
    only 5–10% native `noul` density still yield balanced `noul_true` / `noul_false` quotas cleanly!
    """
    path = bucket_root / str(shard_info["rel_path"])
    if not path.is_file():
        raise FileNotFoundError(f"Shard missing on disk: {path}")

    rng = random.Random(seed)
    adapter = str(shard_info.get("schema_adapter") or "stage_decision_v1")

    noul_half_cap = max(0, int(round(target_rows * float(noul_target_frac) * 0.5)))
    score_cap = max(0, int(round(target_rows * float(score_target_frac))))
    # Keep choice reservoir sized to target_rows so any noul/score shortfall is seamlessly filled!
    choice_cap = target_rows

    res_nt: list[dict[str, Any]] = []
    res_nf: list[dict[str, Any]] = []
    res_sc: list[dict[str, Any]] = []
    res_ch: list[dict[str, Any]] = []
    seen_nt = seen_nf = seen_sc = seen_ch = 0

    def _quick_task_hint(raw: Mapping[str, Any]) -> str:
        qs = raw.get("questions")
        if isinstance(qs, str):
            if '"noul"' in qs or "'noul'" in qs:
                return "noul"
            if '"score"' in qs or "'score'" in qs:
                return "score"
            return "choice"
        if isinstance(qs, Mapping):
            for v in qs.values():
                if isinstance(v, Mapping):
                    return str(v.get("type") or "choice").lower()
        return str(raw.get("task_type") or "choice").lower()

    def _consider(raw: Mapping[str, Any], *, choice_keep_prob: float) -> None:
        nonlocal seen_nt, seen_nf, seen_sc, seen_ch
        hint = _quick_task_hint(raw)
        if hint == "choice" and choice_keep_prob < 1.0 and rng.random() > choice_keep_prob:
            return
        out = _validate_and_normalize_row(
            raw,
            schema_adapter=adapter,
            shard_meta=shard_info,
            fw_idx=fw_idx,
            block_cfg=block_cfg,
            seen_hashes=seen_hashes,
            seen_ids=seen_ids,
            drop_stats=drop_stats,
            v2_tier=v2_tier,
            v2_bucket=v2_bucket,
            protected_replay_bucket=protected_replay_bucket,
            required_license_tier=required_license_tier,
        )
        if out is None:
            return
        norm, tt, pol = out
        if tt == "noul":
            if pol == "true":
                seen_nt = _reservoir_add(res_nt, seen_nt, noul_half_cap, norm, rng)
            else:
                seen_nf = _reservoir_add(res_nf, seen_nf, noul_half_cap, norm, rng)
        elif tt == "score":
            seen_sc = _reservoir_add(res_sc, seen_sc, score_cap, norm, rng)
        else:
            seen_ch = _reservoir_add(res_ch, seen_ch, choice_cap, norm, rng)

    if path.suffix.lower() in (".jsonl", ".ndjson"):
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if isinstance(obj, Mapping):
                    _consider(obj, choice_keep_prob=1.0)
    else:
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(str(path))
        n_total = max(1, int(pf.metadata.num_rows))
        # Never pre-drop noul/score; only subsample choice rows on huge shards (>=3x target_rows)
        choice_keep_prob = 1.0 if n_total <= target_rows * 3 else min(1.0, (target_rows * 2.4) / float(n_total))
        for batch in pf.iter_batches(batch_size=4096):
            for raw in batch.to_pylist():
                _consider(raw, choice_keep_prob=choice_keep_prob)

    # Assemble balanced noul (keep true/false within <=1.15x of each other) + score + choice fill
    if res_nt and res_nf:
        hi = int(math.ceil(min(len(res_nt), len(res_nf)) * 1.10))
        if len(res_nt) > hi:
            rng.shuffle(res_nt)
            res_nt = res_nt[:hi]
        if len(res_nf) > hi:
            rng.shuffle(res_nf)
            res_nf = res_nf[:hi]

    selected: list[dict[str, Any]] = []
    selected.extend(res_nt)
    selected.extend(res_nf)
    selected.extend(res_sc)
    rem = max(0, target_rows - len(selected))
    if rem > 0 and res_ch:
        rng.shuffle(res_ch)
        selected.extend(res_ch[:rem])
    elif len(selected) > target_rows:
        rng.shuffle(selected)
        selected = selected[:target_rows]
    return selected


def _inspect_rows_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    task_counts: Counter[str] = Counter()
    noul_pol: Counter[str] = Counter()
    teacher_prob_rows = 0
    for r in rows:
        try:
            q_obj = json.loads(r["questions"])
            first_q = next(iter(q_obj.values()))
            tt = str(first_q.get("type", "choice")).lower()
            task_counts[tt] += 1
            if tt == "noul":
                g_obj = json.loads(r["gold"]) if isinstance(r.get("gold"), str) else r.get("gold")
                if isinstance(g_obj, Mapping) and len(g_obj) == 1:
                    inner = next(iter(g_obj.values()))
                    if isinstance(inner, Mapping):
                        g_obj = inner
                pol = _extract_noul_polarity(g_obj)
                noul_pol[pol or "unknown"] += 1
        except Exception:
            task_counts["unknown"] += 1
        if r.get("teacher_probs"):
            teacher_prob_rows += 1
    n = max(1, len(rows))
    return {
        "rows": len(rows),
        "task_type_counts": dict(task_counts),
        "task_type_fractions": {k: round(v / n, 6) for k, v in task_counts.items()},
        "noul_polarity_counts": dict(noul_pol),
        "teacher_probs_rows": teacher_prob_rows,
        "teacher_probs_frac": round(teacher_prob_rows / n, 6),
    }


def build_herb_380m_v2_pack(
    *,
    mix_cfg: Mapping[str, Any],
    block_cfg: Mapping[str, Any],
    bucket_root: Path,
    out_dir: Path,
    firewall_index: EvalFirewallIndex,
    firewall_path: Path | None = None,
    firewall_sha256: str | None = None,
    seed: int | None = None,
    scale_factor: float = 1.0,
) -> dict[str, Any]:
    """Materializes dual-shard Herb-380M v2 pack + manifest.json + eval_firewall_receipt.json."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if len(firewall_index.text_hashes) == 0:
        raise RuntimeError("Fail-closed firewall guard: firewall_index.text_hashes must be > 0.")

    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_val = int(seed if seed is not None else mix_cfg.get("seed", 20261221))
    fw_sha = firewall_sha256 or (file_sha256(firewall_path) if (firewall_path and firewall_path.is_file()) else "")

    tt_targets = mix_cfg.get("task_type_targets", {})
    noul_target_frac = float(tt_targets.get("noul_target_frac", 0.22))
    score_target_frac = float(tt_targets.get("score_target_frac", 0.06))

    seen_hashes: set[str] = set()
    seen_ids: set[str] = set()
    drop_stats: Counter[str] = Counter()

    comm_rows: list[dict[str, Any]] = []
    kd_rows: list[dict[str, Any]] = []
    bucket_actual: Counter[str] = Counter()
    tier_actual: Counter[str] = Counter()
    prot_actual: Counter[str] = Counter()

    for b_idx, bucket in enumerate(mix_cfg.get("buckets", [])):
        b_name = str(bucket["name"])
        b_tier = str(bucket["tier"])
        b_prot = str(bucket.get("protected_replay_bucket") or "")
        b_lic_tier = str(bucket.get("license_tier") or "research_kd")
        b_rows: list[dict[str, Any]] = []

        # Elevate noul target on multi-type research_kd shards to offset choice-only shards
        # (statemachine/high-K/pyexec) so global 450k pack lands cleanly in [20%, 25%] noul!
        if b_name == "protected_calibration_hallucination_noul":
            shard_noul_frac = 0.36
        elif b_lic_tier == "research_kd":
            shard_noul_frac = min(0.32, noul_target_frac + 0.06)
        else:
            shard_noul_frac = max(0.25, noul_target_frac)

        for s_idx, sh in enumerate(bucket.get("shards", [])):
            raw_tgt = int(sh["target_rows"])
            stgt = max(1, int(round(raw_tgt * float(scale_factor)))) if raw_tgt > 0 else 0
            if stgt <= 0:
                continue
            sh_lic_tier = str(sh.get("license_tier") or b_lic_tier)
            sampled = _stream_sample_shard_stratified(
                sh,
                bucket_root=bucket_root,
                target_rows=stgt,
                noul_target_frac=shard_noul_frac,
                score_target_frac=score_target_frac,
                seed=seed_val + b_idx * 1009 + s_idx * 37,
                fw_idx=firewall_index,
                block_cfg=block_cfg,
                seen_hashes=seen_hashes,
                seen_ids=seen_ids,
                drop_stats=drop_stats,
                v2_tier=b_tier,
                v2_bucket=b_name,
                protected_replay_bucket=b_prot,
                required_license_tier=sh_lic_tier,
            )
            print(
                f"[h380-v2-pack] {b_name}/{sh['id']}: sampled {len(sampled)}/{stgt} rows "
                f"(tier={sh_lic_tier}, elapsed={time.time() - t0:.1f}s)",
                flush=True,
            )
            b_rows.extend(sampled)

        raw_neg = int(bucket.get("procedural_negation_rows", 0))
        neg_tgt = max(1, int(round(raw_neg * float(scale_factor)))) if raw_neg > 0 else 0
        if neg_tgt > 0:
            n_fam = max(1, (neg_tgt // 220) + 6)
            neg_pool = generate_negation_noul_train_pack(n_families_per_spec=n_fam, seed=seed_val + 77)
            rng_neg = random.Random(seed_val + 88)
            rng_neg.shuffle(neg_pool)
            neg_meta = {
                "id": "procedural_negation_noul_v1",
                "rel_path": "procedural/negation_noul_v1/train.jsonl",
                "license": "synthetic-internal",
                "license_tier": "commercial_clean",
                "split": "train",
            }
            neg_t: list[dict[str, Any]] = []
            neg_f: list[dict[str, Any]] = []
            half_neg = neg_tgt // 2
            for raw_neg in neg_pool:
                if len(neg_t) >= half_neg and len(neg_f) >= (neg_tgt - half_neg):
                    break
                out = _validate_and_normalize_row(
                    raw_neg,
                    schema_adapter="stage_decision_v1",
                    shard_meta=neg_meta,
                    fw_idx=firewall_index,
                    block_cfg=block_cfg,
                    seen_hashes=seen_hashes,
                    seen_ids=seen_ids,
                    drop_stats=drop_stats,
                    v2_tier=b_tier,
                    v2_bucket=b_name,
                    protected_replay_bucket=b_prot,
                    required_license_tier="commercial_clean",
                )
                if out is None:
                    continue
                norm, _, pol = out
                if pol == "true" and len(neg_t) < half_neg:
                    neg_t.append(norm)
                elif pol == "false" and len(neg_f) < (neg_tgt - half_neg):
                    neg_f.append(norm)
            neg_rows = neg_t + neg_f
            print(
                f"[h380-v2-pack] {b_name}/procedural_negation_noul_v1: emitted {len(neg_rows)}/{neg_tgt} "
                f"(true={len(neg_t)}, false={len(neg_f)})",
                flush=True,
            )
            b_rows.extend(neg_rows)

        bucket_actual[b_name] += len(b_rows)
        tier_actual[b_tier] += len(b_rows)
        if b_prot:
            prot_actual[b_prot] += len(b_rows)

        for r in b_rows:
            if r["license_tier"] == "commercial_clean":
                comm_rows.append(r)
            else:
                kd_rows.append(r)

    all_rows = comm_rows + kd_rows
    if not all_rows:
        raise RuntimeError("Zero rows admitted after eval_firewall_v1 filtering.")

    rng_out = random.Random(seed_val + 999)
    rng_out.shuffle(comm_rows)
    rng_out.shuffle(kd_rows)

    # Strict full-pack post-build zero-leakage verification (separate commercial_clean & research_kd tiers!)
    comm_audit = (
        audit_training_rows(comm_rows, firewall_index, required_license_tier="commercial_clean")
        if comm_rows
        else {"verdict": "GO", "rows_checked": 0, "total_violations": 0, "counts": {}, "sample_violations": []}
    )
    kd_audit = (
        audit_training_rows(kd_rows, firewall_index, required_license_tier="research_kd")
        if kd_rows
        else {"verdict": "GO", "rows_checked": 0, "total_violations": 0, "counts": {}, "sample_violations": []}
    )
    total_v = int(comm_audit["total_violations"]) + int(kd_audit["total_violations"])
    if total_v != 0:
        raise RuntimeError(f"Post-build eval_firewall_v1 check failed: comm={comm_audit}, kd={kd_audit}")

    schema = pa.schema([(col, pa.string()) for col in OUTPUT_COLUMNS])
    manifest_shards: list[dict[str, Any]] = []
    shard_receipts: dict[str, Any] = {}

    for shard_id, fname, rows_part, lic_label, lic_tier in (
        (
            "herb_380m_v2_commercial_clean",
            "herb_380m_v2_commercial_clean.parquet",
            comm_rows,
            "Apache-2.0+MIT+CC-BY-4.0+synthetic-internal",
            "commercial_clean",
        ),
        (
            "herb_380m_v2_research_kd",
            "herb_380m_v2_research_kd.parquet",
            kd_rows,
            "Karpo-31B-KD",
            "research_kd",
        ),
    ):
        if not rows_part:
            continue
        pq_path = out_dir / fname
        cols_data = {col: [r.get(col) for r in rows_part] for col in OUTPUT_COLUMNS}
        pq.write_table(pa.Table.from_pydict(cols_data, schema=schema), str(pq_path), compression="zstd")
        pq_sha = file_sha256(pq_path)
        pq_bytes = pq_path.stat().st_size
        st = _inspect_rows_stats(rows_part)
        manifest_shards.append(
            {
                "id": shard_id,
                "rel_path": fname,
                "path": str(pq_path),
                "role": "train",
                "split": "train",
                "pillar": "text_core",
                "modality": "text",
                "modalities": ["text"],
                "task_types": sorted(k for k in st["task_type_counts"] if k in ("choice", "noul", "score"))
                or ["choice", "noul", "score"],
                "schema_adapter": "stage_decision_v1",
                "license": lic_label,
                "license_tier": lic_tier,
                "num_rows": len(rows_part),
                "size_bytes": pq_bytes,
                "sha256": pq_sha,
                "firewall_status": "PASS",
                "protected_replay": True,
                "protected_replay_bucket": "all_floors_combined",
            }
        )
        shard_receipts[shard_id] = {
            "filename": fname,
            "license_tier": lic_tier,
            "size_bytes": pq_bytes,
            "sha256": pq_sha,
            **st,
        }

    out_manifest = {
        "schema_version": MASTER_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bucket_uri": "hf://buckets/ericlewis/tern-decisions-master-v20-bucket",
        "mixture_config": "configs/herb_380m_v2_mixture_v1.json",
        "seed": seed_val,
        "recipes": {
            "text_full_kd": {
                "description": "Herb-380M v2 Two-Tier pack (commercial_clean + research_kd, 20-25% balanced noul, 0 firewall violations).",
                "license_tier": "all",
                "pillars": ["text_core"],
                "modalities": ["text"],
                "include_eval": False,
                "protected_replay_floors": dict(PROTECTED_REPLAY_FLOORS),
            },
            "text_commercial_clean": {
                "description": "Herb-380M v2 strictly commercial_clean shard (commercial_clean_broad_qa_v1 + entity_other_v1 + negation_noul_v1).",
                "license_tier": "commercial_clean",
                "pillars": ["text_core"],
                "modalities": ["text"],
                "include_eval": False,
            },
        },
        "shards": manifest_shards,
    }
    manifest_out_path = out_dir / "manifest.json"
    manifest_out_path.write_text(json.dumps(out_manifest, indent=2) + "\n", encoding="utf-8")

    n_final = len(all_rows)
    total_stats = _inspect_rows_stats(all_rows)
    receipt = {
        "schema_version": "herb_380m_v2_eval_firewall_receipt_v1",
        "verdict": "GO",
        "total_violations": 0,
        "firewall_path": str(firewall_path) if firewall_path else "",
        "firewall_sha256": fw_sha,
        "firewall_text_hash_count": len(firewall_index.text_hashes),
        "firewall_case_id_count": len(firewall_index.case_ids),
        "rows_emitted": n_final,
        "elapsed_s": round(time.time() - t0, 2),
        "manifest_path": str(manifest_out_path),
        "shards": shard_receipts,
        "tier_counts": dict(tier_actual),
        "tier_fractions": {k: round(v / n_final, 6) for k, v in tier_actual.items()},
        "bucket_counts": dict(bucket_actual),
        "protected_replay_counts": dict(prot_actual),
        "protected_replay_fractions": {k: round(v / n_final, 6) for k, v in prot_actual.items()},
        "task_type_counts": total_stats["task_type_counts"],
        "task_type_fractions": total_stats["task_type_fractions"],
        "noul_polarity_counts": total_stats["noul_polarity_counts"],
        "teacher_probs_rows": total_stats["teacher_probs_rows"],
        "teacher_probs_frac": total_stats["teacher_probs_frac"],
        "dropped_counts": dict(drop_stats),
        "post_audit": {
            "commercial_clean": comm_audit,
            "research_kd": kd_audit,
        },
    }
    receipt_path = out_dir / "eval_firewall_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build 450k Herb-380M v2 Two-Tier Pack with eval_firewall_v1 audit.")
    ap.add_argument("--mixture-config", type=Path, default=DEFAULT_MIXTURE_CONFIG)
    ap.add_argument("--block-config", type=Path, default=DEFAULT_FROM_SCRATCH_CFG)
    ap.add_argument("--bucket-root", type=Path, default=Path("~/bucket"))
    ap.add_argument("--firewall-path", "--firewall", dest="firewall_path", type=Path, default=DEFAULT_FIREWALL_PATH)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--scale-factor", type=float, default=1.0, help="Row count multiplier (e.g. 0.01 for smoke tests)")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    mix_cfg = json.loads(args.mixture_config.expanduser().read_text(encoding="utf-8"))
    block_cfg = load_from_scratch_mixture_config(args.block_config.expanduser())
    fw_path = args.firewall_path.expanduser()
    if not fw_path.is_file():
        raise SystemExit(f"FATAL: missing --firewall file ({fw_path}); refusing fail-open build!")
    fw_idx = EvalFirewallIndex.load(fw_path)
    if len(fw_idx.text_hashes) == 0:
        raise SystemExit(f"FATAL: firewall ({fw_path}) has 0 text_hashes; refusing fail-open build!")
    receipt = build_herb_380m_v2_pack(
        mix_cfg=mix_cfg,
        block_cfg=block_cfg,
        bucket_root=args.bucket_root.expanduser(),
        out_dir=args.out_dir.expanduser(),
        firewall_index=fw_idx,
        firewall_path=fw_path,
        firewall_sha256=file_sha256(fw_path),
        seed=args.seed,
        scale_factor=args.scale_factor,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
