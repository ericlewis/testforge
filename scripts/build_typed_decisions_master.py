#!/usr/bin/env python3
"""Build and validate `~/bucket/data_packs/typed_decisions_master_v1/{manifest.json,README.md}`.

Catalogs all immutable shards across `~/bucket/` into one versioned,
manifest-driven master datapack with verified SHA-256 checksums, exact row
counts, schema adapters, explicit `#340` license tiers (`commercial_clean` vs
`research_kd`), `#343` protected replay floors, and `eval_firewall.py`
zero-leakage enforcement.

Note (`#347`): Only reads Parquet footer metadata (`num_rows` + schema) and
`stat()`. When computing SHA-256 over multi-GB files, run this script on a
claimed 128 GB DGX Spark rather than `testforge-hub`.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

# Allow direct invocation without PYTHONPATH=src
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from testforge.data.master_pack import (  # noqa: E402
    CANONICAL_FIELDS,
    MASTER_SCHEMA_VERSION,
    PROTECTED_REPLAY_FLOORS,
    _fw as eval_firewall,
    check_source_path_and_split,
    classify_license_tier,
    validate_master_manifest,
)

DI03_SUITE_SHAS = eval_firewall.DI03_SUITE_SHAS
FORBIDDEN_EXTERNAL_REPOS_AND_SPLITS = eval_firewall.FORBIDDEN_EXTERNAL_REPOS_AND_SPLITS
file_sha256 = eval_firewall.file_sha256

# Pure synthetic-internal stage3 simulators with zero KD teacher provenance
_COMMERCIAL_STAGE3_STEMS: frozenset[str] = frozenset(
    {
        "v34_statemachine_policy_48k",
        "v35_statemachine_policy_96k",
        "v36_code_causal_logic_64k",
        "v36_universal_statemachine_96k",
        "v37_arts_knowledge_prog_80k",
    }
)


def _load_cached_sha256s(bucket_root: Path, extra_sha256_files: Sequence[Path] = ()) -> dict[str, str]:
    """Collect pre-verified SHA-256 digests already recorded in bucket metadata."""
    cache: dict[str, str] = {}

    for sums_path in (bucket_root / "SHA256SUMS", *extra_sha256_files):
        if sums_path.is_file():
            for line in sums_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 2 and len(parts[0]) == 64:
                    cache[parts[1].lstrip("./")] = parts[0]

    omni_manifest = bucket_root / "data_packs/omniv3_vision_wave2/manifest.json"
    if omni_manifest.is_file():
        data = json.loads(omni_manifest.read_text(encoding="utf-8"))
        for shard in data.get("shards", ()):
            fn = shard.get("filename")
            sha = shard.get("sha256")
            if fn and sha:
                cache[f"data_packs/omniv3_vision_wave2/{fn}"] = sha

    fw_path = bucket_root / "eval_harness/eval_firewall_v1.json"
    if fw_path.is_file():
        fw = json.loads(fw_path.read_text(encoding="utf-8"))
        for info in (fw.get("suite_files") or {}).values():
            if info.get("present") and info.get("sha256") and info.get("path"):
                try:
                    rel = str(Path(info["path"]).relative_to(bucket_root))
                    cache[rel] = info["sha256"]
                except ValueError:
                    pass

    for rel_dir in ("eval_harness/multi_image_box_sealed_v1", "eval_harness/span_eval_sealed_v1"):
        sha_file = bucket_root / rel_dir / "manifest_sealed_v1.sha256"
        if sha_file.is_file():
            tok = sha_file.read_text(encoding="utf-8").strip().split()[0]
            if len(tok) == 64:
                cache[f"{rel_dir}/manifest_sealed_v1.jsonl"] = tok

    return cache


def _parquet_num_rows(path: Path) -> int:
    import pyarrow.parquet as pq

    return int(pq.ParquetFile(path).metadata.num_rows)


def _jsonl_num_rows(path: Path) -> int:
    count = 0
    with path.open("rb") as fh:
        for line in fh:
            if line.strip():
                count += 1
    return count


def _resolve_sha256(path: Path, rel_path: str, sha_cache: Mapping[str, str], skip_hash: bool) -> str:
    if rel_path in sha_cache:
        return sha_cache[rel_path]
    if skip_hash:
        return "0" * 64
    return file_sha256(path)


def _classify_stage3_replay(stem: str) -> tuple[bool, str | None, float]:
    """Tag #343 protected replay buckets for stage3_ready shards."""
    low = stem.lower()
    if "statemachine" in low or "longctx_16k_32k" in low or "pyexec_32k" in low:
        return True, "state_machine_16k", PROTECTED_REPLAY_FLOORS["state_machine_16k"]
    if "tools_retrieval" in low or "tsj_clean" in low:
        return True, "tool_calling", PROTECTED_REPLAY_FLOORS["tool_calling"]
    if "alltypes" in low or "tr_o4" in low or "stage3_longctx_mix" in low:
        return True, "high_k_intent", PROTECTED_REPLAY_FLOORS["high_k_intent"]
    if "halluc" in low or "real_esci" in low:
        return True, "calibration_hallucination", PROTECTED_REPLAY_FLOORS["calibration_hallucination"]
    return False, None, 0.0


def _build_shard_entry(
    *,
    shard_id: str,
    rel_path: str,
    path: Path | None,
    role: str,
    pillar: str,
    modality: str,
    modalities: list[str],
    task_types: list[str],
    schema_adapter: str,
    lic: str,
    num_rows: int,
    sha_cache: Mapping[str, str],
    skip_hash: bool,
    split: str = "train",
    protected_replay: bool = False,
    protected_replay_bucket: str | None = None,
    min_mixture_weight: float = 0.0,
    external_reference: bool = False,
    notes: str = "",
) -> dict[str, Any]:
    tier = classify_license_tier(lic)
    if path is not None and path.is_file():
        size_bytes = int(path.stat().st_size)
        sha256 = _resolve_sha256(path, rel_path, sha_cache, skip_hash)
    else:
        size_bytes = 0
        sha256 = sha_cache.get(rel_path, "0" * 64)

    ok_path, fw_reason = check_source_path_and_split(rel_path, split=split)
    if role == "train" and not ok_path:
        raise RuntimeError(f"Refusing to add train shard {rel_path!r}: {fw_reason}")

    entry: dict[str, Any] = {
        "id": shard_id,
        "rel_path": rel_path,
        "role": role,
        "split": split,
        "pillar": pillar,
        "modality": modality,
        "modalities": modalities,
        "task_types": task_types,
        "schema_adapter": schema_adapter,
        "license": lic,
        "license_tier": tier,
        "num_rows": int(num_rows),
        "size_bytes": size_bytes,
        "sha256": sha256,
        "firewall_status": "train_cleared" if role == "train" else "sealed_eval_only",
        "protected_replay": bool(protected_replay),
    }
    if protected_replay_bucket:
        entry["protected_replay_bucket"] = protected_replay_bucket
        entry["min_mixture_weight"] = float(min_mixture_weight)
    if external_reference:
        entry["external_reference"] = True
    if notes:
        entry["notes"] = notes
    return entry


def build_master_manifest(
    bucket_root: Path,
    *,
    skip_hash: bool = False,
    extra_sha256_files: Sequence[Path] = (),
) -> dict[str, Any]:
    """Scan `bucket_root` and assemble the complete `typed_decisions_master_v1` manifest."""
    bucket_root = bucket_root.expanduser().resolve()
    sha_cache = _load_cached_sha256s(bucket_root, extra_sha256_files=extra_sha256_files)
    shards: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Pillar 1: Text Core (noul + choice + score)
    # ------------------------------------------------------------------
    for rel, sid in (
        ("stage1/v19_stage1_820k_karpo_kd.parquet", "p1_stage1_v19_820k"),
        ("stage2_ready/v20_stage2_260k_karpo_kd.parquet", "p1_stage2_v20_260k"),
    ):
        p = bucket_root / rel
        if p.is_file():
            shards.append(
                _build_shard_entry(
                    shard_id=sid,
                    rel_path=rel,
                    path=p,
                    role="train",
                    pillar="text_core",
                    modality="text",
                    modalities=["text"],
                    task_types=["noul", "choice", "score"],
                    schema_adapter="stage_decision_v1",
                    lic="Karpo-31B-KD",
                    num_rows=_parquet_num_rows(p),
                    sha_cache=sha_cache,
                    skip_hash=skip_hash,
                )
            )

    stage3_dir = bucket_root / "stage3_ready"
    if stage3_dir.is_dir():
        for p in sorted(stage3_dir.glob("*.parquet")):
            rel = f"stage3_ready/{p.name}"
            stem = p.stem
            lic = "synthetic-internal" if stem in _COMMERCIAL_STAGE3_STEMS else "Karpo-31B-KD"
            pr, pr_bucket, pr_floor = _classify_stage3_replay(stem)
            shards.append(
                _build_shard_entry(
                    shard_id=f"p1_stage3_{stem}",
                    rel_path=rel,
                    path=p,
                    role="train",
                    pillar="text_core",
                    modality="text",
                    modalities=["text"],
                    task_types=["noul", "choice", "score"],
                    schema_adapter="stage_decision_v1",
                    lic=lic,
                    num_rows=_parquet_num_rows(p),
                    sha_cache=sha_cache,
                    skip_hash=skip_hash,
                    protected_replay=pr,
                    protected_replay_bucket=pr_bucket,
                    min_mixture_weight=pr_floor,
                )
            )

    ent_train = bucket_root / "data_packs/entity_other_v1/train.jsonl"
    if ent_train.is_file():
        shards.append(
            _build_shard_entry(
                shard_id="p1_entity_other_v1_train",
                rel_path="data_packs/entity_other_v1/train.jsonl",
                path=ent_train,
                role="train",
                pillar="text_core",
                modality="text",
                modalities=["text"],
                task_types=["choice", "noul"],
                schema_adapter="entity_other_v1",
                lic="synthetic-internal",
                num_rows=_jsonl_num_rows(ent_train),
                sha_cache=sha_cache,
                skip_hash=skip_hash,
            )
        )

    # ------------------------------------------------------------------
    # Pillar 2: Real-World Multimodal (vision + audio + av + box)
    # ------------------------------------------------------------------
    omni_dir = bucket_root / "data_packs/omniv3_vision_wave2"
    if omni_dir.is_dir():
        for p in sorted(omni_dir.glob("vision_wave2_train_*.parquet")):
            rel = f"data_packs/omniv3_vision_wave2/{p.name}"
            shards.append(
                _build_shard_entry(
                    shard_id=f"p2_{p.stem}",
                    rel_path=rel,
                    path=p,
                    role="train",
                    pillar="multimodal",
                    modality="vision",
                    modalities=["vision"],
                    task_types=["choice", "noul"],
                    schema_adapter="omniv3_vision_wave2",
                    lic="CC-BY-4.0",
                    num_rows=_parquet_num_rows(p),
                    sha_cache=sha_cache,
                    skip_hash=skip_hash,
                    notes="Mixed Apache-2.0/MIT/CC-BY-4.0 commercial-clean real-world vision wave2.",
                )
            )

    mm_dir = bucket_root / "r3_omni_archive_20261130/mm_v2"
    if mm_dir.is_dir():
        mm_specs = [
            ("av_true_train.parquet", "p2_mm_v2_av_true_train", "av", ["vision", "audio", "av"], "train"),
            ("av_train_v2.parquet", "p2_mm_v2_av_train_v2", "av", ["vision", "audio", "av"], "train"),
            ("omni_train_v2.parquet", "p2_mm_v2_omni_train_v2", "omni", ["vision", "audio", "av", "omni"], "train"),
            ("av_eval_v2.parquet", "p4_mm_v2_av_eval_v2", "av", ["vision", "audio", "av"], "eval_only"),
            ("av_true_eval.parquet", "p4_mm_v2_av_true_eval", "av", ["vision", "audio", "av"], "eval_only"),
        ]
        for fname, sid, mod, mods, role in mm_specs:
            p = mm_dir / fname
            if p.is_file():
                shards.append(
                    _build_shard_entry(
                        shard_id=sid,
                        rel_path=f"r3_omni_archive_20261130/mm_v2/{fname}",
                        path=p,
                        role=role,
                        pillar="multimodal" if role == "train" else "eval_sealed",
                        modality=mod,
                        modalities=mods,
                        task_types=["choice", "noul"],
                        schema_adapter="mm_v2_av",
                        lic="CC-BY-4.0",
                        num_rows=_parquet_num_rows(p),
                        sha_cache=sha_cache,
                        skip_hash=skip_hash,
                        split="train" if role == "train" else "eval",
                    )
                )

    shards.append(
        _build_shard_entry(
            shard_id="p2_multi_image_box_procedural_spec",
            rel_path="procedural://testforge/box/multi_image_box_train_v1",
            path=None,
            role="train",
            pillar="multimodal",
            modality="box",
            modalities=["box", "vision"],
            task_types=["box"],
            schema_adapter="omniv3_vision_wave2",
            lic="synthetic-internal",
            num_rows=0,
            sha_cache=sha_cache,
            skip_hash=True,
            external_reference=True,
            notes="Procedural multi-image spatial grounding spec (see src/testforge/box/).",
        )
    )

    # ------------------------------------------------------------------
    # Pillar 3: Structured Extraction & Routing (span + router)
    # ------------------------------------------------------------------
    p3_sources = [
        {
            "id": "p3_router_signal_suite_clear_train",
            "rel_path": "hf://vllm-sr/router-signal-suite/train_clear_odc_by_false",
            "task_types": ["router"],
            "schema_adapter": "router_signal_v1",
            "lic": "Apache-2.0",
            "pr": True,
            "pr_bucket": "tool_calling",
            "pr_floor": PROTECTED_REPLAY_FLOORS["tool_calling"],
            "notes": "Strict-CLEAR commercial slices (odc_by=False) used for router_lora_v2.",
        },
        {
            "id": "p3_ragtruth_mit_train",
            "rel_path": "hf://wandb/RAGTruth/train",
            "task_types": ["span", "router"],
            "schema_adapter": "span_extraction_v1",
            "lic": "MIT",
            "pr": True,
            "pr_bucket": "calibration_hallucination",
            "pr_floor": PROTECTED_REPLAY_FLOORS["calibration_hallucination"],
            "notes": "RAGTruth MIT hallucination & evidence span grounding train split.",
        },
        {
            "id": "p3_span_clear_qa_sources",
            "rel_path": "hf://testforge/span_clear_quac_duorc_qasper_cuad_train",
            "task_types": ["span"],
            "schema_adapter": "span_extraction_v1",
            "lic": "CC-BY-4.0",
            "pr": False,
            "pr_bucket": None,
            "pr_floor": 0.0,
            "notes": "QuAC / DuoRC / QASPER / CUAD-QA CLEAR commercial span sources.",
        },
    ]
    for spec in p3_sources:
        shards.append(
            _build_shard_entry(
                shard_id=spec["id"],
                rel_path=spec["rel_path"],
                path=None,
                role="train",
                pillar="structured_routing",
                modality="text",
                modalities=["text"],
                task_types=spec["task_types"],
                schema_adapter=spec["schema_adapter"],
                lic=spec["lic"],
                num_rows=0,
                sha_cache=sha_cache,
                skip_hash=True,
                protected_replay=spec["pr"],
                protected_replay_bucket=spec["pr_bucket"],
                min_mixture_weight=spec["pr_floor"],
                external_reference=True,
                notes=spec["notes"],
            )
        )

    # ------------------------------------------------------------------
    # Pillar 4: Held-Out eval_cal/ & Sealed Firewall Registry (NEVER TRAIN)
    # ------------------------------------------------------------------
    eval_cal_dir = bucket_root / "eval_cal"
    if eval_cal_dir.is_dir():
        for p in sorted(eval_cal_dir.glob("*.parquet")):
            shards.append(
                _build_shard_entry(
                    shard_id=f"p4_eval_cal_{p.stem}",
                    rel_path=f"eval_cal/{p.name}",
                    path=p,
                    role="eval_only",
                    pillar="eval_sealed",
                    modality="text",
                    modalities=["text"],
                    task_types=["noul", "choice", "score", "router"],
                    schema_adapter="stage_decision_v1",
                    lic="synthetic-internal",
                    num_rows=_parquet_num_rows(p),
                    sha_cache=sha_cache,
                    skip_hash=skip_hash,
                    split="eval",
                )
            )

    sealed_jsonls = [
        ("p4_entity_other_v1_eval_sealed", "data_packs/entity_other_v1/eval_sealed.jsonl", "text", ["choice", "noul"], "entity_other_v1"),
        ("p4_multi_image_box_sealed_v1", "eval_harness/multi_image_box_sealed_v1/manifest_sealed_v1.jsonl", "box", ["box"], "omniv3_vision_wave2"),
        ("p4_span_eval_sealed_v1", "eval_harness/span_eval_sealed_v1/manifest_sealed_v1.jsonl", "text", ["span"], "span_extraction_v1"),
    ]
    for sid, rel, mod, ttypes, adapter in sealed_jsonls:
        p = bucket_root / rel
        if p.is_file():
            shards.append(
                _build_shard_entry(
                    shard_id=sid,
                    rel_path=rel,
                    path=p,
                    role="eval_only",
                    pillar="eval_sealed",
                    modality=mod,
                    modalities=[mod],
                    task_types=ttypes,
                    schema_adapter=adapter,
                    lic="synthetic-internal",
                    num_rows=_jsonl_num_rows(p),
                    sha_cache=sha_cache,
                    skip_hash=skip_hash,
                    split="eval",
                )
            )

    # Certified adapters (Pillar 3 pointers)
    certified_adapters: list[dict[str, Any]] = []
    for ad_rel, ad_role in (
        ("research/span_lora_v1/adapters/span_pii.safetensors", "span_pii"),
        ("research/span_lora_v1/adapters/span_ner.safetensors", "span_ner"),
        ("research/span_lora_v1/adapters/span_evidence.safetensors", "span_evidence"),
        ("research/span_lora_v1/adapters/span_hallucination.safetensors", "span_hallucination"),
        ("research/router_lora_v2/adapters/router_lora.safetensors", "router"),
    ):
        ap = bucket_root / ad_rel
        if ap.is_file():
            certified_adapters.append(
                {
                    "name": ad_role,
                    "rel_path": ad_rel,
                    "size_bytes": int(ap.stat().st_size),
                    "sha256": _resolve_sha256(ap, ad_rel, sha_cache, skip_hash),
                }
            )

    # Firewall metadata summary
    fw_counts = {"suites": 0, "text_hashes": 0, "case_ids": 0, "image_hashes": 0}
    fw_path = bucket_root / "eval_harness/eval_firewall_v1.json"
    if fw_path.is_file():
        fw_counts = json.loads(fw_path.read_text(encoding="utf-8")).get("counts") or fw_counts

    # Aggregate summary counts
    train_shards = [s for s in shards if s["role"] == "train"]
    eval_shards = [s for s in shards if s["role"] == "eval_only"]
    summary = {
        "total_shards": len(shards),
        "train_shards": len(train_shards),
        "eval_only_shards": len(eval_shards),
        "train_rows_total": sum(s["num_rows"] for s in train_shards),
        "eval_only_rows_total": sum(s["num_rows"] for s in eval_shards),
        "commercial_clean_train_shards": sum(1 for s in train_shards if s["license_tier"] == "commercial_clean"),
        "commercial_clean_train_rows": sum(s["num_rows"] for s in train_shards if s["license_tier"] == "commercial_clean"),
        "research_kd_train_shards": sum(1 for s in train_shards if s["license_tier"] == "research_kd"),
        "research_kd_train_rows": sum(s["num_rows"] for s in train_shards if s["license_tier"] == "research_kd"),
        "protected_replay_shards": sum(1 for s in train_shards if s.get("protected_replay")),
    }

    recipes = {
        "text_commercial_clean": {
            "description": "Strict commercial-clean text core (Apache-2.0/MIT/CC-BY-4.0/synthetic-internal only).",
            "license_tier": "commercial_clean",
            "pillars": ["text_core"],
            "modalities": ["text"],
            "include_eval": False,
            "protected_replay_floors": dict(PROTECTED_REPLAY_FLOORS),
        },
        "text_full_kd": {
            "description": "Full text core including Karpo-31B KD waves + #343 protected replay floors.",
            "license_tier": "all",
            "pillars": ["text_core"],
            "modalities": ["text"],
            "include_eval": False,
            "protected_replay_floors": dict(PROTECTED_REPLAY_FLOORS),
        },
        "omni_multimodal_v3": {
            "description": "Real-world vision wave2 + AV/Omni v2 + multi-image box + text replay.",
            "license_tier": "commercial_clean",
            "pillars": ["multimodal", "text_core"],
            "modalities": ["vision", "audio", "av", "omni", "box", "text"],
            "include_eval": False,
            "protected_replay_floors": {"state_machine_16k": PROTECTED_REPLAY_FLOORS["state_machine_16k"]},
        },
        "adapter_router_span": {
            "description": "Structured extraction & routing (strict-CLEAR router-signal-suite + RAGTruth + CLEAR span).",
            "license_tier": "commercial_clean",
            "pillars": ["structured_routing"],
            "modalities": ["text"],
            "include_eval": False,
            "protected_replay_floors": {
                "tool_calling": PROTECTED_REPLAY_FLOORS["tool_calling"],
                "calibration_hallucination": PROTECTED_REPLAY_FLOORS["calibration_hallucination"],
            },
        },
    }

    return {
        "schema_version": MASTER_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bucket_uri": "hf://buckets/ericlewis/tern-decisions-master-v20-bucket",
        "canonical_fields": list(CANONICAL_FIELDS),
        "summary": summary,
        "firewall": {
            "registry_rel_path": "eval_harness/eval_firewall_v1.json",
            "counts": fw_counts,
            "di03_suite_shas": dict(DI03_SUITE_SHAS),
            "forbidden_external_repos_and_splits": {
                k: list(v) for k, v in FORBIDDEN_EXTERNAL_REPOS_AND_SPLITS.items()
            },
        },
        "certified_adapters": certified_adapters,
        "recipes": recipes,
        "shards": shards,
    }


def _render_readme(manifest: Mapping[str, Any]) -> str:
    s = manifest["summary"]
    return (
        "# typed_decisions_master_v1\n\n"
        f"- **Schema Version:** `{manifest['schema_version']}`\n"
        f"- **Generated (UTC):** `{manifest['generated_at_utc']}`\n"
        f"- **Bucket URI:** `{manifest['bucket_uri']}`\n"
        f"- **Train Shards:** `{s['train_shards']}` (`{s['train_rows_total']:,}` rows)\n"
        f"  - `commercial_clean`: `{s['commercial_clean_train_shards']}` shards (`{s['commercial_clean_train_rows']:,}` rows)\n"
        f"  - `research_kd`: `{s['research_kd_train_shards']}` shards (`{s['research_kd_train_rows']:,}` rows)\n"
        f"- **Sealed Eval Shards (`eval_only`, NEVER sampled in training):** `{s['eval_only_shards']}` (`{s['eval_only_rows_total']:,}` rows)\n"
        f"- **Eval Firewall (`eval_firewall_v1.json`):** `{manifest['firewall']['counts'].get('text_hashes', 0):,}` text hashes, "
        f"`{manifest['firewall']['counts'].get('case_ids', 0):,}` case IDs\n\n"
        "## Quickstart\n\n"
        "```python\n"
        "from testforge.data.master_pack import load_master_manifest, filter_shards, adapt_row_to_canonical\n\n"
        "manifest = load_master_manifest()\n"
        "clean_shards = filter_shards(manifest, license_tier='commercial_clean', pillars=['multimodal'])\n"
        "```\n"
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build typed_decisions_master_v1 manifest & README.")
    ap.add_argument("--bucket-root", type=Path, default=Path("~/bucket").expanduser())
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("~/bucket/data_packs/typed_decisions_master_v1").expanduser(),
    )
    ap.add_argument("--sha256-file", type=Path, action="append", default=[], help="Extra sha256sum file(s) from Spark scan.")
    ap.add_argument("--skip-hash", action="store_true", help="Skip SHA-256 computation for uncached files (tests only).")
    ap.add_argument("--dry-run", action="store_true", help="Validate and print summary without writing files.")
    args = ap.parse_args(argv)

    manifest = build_master_manifest(
        args.bucket_root.expanduser(),
        skip_hash=args.skip_hash,
        extra_sha256_files=args.sha256_file,
    )
    report = validate_master_manifest(manifest, bucket_root=args.bucket_root.expanduser(), check_files_exist=True)
    if not report["valid"]:
        print(json.dumps(report, indent=2), file=sys.stderr)
        return 1

    if not args.dry_run:
        out_dir = args.out_dir.expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (out_dir / "README.md").write_text(_render_readme(manifest), encoding="utf-8")

    print(json.dumps({"summary": manifest["summary"], "validation": report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
