"""Unified Master Datapack loader, schema adapters, and validator (`typed_decisions_master_v1`).

Provides a dependency-minimal API for any backbone trainer (UltraBERT, Qwen,
ModernBERT, DeBERTa) to load, filter, validate, and stream canonical typed
decision rows from ``~/bucket/data_packs/typed_decisions_master_v1/manifest.json``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping

try:
    from testforge.eval import eval_firewall as _fw
except ImportError:
    _fw_path = Path("/home/ericlewis777_gmail_com/testforge/src/testforge/eval/eval_firewall.py")
    if not _fw_path.is_file():
        raise
    _spec = importlib.util.spec_from_file_location("testforge.eval.eval_firewall", _fw_path)
    assert _spec is not None and _spec.loader is not None
    _fw = importlib.util.module_from_spec(_spec)
    sys.modules["testforge.eval.eval_firewall"] = _fw
    _spec.loader.exec_module(_fw)

check_natural_phrasing = _fw.check_natural_phrasing
check_source_path_and_split = _fw.check_source_path_and_split
classify_license_tier = _fw.classify_license_tier

MASTER_SCHEMA_VERSION = "typed_decisions_master_v1"
DEFAULT_MANIFEST_PATH = Path("~/bucket/data_packs/typed_decisions_master_v1/manifest.json")

CANONICAL_FIELDS: tuple[str, ...] = (
    "id",
    "pillar",
    "modality",
    "task_type",
    "state",
    "question",
    "options",
    "gold",
    "media_refs",
    "license",
    "license_tier",
    "source",
    "split",
)

PILLARS: tuple[str, ...] = (
    "text_core",
    "multimodal",
    "structured_routing",
    "eval_sealed",
)

# #343 Protected Replay minimum mixture floors
PROTECTED_REPLAY_FLOORS: dict[str, float] = {
    "tool_calling": 0.04,
    "high_k_intent": 0.05,
    "calibration_hallucination": 0.03,
    "state_machine_16k": 0.06,
}

_REQUIRED_SHARD_KEYS: tuple[str, ...] = (
    "id",
    "rel_path",
    "role",
    "pillar",
    "modality",
    "task_types",
    "schema_adapter",
    "license",
    "license_tier",
    "num_rows",
    "size_bytes",
    "sha256",
    "firewall_status",
)


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        s = value.strip()
        if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            try:
                return json.loads(s)
            except Exception:
                return value
    return value


def _normalize_set(values: str | Iterable[str] | None) -> set[str] | None:
    if values is None:
        return None
    if isinstance(values, str):
        return {values.strip().lower()}
    return {str(v).strip().lower() for v in values if str(v).strip()}


def load_master_manifest(
    manifest_path: str | Path | None = None,
    *,
    license_tier: Literal["commercial_clean", "all", "research_kd"] | None = None,
    pillars: str | Iterable[str] | None = None,
    modalities: str | Iterable[str] | None = None,
    task_types: str | Iterable[str] | None = None,
    include_eval: bool = False,
) -> dict[str, Any]:
    """Load `typed_decisions_master_v1/manifest.json` with optional shard filtering.

    When no filter arguments are provided, returns the full manifest unmodified
    (including `eval_only` entries for audit/validation). When any filter
    argument is provided, `manifest["shards"]` is filtered via `filter_shards`.
    """
    path = Path(manifest_path or DEFAULT_MANIFEST_PATH).expanduser()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if any(arg is not None for arg in (license_tier, pillars, modalities, task_types)) or include_eval:
        manifest = dict(manifest)
        manifest["shards"] = filter_shards(
            manifest,
            license_tier=license_tier or "all",
            pillars=pillars,
            modalities=modalities,
            task_types=task_types,
            include_eval=include_eval,
        )
    return manifest


def filter_shards(
    manifest: Mapping[str, Any],
    *,
    license_tier: Literal["commercial_clean", "all", "research_kd"] = "commercial_clean",
    pillars: str | Iterable[str] | None = None,
    modalities: str | Iterable[str] | None = None,
    task_types: str | Iterable[str] | None = None,
    protected_replay_only: bool = False,
    include_eval: bool = False,
) -> list[dict[str, Any]]:
    """Filter manifest shards by license tier, pillar, modality, and task type.

    By default (`include_eval=False`), `eval_only` shards and any path failing
    `eval_firewall.check_source_path_and_split` are strictly excluded.
    """
    if license_tier not in ("commercial_clean", "all", "research_kd"):
        raise ValueError(f"Unsupported license_tier: {license_tier!r}")

    pillar_set = _normalize_set(pillars)
    modality_set = _normalize_set(modalities)
    task_set = _normalize_set(task_types)

    out: list[dict[str, Any]] = []
    for shard in manifest.get("shards", ()):
        role = str(shard.get("role", "train")).lower()
        rel_path = str(shard.get("rel_path", ""))
        split = str(shard.get("split", "train" if role == "train" else "eval"))

        if not include_eval:
            if role != "train":
                continue
            ok_path, _ = check_source_path_and_split(rel_path, split=split)
            if not ok_path:
                continue

        tier = str(shard.get("license_tier", "")).lower()
        classified = classify_license_tier(shard.get("license"))
        if tier == "blocked" or classified == "blocked":
            continue
        if license_tier == "commercial_clean":
            if tier != "commercial_clean" or classified != "commercial_clean":
                continue

        if pillar_set is not None and str(shard.get("pillar", "")).lower() not in pillar_set:
            continue

        if modality_set is not None:
            shard_mods = _normalize_set(shard.get("modalities") or shard.get("modality")) or set()
            if not (shard_mods & modality_set):
                continue

        if task_set is not None:
            shard_tasks = _normalize_set(shard.get("task_types")) or set()
            if not (shard_tasks & task_set):
                continue

        if protected_replay_only and not shard.get("protected_replay"):
            continue

        out.append(dict(shard))
    return out


def _detect_schema_adapter(row: Mapping[str, Any]) -> str:
    if all(k in row for k in CANONICAL_FIELDS):
        return "canonical_v1"
    if "options_json" in row or "gold_key" in row:
        if "bucket" in row or "image_bytes" in row or "image_width" in row:
            return "omniv3_vision_wave2"
        return "mm_v2_av"
    if "questions" in row:
        if "family_id" in row or "eval_split" in row:
            return "entity_other_v1"
        return "stage_decision_v1"
    if "spans" in row or "answers" in row:
        return "span_extraction_v1"
    return "router_signal_v1"


def _adapt_stage_questions(row: Mapping[str, Any]) -> tuple[str, str, Any, Any]:
    questions = _maybe_json(row.get("questions"))
    gold = _maybe_json(row.get("gold"))
    task_type = "choice"
    question_text = ""
    options: Any = {}
    norm_gold: Any = gold

    if isinstance(questions, Mapping) and questions:
        first_key = next(iter(questions))
        q_obj = questions[first_key]
        if isinstance(q_obj, Mapping):
            task_type = str(q_obj.get("type") or "choice").lower()
            question_text = str(q_obj.get("instructions") or q_obj.get("question") or "")
            if q_obj.get("criteria") is not None:
                options = q_obj.get("criteria")
            elif q_obj.get("options") is not None:
                options = q_obj.get("options")
            elif q_obj.get("levels") is not None:
                raw_levels = _maybe_json(q_obj.get("levels"))
                options = (
                    {str(lvl): str(lvl) for lvl in raw_levels}
                    if isinstance(raw_levels, (list, tuple))
                    else raw_levels
                )
            else:
                options = {}
        if isinstance(gold, Mapping) and first_key in gold:
            norm_gold = gold[first_key]
    return task_type, question_text, options, norm_gold


def adapt_row_to_canonical(
    row: Mapping[str, Any],
    *,
    schema_adapter: str | None = None,
    source_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize any supported bucket row format into the canonical 13-key dict."""
    meta = source_meta or {}
    adapter = schema_adapter or _detect_schema_adapter(row)

    if adapter == "canonical_v1":
        lic = str(row.get("license") or meta.get("license") or "unknown")
        return {
            "id": str(row["id"]),
            "pillar": str(row["pillar"]),
            "modality": str(row["modality"]),
            "task_type": str(row["task_type"]),
            "state": _maybe_json(row["state"]),
            "question": str(row["question"]),
            "options": _maybe_json(row["options"]),
            "gold": _maybe_json(row["gold"]),
            "media_refs": dict(row["media_refs"] or {}),
            "license": lic,
            "license_tier": str(row.get("license_tier") or classify_license_tier(lic)),
            "source": str(row["source"]),
            "split": str(row["split"]),
        }

    if adapter in ("stage_decision_v1", "entity_other_v1"):
        task_type, question_text, options, norm_gold = _adapt_stage_questions(row)
        default_lic = "synthetic-internal" if adapter == "entity_other_v1" else "Karpo-31B-KD"
        lic = str(row.get("license") or meta.get("license") or default_lic)
        return {
            "id": str(row.get("id") or row.get("uid") or ""),
            "pillar": str(meta.get("pillar") or "text_core"),
            "modality": str(meta.get("modality") or "text"),
            "task_type": task_type,
            "state": _maybe_json(row.get("state")),
            "question": question_text,
            "options": _maybe_json(options),
            "gold": norm_gold,
            "media_refs": {},
            "license": lic,
            "license_tier": classify_license_tier(lic),
            "source": str(row.get("source") or row.get("source_family") or meta.get("source") or ""),
            "split": str(row.get("eval_split") or row.get("split") or meta.get("split") or "train"),
        }

    if adapter in ("omniv3_vision_wave2", "mm_v2_av"):
        img_path = str(row.get("image_path") or "")
        aud_path = str(row.get("audio_path") or "")
        if adapter == "omniv3_vision_wave2":
            modality = "vision"
        elif img_path and aud_path:
            modality = "av"
        elif aud_path:
            modality = "audio"
        elif img_path:
            modality = "vision"
        else:
            modality = "omni"

        media_refs: dict[str, Any] = {}
        if img_path:
            media_refs["image_path"] = img_path
        if aud_path:
            media_refs["audio_path"] = aud_path
        if row.get("image_bytes") is not None:
            media_refs["has_image_bytes"] = True
        if row.get("image_width") is not None:
            media_refs["image_width"] = row.get("image_width")
        if row.get("image_height") is not None:
            media_refs["image_height"] = row.get("image_height")
        if row.get("duration_s") is not None:
            media_refs["duration_s"] = row.get("duration_s")
        if row.get("transcript"):
            media_refs["transcript"] = row.get("transcript")

        lic = str(row.get("license") or meta.get("license") or "CC-BY-4.0")
        gold_val = row.get("gold_key") if row.get("gold_key") is not None else row.get("gold")
        return {
            "id": str(row.get("uid") or row.get("id") or ""),
            "pillar": str(meta.get("pillar") or "multimodal"),
            "modality": modality,
            "task_type": str(row.get("question_type") or "choice").lower(),
            "state": _maybe_json(row.get("state")),
            "question": str(row.get("question") or ""),
            "options": _maybe_json(row.get("options_json") if "options_json" in row else row.get("options", {})),
            "gold": {"choice": gold_val} if not isinstance(gold_val, Mapping) else dict(gold_val),
            "media_refs": media_refs,
            "license": lic,
            "license_tier": classify_license_tier(lic),
            "source": str(row.get("source") or row.get("benchmark") or meta.get("source") or ""),
            "split": str(row.get("split") or meta.get("split") or "train"),
        }

    if adapter == "span_extraction_v1":
        lic = str(row.get("license") or meta.get("license") or "MIT")
        return {
            "id": str(row.get("id") or row.get("case_id") or ""),
            "pillar": str(meta.get("pillar") or "structured_routing"),
            "modality": "text",
            "task_type": "span",
            "state": _maybe_json(row.get("state") or row.get("context") or row.get("text") or ""),
            "question": str(row.get("question") or row.get("query") or row.get("mode") or ""),
            "options": _maybe_json(row.get("options") or {}),
            "gold": _maybe_json(row.get("gold") or row.get("spans") or row.get("answers") or []),
            "media_refs": {},
            "license": lic,
            "license_tier": classify_license_tier(lic),
            "source": str(row.get("source") or meta.get("source") or ""),
            "split": str(row.get("split") or meta.get("split") or "train"),
        }

    # router_signal_v1 fallback
    lic = str(row.get("license") or meta.get("license") or "Apache-2.0")
    return {
        "id": str(row.get("id") or row.get("uid") or ""),
        "pillar": str(meta.get("pillar") or "structured_routing"),
        "modality": "text",
        "task_type": "router",
        "state": _maybe_json(row.get("state") or row.get("text") or row.get("prompt") or ""),
        "question": str(row.get("question") or row.get("signal") or ""),
        "options": _maybe_json(row.get("options") or {}),
        "gold": _maybe_json(row.get("gold") if "gold" in row else row.get("label")),
        "media_refs": {},
        "license": lic,
        "license_tier": classify_license_tier(lic),
        "source": str(row.get("source") or meta.get("source") or ""),
        "split": str(row.get("split") or meta.get("split") or "train"),
    }


def validate_master_manifest(
    manifest: Mapping[str, Any],
    *,
    bucket_root: Path | None = None,
    check_files_exist: bool = False,
) -> dict[str, Any]:
    """Validate schema, license-tier invariants, zero-leakage firewall, and #343 replay floors."""
    errors: list[str] = []
    warnings: list[str] = []

    if manifest.get("schema_version") != MASTER_SCHEMA_VERSION:
        errors.append(
            f"Expected schema_version={MASTER_SCHEMA_VERSION!r}, got {manifest.get('schema_version')!r}"
        )

    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        errors.append("Manifest must contain a non-empty 'shards' list.")
        shards = []

    seen_ids: set[str] = set()
    train_count = 0
    eval_count = 0
    commercial_count = 0
    research_kd_count = 0

    for idx, shard in enumerate(shards):
        sid = str(shard.get("id") or f"index_{idx}")
        if sid in seen_ids:
            errors.append(f"Duplicate shard id: {sid!r}")
        seen_ids.add(sid)

        missing = [k for k in _REQUIRED_SHARD_KEYS if k not in shard]
        if missing:
            errors.append(f"Shard {sid!r} missing required keys: {missing}")

        role = str(shard.get("role", ""))
        rel_path = str(shard.get("rel_path", ""))
        split = str(shard.get("split", "train" if role == "train" else "eval"))
        if role == "train":
            train_count += 1
            ok_path, reason = check_source_path_and_split(rel_path, split=split)
            if not ok_path:
                errors.append(f"Train shard {sid!r} failed eval firewall: {reason}")
        elif role == "eval_only":
            eval_count += 1
        else:
            errors.append(f"Shard {sid!r} has invalid role {role!r}")

        tier = str(shard.get("license_tier", ""))
        classified = classify_license_tier(shard.get("license"))
        if tier == "commercial_clean":
            commercial_count += 1
            if classified != "commercial_clean":
                errors.append(
                    f"Shard {sid!r} tagged commercial_clean but license {shard.get('license')!r} classified as {classified!r}"
                )
        elif tier == "research_kd":
            research_kd_count += 1
        else:
            errors.append(f"Shard {sid!r} has disallowed license_tier {tier!r}")

        q_sample = shard.get("sample_question")
        if q_sample and shard.get("modality") in ("vision", "audio", "av", "omni", "box"):
            ok_ph, hits = check_natural_phrasing(str(q_sample))
            if not ok_ph:
                errors.append(f"Shard {sid!r} sample_question has brittle placeholders: {hits}")

        if check_files_exist and bucket_root is not None and not shard.get("external_reference"):
            p = bucket_root / rel_path
            if not p.exists():
                errors.append(f"Shard {sid!r} missing on disk: {p}")

    recipes = manifest.get("recipes") or {}
    if not isinstance(recipes, Mapping) or not recipes:
        errors.append("Manifest must include non-empty 'recipes' profiles.")
    else:
        for rname, rcfg in recipes.items():
            if not isinstance(rcfg, Mapping):
                errors.append(f"Recipe {rname!r} must be a mapping.")
                continue
            if rcfg.get("include_eval", False):
                errors.append(f"Recipe {rname!r} must never set include_eval=True.")
            if rname in ("text_commercial_clean", "text_full_kd"):
                floors = rcfg.get("protected_replay_floors") or {}
                for req_bucket in ("tool_calling", "high_k_intent", "state_machine_16k"):
                    if req_bucket not in floors or float(floors[req_bucket]) <= 0.0:
                        errors.append(
                            f"Recipe {rname!r} missing positive #343 protected_replay_floors[{req_bucket!r}]."
                        )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "counts": {
            "total_shards": len(shards),
            "train_shards": train_count,
            "eval_only_shards": eval_count,
            "commercial_clean_shards": commercial_count,
            "research_kd_shards": research_kd_count,
            "recipes": len(recipes) if isinstance(recipes, Mapping) else 0,
        },
    }
