"""Compatibility adapters, policy validators, and cost planner for `qwen4_35b_a3b_50k` KD waves.

Bridges `scripts/generate_qwen4_kd_pack.py` (`QWEN4_KD_PARQUET_SCHEMA`) outputs cleanly into
both downstream distillation lines without duplicating parsing logic:
  1. `herb-150m`: high-K (`noul`/`choice`/`score`, up to `120+` options via replay mixing) +
     reasoning offline KL/W-Clip training gated strictly against `herb-150m` (`43.03` Official /
     `42.61` `fixed-1k` DI).
  2. `EG2-Omni` (`arm_2g_modulewise`): English text KD + single/multi-image VQA soft KD with
     strict modulewise tower preservation (`85.62%` Photo Box / `88.33%` Audio / `97.50%`
     Multi-Image Box / `62.50%` `realworld_vqa` baseline) and `text_cal_keep_mm_unscaled`
     modality-aware calibration.

Delisted `herb-380m` models are strictly excluded across configs, targets, and validators.
"""

from __future__ import annotations

import collections
import glob
import json
import math
import random
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from testforge.eval.eval_firewall import check_source_path_and_split

DEFAULT_QWEN4_50K_DIR = Path("~/bucket/kd_packs/qwen4_35b_a3b_50k")

HERB150M_PROD_BASELINES: dict[str, float] = {
    "official_di03_o1": 43.03,
    "official_di03_o2": 43.33,
    "fixed1k_di03_o1": 42.61,
    "sealed_negation_acc": 0.9906,
}

ARM2G_OMNI_BASELINES: dict[str, Any] = {
    "photo_box_gated_acc50": 0.8562,
    "photo_box_absent_fp_k": 5,
    "photo_box_absent_fp_n": 320,
    "audio_sealed_real_acc": 0.8833,
    "audio_sealed_ece": 0.05213,
    "multi_image_box_raw_acc50": 0.9750,
    "multi_image_box_gated_acc50": 0.4300,
    "multi_image_box_absent_fp": 0,
    "realworld_vqa_real_acc": 0.6250,
}

FORBIDDEN_DELISTED_MODEL_RE = re.compile(r"\bherb[-_]?380m\b", re.IGNORECASE)

_LITERAL_PLACEHOLDER_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"`(?:photo|image|img|img_\d+|picture|frame|scene|screenshot|asset_[a-z0-9_]+)`", re.I), "the image"),
    (re.compile(r"<(?:image|photo|img|img_\d+|scene|exemplar|asset_key|visual|picture)>", re.I), "the image"),
    (re.compile(r"\bthe\s+the\s+image\b", re.I), "the image"),
    (re.compile(r"\bthis\s+the\s+image\b", re.I), "this image"),
    (re.compile(r"\bin\s+a\s+the\s+image\b", re.I), "in the image"),
)

# Verified read-only Vast.ai single-GPU quotes (`vast_fleet.py search`, 2026-12-04T22:42Z-22:44Z).
LIVE_SINGLE_GPU_VAST_QUOTES: dict[str, dict[str, Any]] = {
    "rtx_5090_1x": {
        "gpu_name": "1x RTX 5090",
        "offer_id": 63139427,
        "location": "California, US",
        "dph_usd": 0.47,
        "vram_gib": 31.8,
        "inet_down_mbps": 1684.0,
        "recommended_for": ["herb_150m_text_highk_reasoning", "eg2_omni_text_leg_grad_ckpt"],
    },
    "l40s_1x": {
        "gpu_name": "1x L40S",
        "offer_id": 58081963,
        "location": "Israel, IL",
        "dph_usd": 0.57,
        "vram_gib": 45.0,
        "inet_down_mbps": 907.0,
        "recommended_for": ["herb_150m_text_highk_reasoning", "eg2_omni_vqa_grad_ckpt"],
    },
    "h200_1x_ro": {
        "gpu_name": "1x H200",
        "offer_id": 63504576,
        "location": "Romania, RO",
        "dph_usd": 3.75,
        "vram_gib": 140.4,
        "inet_down_mbps": 895.0,
        "recommended_for": ["eg2_omni_arm2g_vqa_multi_image", "combined_track4_single_gpu"],
    },
    "h200_1x_us": {
        "gpu_name": "1x H200",
        "offer_id": 55289464,
        "location": "Georgia, US",
        "dph_usd": 5.26,
        "vram_gib": 140.4,
        "inet_down_mbps": 12575.0,
        "recommended_for": ["eg2_omni_arm2g_vqa_multi_image", "combined_track4_single_gpu"],
    },
    "b200_1x_us": {
        "gpu_name": "1x B200",
        "offer_id": 50255938,
        "location": "Oregon, US",
        "dph_usd": 7.50,
        "vram_gib": 180.0,
        "inet_down_mbps": 8441.0,
        "recommended_for": ["combined_track4_single_gpu_fast_turnaround"],
    },
}


def sanitize_vision_question_text(question: str) -> str:
    """Strip brittle literal image placeholders cleanly into natural phrasing."""
    out = str(question or "").strip()
    for pat, repl in _LITERAL_PLACEHOLDER_PATTERNS:
        out = pat.sub(repl, out)
    return re.sub(r"\s{2,}", " ", out).strip()


def _maybe_json_mapping(val: Any) -> Any:
    if isinstance(val, Mapping):
        return val
    if isinstance(val, str):
        s = val.strip()
        if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            try:
                return json.loads(s)
            except Exception:
                return val
    return val


def _extract_ordered_keys_and_options(kind: str, criteria: Any) -> tuple[list[str], dict[str, str]] | None:
    if kind == "noul":
        if isinstance(criteria, Mapping) and criteria:
            low = {str(k).strip().lower(): str(k) for k in criteria.keys()}
            if "false" in low and "true" in low:
                keys = [low["false"], low["true"]]
                return keys, {k: str(criteria[k] or k) for k in keys}
            if "no" in low and "yes" in low:
                keys = [low["no"], low["yes"]]
                return keys, {k: str(criteria[k] or k) for k in keys}
        return ["false", "true"], {
            "false": "False — unsupported / condition does not hold",
            "true": "True — supported / condition holds",
        }

    if isinstance(criteria, Mapping) and len(criteria) >= 2:
        keys = [str(k) for k in criteria.keys()]
        return keys, {k: str(criteria[k] if criteria[k] is not None else k) for k in keys}
    if isinstance(criteria, Sequence) and not isinstance(criteria, (str, bytes)) and len(criteria) >= 2:
        keys = [str(i) for i in range(len(criteria))]
        return keys, {str(i): str(v if v is not None else i) for i, v in enumerate(criteria)}
    return None


def _align_keyed_dist(
    raw_map: Any,
    kind: str,
    canon_keys: Sequence[str],
    *,
    is_logits: bool = False,
) -> dict[str, float] | None:
    if not isinstance(raw_map, Mapping):
        return None
    if raw_map.get("score_complete") is False or raw_map.get("quarantined") is True:
        return None
    if not is_logits and isinstance(raw_map.get("probabilities"), Mapping):
        raw_map = raw_map["probabilities"]
    elif is_logits and isinstance(raw_map.get("logits"), Mapping):
        raw_map = raw_map["logits"]

    str_map = {str(k): v for k, v in raw_map.items()}
    low_map = {str(k).strip().lower(): v for k, v in raw_map.items()}
    vals: list[float] = []
    for idx, k in enumerate(canon_keys):
        raw_v = str_map.get(k)
        if raw_v is None and kind == "noul":
            kl = k.strip().lower()
            aliases = ("true", "yes", "1") if kl in ("true", "yes", "1") else ("false", "no", "0")
            for al in aliases:
                if al in low_map:
                    raw_v = low_map[al]
                    break
        if raw_v is None and str(idx) in str_map:
            raw_v = str_map[str(idx)]
        if raw_v is None or isinstance(raw_v, bool):
            return None
        try:
            fv = float(raw_v)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fv) or (not is_logits and fv < 0.0):
            return None
        vals.append(fv)

    if not is_logits:
        tot = math.fsum(vals)
        if tot <= 1e-12:
            return None
        vals = [v / tot for v in vals]
    return {str(k): float(v) for k, v in zip(canon_keys, vals)}


def _extract_qid_entry(spec: Any, qid: str, total_qs: int) -> Any:
    if not isinstance(spec, Mapping):
        return None
    if qid in spec:
        return spec[qid]
    if total_qs == 1:
        return spec
    return None


def _passes_kd_row_quality(
    row: Mapping[str, Any],
    *,
    min_valid_mass: float,
    allow_brief_cot_low_mass: bool,
    required_license_tier: str | None,
) -> tuple[bool, str]:
    if required_license_tier:
        tier = str(row.get("license_tier") or "").strip().lower()
        if tier != str(required_license_tier).strip().lower():
            return False, "license_tier_filtered"

    kd_mode = str(row.get("kd_mode") or "1tok_logprob").strip().lower()
    vm = row.get("valid_mass")
    if vm is not None:
        try:
            vm_f = float(vm)
        except (TypeError, ValueError):
            return False, "invalid_valid_mass"
        if kd_mode == "1tok_logprob" and vm_f < float(min_valid_mass):
            return False, "low_valid_mass"
        if kd_mode == "brief_cot" and not allow_brief_cot_low_mass and vm_f < float(min_valid_mass):
            return False, "low_valid_mass_cot"
    return True, "ok"


def qwen4_kd_row_to_tern_row(
    row: Mapping[str, Any],
    *,
    disagreement_policy: str = "wclip",
    min_valid_mass: float = 0.95,
    allow_brief_cot_low_mass: bool = True,
    required_license_tier: str | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Validate and adapt one `QWEN4_KD_PARQUET_SCHEMA` row into canonical Tern row format.

    Enforces `cot_trace` isolation: reasoning traces are NEVER appended to `state` or `questions`.
    """
    ok, reason = _passes_kd_row_quality(
        row,
        min_valid_mass=min_valid_mass,
        allow_brief_cot_low_mass=allow_brief_cot_low_mass,
        required_license_tier=required_license_tier,
    )
    if not ok:
        return None, reason

    agrees = row.get("teacher_agrees_with_gold")
    pol = str(disagreement_policy).strip().lower()
    if pol not in ("wclip", "keep_all", "require_agree", "gold_fallback"):
        raise ValueError(f"Unsupported disagreement_policy: {disagreement_policy!r}")
    if pol == "require_agree" and agrees is False:
        return None, "teacher_disagrees_filtered"

    qs = _maybe_json_mapping(row.get("questions"))
    gs = _maybe_json_mapping(row.get("gold"))
    if not isinstance(qs, Mapping) or not isinstance(gs, Mapping) or not qs:
        return None, "missing_questions_or_gold"

    out = dict(row)
    # Prompt isolation guardrail: never allow cot_trace to contaminate student inputs.
    out["cot_trace"] = ""

    if pol == "gold_fallback" and agrees is False:
        out["teacher_probs"] = None
        out["teacher_logits"] = None
    return out, "ok"


def qwen4_kd_row_to_vision_record(
    row: Mapping[str, Any],
    *,
    pack_dir: Path | None = None,
    disagreement_policy: str = "wclip",
    min_valid_mass: float = 0.95,
    allow_brief_cot_low_mass: bool = True,
) -> dict[str, Any] | None:
    """Adapt a `QWEN4_KD_PARQUET_SCHEMA` (or multi-image Tern/VQA) row into a normalized EG2 VQA item."""
    ok, _reason = _passes_kd_row_quality(
        row,
        min_valid_mass=min_valid_mass,
        allow_brief_cot_low_mass=allow_brief_cot_low_mass,
        required_license_tier=None,
    )
    if not ok:
        return None

    agrees = row.get("teacher_agrees_with_gold")
    pol = str(disagreement_policy).strip().lower()
    if pol == "require_agree" and agrees is False:
        return None

    # Extract single or multi-image payload
    img_bytes = bytes(row["image_bytes"]) if isinstance(row.get("image_bytes"), (bytes, bytearray)) and len(row["image_bytes"]) > 0 else None
    img_path_raw = row.get("image_path") or row.get("image_file") or row.get("img_path")
    img_path: str | None = None
    if img_path_raw:
        p = Path(str(img_path_raw))
        if not p.is_absolute() and pack_dir is not None:
            p = pack_dir / p
        img_path = str(p)

    img_bytes_list: list[bytes] = []
    if isinstance(row.get("image_bytes_list"), Sequence) and not isinstance(row.get("image_bytes_list"), (str, bytes)):
        for b in row["image_bytes_list"]:
            if isinstance(b, (bytes, bytearray)) and len(b) > 0:
                img_bytes_list.append(bytes(b))

    img_paths: list[str] = []
    if isinstance(row.get("image_paths"), Sequence) and not isinstance(row.get("image_paths"), (str, bytes)):
        for rp in row["image_paths"]:
            if not rp:
                continue
            p = Path(str(rp))
            if not p.is_absolute() and pack_dir is not None:
                p = pack_dir / p
            img_paths.append(str(p))

    if img_bytes is None and img_path is None and not img_bytes_list and not img_paths:
        return None

    qs = _maybe_json_mapping(row.get("questions"))
    gs = _maybe_json_mapping(row.get("gold"))
    if not isinstance(qs, Mapping) or not isinstance(gs, Mapping) or not qs:
        return None

    tp_root = _maybe_json_mapping(row.get("teacher_probs"))
    tl_root = _maybe_json_mapping(row.get("teacher_logits"))
    qid = next(iter(qs.keys()))
    raw_q = qs.get(qid)
    raw_g = gs.get(qid)
    if not isinstance(raw_q, Mapping) or not isinstance(raw_g, Mapping):
        return None

    kind = str(raw_q.get("type") or raw_q.get("kind") or "choice").strip().lower()
    if kind == "verify":
        kind = "noul"
    if kind not in ("choice", "noul", "score"):
        return None

    crit_res = _extract_ordered_keys_and_options(kind, raw_q.get("criteria") if raw_q.get("criteria") is not None else raw_q.get("options"))
    if crit_res is None:
        return None
    canon_keys, options = crit_res

    gold_dist = _align_keyed_dist(raw_g, kind, canon_keys, is_logits=False)
    if gold_dist is None:
        lbl = raw_g.get("label", raw_g.get("choice", raw_g.get("score")))
        if lbl is not None:
            sl = str(lbl).strip()
            low_keys = [k.lower() for k in canon_keys]
            if kind == "noul":
                is_t = sl.lower() in ("true", "yes", "1", "t", "y")
                gold_dist = {k: (1.0 if (k.lower() in ("true", "yes", "1")) == is_t else 0.0) for k in canon_keys}
            elif sl in canon_keys:
                gold_dist = {k: (1.0 if k == sl else 0.0) for k in canon_keys}
            elif sl.lower() in low_keys:
                hit = canon_keys[low_keys.index(sl.lower())]
                gold_dist = {k: (1.0 if k == hit else 0.0) for k in canon_keys}
    if gold_dist is None:
        return None

    gold_probs = [gold_dist[k] for k in canon_keys]
    gold_idx = max(range(len(gold_probs)), key=lambda i: gold_probs[i])

    teacher_probs_map: dict[str, float] | None = None
    teacher_logits_map: dict[str, float] | None = None
    if not (pol == "gold_fallback" and agrees is False):
        tp_q = _extract_qid_entry(tp_root, str(qid), len(qs))
        tl_q = _extract_qid_entry(tl_root, str(qid), len(qs))
        teacher_probs_map = _align_keyed_dist(tp_q, kind, canon_keys, is_logits=False)
        teacher_logits_map = _align_keyed_dist(tl_q, kind, canon_keys, is_logits=True)

    instr = raw_q.get("instructions") or raw_q.get("prompt") or raw_q.get("question") or qid
    q_text = sanitize_vision_question_text(json.dumps(instr, sort_keys=True) if isinstance(instr, Mapping) else str(instr))
    if not q_text:
        return None

    raw_bucket = str(row.get("workflow") or row.get("source_family") or row.get("source") or "").lower()
    if any(k in raw_bucket for k in ("defect", "damage", "crack", "inspect", "highres", "device")):
        bucket = "defect_attribute"
    elif any(k in raw_bucket for k in ("claim", "contrastive", "verify", "entail", "support")):
        bucket = "claim_verify"
    elif kind == "noul":
        bucket = "binary_noul"
    else:
        bucket = "vqa_mcq"

    return {
        "id": str(row.get("id") or ""),
        "kind": kind,
        "bucket": bucket,
        "question": q_text,
        "options": options,
        "opt_keys": list(canon_keys),
        "gold_idx": int(gold_idx),
        "gold_probs": gold_probs,
        "teacher_probs": ([teacher_probs_map[k] for k in canon_keys] if teacher_probs_map is not None else None),
        "teacher_logits": ([teacher_logits_map[k] for k in canon_keys] if teacher_logits_map is not None else None),
        "teacher_map": teacher_probs_map,
        "teacher_logits_map": teacher_logits_map,
        "kd_mode": str(row.get("kd_mode") or "1tok_logprob"),
        "valid_mass": float(row["valid_mass"]) if row.get("valid_mass") is not None else 1.0,
        "teacher_agrees_with_gold": bool(agrees) if agrees is not None else True,
        "high_res": bool(bucket == "defect_attribute"),
        "image_path": img_path,
        "image_bytes": img_bytes,
        "image_paths": img_paths or None,
        "image_bytes_list": img_bytes_list or None,
        "raw_state": _maybe_json_mapping(row.get("state")),
        "source": str(row.get("source_family") or row.get("source") or "qwen4_kd_vqa"),
        "infonce_caption": row.get("infonce_caption"),
    }


def resolve_parquet_files(patterns: Sequence[str | Path]) -> list[Path]:
    """Expand file paths, directories, or glob patterns into sorted Parquet paths."""
    out: list[Path] = []
    seen: set[Path] = set()
    for pat in patterns:
        raw = str(pat)
        p = Path(raw).expanduser()
        matches: list[Path] = []
        if p.is_dir():
            matches = sorted(p.rglob("*.parquet"))
        elif p.is_file():
            matches = [p]
        else:
            matches = sorted(Path(m) for m in glob.glob(str(p), recursive=True) if Path(m).is_file())
        for m in matches:
            rm = m.resolve()
            if rm not in seen:
                seen.add(rm)
                out.append(m)
    return out


def load_qwen4_kd_parquet_rows(
    parquet_patterns: Sequence[str | Path],
    *,
    modality: str | None = None,
    disagreement_policy: str = "wclip",
    min_valid_mass: float = 0.95,
    allow_brief_cot_low_mass: bool = True,
    required_license_tier: str | None = None,
    max_rows: int = 0,
    seed: int = 20261204,
    blocked_eval_index: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load and audit `qwen4_35b_a3b_50k` Parquet rows with fail-closed source & `cot_trace` isolation."""
    import pyarrow.parquet as pq

    files = resolve_parquet_files(parquet_patterns)
    if not files:
        raise FileNotFoundError(f"No Parquet files matched patterns: {[str(x) for x in parquet_patterns]}")

    want_mod = str(modality).strip().lower() if modality else None
    raw_candidates: list[dict[str, Any]] = []
    skipped = collections.Counter()
    by_kind = collections.Counter()
    by_kd_mode = collections.Counter()
    max_num_options = 0
    with_logits = 0
    probs_only = 0
    disagree_cnt = 0
    cot_withheld = 0
    multi_img_rows = 0

    for fp in files:
        ok_path, path_reason = check_source_path_and_split(fp, split=None)
        if not ok_path:
            raise ValueError(f"Blocked KD Parquet path ({fp}): {path_reason}")
        pf = pq.ParquetFile(str(fp))
        for batch in pf.iter_batches(batch_size=2048):
            for raw in batch.to_pylist():
                row_mod = str(raw.get("modality") or ("vision" if raw.get("image_bytes") else "text")).strip().lower()
                if want_mod is not None and row_mod != want_mod:
                    skipped["modality_filtered"] += 1
                    continue
                if blocked_eval_index is not None:
                    hit, fw_reason = blocked_eval_index.check_row(raw)
                    if hit:
                        skipped[f"firewall_{fw_reason}"] += 1
                        continue
                adapted, reason = qwen4_kd_row_to_tern_row(
                    raw,
                    disagreement_policy=disagreement_policy,
                    min_valid_mass=min_valid_mass,
                    allow_brief_cot_low_mass=allow_brief_cot_low_mass,
                    required_license_tier=required_license_tier,
                )
                if adapted is None:
                    skipped[reason] += 1
                    continue
                if str(raw.get("cot_trace") or "").strip():
                    cot_withheld += 1
                if adapted.get("teacher_logits"):
                    with_logits += 1
                elif adapted.get("teacher_probs"):
                    probs_only += 1
                if adapted.get("teacher_agrees_with_gold") is False:
                    disagree_cnt += 1
                by_kind[str(adapted.get("question_type") or "unknown")] += 1
                by_kd_mode[str(adapted.get("kd_mode") or "unknown")] += 1
                max_num_options = max(max_num_options, int(adapted.get("num_options") or 0))
                if (
                    isinstance(adapted.get("image_bytes_list"), Sequence)
                    and not isinstance(adapted.get("image_bytes_list"), (str, bytes))
                    and len(adapted["image_bytes_list"]) > 1
                ) or (
                    isinstance(adapted.get("image_paths"), Sequence)
                    and not isinstance(adapted.get("image_paths"), (str, bytes))
                    and len(adapted["image_paths"]) > 1
                ):
                    multi_img_rows += 1
                raw_candidates.append(adapted)

    if int(max_rows) > 0 and len(raw_candidates) > int(max_rows):
        rng = random.Random(int(seed))
        rng.shuffle(raw_candidates)
        raw_candidates = raw_candidates[: int(max_rows)]

    stats: dict[str, Any] = {
        "files": [str(f) for f in files],
        "admitted": len(raw_candidates),
        "skipped": dict(skipped),
        "by_kind": dict(by_kind),
        "by_kd_mode": dict(by_kd_mode),
        "with_teacher_logits": with_logits,
        "probs_only_fallback": probs_only,
        "teacher_disagrees_kept": disagree_cnt,
        "cot_traces_withheld_from_student_prompt": cot_withheld,
        "max_num_options": max_num_options,
        "multi_image_rows": multi_img_rows,
    }
    return raw_candidates, stats


def _find_forbidden_herb380m_paths(obj: Any, prefix: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            if FORBIDDEN_DELISTED_MODEL_RE.search(str(k)):
                hits.append(p)
            hits.extend(_find_forbidden_herb380m_paths(v, p))
    elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        for idx, v in enumerate(obj):
            hits.extend(_find_forbidden_herb380m_paths(v, f"{prefix}[{idx}]"))
    elif isinstance(obj, str):
        if FORBIDDEN_DELISTED_MODEL_RE.search(obj):
            hits.append(prefix or "<root>")
    return hits


def validate_qwen4_50k_recipe(recipe: Mapping[str, Any]) -> list[str]:
    """Return a list of schema, compatibility, baseline, or policy violations (empty == valid)."""
    errors: list[str] = []

    def _req(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    _req(recipe.get("schema_version") == "herb.qwen4_50k_kd_wave.v1", "invalid schema_version")
    _req(recipe.get("recipe_id") == "qwen4_50k_kd_wave1", "invalid recipe_id")
    bad_380_hits = _find_forbidden_herb380m_paths(recipe)
    _req(not bad_380_hits, f"delisted model references forbidden: {bad_380_hits}")

    pack = recipe.get("teacher_pack") or {}
    _req("qwen4_35b_a3b_50k" in str(pack.get("bucket_dir") or ""), "teacher_pack.bucket_dir must point to qwen4_35b_a3b_50k")
    _req(int(pack.get("qwen4_max_options_per_question", 0)) == 26, "teacher_pack.qwen4_max_options_per_question must reflect 26-letter ceiling")
    cot_pol = pack.get("brief_cot_policy") or {}
    _req(cot_pol.get("forbid_cot_trace_in_student_input") is True, "brief_cot_policy.forbid_cot_trace_in_student_input must be true")
    _req(cot_pol.get("allow_missing_teacher_logits_fallback") is True, "brief_cot_policy.allow_missing_teacher_logits_fallback must be true")

    tracks = recipe.get("tracks") or {}

    # Track A: herb-150m
    t_h150 = tracks.get("herb_150m_text_highk_reasoning") or {}
    base_h = t_h150.get("prod_baseline") or {}
    _req(abs(float(base_h.get("official_di03_o1", 0.0)) - 43.03) <= 1e-3, "herb-150m prod_baseline.official_di03_o1 must be 43.03")
    _req(abs(float(base_h.get("fixed1k_di03_o1", 0.0)) - 42.61) <= 1e-3, "herb-150m prod_baseline.fixed1k_di03_o1 must be 42.61")
    h_modes = t_h150.get("supported_primitives") or []
    for prim in ("noul", "choice", "score"):
        _req(prim in h_modes, f"herb-150m supported_primitives missing {prim}")
    _req(int(t_h150.get("high_k_replay_max_options", 0)) >= 120, "herb-150m high_k_replay_max_options must be >= 120")
    h_loss = t_h150.get("loss") or {}
    _req(h_loss.get("use_wclip") is True, "herb-150m loss.use_wclip must be true")
    _req(float(h_loss.get("tau", 0.0)) >= 1.2, "herb-150m loss.tau must be >= 1.2")
    _req((t_h150.get("calibration") or {}).get("refit_on_val_balanced") is True, "herb-150m calibration.refit_on_val_balanced must be true")
    _req((t_h150.get("parity_gate") or {}).get("require_fixed1k_non_regression") is True, "herb-150m parity_gate.require_fixed1k_non_regression must be true")
    _req(float((t_h150.get("parity_gate") or {}).get("fixed1k_min_di", 0.0)) >= 42.61, "herb-150m parity_gate.fixed1k_min_di must be >= 42.61")

    # Track B: EG2-Omni (arm_2g_modulewise)
    t_eg2 = tracks.get("eg2_omni_arm2g_vqa_multi_image") or {}
    base_e = t_eg2.get("prod_baseline") or {}
    _req(abs(float(base_e.get("photo_box_gated_acc50", 0.0)) - 0.8562) <= 1e-4, "EG2 photo_box_gated_acc50 baseline must be 0.8562")
    _req(abs(float(base_e.get("audio_sealed_real_acc", 0.0)) - 0.8833) <= 1e-4, "EG2 audio_sealed_real_acc baseline must be 0.8833")
    _req(abs(float(base_e.get("multi_image_box_raw_acc50", 0.0)) - 0.9750) <= 1e-4, "EG2 multi_image_box_raw_acc50 baseline must be 0.9750")
    _req(abs(float(base_e.get("realworld_vqa_real_acc", 0.0)) - 0.6250) <= 1e-4, "EG2 realworld_vqa_real_acc baseline must be 0.6250")
    cal_e = t_eg2.get("modality_aware_calibration") or {}
    _req(cal_e.get("regime") == "text_cal_keep_mm_unscaled", "EG2 calibration regime must be text_cal_keep_mm_unscaled")
    _req(cal_e.get("vision_cal_a") == [0.0, 0.0, 0.0], "EG2 vision_cal_a must stay [0,0,0]")
    _req(cal_e.get("audio_cal_a") == [0.0, 0.0, 0.0], "EG2 audio_cal_a must stay [0,0,0]")
    _req(cal_e.get("omni_cal_a") == [0.0, 0.0, 0.0], "EG2 omni_cal_a must stay [0,0,0]")
    graft = t_eg2.get("modulewise_graft") or {}
    _req(graft.get("preserve_box_and_audio_towers") is True, "EG2 modulewise_graft.preserve_box_and_audio_towers must be true")
    _req((t_eg2.get("vqa_kd") or {}).get("multi_image_enabled") is True, "EG2 vqa_kd.multi_image_enabled must be true")

    finops = recipe.get("finops") or {}
    _req(finops.get("dry_run_first") is True, "finops.dry_run_first must be true")
    _req(finops.get("no_paid_launch_during_prep") is True, "finops.no_paid_launch_during_prep must be true")
    return errors


def estimate_single_gpu_vast_cost(
    *,
    herb150m_steps: int = 2400,
    eg2_text_steps: int = 3000,
    eg2_omni_vqa_steps: int = 900,
    gpu_tier: str = "rtx_5090_1x",
    omni_gpu_tier: str = "h200_1x_us",
) -> dict[str, Any]:
    """Compute single-GPU Vast time and USD cost estimates from observed throughput + live offers."""
    if gpu_tier not in LIVE_SINGLE_GPU_VAST_QUOTES:
        raise KeyError(f"Unknown gpu_tier {gpu_tier!r}")
    if omni_gpu_tier not in LIVE_SINGLE_GPU_VAST_QUOTES:
        raise KeyError(f"Unknown omni_gpu_tier {omni_gpu_tier!r}")

    q150 = LIVE_SINGLE_GPU_VAST_QUOTES[gpu_tier]
    qeg2 = LIVE_SINGLE_GPU_VAST_QUOTES[omni_gpu_tier]

    # Herb-150M (152.9M BF16, ~16K tok/step micro * grad_accum=2):
    # Conservative 0.55 s/step train + ~0.25h sync/WiSE-FT/cal/fixed-1k parity gate
    h150_sec_per_step = 0.55 if "5090" in gpu_tier or "l40s" in gpu_tier else 0.32
    h150_train_h = (int(herb150m_steps) * h150_sec_per_step) / 3600.0
    h150_overhead_h = 0.25
    h150_total_h = round(h150_train_h + h150_overhead_h, 2)
    h150_cost = round(h150_total_h * float(q150["dph_usd"]), 2)

    # EG2-Omni Text leg anchored directly to c1_v4_full_kd observed GPU throughput:
    # 12,648 steps in 10,201s on 8 GPUs (19.2K tok/GPU/step, grad_accum=2 -> ~0.81 s/step per GPU).
    # Single GPU runs same 19.2K tok/step at ~0.85 s/step on H200/B200 (0.95 s/step on 5090 w/ grad_ckpt).
    eg2_txt_sps = 0.95 if "5090" in omni_gpu_tier else (0.85 if "h200" in omni_gpu_tier or "l40s" in omni_gpu_tier else 0.65)
    eg2_vqa_sps = 1.60 if "h200" in omni_gpu_tier else (1.20 if "b200" in omni_gpu_tier else 2.20)
    eg2_text_h = (int(eg2_text_steps) * eg2_txt_sps) / 3600.0
    eg2_vqa_h = (int(eg2_omni_vqa_steps) * eg2_vqa_sps) / 3600.0
    eg2_eval_overhead_h = 0.40  # soup + text_cal_keep_mm_unscaled + fixed-1k + cert_suite_v2
    eg2_total_h = round(eg2_text_h + eg2_vqa_h + eg2_eval_overhead_h, 2)
    eg2_cost = round(eg2_total_h * float(qeg2["dph_usd"]), 2)

    return {
        "herb_150m_run": {
            "gpu_tier": gpu_tier,
            "gpu_name": q150["gpu_name"],
            "offer_id": q150["offer_id"],
            "dph_usd": q150["dph_usd"],
            "steps": int(herb150m_steps),
            "train_hours": round(h150_train_h, 2),
            "eval_and_sync_hours": h150_overhead_h,
            "total_hours": h150_total_h,
            "estimated_cost_usd": h150_cost,
        },
        "eg2_omni_arm2g_run": {
            "gpu_tier": omni_gpu_tier,
            "gpu_name": qeg2["gpu_name"],
            "offer_id": qeg2["offer_id"],
            "dph_usd": qeg2["dph_usd"],
            "text_steps": int(eg2_text_steps),
            "vqa_steps": int(eg2_omni_vqa_steps),
            "text_hours": round(eg2_text_h, 2),
            "vqa_multi_image_hours": round(eg2_vqa_h, 2),
            "soup_cal_cert_hours": eg2_eval_overhead_h,
            "total_hours": eg2_total_h,
            "estimated_cost_usd": eg2_cost,
        },
        "combined_sequential_total_usd": round(h150_cost + eg2_cost, 2),
    }
