#!/usr/bin/env python3
"""DDP-Ready Unified Trainer & End-of-Arm Certifier for Herb-EmbeddingGemma2 ("True-Unified Omni").

Trains ``HerbEmbeddingGemma2`` (``google/embeddinggemma-2`` 744M: 130M non-embed 24L bidirectional
trunk + 167M Gemma4Vision + 305M Gemma4Audio + FP32 HybridSetAttentionHead + SpatialBoxHeadV3) across
strictly commercial-clean packs with ZERO cross-attention bridges and ZERO modality LoRA switching.

Supports 4 fast parallel ablation arms (`1-2 GPUs/arm` via ``torchrun`` on Vast `/dev/shm`):
  1. ``head_only``: Frozen 744M trunk + trainable ``HybridSetAttentionHead`` + ``SpatialBoxHeadV3``
  2. ``full_unified``: Joint unfreeze of bidirectional trunk + towers + heads (`CE + 0.5*Brier` + RPS + Box)
  3. ``full_unified_contrastive``: Arm 2 + symmetric InfoNCE + Real-vs-Blank/Swapped contrast + Failure-Family Invariance/CF
  4. ``full_unified_32k``: Arm 2 + 16K-32K long-context needle mix testing 5:1 sliding window + 262K RoPE

Automatically runs end-of-arm certification (rank 0) across Real/Blank/Swapped Vision, ``audio_sealed_24``,
``SEALED150`` box, ``eval_invariance_gate_v1``, ``32K`` needle, and GPU ``latency_ms``, saving results to ``--out-dir``.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from testforge.core.types import KIND_TO_TYPE_ID  # noqa: E402
from testforge.data.master_pack import adapt_row_to_canonical  # noqa: E402
from testforge.eval.eg2_omni_eval import (  # noqa: E402
    eval_eg2_audio_sealed,
    eval_eg2_box_sealed,
    eval_eg2_invariance_gate,
    eval_eg2_latency_ms,
    eval_eg2_needle_32k,
    eval_eg2_vision_real_blank_swapped,
)
from testforge.eval.vision_ood_gate import make_blank_control_image  # noqa: E402
from testforge.modeling.herb_embeddinggemma2 import (  # noqa: E402
    DEFAULT_EG2_MODEL_ID,
    HerbEmbeddingGemma2,
    HerbEmbeddingGemma2Config,
    build_eg2_param_groups,
    configure_trainable_arm,
    load_eg2_checkpoint,
    move_model_inputs,
    ordered_option_pairs,
    prepare_eg2_box_input,
    prepare_eg2_decision_batch,
    save_eg2_checkpoint,
)
from testforge.modeling.omniv3_infonce import (  # noqa: E402
    compute_symmetric_infonce_loss,
    extract_positive_infonce_caption,
)
from testforge.training.herb_optim import WSDScheduleConfig  # noqa: E402
from testforge.training.invariance_losses import (  # noqa: E402
    align_logits_by_choice_ids,
    compute_family_total_loss,
    group_rows_into_families,
)
from testforge.training.losses import logit_distillation_loss, typed_proper_scoring_loss  # noqa: E402
from testforge.training.qwen4_kd_recipe import (  # noqa: E402
    ARM2G_OMNI_BASELINES,
    DEFAULT_EG2_VQA_CERT_MANIFEST_PATHS,
    add_holdout_firewall_args,
    build_mandatory_holdout_probe_from_args,
    build_preflight_audit_report,
    has_explicit_holdout_override,
    load_qwen4_kd_parquet_rows,
    qwen4_kd_row_to_vision_record,
    resolve_configured_holdout_specs,
)

ARMS: tuple[str, ...] = (
    "head_only",
    "full_unified",
    "full_unified_contrastive",
    "full_unified_32k",
    "stage2_1_control",
    "stage2_1_pcgrad_contrastive",
    "stage2_1_grounding_distill",
)


def _apply_spark_triton_guard() -> None:
    try:
        reg = getattr(getattr(torch, "_native", None), "registry", None)
        if reg is not None and hasattr(reg, "deregister_op_overrides"):
            reg.deregister_op_overrides(disable_dsl_names=["triton"])
    except Exception:
        pass


def verify_pack_firewalls(pack_dirs: Sequence[Path]) -> None:
    """Fail-closed check ensuring every training pack carries a 0-violation GO firewall receipt."""
    for pdir in pack_dirs:
        if not pdir.exists():
            raise FileNotFoundError(f"Missing required training pack directory: {pdir}")
        rec_p = pdir / "eval_firewall_receipt.json"
        if not rec_p.is_file():
            raise FileNotFoundError(f"Missing required eval_firewall_receipt.json in {pdir}")
        rec = json.loads(rec_p.read_text(encoding="utf-8"))
        verdict = str(rec.get("verdict") or rec.get("eval_firewall_verdict") or "").upper()
        viols = int(rec.get("total_violations", rec.get("eval_firewall_total_violations", -1)))
        if verdict != "GO" or viols != 0:
            raise ValueError(f"Firewall gate rejected {rec_p}: verdict={verdict!r}, total_violations={viols}")


def _extract_gold_target_vector(canon: Mapping[str, Any], opt_keys: Sequence[str], kind: str) -> list[float] | None:
    gold = canon.get("gold")
    k = len(opt_keys)
    if k == 0:
        return None
    if isinstance(gold, Mapping):
        probs = gold.get("probabilities") or gold.get("probs")
        if isinstance(probs, Mapping):
            vec = [max(0.0, float(probs.get(ok, 0.0))) for ok in opt_keys]
            s = sum(vec)
            if s > 0:
                return [v / s for v in vec]
        for key_field in ("choice", "score", "answer", "gold_key", "label", "value", "noul"):
            if key_field in gold and gold[key_field] is not None:
                val = gold[key_field]
                if kind == "noul":
                    is_true: bool | None = None
                    if isinstance(val, bool):
                        is_true = val
                    elif isinstance(val, (int, float)):
                        is_true = float(val) >= 0.5
                    else:
                        sv = str(val).strip().lower()
                        if sv in ("true", "yes", "1", "present", "supported", "valid"):
                            is_true = True
                        elif sv in ("false", "no", "0", "absent", "unsupported", "invalid"):
                            is_true = False
                    if is_true is not None:
                        target_key = "true" if is_true else "false"
                        idx = opt_keys.index(target_key) if target_key in opt_keys else (1 if is_true else 0)
                        return [1.0 if i == idx else 0.0 for i in range(k)]
                s_val = str(val)
                if s_val in opt_keys:
                    idx = opt_keys.index(s_val)
                    return [1.0 if i == idx else 0.0 for i in range(k)]
                low = [x.lower() for x in opt_keys]
                if s_val.lower() in low:
                    idx = low.index(s_val.lower())
                    return [1.0 if i == idx else 0.0 for i in range(k)]
                if isinstance(val, int) and not isinstance(val, bool) and 0 <= int(val) < k:
                    idx = int(val)
                    return [1.0 if i == idx else 0.0 for i in range(k)]
    if isinstance(gold, (int, float)) and 0 <= int(gold) < k:
        idx = int(gold)
        return [1.0 if i == idx else 0.0 for i in range(k)]
    return None


def load_text_commercial_clean(pack_dir: Path, *, max_rows: int = 24000, seed: int = 20261202) -> list[dict[str, Any]]:
    """Stream commercial-clean text decision rows from ``herb_380m_v3_pack``."""
    import pyarrow.parquet as pq

    pq_path = pack_dir / "herb_380m_v3_commercial_clean.parquet"
    if not pq_path.is_file():
        candidates = sorted(pack_dir.glob("*commercial_clean*.parquet"))
        if not candidates:
            raise FileNotFoundError(f"No commercial_clean parquet found in {pack_dir}")
        pq_path = candidates[0]

    pf = pq.ParquetFile(str(pq_path))
    total = int(pf.metadata.num_rows) if pf.metadata is not None else max_rows
    keep_prob = min(1.0, (float(max_rows) * 1.35) / float(max(1, total)))
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for batch in pf.iter_batches(batch_size=4096):
        rows = batch.to_pylist()
        rng.shuffle(rows)
        for raw in rows:
            if keep_prob < 1.0 and rng.random() > keep_prob:
                continue
            canon = adapt_row_to_canonical(raw, schema_adapter="stage_decision_v1")
            kind = str(canon["task_type"]).lower()
            if kind not in ("choice", "score", "noul"):
                continue
            opts_raw = canon.get("options")
            if kind == "noul" and (not isinstance(opts_raw, Mapping) or not opts_raw):
                opts_raw = {"false": "No / False", "true": "Yes / True"}
            pairs = ordered_option_pairs(opts_raw, kind)
            if len(pairs) < 2:
                continue
            opt_keys = [k for k, _ in pairs]
            target = _extract_gold_target_vector(canon, opt_keys, kind)
            if target is None:
                continue
            items.append(
                {
                    "state": canon["state"],
                    "question": canon["question"],
                    "options": dict(pairs),
                    "opt_keys": opt_keys,
                    "kind": kind,
                    "target": target,
                }
            )
            if len(items) >= max_rows:
                return items
    rng.shuffle(items)
    return items[:max_rows]


def _row_dict_to_vision_item(row: Mapping[str, Any], rng: random.Random) -> dict[str, Any] | None:
    """Format one vision record (`Wave2/Wave3` or `QWEN4_KD_PARQUET_SCHEMA`) for EG2 decisions."""
    from train_omni_v3_wave2 import format_natural_vision_prompt

    opts = row["options"]
    pairs = ordered_option_pairs(opts, row["kind"])
    opt_keys = [k for k, _ in pairs]
    if "gold_probs" in row and isinstance(row["gold_probs"], Sequence) and "opt_keys" in row:
        src_keys = [str(k) for k in row["opt_keys"]]
        gmap = {src_keys[i]: float(row["gold_probs"][i]) for i in range(min(len(src_keys), len(row["gold_probs"])))}
        target = [gmap.get(k, 0.0) for k in opt_keys]
    else:
        orig_keys = list(opts.keys())
        gold_key = orig_keys[row["gold_idx"]]
        if gold_key not in opt_keys:
            return None
        gidx = opt_keys.index(gold_key)
        target = [1.0 if i == gidx else 0.0 for i in range(len(opt_keys))]

    gold_key_best = opt_keys[max(range(len(target)), key=lambda i: target[i])]
    raw_imgs = row.get("image_bytes_list") or row.get("image_paths")
    n_imgs = len(raw_imgs) if isinstance(raw_imgs, Sequence) and not isinstance(raw_imgs, (str, bytes)) else 1
    state_d, nat_q = format_natural_vision_prompt(
        row["question"], kind=row["kind"], rng=rng, varied_phrasing=True
    )
    if n_imgs > 1:
        state_d = {"images": " ".join(["<image>"] * n_imgs)}
    if isinstance(row.get("raw_state"), Mapping):
        _media_state_keys = {
            "image",
            "photo",
            "picture",
            "scene",
            "visual",
            "images",
            "images_b64",
            "image_b64_list",
            "image_bytes_list",
            "extra_images_b64",
            "image_paths",
        }
        extra_meta = {
            str(k): v
            for k, v in row["raw_state"].items()
            if str(k).lower() not in _media_state_keys and "<image>" not in str(v)
        }
        if extra_meta:
            state_d = {**state_d, **extra_meta}

    cap = extract_positive_infonce_caption(
        kind=row["kind"],
        question=row["question"],
        options=opts,
        gold_key=gold_key_best,
        infonce_caption=row.get("infonce_caption"),
    )

    teacher_map = row.get("teacher_map")
    teacher_logits_map = row.get("teacher_logits_map")
    if teacher_map is None and isinstance(row.get("teacher_probs"), Sequence) and len(row["teacher_probs"]) == len(row.get("opt_keys") or opt_keys):
        tk = [str(k) for k in (row.get("opt_keys") or opt_keys)]
        teacher_map = {tk[i]: float(row["teacher_probs"][i]) for i in range(len(tk))}
    if teacher_logits_map is None and isinstance(row.get("teacher_logits"), Sequence) and len(row["teacher_logits"]) == len(row.get("opt_keys") or opt_keys):
        tk = [str(k) for k in (row.get("opt_keys") or opt_keys)]
        teacher_logits_map = {tk[i]: float(row["teacher_logits"][i]) for i in range(len(tk))}

    out_item: dict[str, Any] = {
        "state": state_d,
        "question": nat_q,
        "options": dict(pairs),
        "opt_keys": opt_keys,
        "kind": row["kind"],
        "target": target,
        "image_path": row.get("image_path"),
        "image_bytes": row.get("image_bytes"),
        "image_paths": row.get("image_paths"),
        "image_bytes_list": row.get("image_bytes_list"),
        "infonce_caption": cap,
    }
    if teacher_map is not None:
        out_item["teacher_map"] = teacher_map
    if teacher_logits_map is not None:
        out_item["teacher_logits_map"] = teacher_logits_map
    if row.get("kd_mode") is not None:
        out_item["kd_mode"] = str(row["kd_mode"])
    if row.get("teacher_agrees_with_gold") is not None:
        out_item["teacher_agrees_with_gold"] = bool(row["teacher_agrees_with_gold"])
    return out_item


def load_qwen4_vqa_vision_items(
    parquet_patterns: Sequence[str | Path],
    *,
    disagreement_policy: str = "wclip",
    min_valid_mass: float = 0.95,
    max_rows: int = 0,
    seed: int = 20261202,
    blocked_eval_index: Any | None = None,
    blocked_ids: Sequence[str] | None = None,
    blocked_hashes: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load `qwen4_35b_a3b_50k` vision VQA & multi-image KD rows with firewall & quality checks."""
    raw_rows, stats = load_qwen4_kd_parquet_rows(
        parquet_patterns,
        modality="vision",
        disagreement_policy=disagreement_policy,
        min_valid_mass=min_valid_mass,
        max_rows=max_rows,
        seed=seed,
        blocked_eval_index=blocked_eval_index,
        blocked_ids=blocked_ids,
        blocked_hashes=blocked_hashes,
    )
    rng = random.Random(seed)
    vis_items: list[dict[str, Any]] = []
    for raw in raw_rows:
        rec = qwen4_kd_row_to_vision_record(
            raw,
            disagreement_policy=disagreement_policy,
            min_valid_mass=min_valid_mass,
            blocked_eval_index=blocked_eval_index,
            blocked_ids=blocked_ids,
            blocked_hashes=blocked_hashes,
        )
        if rec is None:
            continue
        item = _row_dict_to_vision_item(rec, rng)
        if item is not None:
            vis_items.append(item)
    return vis_items, stats


def load_qwen4_text_kd_items(
    parquet_patterns: Sequence[str | Path],
    *,
    disagreement_policy: str = "wclip",
    min_valid_mass: float = 0.95,
    max_rows: int = 0,
    seed: int = 20261202,
    blocked_eval_index: Any | None = None,
    blocked_ids: Sequence[str] | None = None,
    blocked_hashes: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load `qwen4_35b_a3b_50k` text high-K/CoT KD rows for unified EG2-Omni batches."""
    from testforge.training.train_from_scratch import parse_tern_parquet_row

    raw_rows, stats = load_qwen4_kd_parquet_rows(
        parquet_patterns,
        modality="text",
        disagreement_policy=disagreement_policy,
        min_valid_mass=min_valid_mass,
        max_rows=max_rows,
        seed=seed,
        blocked_eval_index=blocked_eval_index,
        blocked_ids=blocked_ids,
        blocked_hashes=blocked_hashes,
    )
    items: list[dict[str, Any]] = []
    for raw in raw_rows:
        parsed, _ = parse_tern_parquet_row(raw, render_format="compact")
        for ex in parsed:
            dq = ex["question"]
            opts_raw = {str(o.id): str(o.description or o.id) for o in dq.options}
            pairs = ordered_option_pairs(opts_raw, str(dq.kind))
            opt_keys = [k for k, _ in pairs]
            g_src = {str(o.id): float(p) for o, p in zip(dq.options, dq.target_probs)}
            target = [g_src.get(k, 0.0) for k in opt_keys]
            it: dict[str, Any] = {
                "state": ex.get("raw_state") if ex.get("raw_state") is not None else ex.get("state_text", ""),
                "question": str(dq.prompt),
                "options": dict(pairs),
                "opt_keys": opt_keys,
                "kind": str(dq.kind),
                "target": target,
            }
            if isinstance(ex.get("teacher_probs"), Sequence) and len(ex["teacher_probs"]) == len(dq.options):
                it["teacher_map"] = {str(o.id): float(p) for o, p in zip(dq.options, ex["teacher_probs"])}
            if isinstance(ex.get("teacher_logits"), Sequence) and len(ex["teacher_logits"]) == len(dq.options):
                it["teacher_logits_map"] = {str(o.id): float(l) for o, l in zip(dq.options, ex["teacher_logits"])}
            items.append(it)
    return items, stats


def load_multimodal_pools(
    data_root: Path,
    *,
    max_text_rows: int = 24000,
    max_vision_per_bucket: int = 8000,
    seed: int = 20261202,
    qwen4_vqa_parquets: Sequence[Path | str] = (),
    qwen4_text_parquets: Sequence[Path | str] = (),
    disagreement_policy: str = "wclip",
    min_valid_mass: float = 0.95,
    blocked_eval_index: Any | None = None,
    blocked_ids: Sequence[str] | None = None,
    blocked_hashes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Verify receipts and load text, failure-family, vision (single+multi-image/Qwen4 KD), audio, and box pools."""
    from train_omni_v3_audio_lora import load_audio_decision_rows, normalize_audio_row
    from train_omni_v3_stage3_box import load_real_box_grounding_pool
    from train_omni_v3_wave2 import CANONICAL_BUCKETS, load_wave2_vision_pack

    p_text = data_root / "herb_380m_v3_pack"
    p_fail = data_root / "failure_family_no_teacher_v1"
    p_w2 = data_root / "omniv3_vision_wave2"
    p_w3 = data_root / "omniv3_vision_wave3"
    p_rv = data_root / "real_vision_vqa_ocr_v1"
    p_aud = data_root / "audio_decision_v1"
    p_box = data_root / "real_box_grounding_v1"

    vis_dirs = [d for d in (p_rv, p_w2, p_w3) if d.exists()]
    required = [p_text, p_fail, p_aud, p_box, *vis_dirs]
    if not vis_dirs and not qwen4_vqa_parquets:
        raise FileNotFoundError(f"Expected at least one vision pack under {data_root}")
    verify_pack_firewalls(required)

    text_rows = load_text_commercial_clean(p_text, max_rows=max_text_rows, seed=seed)
    if qwen4_text_parquets:
        q4_txt, _ = load_qwen4_text_kd_items(
            qwen4_text_parquets,
            disagreement_policy=disagreement_policy,
            min_valid_mass=min_valid_mass,
            max_rows=max_text_rows,
            seed=seed,
            blocked_eval_index=blocked_eval_index,
            blocked_ids=blocked_ids,
            blocked_hashes=blocked_hashes,
        )
        text_rows.extend(q4_txt)
        random.Random(seed).shuffle(text_rows)

    raw_ff = [json.loads(ln) for ln in (p_fail / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    families = group_rows_into_families(raw_ff, allowed_splits=("train",))

    buckets = load_wave2_vision_pack(vis_dirs, max_per_bucket=max_vision_per_bucket, seed=seed) if vis_dirs else {}
    vis_rows: list[dict[str, Any]] = []
    rng = random.Random(seed)
    for bname in CANONICAL_BUCKETS:
        for row in buckets.get(bname, []):
            item = _row_dict_to_vision_item(row, rng)
            if item is not None:
                vis_rows.append(item)
    if qwen4_vqa_parquets:
        q4_vis, _ = load_qwen4_vqa_vision_items(
            qwen4_vqa_parquets,
            disagreement_policy=disagreement_policy,
            min_valid_mass=min_valid_mass,
            max_rows=max_vision_per_bucket * 4 if max_vision_per_bucket > 0 else 0,
            seed=seed,
            blocked_eval_index=blocked_eval_index,
            blocked_ids=blocked_ids,
            blocked_hashes=blocked_hashes,
        )
        vis_rows.extend(q4_vis)
    rng.shuffle(vis_rows)

    raw_aud = load_audio_decision_rows(p_aud, split="train")
    aud_rows: list[dict[str, Any]] = []
    for r in raw_aud:
        it = normalize_audio_row(r, p_aud)
        pairs = ordered_option_pairs(it["options"], it["task_type"])
        opt_keys = [k for k, _ in pairs]
        gk = str(it["gold_key"])
        if gk not in opt_keys:
            continue
        gidx = opt_keys.index(gk)
        aud_rows.append(
            {
                "state": it["state_str"],
                "question": it["question"],
                "options": dict(pairs),
                "opt_keys": opt_keys,
                "kind": it["task_type"],
                "target": [1.0 if i == gidx else 0.0 for i in range(len(opt_keys))],
                "audio_path": it["audio_path"],
                "image_path": it.get("image_path"),
            }
        )

    box_pres, box_abs = load_real_box_grounding_pool(p_box, require_firewall_go=True)
    return {
        "text": text_rows,
        "families": families,
        "vision": vis_rows,
        "audio": aud_rows,
        "box_present": box_pres,
        "box_absent": box_abs,
    }


def make_disjoint_needle_batch(
    rng: random.Random,
    *,
    target_tokens: int,
    filler_tokens_per_unit: float = 1.22,
) -> list[dict[str, Any]]:
    """Build disjoint long-context needle training items across choice/noul/score & start/middle/end."""
    from bench_diagnostic2_1q_vs_4q_needle import make_filler_tokens

    inv_id = f"TXN-{rng.randint(10000, 89999)}"
    rails = [("ach", "ACH transfer"), ("wire", "Wire transfer"), ("card", "Corporate card"), ("check", "Paper check")]
    regions = [("us_east", "US East"), ("us_west", "US West"), ("eu_west", "EU West"), ("latam", "LATAM")]
    urgencies = ["Low routine", "Medium follow-up", "High priority", "Critical outage"]

    r_key, r_txt = rng.choice(rails)
    reg_key, reg_txt = rng.choice(regions)
    is_settled = rng.random() < 0.5
    urg_idx = rng.randrange(len(urgencies))
    urg_txt = urgencies[urg_idx]
    status_phrase = "fully settled and cleared with zero balance" if is_settled else "unsettled and pending manual review"

    needle = (
        f"LEDGER EVENT [{inv_id}]: Transaction {inv_id} in clearing region {reg_txt} is {status_phrase} "
        f"using {r_txt}; operational escalation level is {urg_txt}."
    )
    placement = rng.choice(("start", "middle", "end"))
    filler_toks = max(128, int((int(target_tokens) - 160) / max(float(filler_tokens_per_unit), 0.5)))
    if placement == "start":
        state = f"{needle}\n\n{make_filler_tokens(filler_toks)}"
    elif placement == "end":
        state = f"{make_filler_tokens(filler_toks)}\n\n{needle}"
    else:
        half = filler_toks // 2
        state = f"{make_filler_tokens(half)}\n\n{needle}\n\n{make_filler_tokens(half)}"

    q_choice = {
        "state": state,
        "question": f"Which payment rail was used for {inv_id}?",
        "options": dict(sorted(rails)),
        "opt_keys": [k for k, _ in sorted(rails)],
        "kind": "choice",
        "target": [1.0 if k == r_key else 0.0 for k, _ in sorted(rails)],
    }
    q_noul = {
        "state": state,
        "question": f"Has transaction {inv_id} been fully settled and cleared?",
        "options": {"false": "No / False", "true": "Yes / True"},
        "opt_keys": ["false", "true"],
        "kind": "noul",
        "target": [0.0, 1.0] if is_settled else [1.0, 0.0],
    }
    q_score = {
        "state": state,
        "question": f"Rate the operational escalation level for {inv_id}.",
        "options": {u: u for u in urgencies},
        "opt_keys": list(urgencies),
        "kind": "score",
        "target": [1.0 if i == urg_idx else 0.0 for i in range(len(urgencies))],
    }
    return [rng.choice((q_choice, q_noul, q_score))]


def _open_vision_image(row: Mapping[str, Any]) -> Image.Image:
    if row.get("image") is not None:
        return row["image"].convert("RGB")
    raw_bytes = row.get("image_bytes")
    if isinstance(raw_bytes, (bytes, bytearray)):
        return Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    return Image.open(str(row["image_path"])).convert("RGB")


def _open_vision_images(row: Mapping[str, Any]) -> list[Image.Image]:
    """Load 1 or multiple RGB images cleanly for single-image VQA and multi-image comparison items."""
    raw_imgs = row.get("images")
    if isinstance(raw_imgs, Sequence) and not isinstance(raw_imgs, (str, bytes)) and len(raw_imgs) > 0:
        out: list[Image.Image] = []
        for im in raw_imgs:
            if isinstance(im, Image.Image):
                out.append(im.convert("RGB"))
            elif isinstance(im, (bytes, bytearray)):
                out.append(Image.open(io.BytesIO(im)).convert("RGB"))
            else:
                out.append(Image.open(str(im)).convert("RGB"))
        return out
    raw_bl = row.get("image_bytes_list")
    if isinstance(raw_bl, Sequence) and not isinstance(raw_bl, (str, bytes)) and len(raw_bl) > 0:
        return [Image.open(io.BytesIO(b)).convert("RGB") for b in raw_bl]
    raw_pl = row.get("image_paths")
    if isinstance(raw_pl, Sequence) and not isinstance(raw_pl, (str, bytes)) and len(raw_pl) > 0:
        return [Image.open(str(p)).convert("RGB") for p in raw_pl]
    return [_open_vision_image(row)]


def _align_teacher_vec_to_opt_keys(
    m: Mapping[str, Any],
    kind: str,
    opt_keys: Sequence[str],
    *,
    is_logits: bool = False,
) -> list[float] | None:
    str_map = {str(k): v for k, v in m.items()}
    low_map = {str(k).strip().lower(): v for k, v in m.items()}
    vals: list[float] = []
    for k in opt_keys:
        raw_v = str_map.get(str(k))
        if raw_v is None and kind == "noul":
            kl = str(k).strip().lower()
            aliases = ("true", "yes", "1") if kl in ("true", "yes", "1") else ("false", "no", "0")
            for al in aliases:
                if al in low_map:
                    raw_v = low_map[al]
                    break
        if raw_v is None:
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
    return vals


def _compute_decision_batch_loss(
    model: nn.Module,
    processor: Any,
    items: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    max_seq_len: int | None = None,
    w_brier: float = 0.5,
    w_rps: float = 0.5,
    kd_beta: float = 0.0,
    kd_tau: float = 1.5,
    use_wclip: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    batch = prepare_eg2_decision_batch(processor, items, max_seq_len=max_seq_len)
    dev_in = move_model_inputs(batch["model_inputs"], device)
    qt = batch["q_types"].to(device=device)

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model(
            mode="decisions",
            model_inputs=dev_in,
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=qt,
        )

    logits = out["logits"]
    opt_mask = out["opt_mask"]
    q_num_opts = out["q_num_opts"]
    max_k = int(logits.shape[1])
    targets = torch.zeros((len(items), max_k), dtype=torch.float32, device=device)
    t_probs_t = torch.zeros((len(items), max_k), dtype=torch.float32, device=device)
    has_tp = torch.zeros((len(items),), dtype=torch.bool, device=device)
    t_logits_t = torch.zeros((len(items), max_k), dtype=torch.float32, device=device)
    has_tl = torch.zeros((len(items),), dtype=torch.bool, device=device)

    opt_keys_batch = batch.get("opt_keys") or [list((it.get("options") or {}).keys()) for it in items]
    for bi, (it, b_keys) in enumerate(zip(items, opt_keys_batch)):
        src_keys = [str(k) for k in (it.get("opt_keys") or list((it.get("options") or {}).keys()))]
        tv_raw = list(it["target"])
        if src_keys and b_keys and len(src_keys) == len(tv_raw) and set(src_keys) == set(b_keys) and src_keys != list(b_keys):
            g_map = {src_keys[j]: float(tv_raw[j]) for j in range(len(src_keys))}
            tv = [g_map[str(k)] for k in b_keys]
        else:
            tv = tv_raw
        targets[bi, : len(tv)] = torch.tensor(tv, dtype=torch.float32, device=device)

        kind_i = str(it.get("kind") or "choice").strip().lower()
        tp_m = it.get("teacher_map")
        if isinstance(tp_m, Mapping):
            tp_vec = _align_teacher_vec_to_opt_keys(tp_m, kind_i, b_keys, is_logits=False)
            if tp_vec is not None:
                t_probs_t[bi, : len(tp_vec)] = torch.tensor(tp_vec, dtype=torch.float32, device=device)
                has_tp[bi] = True
        tl_m = it.get("teacher_logits_map")
        if isinstance(tl_m, Mapping):
            tl_vec = _align_teacher_vec_to_opt_keys(tl_m, kind_i, b_keys, is_logits=True)
            if tl_vec is not None:
                t_logits_t[bi, : len(tl_vec)] = torch.tensor(tl_vec, dtype=torch.float32, device=device)
                has_tl[bi] = True

    if float(kd_beta) > 0.0 and (bool(has_tp.any().item()) or bool(has_tl.any().item())):
        loss, stats = logit_distillation_loss(
            logits,
            targets,
            opt_mask,
            qt,
            q_num_opts,
            teacher_probs=t_probs_t,
            has_teacher_probs=has_tp,
            teacher_logits=t_logits_t,
            has_teacher_logits=has_tl,
            mode="temp_kl",
            alpha_kd=float(kd_beta),
            tau=float(kd_tau),
            use_wclip=bool(use_wclip),
            w_rps=float(w_rps),
            w_brier=float(w_brier),
            reduction="mean",
        )
    else:
        loss, stats = typed_proper_scoring_loss(
            logits,
            targets,
            opt_mask,
            qt,
            q_num_opts,
            w_rps=w_rps,
            w_brier=w_brier,
            reduction="mean",
        )
    out["stats"] = stats
    out["targets"] = targets
    return loss, out


def _compute_contrastive_vision_loss(
    model: nn.Module,
    raw_model: HerbEmbeddingGemma2,
    processor: Any,
    vis_items: Sequence[Mapping[str, Any]],
    out_real: Mapping[str, Any],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Enforce symmetric InfoNCE + Real-vs-Blank/Swapped embedding separation without bridges."""
    # Pair real images against blank (128,128,128) and cyclic swapped controls preserving per-item image count
    blank_items = [{**it, "images": [make_blank_control_image(im) for im in it["images"]]} for it in vis_items]
    n = len(vis_items)
    swap_items = [
        {
            **it,
            "images": [
                vis_items[(i + max(1, n // 2)) % n]["images"][
                    j % max(1, len(vis_items[(i + max(1, n // 2)) % n]["images"]))
                ]
                for j in range(max(1, len(it["images"])))
            ],
        }
        for i, it in enumerate(vis_items)
    ]

    b_blank = prepare_eg2_decision_batch(processor, blank_items)
    b_swap = prepare_eg2_decision_batch(processor, swap_items)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        emb_blank = model(mode="embed", model_inputs=move_model_inputs(b_blank["model_inputs"], device))["pooled_emb"]
        emb_swap = model(mode="embed", model_inputs=move_model_inputs(b_swap["model_inputs"], device))["pooled_emb"]

    emb_real = out_real["pooled_emb"]
    cos_rb = (emb_real * emb_blank).sum(dim=-1)
    cos_rs = (emb_real * emb_swap).sum(dim=-1)
    repulsion_loss = F.relu(cos_rb - 0.70).mean() + F.relu(cos_rs - 0.65).mean()

    # Positive InfoNCE alignment against batch captions when >=2 positive captions exist
    pos_indices = [i for i, it in enumerate(vis_items) if it.get("infonce_caption")]
    infonce_val = 0.0
    if len(pos_indices) >= 2:
        caps = [str(vis_items[i]["infonce_caption"]) for i in pos_indices]
        cap_enc = processor(text=caps, padding=True, return_tensors="pt")
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            cap_emb = model(mode="embed", model_inputs=move_model_inputs(dict(cap_enc), device))["pooled_emb"]
        l_nce, _ = compute_symmetric_infonce_loss(emb_real[pos_indices], cap_emb, raw_model.logit_scale)
        total = l_nce + 0.5 * repulsion_loss
        infonce_val = float(l_nce.detach().item())
    else:
        total = repulsion_loss
    return total, {
        "infonce": infonce_val,
        "cos_rb": float(cos_rb.detach().mean().item()),
        "cos_rs": float(cos_rs.detach().mean().item()),
    }


def _compute_family_invariance_loss(
    model: nn.Module,
    processor: Any,
    fam: Any,
    *,
    device: torch.device,
    max_inv_views: int = 4,
) -> torch.Tensor:
    """Compute invariance + counterfactual flip loss on one failure family."""
    canon = fam.canonical_option_ids
    g_base = canon.index(fam.base_view.gold_id)
    inv_views = list(fam.invariant_views[:max_inv_views])

    all_views = inv_views + list(fam.counterfactual_views[:1])
    req_items = [
        {
            "state": v.state,
            "question": v.question,
            "options": v.ordered_options,
            "kind": v.kind,
        }
        for v in all_views
    ]
    batch = prepare_eg2_decision_batch(processor, req_items, max_seq_len=2048)
    dev_in = move_model_inputs(batch["model_inputs"], device)
    qt = batch["q_types"].to(device=device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model(
            mode="decisions",
            model_inputs=dev_in,
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=qt,
        )

    logits = out["logits"]
    aligned_inv: list[torch.Tensor] = []
    for idx, v in enumerate(inv_views):
        k = len(v.option_ids)
        aligned_inv.append(align_logits_by_choice_ids(logits[idx, :k], v.option_ids, canon))

    cf_pairs: list[tuple[torch.Tensor, int]] = []
    if fam.counterfactual_views:
        cf = fam.counterfactual_views[0]
        c_idx = len(inv_views)
        k = len(cf.option_ids)
        cf_aligned = align_logits_by_choice_ids(logits[c_idx, :k], cf.option_ids, canon)
        cf_pairs.append((cf_aligned, canon.index(cf.gold_id)))

    ld = compute_family_total_loss(
        aligned_inv,
        g_base,
        counterfactual_logits=cf_pairs,
        calibration_mode="nll_brier",
        w_cal=1.0,
        w_brier=0.5,
        is_score=(str(fam.kind).lower() == "score"),
        w_rps=(0.5 if str(fam.kind).lower() == "score" else 0.0),
        w_o4_kl=0.0,
        w_inv=0.75,
        w_cf=1.0,
        w_ref_kl=0.0,
    )
    return ld["loss"]


def compute_box_distill_and_margin_loss(
    student_out: Mapping[str, torch.Tensor],
    teacher_out: Mapping[str, torch.Tensor],
    *,
    present: bool,
    pos_margin: float = 1.0,
    neg_margin: float = -1.5,
    margin_weight: float = 0.50,
) -> dict[str, torch.Tensor]:
    """Arm 2D spatial mask/box grounding distillation + asymmetric confidence margin hinge."""
    s_mask = student_out["mask_logits"].float()
    t_prob = torch.sigmoid(teacher_out["mask_logits"].detach().float())
    if t_prob.shape != s_mask.shape:
        t_prob = F.interpolate(
            t_prob.unsqueeze(0).unsqueeze(0),
            size=s_mask.shape,
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)
    mask_kd = F.binary_cross_entropy_with_logits(s_mask, t_prob)

    s_conf = student_out["conf_logit"].float()
    t_conf = teacher_out["conf_logit"].detach().float()
    conf_kd = F.smooth_l1_loss(s_conf, t_conf, beta=0.25)

    if present:
        box_kd = F.smooth_l1_loss(student_out["box"].float(), teacher_out["box"].detach().float(), beta=0.05)
        margin_loss = F.relu(float(pos_margin) - s_conf)
    else:
        box_kd = s_conf.new_zeros(())
        margin_loss = F.relu(s_conf - float(neg_margin))

    total = mask_kd + box_kd + 0.5 * conf_kd + float(margin_weight) * margin_loss
    return {"loss": total, "mask_kd": mask_kd, "box_kd": box_kd, "conf_kd": conf_kd, "margin": margin_loss}


def collect_task_param_grads(
    loss: torch.Tensor,
    params: Sequence[nn.Parameter],
    *,
    retain_graph: bool = False,
) -> dict[int, torch.Tensor]:
    """Extract compact per-task gradient tensors (BF16 on large weights, FP32 on small tensors)."""
    raw_grads = torch.autograd.grad(
        loss,
        list(params),
        retain_graph=retain_graph,
        allow_unused=True,
    )
    out: dict[int, torch.Tensor] = {}
    for p, g in zip(params, raw_grads):
        if g is None:
            continue
        gd = g.detach()
        out[id(p)] = gd.to(torch.bfloat16) if (gd.is_cuda and gd.numel() > 4096) else gd.float()
    return out


def apply_pcgrad_and_set_grads(
    params: Sequence[nn.Parameter],
    task_grads: Sequence[Mapping[int, torch.Tensor]],
    *,
    shared_param_ids: set[int],
    apply_pcgrad: bool = True,
    rng: random.Random | None = None,
) -> dict[str, int]:
    """Optionally project conflicting task gradients on shared params (Yu et al., 2020) and write `.grad`."""
    p_by_id = {id(p): p for p in params}
    conflicts = 0
    pairs_checked = 0

    if not apply_pcgrad or len(task_grads) < 2:
        accum: dict[int, torch.Tensor] = {}
        for tg in task_grads:
            by_dev: dict[torch.device, list[tuple[torch.Tensor, torch.Tensor]]] = {}
            for pid, g in tg.items():
                gf = g if g.dtype == torch.float32 else g.float()
                if pid not in accum:
                    accum[pid] = gf.clone()
                else:
                    by_dev.setdefault(accum[pid].device, []).append((accum[pid], gf))
            for pairs in by_dev.values():
                if pairs:
                    torch._foreach_add_([d for d, _ in pairs], [s for _, s in pairs])
        for pid, p in p_by_id.items():
            p.grad = accum[pid].to(device=p.device, dtype=p.dtype) if pid in accum else None
        return {"conflicts_resolved": 0, "pairs_checked": 0}

    projected: list[dict[int, torch.Tensor]] = [
        {pid: g.float() for pid, g in tg.items()} for tg in task_grads
    ]
    n_tasks = len(projected)
    order_base = list(range(n_tasks))
    for i in range(n_tasks):
        others = [j for j in order_base if j != i]
        if rng is not None:
            rng.shuffle(others)
        gi = projected[i]
        for j in others:
            gj = projected[j]
            common = [pid for pid in gi if pid in gj and pid in shared_param_ids]
            if not common:
                continue
            pairs_checked += 1
            by_dev_common: dict[torch.device, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
            for pid in common:
                gi_p, gj_p = gi[pid], gj[pid]
                pair_lists = by_dev_common.setdefault(gi_p.device, ([], []))
                pair_lists[0].append(gi_p)
                pair_lists[1].append(gj_p)
            dot = 0.0
            for g1_list, g2_list in by_dev_common.values():
                prods = torch._foreach_mul(g1_list, g2_list)
                dot += float(torch.stack([t.sum() for t in prods]).sum().item())
            if dot < 0.0:
                norm_sq = 0.0
                for _, g2_list in by_dev_common.values():
                    sq = torch._foreach_mul(g2_list, g2_list)
                    norm_sq += float(torch.stack([t.sum() for t in sq]).sum().item())
                if norm_sq > 1e-12:
                    coeff = dot / (norm_sq + 1e-12)
                    for g1_list, g2_list in by_dev_common.values():
                        torch._foreach_add_(g1_list, g2_list, alpha=-coeff)
                    conflicts += 1

    accum = {}
    for tg in projected:
        by_dev_acc: dict[torch.device, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        for pid, g in tg.items():
            if pid not in accum:
                accum[pid] = g.clone()
            else:
                by_dev_acc.setdefault(accum[pid].device, []).append((accum[pid], g))
        for pairs in by_dev_acc.values():
            if pairs:
                torch._foreach_add_([d for d, _ in pairs], [s for _, s in pairs])
    for pid, p in p_by_id.items():
        if pid in accum:
            p.grad = accum[pid].to(device=p.device, dtype=p.dtype)
        else:
            p.grad = None
    return {"conflicts_resolved": conflicts, "pairs_checked": pairs_checked}


# ---------------------------------------------------------------------------
# Fast Offline CPU Smoke Test (All 4 Arms, Real Tiny EmbeddingGemma2Model)
# ---------------------------------------------------------------------------


class _SyntheticMultimodalProcessor:
    """Deterministic minimal HuggingFace-compatible processor for offline CPU smoke tests."""

    def __init__(self, cfg: Any) -> None:
        self.image_token = "<|image|>"
        self.audio_token = "<|audio|>"
        self.boi_token_id = int(cfg.boi_token_id)
        self.eoi_token_id = int(cfg.eoi_token_id)
        self.image_token_id = int(cfg.image_token_id)
        self.boa_token_id = int(cfg.boa_token_id)
        self.eoa_token_id = int(cfg.eoa_token_index)
        self.audio_token_id = int(cfg.audio_token_id)
        self.pad_token_id = int(cfg.text_config.pad_token_id)
        self.v_patch_dim = 16 * 16 * 3
        self.k_pool = int(cfg.vision_config.pooling_kernel_size)
        self.raw_h = 6
        self.raw_w = 6
        self.n_vis_tok = (self.raw_h // self.k_pool) * (self.raw_w // self.k_pool)
        self.aud_feat_dim = int(cfg.audio_config.subsampling_conv_channels[0])
        self.n_aud_tok = 4

    def _encode_str(self, s: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids: list[int] = [2]
        offs: list[tuple[int, int]] = [(0, 0)]
        i = 0
        while i < len(s):
            if s.startswith(self.image_token, i):
                end_i = i + len(self.image_token)
                ids.extend([self.boi_token_id] + [self.image_token_id] * self.n_vis_tok + [self.eoi_token_id])
                offs.extend([(i, end_i)] * (self.n_vis_tok + 2))
                i = end_i
            elif s.startswith(self.audio_token, i):
                end_i = i + len(self.audio_token)
                ids.extend([self.boa_token_id] + [self.audio_token_id] * self.n_aud_tok + [self.eoa_token_id])
                offs.extend([(i, end_i)] * (self.n_aud_tok + 2))
                i = end_i
            else:
                next_media = [p for p in (s.find(self.image_token, i), s.find(self.audio_token, i)) if p != -1]
                j = min([len(s), i + 4, *next_media])
                tok = 10 + (sum(ord(c) for c in s[i:j]) % 200)
                ids.append(tok)
                offs.append((i, j))
                i = j
        ids.append(1)
        offs.append((0, 0))
        return ids, offs

    def __call__(
        self,
        *,
        text: Sequence[str] | str,
        images: Any = None,
        audio: Any = None,
        padding: bool = True,
        return_offsets_mapping: bool = False,
        return_tensors: str = "pt",
    ) -> dict[str, Any]:
        _ = padding, return_tensors
        texts = [text] if isinstance(text, str) else list(text)
        enc = [self._encode_str(t) for t in texts]
        max_l = max(len(ids) for ids, _ in enc)
        out_ids = torch.full((len(texts), max_l), self.pad_token_id, dtype=torch.long)
        out_mask = torch.zeros((len(texts), max_l), dtype=torch.long)
        out_offs: list[list[tuple[int, int]]] = []
        for bi, (ids, offs) in enumerate(enc):
            out_ids[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            out_mask[bi, : len(ids)] = 1
            out_offs.append(offs + [(0, 0)] * (max_l - len(ids)))

        res: dict[str, Any] = {"input_ids": out_ids, "attention_mask": out_mask}
        if return_offsets_mapping:
            res["offset_mapping"] = out_offs

        if images is not None:
            flat_imgs = [im for sub in images for im in (sub if isinstance(sub, (list, tuple)) else [sub])]
            if flat_imgs:
                n_img = len(flat_imgs)
                n_patches = self.raw_h * self.raw_w
                pix = torch.randn((n_img, n_patches, self.v_patch_dim), dtype=torch.float32) * 0.1
                # Deterministic grid colors so Real vs Blank differs cleanly in smoke
                for idx, im in enumerate(flat_imgs):
                    arr = np.asarray(im, dtype=np.float32).mean() / 255.0
                    pix[idx] += float(arr)
                coords = [[x, y] for y in range(self.raw_h) for x in range(self.raw_w)]
                pos = torch.tensor(coords, dtype=torch.long).unsqueeze(0).expand(n_img, -1, -1).clone()
                res["pixel_values"] = pix
                res["image_position_ids"] = pos

        if audio is not None:
            auds = [audio] if isinstance(audio, np.ndarray) else list(audio)
            n_aud = len(auds)
            mel_t = 16
            feats = torch.zeros((n_aud, mel_t, self.aud_feat_dim), dtype=torch.float32)
            for idx, w in enumerate(auds):
                feats[idx] += float(np.abs(w).mean())
            res["input_features"] = feats
            res["input_features_mask"] = torch.ones((n_aud, mel_t), dtype=torch.bool)
        return res


def _build_tiny_eg2_config():
    from transformers.models.embedding_gemma2.configuration_embedding_gemma2 import EmbeddingGemma2Config

    return EmbeddingGemma2Config(
        vocab_size=300000,
        text_config={
            "vocab_size": 300000,
            "hidden_size": 32,
            "embedding_dim": 48,
            "hidden_size_per_layer_input": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 6,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "sliding_window": 32,
            "max_position_embeddings": 4096,
            "layer_types": [
                "sliding_attention", "sliding_attention", "full_attention",
                "sliding_attention", "sliding_attention", "full_attention",
            ],
            "per_layer_config": {
                "02": {"head_dim": 16, "num_key_value_heads": 1},
                "05": {"head_dim": 16, "num_key_value_heads": 1},
            },
            "pad_token_id": 0,
            "bos_token_id": 2,
            "eos_token_id": 1,
        },
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "global_head_dim": 16,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "default_output_length": 4,
            "position_embedding_size": 128,
            "standardize": False,
        },
        audio_config={
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "output_proj_dims": 32,
            "conv_kernel_size": 5,
            "subsampling_conv_channels": [8, 4],
            "attention_chunk_size": 12,
            "attention_context_left": 13,
            "attention_context_right": 0,
        },
    )


def run_synthetic_smoke(arm: str = "full_unified", *, steps: int = 3) -> dict[str, Any]:
    """Run an offline CPU end-to-end synthetic training + eval smoke check for ``arm``."""
    from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import EmbeddingGemma2Model
    from train_omni_v3_stage3_box import compute_stage3_box_loss

    torch.manual_seed(42)
    rng = random.Random(42)
    hf_cfg = _build_tiny_eg2_config()
    backbone = EmbeddingGemma2Model(hf_cfg)
    proc = _SyntheticMultimodalProcessor(hf_cfg)
    cfg = HerbEmbeddingGemma2Config.from_backbone_config(
        hf_cfg,
        head_width=32,
        sab_heads=2,
        sab_ffn=64,
        box_head_dim=32,
        scalar_mix_stride=2,
    )
    model = HerbEmbeddingGemma2(backbone, cfg)
    counts = configure_trainable_arm(model, arm)
    pgs = build_eg2_param_groups(model, lr_trunk=1e-3, lr_towers=1e-3, lr_head=5e-3)
    opt = torch.optim.AdamW(pgs)

    img_r = Image.new("RGB", (96, 96), (220, 40, 40))
    img_g = Image.new("RGB", (96, 96), (40, 200, 50))
    wav = np.sin(2.0 * math.pi * 440.0 * np.arange(1600) / 16000.0).astype(np.float32)

    text_batch = [
        {"state": {"paid": True}, "question": "Is paid?", "options": {"false": "No", "true": "Yes"}, "kind": "noul", "target": [0.0, 1.0]},
        {"state": {"tier": "high"}, "question": "Pick tier?", "options": {"low": "Low", "high": "High"}, "kind": "choice", "target": [0.0, 1.0]},
    ]
    vis_batch = [
        {"state": "Photo", "question": "Color?", "options": {"red": "Red", "green": "Green"}, "kind": "choice", "target": [1.0, 0.0], "images": [img_r], "infonce_caption": "Red square"},
        {"state": "Photo", "question": "Color?", "options": {"red": "Red", "green": "Green"}, "kind": "choice", "target": [0.0, 1.0], "images": [img_g], "infonce_caption": "Green square"},
    ]
    aud_batch = [
        {"state": "Tone", "question": "Bursts?", "options": {"1": "One", "2": "Two"}, "kind": "choice", "target": [1.0, 0.0], "audio": wav, "images": [img_r]},
    ]
    raw_ff = [
        {"family_id": "f1", "slice": "router", "split": "train", "kind": "choice", "view_type": "base", "state": {"ok": 1}, "question": "Pick", "options": {"A": "Alpha", "B": "Beta"}, "slot_to_choice_id": {"A": "c0", "B": "c1"}, "gold_id": "c0"},
        {"family_id": "f1", "slice": "router", "split": "train", "kind": "choice", "view_type": "shuffle_1", "state": {"ok": 1}, "question": "Pick", "options": {"A": "Beta", "B": "Alpha"}, "slot_to_choice_id": {"A": "c1", "B": "c0"}, "gold_id": "c0"},
        {"family_id": "f1", "slice": "router", "split": "train", "kind": "choice", "view_type": "counterfactual", "state": {"ok": 0}, "question": "Pick", "options": {"A": "Alpha", "B": "Beta"}, "slot_to_choice_id": {"A": "c0", "B": "c1"}, "gold_id": "c1"},
    ]
    fam = group_rows_into_families(raw_ff, allowed_splits=("train",))[0]

    losses: list[float] = []
    dev = torch.device("cpu")
    model.train()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        lt, _ = _compute_decision_batch_loss(model, proc, text_batch, device=dev)
        lv, out_v = _compute_decision_batch_loss(model, proc, vis_batch, device=dev)
        la, _ = _compute_decision_batch_loss(model, proc, aud_batch, device=dev)
        box_in = prepare_eg2_box_input(proc, scene_image=img_r, exemplar_image=img_g, instructions="Locate target")
        box_out = model(
            mode="box",
            model_inputs=box_in["model_inputs"],
            scene_image_idx=box_in["scene_image_idx"],
            ref_image_indices=box_in["ref_image_indices"],
            question_span=box_in["question_span"],
        )
        lb = compute_stage3_box_loss(box_out, [0.2, 0.2, 0.6, 0.6], present=True, step=step)["loss"]
        total = lt + lv + la + 0.5 * lb

        if arm in {"full_unified_contrastive"}:
            lc, _ = _compute_contrastive_vision_loss(model, model, proc, vis_batch, out_v, device=dev)
            lf = _compute_family_invariance_loss(model, proc, fam, device=dev)
            total = total + 0.25 * lc + 0.5 * lf
        elif arm == "full_unified_32k":
            needle_items = make_disjoint_needle_batch(rng, target_tokens=256)
            ln, _ = _compute_decision_batch_loss(model, proc, needle_items, device=dev, max_seq_len=512)
            total = total + ln
        elif arm == "stage2_1_grounding_distill":
            import copy as _copy
            teacher_m = _copy.deepcopy(model).eval()
            for tp in teacher_m.parameters():
                tp.requires_grad_(False)
            with torch.no_grad():
                t_out = teacher_m(
                    mode="box",
                    model_inputs=box_in["model_inputs"],
                    scene_image_idx=box_in["scene_image_idx"],
                    ref_image_indices=box_in["ref_image_indices"],
                    question_span=box_in["question_span"],
                )
            kd = compute_box_distill_and_margin_loss(box_out, t_out, present=True)["loss"]
            lf = _compute_family_invariance_loss(model, proc, fam, device=dev)
            total = total + 0.75 * kd + 0.5 * lf

        if arm == "stage2_1_pcgrad_contrastive":
            trainable = [p for p in model.parameters() if p.requires_grad]
            shared_ids = {
                id(p) for n, p in model.named_parameters()
                if p.requires_grad and not n.startswith(("head.", "box_head.", "logit_scale"))
            }
            lc, _ = _compute_contrastive_vision_loss(model, model, proc, vis_batch, out_v, device=dev)
            lf = _compute_family_invariance_loss(model, proc, fam, device=dev)
            t_grads = [
                collect_task_param_grads(lt, trainable),
                collect_task_param_grads(lv, trainable, retain_graph=True),
                collect_task_param_grads(0.35 * lc, trainable),
                collect_task_param_grads(la, trainable),
                collect_task_param_grads(0.5 * lb, trainable),
                collect_task_param_grads(0.5 * lf, trainable),
            ]
            apply_pcgrad_and_set_grads(trainable, t_grads, shared_param_ids=shared_ids, apply_pcgrad=True, rng=rng)
            total = total + 0.35 * lc + 0.5 * lf
        else:
            total.backward()
        opt.step()
        losses.append(float(total.detach().item()))

    needle_eval = eval_eg2_needle_32k(model, proc, device=dev, long_tokens=256)
    return {
        "arm": arm,
        "counts": counts,
        "loss_start": round(losses[0], 4),
        "loss_end": round(losses[-1], 4),
        "needle_acc_middle": needle_eval["middle"]["acc"],
    }


def _train_and_certify(args: argparse.Namespace) -> int:
    fw_probe, fw_registries = build_mandatory_holdout_probe_from_args(args)
    _apply_spark_triton_guard()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_dist = world_size > 1
    if is_dist:
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    rank = dist.get_rank() if is_dist else 0

    seed = int(args.seed) + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    from transformers import AutoModel, AutoProcessor
    from bench_diagnostic2_1q_vs_4q_needle import make_filler_tokens
    from train_omni_v3_stage3_box import compute_stage3_box_loss, sample_real_or_procedural_box_pair

    t0 = time.time()
    out_dir = Path(args.out_dir).expanduser()
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[eg2-omni] arm={args.arm} world_size={world_size} model={args.model_path} out={out_dir}", flush=True)

    load_src = args.resume_from if args.resume_from is not None else args.init_ckpt
    bb_dtype = torch.bfloat16 if args.arm == "head_only" else torch.float32
    if load_src is not None:
        raw_model, proc = load_eg2_checkpoint(
            Path(load_src).expanduser(),
            fallback_backbone_path=str(args.model_path),
            dtype=bb_dtype,
            device=device,
        )
        if args.grad_checkpoint and args.arm != "head_only" and hasattr(raw_model.backbone, "gradient_checkpointing_enable"):
            raw_model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        proc = AutoProcessor.from_pretrained(str(args.model_path))
        backbone = AutoModel.from_pretrained(str(args.model_path), dtype=bb_dtype).to(device)
        if args.grad_checkpoint and args.arm != "head_only" and hasattr(backbone, "gradient_checkpointing_enable"):
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        cfg = HerbEmbeddingGemma2Config.from_backbone_config(
            backbone.config,
            backbone_name_or_path=str(args.model_path),
            scalar_mix_stride=int(args.scalar_mix_stride),
        )
        raw_model = HerbEmbeddingGemma2(backbone, cfg).to(device)

    needle_filler_density = max(
        0.5,
        float(len(proc(text=[make_filler_tokens(200)], padding=False)["input_ids"][0])) / 200.0,
    )
    raw_model.head.float()
    if raw_model.box_head is not None:
        raw_model.box_head.float()
    counts = configure_trainable_arm(raw_model, args.arm)
    if bool(getattr(args, "freeze_box_and_audio", False)):
        for n, p in raw_model.named_parameters():
            if n.startswith("box_head.") or "audio_tower." in n or "embed_audio." in n:
                p.requires_grad_(False)
        counts = {
            "total_params": int(sum(p.numel() for p in raw_model.parameters())),
            "trainable_params": int(sum(p.numel() for p in raw_model.parameters() if p.requires_grad)),
        }

    teacher_model: HerbEmbeddingGemma2 | None = None
    if args.arm == "stage2_1_grounding_distill":
        if args.teacher_ckpt is None:
            raise ValueError("--teacher-ckpt is required for stage2_1_grounding_distill")
        t_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        teacher_model, _ = load_eg2_checkpoint(
            Path(args.teacher_ckpt).expanduser(),
            fallback_backbone_path=str(args.model_path),
            dtype=t_dtype,
            device=device,
        )
        teacher_model.eval()
        for tp in teacher_model.parameters():
            tp.requires_grad_(False)

    if is_dist:
        for p in raw_model.parameters():
            dist.broadcast(p.data, src=0)

    pools = load_multimodal_pools(
        Path(args.data_root).expanduser(),
        max_text_rows=int(args.max_text_rows),
        max_vision_per_bucket=int(args.max_vision_per_bucket),
        seed=int(args.seed),
        qwen4_vqa_parquets=[Path(p).expanduser() for p in (getattr(args, "qwen4_vqa_parquet", []) or [])],
        qwen4_text_parquets=[Path(p).expanduser() for p in (getattr(args, "qwen4_text_parquet", []) or [])],
        disagreement_policy=str(getattr(args, "kd_disagreement_policy", "wclip")),
        min_valid_mass=float(getattr(args, "kd_min_valid_mass", 0.95)),
        blocked_eval_index=fw_probe,
        blocked_ids=getattr(args, "blocked_id", None),
        blocked_hashes=getattr(args, "blocked_hash", None),
    )
    if rank == 0:
        print(
            f"[eg2-omni] Loaded pools: text={len(pools['text'])} fam={len(pools['families'])} "
            f"vis={len(pools['vision'])} aud={len(pools['audio'])} box={len(pools['box_present'])}+{len(pools['box_absent'])} | {counts}",
            flush=True,
        )

    pgs = build_eg2_param_groups(
        raw_model,
        lr_trunk=float(args.lr_trunk),
        lr_towers=float(args.lr_towers),
        lr_head=float(args.lr_head),
        weight_decay=float(args.weight_decay),
    )
    optimizer = torch.optim.AdamW(pgs)
    sched = WSDScheduleConfig(schedule_type="cosine", warmup_frac=0.06, min_lr_ratio=0.10)

    model: nn.Module = raw_model
    rng = random.Random(seed + 1009)
    all_trainable = [p for p in raw_model.parameters() if p.requires_grad]
    shared_param_ids = {
        id(p) for n, p in raw_model.named_parameters()
        if p.requires_grad and not n.startswith(("head.", "box_head.", "logit_scale"))
    }
    start_step = 1
    if args.resume_from is not None:
        st_path = Path(args.resume_from).expanduser() / "trainer_state.pt"
        if st_path.is_file():
            st = torch.load(st_path, map_location="cpu", weights_only=False)
            optimizer.load_state_dict(st["optimizer"])
            start_step = int(st["step"]) + 1
            if "py_rng" in st:
                rng.setstate(st["py_rng"])
            if "np_rng" in st:
                np.random.set_state(st["np_rng"])
            if "torch_rng" in st:
                torch.set_rng_state(st["torch_rng"])
            if rank == 0:
                print(f"[eg2-omni] Resumed trainer_state from step {start_step - 1} -> next step {start_step}", flush=True)

    last_losses: dict[str, float] = {}
    model.train()
    for step in range(start_step, int(args.steps) + 1):
        mult = sched.multiplier(step - 1, int(args.steps))
        for g in optimizer.param_groups:
            g["lr"] = float(g["base_lr"]) * mult

        optimizer.zero_grad(set_to_none=True)
        use_pcgrad_collect = args.arm == "stage2_1_pcgrad_contrastive"
        task_grads: list[dict[int, torch.Tensor]] = []

        # 1. Text core batch
        txt_items = [rng.choice(pools["text"]) for _ in range(int(args.batch_text))]
        loss_txt, out_txt = _compute_decision_batch_loss(
            model,
            proc,
            txt_items,
            device=device,
            max_seq_len=2048,
            kd_beta=float(getattr(args, "kd_beta", 0.0)),
            kd_tau=float(getattr(args, "kd_tau", 1.5)),
            use_wclip=bool(getattr(args, "wclip", True)),
        )
        if use_pcgrad_collect:
            task_grads.append(collect_task_param_grads(loss_txt, all_trainable))
        else:
            loss_txt.backward()

        # 2. Vision batch (single + multi-image VQA + optional Qwen4 KD + contrastive real/blank/swap + InfoNCE)
        vis_raw = [rng.choice(pools["vision"]) for _ in range(int(args.batch_vision))]
        vis_items = [{**r, "images": _open_vision_images(r)} for r in vis_raw]
        loss_vis, out_vis = _compute_decision_batch_loss(
            model,
            proc,
            vis_items,
            device=device,
            max_seq_len=2048,
            kd_beta=float(getattr(args, "kd_beta", 0.0)),
            kd_tau=float(getattr(args, "kd_tau", 1.5)),
            use_wclip=bool(getattr(args, "wclip", True)),
        )
        vis_extras: dict[str, float] = {}
        if args.arm in {"full_unified_contrastive", "stage2_1_pcgrad_contrastive"}:
            l_con, vis_extras = _compute_contrastive_vision_loss(
                model, raw_model, proc, vis_items, out_vis, device=device
            )
            if use_pcgrad_collect:
                task_grads.append(collect_task_param_grads(loss_vis, all_trainable, retain_graph=True))
                task_grads.append(collect_task_param_grads(float(args.contrastive_weight) * l_con, all_trainable))
            else:
                (loss_vis + float(args.contrastive_weight) * l_con).backward()
        else:
            if use_pcgrad_collect:
                task_grads.append(collect_task_param_grads(loss_vis, all_trainable))
            else:
                loss_vis.backward()

        # 3. Audio / AV batch (single item safely supports optional image + wav)
        import soundfile as sf

        aud_r = rng.choice(pools["audio"])
        wav, _sr = sf.read(str(aud_r["audio_path"]), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        aud_item: dict[str, Any] = {
            "state": aud_r["state"],
            "question": aud_r["question"],
            "options": aud_r["options"],
            "kind": aud_r["kind"],
            "target": aud_r["target"],
            "audio": wav,
        }
        if aud_r.get("image_path"):
            aud_item["images"] = [Image.open(str(aud_r["image_path"])).convert("RGB")]
        loss_aud, out_aud = _compute_decision_batch_loss(model, proc, [aud_item], device=device, max_seq_len=2048)
        if use_pcgrad_collect:
            task_grads.append(collect_task_param_grads(0.5 * loss_aud, all_trainable))
        else:
            (0.5 * loss_aud).backward()

        # 4. Box grounding pair (75% real photographic, 25% procedural shelf/clutter; ~65% present, ~35% absent)
        bsamp = sample_real_or_procedural_box_pair(
            rng,
            absent_prob=0.35,
            real_present_pool=pools["box_present"],
            real_absent_pool=pools["box_absent"],
            real_box_prob=0.75,
        )
        use_pres = bool(bsamp["present"])
        box_in = prepare_eg2_box_input(
            proc,
            scene_image=bsamp["scene"],
            exemplar_image=bsamp["exemplar"],
            instructions="Locate the matching exemplar object in the target scene.",
        )
        box_dev_in = move_model_inputs(box_in["model_inputs"], device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            box_out = model(
                mode="box",
                model_inputs=box_dev_in,
                scene_image_idx=box_in["scene_image_idx"],
                ref_image_indices=box_in["ref_image_indices"],
                question_span=box_in["question_span"],
            )
        loss_box = compute_stage3_box_loss(box_out, bsamp.get("gt_box"), present=use_pres, step=step)["loss"]
        box_total = float(args.box_weight) * loss_box

        extra_log = ""
        if args.arm == "stage2_1_grounding_distill" and teacher_model is not None:
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                t_box_out = teacher_model(
                    mode="box",
                    model_inputs=box_dev_in,
                    scene_image_idx=box_in["scene_image_idx"],
                    ref_image_indices=box_in["ref_image_indices"],
                    question_span=box_in["question_span"],
                )
            kd = compute_box_distill_and_margin_loss(
                box_out,
                t_box_out,
                present=use_pres,
                pos_margin=float(args.pos_conf_margin),
                neg_margin=float(args.neg_conf_margin),
                margin_weight=float(args.distill_margin_weight),
            )
            box_total = box_total + float(args.distill_weight) * kd["loss"]
            extra_log += f" kd={kd['loss'].item():.4f} margin={kd['margin'].item():.4f}"

        if use_pcgrad_collect:
            task_grads.append(collect_task_param_grads(box_total, all_trainable))
        else:
            box_total.backward()

        # 5. Arm-specific microsteps (Arm 3 / 2C / 2D Invariance/CF or Arm 4 16K-32K needle)
        if args.arm in {"full_unified_contrastive", "stage2_1_pcgrad_contrastive", "stage2_1_grounding_distill"}:
            fam = rng.choice(pools["families"])
            loss_fam = _compute_family_invariance_loss(model, proc, fam, device=device)
            if use_pcgrad_collect:
                task_grads.append(collect_task_param_grads(float(args.invariance_weight) * loss_fam, all_trainable))
            else:
                (float(args.invariance_weight) * loss_fam).backward()
            extra_log += f" inv={loss_fam.item():.4f} cos_rb={vis_extras.get('cos_rb', 0):.3f}"
        elif args.arm == "full_unified_32k":
            n_toks = rng.randint(int(args.needle_min_tokens), int(args.needle_max_tokens))
            n_items = make_disjoint_needle_batch(
                rng,
                target_tokens=n_toks,
                filler_tokens_per_unit=needle_filler_density,
            )
            loss_n, _ = _compute_decision_batch_loss(model, proc, n_items, device=device, max_seq_len=32768)
            (float(args.needle_weight) * loss_n).backward()
            extra_log += f" needle({n_toks})={loss_n.item():.4f}"

        if int(getattr(args, "add_needle_every", 0)) > 0 and args.arm != "full_unified_32k" and step % int(args.add_needle_every) == 0:
            n_toks = rng.randint(int(args.needle_min_tokens), int(args.needle_max_tokens))
            n_items = make_disjoint_needle_batch(
                rng,
                target_tokens=n_toks,
                filler_tokens_per_unit=needle_filler_density,
            )
            loss_n, _ = _compute_decision_batch_loss(model, proc, n_items, device=device, max_seq_len=32768)
            (float(args.needle_weight) * loss_n).backward()
            extra_log += f" needle({n_toks})={loss_n.item():.4f}"

        if use_pcgrad_collect:
            pcg_stats = apply_pcgrad_and_set_grads(
                all_trainable,
                task_grads,
                shared_param_ids=shared_param_ids,
                apply_pcgrad=bool(args.pcgrad),
                rng=rng,
            )
            extra_log += f" pcgrad={int(bool(args.pcgrad))} conflicts={pcg_stats['conflicts_resolved']}/{pcg_stats['pairs_checked']}"

        if is_dist:
            for p in all_trainable:
                if p.grad is None:
                    p.grad = torch.zeros_like(p.data)
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad.div_(float(world_size))

        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        optimizer.step()

        last_losses = {
            "txt": round(float(loss_txt.detach().item()), 4),
            "vis": round(float(loss_vis.detach().item()), 4),
            "aud": round(float(loss_aud.detach().item()), 4),
            "box": round(float(loss_box.detach().item()), 4),
        }
        if rank == 0 and (step == start_step or step % int(args.log_every) == 0 or step == int(args.steps)):
            print(
                f"[{args.arm}] step {step}/{args.steps} lr={optimizer.param_groups[0]['lr']:.2e} "
                f"txt={last_losses['txt']:.4f} vis={last_losses['vis']:.4f} aud={last_losses['aud']:.4f} box={last_losses['box']:.4f}{extra_log}",
                flush=True,
            )
        if int(args.save_every) > 0 and step % int(args.save_every) == 0 and step < int(args.steps):
            if rank == 0:
                step_dir = out_dir / f"ckpt_step_{step}"
                save_eg2_checkpoint(raw_model, step_dir, extra_meta={"arm": args.arm, "step": int(step)})
                torch.save(
                    {
                        "step": int(step),
                        "arm": str(args.arm),
                        "optimizer": optimizer.state_dict(),
                        "py_rng": rng.getstate(),
                        "np_rng": np.random.get_state(),
                        "torch_rng": torch.get_rng_state(),
                    },
                    step_dir / "trainer_state.pt",
                )
                print(f"[eg2-omni] Saved resumable checkpoint -> {step_dir}", flush=True)
            if is_dist:
                dist.barrier()

    if is_dist:
        dist.barrier()

    optimizer.zero_grad(set_to_none=True)
    del optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if rank == 0:
        save_eg2_checkpoint(raw_model, out_dir / "checkpoint", extra_meta={"arm": args.arm, "steps": int(args.steps)})
        eval_report: dict[str, Any] = {
            "arm": args.arm,
            "start_step": int(start_step),
            "steps": int(args.steps),
            "counts": counts,
            "last_losses": last_losses,
            "train_sec": round(time.time() - t0, 2),
        }
        if bool(args.end_cert):
            # End-of-arm comprehensive certification
            raw_model.eval()
            eval_report["vision"] = eval_eg2_vision_real_blank_swapped(
                raw_model,
                proc,
                device=device,
                include_ood_hf=bool(args.eval_ood_hf),
                ood_max_per_bench=int(args.ood_max_per_bench),
            )
            if args.audio_eval_dir is not None and Path(args.audio_eval_dir).exists():
                eval_report["audio_sealed"] = eval_eg2_audio_sealed(
                    raw_model, proc, Path(args.audio_eval_dir), device=device
                )
            if args.box_eval_manifest is not None and Path(args.box_eval_manifest).is_file():
                eval_report["box_sealed_150"] = eval_eg2_box_sealed(
                    raw_model, proc, Path(args.box_eval_manifest), device=device
                )
            if args.invariance_eval_manifest is not None and Path(args.invariance_eval_manifest).is_file():
                eval_report["invariance_gate_v1"] = eval_eg2_invariance_gate(
                    raw_model, proc, Path(args.invariance_eval_manifest), device=device
                )
            eval_report["needle_32k"] = eval_eg2_needle_32k(
                raw_model, proc, device=device, long_tokens=int(args.eval_needle_tokens)
            )
            eval_report["latency_ms"] = eval_eg2_latency_ms(
                raw_model, proc, device=device, seq_lengths=(256, 2048, 8192)
            )
        else:
            eval_report["end_cert_skipped"] = True
        (out_dir / "eval_summary.json").write_text(json.dumps(eval_report, indent=2) + "\n", encoding="utf-8")
        print(f"[eg2-omni] DONE {args.arm} in {time.time() - t0:.1f}s -> {out_dir / 'eval_summary.json'}", flush=True)

    if is_dist:
        dist.destroy_process_group()
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Herb-EmbeddingGemma2 True-Unified Omni Ablation Trainer")
    p.add_argument("--smoke-synthetic", action="store_true", help="Run fast offline CPU synthetic smoke test")
    p.add_argument("--arm", choices=ARMS, default="full_unified")
    p.add_argument("--model-path", type=str, default=DEFAULT_EG2_MODEL_ID)
    p.add_argument("--data-root", type=Path, default=Path("/dev/shm/eg2_omni/data_packs"))
    p.add_argument("--out-dir", type=Path, default=Path("~/bucket/research/embeddinggemma2_omni_v1/full_unified"))
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch-text", type=int, default=4)
    p.add_argument("--batch-vision", type=int, default=4)
    p.add_argument("--max-text-rows", type=int, default=24000)
    p.add_argument("--max-vision-per-bucket", type=int, default=8000)
    p.add_argument("--lr-trunk", type=float, default=1.5e-5)
    p.add_argument("--lr-towers", type=float, default=5.0e-6)
    p.add_argument("--lr-head", type=float, default=5.0e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--scalar-mix-stride", type=int, default=2)
    p.add_argument("--box-weight", type=float, default=0.5)
    p.add_argument("--contrastive-weight", type=float, default=0.35)
    p.add_argument("--invariance-weight", type=float, default=0.50)
    p.add_argument("--needle-weight", type=float, default=0.75)
    p.add_argument("--add-needle-every", type=int, default=0, help="Optional long-context needle cadence for multimodal+32K Stage 2.2")
    p.add_argument("--needle-min-tokens", type=int, default=16384)
    p.add_argument("--needle-max-tokens", type=int, default=28000)
    p.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=20261202)
    # Sealed eval paths
    p.add_argument("--audio-eval-dir", type=Path, default=Path("/dev/shm/eg2_omni/eval_harness/audio_decision_sealed_v1"))
    p.add_argument("--box-eval-manifest", type=Path, default=Path("/dev/shm/eg2_omni/eval_harness/multi_image_box_sealed_v1/manifest_sealed_v1.jsonl"))
    p.add_argument("--invariance-eval-manifest", type=Path, default=Path("/dev/shm/eg2_omni/eval_harness/eval_invariance_gate_v1/calibration_split.jsonl"))
    p.add_argument("--eval-ood-hf", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--ood-max-per-bench", type=int, default=100)
    p.add_argument("--eval-needle-tokens", type=int, default=32768)
    # Stage 2.1 checkpointing, teacher distillation, and PCGrad controls
    p.add_argument("--init-ckpt", type=Path, default=None)
    p.add_argument("--teacher-ckpt", type=Path, default=None)
    p.add_argument("--resume-from", type=Path, default=None)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--pcgrad", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--distill-weight", type=float, default=0.75)
    p.add_argument("--distill-margin-weight", type=float, default=0.50)
    p.add_argument("--pos-conf-margin", type=float, default=1.0)
    p.add_argument("--neg-conf-margin", type=float, default=-1.5)
    p.add_argument("--end-cert", action=argparse.BooleanOptionalAction, default=True)
    # Qwen4 50K VQA + multi-image KD extensions
    p.add_argument("--qwen4-vqa-parquet", type=Path, action="append", default=[], help="Optional Qwen4 VQA/multi-image KD Parquet path/glob.")
    p.add_argument("--qwen4-text-parquet", type=Path, action="append", default=[], help="Optional Qwen4 text KD Parquet path/glob.")
    p.add_argument("--kd-beta", type=float, default=0.0, help="Born-Again KL blend weight on teacher soft targets (0 = hard targets only).")
    p.add_argument("--kd-tau", type=float, default=1.6, help="Temperature for Born-Again KL over VQA/text teacher logits.")
    p.add_argument("--wclip", action=argparse.BooleanOptionalAction, default=True, help="Enable W-Clip protection when teacher disagrees with gold.")
    p.add_argument("--kd-disagreement-policy", default="wclip", choices=("wclip", "keep_all", "require_agree", "gold_fallback"))
    p.add_argument("--kd-min-valid-mass", type=float, default=0.95)
    p.add_argument("--freeze-box-and-audio", action=argparse.BooleanOptionalAction, default=False, help="Freeze box_head and audio tower during VQA KD pass.")
    p.add_argument("--dry-run-config", action="store_true", help="Audit Qwen4 VQA/text KD compatibility and print baseline preservation summary without GPU training.")
    add_holdout_firewall_args(p, default_cert_manifests=DEFAULT_EG2_VQA_CERT_MANIFEST_PATHS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.smoke_synthetic:
        res = run_synthetic_smoke(arm=args.arm, steps=3)
        print(json.dumps(res, indent=2))
        return 0

    if args.preflight_audit:
        fw_probe, fw_registries = build_mandatory_holdout_probe_from_args(args)
        unprotected = bool(args.allow_unprotected_no_firewall)
        max_vis = int(args.max_vision_per_bucket) * 4 if int(args.max_vision_per_bucket) > 0 else 0
        vqa_stats: dict[str, Any] | None = None
        txt_stats: dict[str, Any] | None = None
        input_files: list[str] = []
        gate_failures: list[str] = []

        if args.qwen4_vqa_parquet:
            vqa_items, vqa_stats = load_qwen4_vqa_vision_items(
                args.qwen4_vqa_parquet,
                disagreement_policy=args.kd_disagreement_policy,
                min_valid_mass=args.kd_min_valid_mass,
                max_rows=max_vis,
                seed=int(args.seed),
                blocked_eval_index=fw_probe,
                blocked_ids=args.blocked_id,
                blocked_hashes=args.blocked_hash,
            )
            input_files.extend(vqa_stats["files"])
            if not vqa_items:
                gate_failures.append("zero_qwen4_vqa_rows_survived_exclusion")

        if args.qwen4_text_parquet:
            txt_items, txt_stats = load_qwen4_text_kd_items(
                args.qwen4_text_parquet,
                disagreement_policy=args.kd_disagreement_policy,
                min_valid_mass=args.kd_min_valid_mass,
                max_rows=int(args.max_text_rows),
                seed=int(args.seed),
                blocked_eval_index=fw_probe,
                blocked_ids=args.blocked_id,
                blocked_hashes=args.blocked_hash,
            )
            input_files.extend(txt_stats["files"])
            if not txt_items:
                gate_failures.append("zero_qwen4_text_rows_survived_exclusion")

        if not args.qwen4_vqa_parquet and not args.qwen4_text_parquet:
            if not unprotected:
                data_root = Path(args.data_root).expanduser()
                vis_dirs = [d for d in (data_root / "real_vision_vqa_ocr_v1", data_root / "omniv3_vision_wave2", data_root / "omniv3_vision_wave3") if d.exists()]
                if not vis_dirs and not (data_root / "herb_380m_v3_pack").exists():
                    raise FileNotFoundError(
                        f"Preflight requires --qwen4-vqa-parquet / --qwen4-text-parquet or existing packs under {data_root}"
                    )
                req = [data_root / "herb_380m_v3_pack", data_root / "failure_family_no_teacher_v1", data_root / "audio_decision_v1", data_root / "real_box_grounding_v1", *vis_dirs]
                verify_pack_firewalls(req)
            else:
                gate_failures.append("missing_preflight_input_parquets")

        report = build_preflight_audit_report(
            entry_point="scripts/train_embeddinggemma2_omni.py",
            input_files=input_files,
            firewall_registries=fw_registries,
            stream_audits={"qwen4_vqa": vqa_stats, "qwen4_text": txt_stats},
            allow_unprotected_no_firewall=unprotected,
            gate_failure_reasons=gate_failures,
            extra={
                "arm": args.arm,
                "kd_beta": float(args.kd_beta),
                "kd_tau": float(args.kd_tau),
                "wclip": bool(args.wclip),
                "freeze_box_and_audio": bool(args.freeze_box_and_audio),
                "arm2g_baselines": ARM2G_OMNI_BASELINES,
                "qwen4_vqa_audit": vqa_stats,
                "qwen4_text_audit": txt_stats,
            },
        )
        print(json.dumps(report, indent=2))
        return 0 if report["gate_pass"] else 2

    if args.dry_run_config:
        specs = resolve_configured_holdout_specs(args)
        if has_explicit_holdout_override(args):
            fw_probe, fw_registries = build_mandatory_holdout_probe_from_args(args)
        else:
            fw_probe = None
            fw_registries = {
                "status": "dry_run_default_holdouts_skipped_use_preflight_audit",
                "configured_paths": {k: str(v) for k, v in specs.items()},
            }

        max_vis = int(args.max_vision_per_bucket) * 4 if int(args.max_vision_per_bucket) > 0 else 0
        vqa_stats = (
            load_qwen4_kd_parquet_rows(
                args.qwen4_vqa_parquet,
                modality="vision",
                disagreement_policy=args.kd_disagreement_policy,
                min_valid_mass=args.kd_min_valid_mass,
                max_rows=max_vis,
                seed=int(args.seed),
                blocked_eval_index=fw_probe,
                blocked_ids=args.blocked_id,
                blocked_hashes=args.blocked_hash,
            )[1]
            if args.qwen4_vqa_parquet
            else None
        )
        txt_stats = (
            load_qwen4_kd_parquet_rows(
                args.qwen4_text_parquet,
                modality="text",
                disagreement_policy=args.kd_disagreement_policy,
                min_valid_mass=args.kd_min_valid_mass,
                max_rows=int(args.max_text_rows),
                seed=int(args.seed),
                blocked_eval_index=fw_probe,
                blocked_ids=args.blocked_id,
                blocked_hashes=args.blocked_hash,
            )[1]
            if args.qwen4_text_parquet
            else None
        )
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "arm": args.arm,
                    "kd_beta": float(args.kd_beta),
                    "kd_tau": float(args.kd_tau),
                    "wclip": bool(args.wclip),
                    "freeze_box_and_audio": bool(args.freeze_box_and_audio),
                    "arm2g_baselines": ARM2G_OMNI_BASELINES,
                    "firewall_registries": fw_registries,
                    "qwen4_vqa_audit": vqa_stats,
                    "qwen4_text_audit": txt_stats,
                },
                indent=2,
            )
        )
        return 0
    return _train_and_certify(args)


if __name__ == "__main__":
    raise SystemExit(main())
