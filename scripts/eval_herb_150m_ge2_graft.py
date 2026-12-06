#!/usr/bin/env python3
"""Comprehensive Held-Out Evaluation, Modality Calibration & Pure-Text Bit-Invariance Certifier.

Evaluates a unified ``Herb150mGe2Graft`` checkpoint (single ``config.json`` + ``model.safetensors``)
across all 5 required gates:
  1. Pure-text ``fixed-1k`` (``1,000`` rows) bit-invariance vs independent unwrapped ``Herb-150M v1.1.4``
     (``max_abs_diff == 0.000000`` on raw logits, calibrated logits, and probs) + co-batched pure-text
     interleaved with vision/audio invariance (``0.000000``).
  2. Single-image Photo Box Localization (``real_box_cert_v2`` ``160+320``) with disjoint-dev
     ``dev_cal_v2`` (``120+30``, ``seed=20261209``) Platt & ``tau_dev_0fp`` transfer.
  3. Multi-image Cross-Reference Localization (``multi_image_box_cert_v2`` ``200+200``) + Combined Box.
  4. Audio Decision Sealed (``audio_decision_sealed_v1`` ``240`` items).
  5. Real-World VQA Paired Real/Blank/Swap (``realworld_multimodal_v2`` ``160`` items).

Optionally fits ``vision_cal_{a,b}`` and ``audio_cal_{a,b}`` on held-aside dev slices BEFORE scoring
held-out decision benchmarks while strictly asserting pure-text ``cal_a/cal_b`` remain untouched.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import hmac
import io
import json
import math
import os
import platform
import random
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel, AutoProcessor, AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_realworld_multimodal_v2 import load_realworld_v2_as_ood_items  # noqa: E402
from diag_eg2_stage2_ab import fit_dev_and_transfer_to_sealed  # noqa: E402
from eval_cert_v2_eg2 import (  # noqa: E402
    _augment_transfer_cp95,
    _resolve_case_image,
    score_box_records_at_threshold,
)
from eval_cert_v2_prod_baseline import summarize_box_eval_outputs, summarize_realworld_v2_report  # noqa: E402
from eval_omni_realworld_demo import evaluate_realworld_demo  # noqa: E402
from testforge.core.types import KIND_TO_TYPE_ID  # noqa: E402
from testforge.eval.multi_image_box_bench import (  # noqa: E402
    compute_box_iou,
    generate_multi_image_box_suite,
    point_in_box,
)
from testforge.eval.vision_ood_gate import VisionOODItem, make_blank_control_image  # noqa: E402
from testforge.modeling.herb_150m_ge2_graft import (  # noqa: E402
    Herb150mGe2Graft,
    ordered_option_pairs,
)
from testforge.modeling.heads import HybridSetAttentionHead  # noqa: E402
from testforge.training.qwen4_kd_recipe import _maybe_json_mapping, qwen4_kd_row_to_vision_record  # noqa: E402
from train_herb_150m_ge2_graft import (  # noqa: E402
    _checkpoint_binding_digests,
    _decode_pil_images,
    _tokenize_decision_sequence,
    compute_split_receipt_sha256,
    partition_photo_box_train_dev_disjoint,
    verify_checkpoint_photo_box_split_receipt,
    verify_photo_split_disjointness,
)


def _load_independent_herb150m_ref(
    herb150m_dir: Path,
    *,
    device: torch.device,
) -> tuple[Any, HybridSetAttentionHead, torch.Tensor, torch.Tensor]:
    """Load unwrapped ``Herb-150M`` trunk, FP32 ``HybridSetAttentionHead``, and ``cal_a/b`` from disk."""
    bb = AutoModel.from_pretrained(str(herb150m_dir), trust_remote_code=True, dtype=torch.bfloat16).to(device).eval()
    dec_cfg = json.loads((herb150m_dir / "decision_config.json").read_text(encoding="utf-8"))
    tc = bb.config
    head = HybridSetAttentionHead(
        hidden_size=int(getattr(tc, "hidden_size", 768)),
        num_layers=int(getattr(tc, "num_hidden_layers", 24)),
        width=int(dec_cfg.get("head_width", 384)),
        sab_heads=int(dec_cfg.get("sab_heads", 6)),
        sab_ffn=int(dec_cfg.get("sab_ffn", 768)),
        scalar_mix_stride=int(dec_cfg.get("scalar_mix_stride", 2)),
        use_scalar_mix=bool(dec_cfg.get("use_scalar_mix", True)),
        per_type_scalar_mix=bool(dec_cfg.get("per_type_scalar_mix", True)),
        init_scale=float(dec_cfg.get("init_scale", 1.0)),
    )
    raw_head = load_file(str(herb150m_dir / "joint_head.safetensors"), device="cpu")
    clean_head = {k[len("head.") :] if k.startswith("head.") else k: v for k, v in raw_head.items()}
    head.load_state_dict(clean_head, strict=True)
    head = head.to(device=device, dtype=torch.float32).eval()
    cal_a = torch.tensor(dec_cfg["cal_a"], device=device, dtype=torch.float32)
    cal_b = torch.tensor(dec_cfg["cal_b"], device=device, dtype=torch.float32)
    return bb, head, cal_a, cal_b


@torch.inference_mode()
def _score_unwrapped_ref(
    bb: Any,
    head: HybridSetAttentionHead,
    cal_a: torch.Tensor,
    cal_b: torch.Tensor,
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    question_span: tuple[int, int],
    option_spans: Sequence[tuple[int, int]],
    q_type: int,
    scalar_mix_stride: int = 2,
) -> dict[str, torch.Tensor]:
    """Run independent unwrapped ``Herb-150M`` trunk + FP32 head + ``cal_a/b``."""
    out = bb(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
    hs_tuple = out.hidden_states
    qt = torch.tensor([q_type], dtype=torch.long, device=input_ids.device)
    if head.scalar_mix is not None:
        captured = {int(i): hs_tuple[int(i) + 1] for i in head.scalar_mix.selected_indices}
        if not getattr(head.scalar_mix, "per_type", False):
            seq_h = head.scalar_mix(captured).float()[0]
        else:
            seq_h = head.scalar_mix(captured, q_types=qt).float()[0]
    else:
        seq_h = out.last_hidden_state.float()[0]

    q_vec = head.span_pool.pool_spans(seq_h, [question_span], role="question")[0].unsqueeze(0)
    k = len(option_spans)
    o_vecs = head.span_pool.pool_spans(seq_h, list(option_spans), role="option").unsqueeze(0)
    opt_mask = torch.ones((1, k), dtype=torch.bool, device=input_ids.device)
    qn = torch.tensor([k], dtype=torch.long, device=input_ids.device)

    raw_logits = head.score_pooled(q_vec, o_vecs, opt_mask, qt, qn)
    k_clamp = qn.float().clamp_min(2.0)
    log_t = (cal_a[qt] + cal_b[qt] * torch.log(k_clamp / 2.0)).clamp(-2.5, 2.5)
    cal_logits = raw_logits.float() / torch.exp(log_t).view(-1, 1)
    probs = F.softmax(cal_logits, dim=-1)
    return {"raw_logits": raw_logits, "calibrated_logits": cal_logits, "probs": probs}


@torch.inference_mode()
def _score_unwrapped_ref_batch(
    bb: Any,
    head: HybridSetAttentionHead,
    cal_a: torch.Tensor,
    cal_b: torch.Tensor,
    items: Sequence[Mapping[str, Any]],
    *,
    pad_token_id: int = 0,
) -> dict[str, torch.Tensor]:
    """Run independent unwrapped ``Herb-150M`` trunk + FP32 head on padded batch ``items``."""
    dev = next(head.parameters()).device
    lens = [int(it["input_ids"].shape[-1]) for it in items]
    max_l = max(lens)
    bsz = len(items)
    ids_b = torch.full((bsz, max_l), int(pad_token_id), dtype=torch.long, device=dev)
    mask_b = torch.zeros((bsz, max_l), dtype=torch.long, device=dev)
    for bi, it in enumerate(items):
        l_i = lens[bi]
        t_id = it["input_ids"][0] if it["input_ids"].ndim == 2 else it["input_ids"]
        ids_b[bi, :l_i] = t_id.to(device=dev)
        am = it.get("attention_mask")
        if am is not None:
            am_1d = am[0] if am.ndim == 2 else am
            mask_b[bi, :l_i] = am_1d.to(device=dev)
        else:
            mask_b[bi, :l_i] = 1

    out = bb(input_ids=ids_b, attention_mask=mask_b, output_hidden_states=True)
    hs_tuple = out.hidden_states
    qt = torch.tensor([int(it["q_type"]) for it in items], dtype=torch.long, device=dev)
    if head.scalar_mix is not None:
        captured = {int(i): hs_tuple[int(i) + 1] for i in head.scalar_mix.selected_indices}
        if not getattr(head.scalar_mix, "per_type", False):
            mixed = head.scalar_mix(captured).float()
            seq_for_q = [mixed[bi] for bi in range(bsz)]
        else:
            seq_for_q = []
            for bi in range(bsz):
                row_cap = {idx: t[bi : bi + 1] for idx, t in captured.items()}
                seq_for_q.append(head.scalar_mix(row_cap, q_types=qt[bi : bi + 1]).float()[0])
    else:
        lf = out.last_hidden_state.float()
        seq_for_q = [lf[bi] for bi in range(bsz)]

    h_dim = int(seq_for_q[0].shape[-1])
    max_k = max(len(it["option_spans"]) for it in items)
    q_vecs = torch.zeros((bsz, h_dim), dtype=torch.float32, device=dev)
    o_vecs = torch.zeros((bsz, max_k, h_dim), dtype=torch.float32, device=dev)
    opt_mask = torch.zeros((bsz, max_k), dtype=torch.bool, device=dev)
    q_num_opts = torch.zeros((bsz,), dtype=torch.long, device=dev)
    for bi, it in enumerate(items):
        q_vecs[bi] = head.span_pool.pool_spans(seq_for_q[bi], [it["question_span"]], role="question")[0]
        o_s = list(it["option_spans"])
        k_i = len(o_s)
        q_num_opts[bi] = k_i
        o_vecs[bi, :k_i] = head.span_pool.pool_spans(seq_for_q[bi], o_s, role="option")
        opt_mask[bi, :k_i] = True

    raw_logits = head.score_pooled(q_vecs, o_vecs, opt_mask, qt, q_num_opts)
    k_clamp = q_num_opts.float().clamp_min(2.0)
    log_t = (cal_a[qt] + cal_b[qt] * torch.log(k_clamp / 2.0)).clamp(-2.5, 2.5)
    cal_logits = (raw_logits.float() / torch.exp(log_t).view(-1, 1)).masked_fill(~opt_mask, -1e9)
    probs = F.softmax(cal_logits, dim=-1) * opt_mask.float()
    return {"raw_logits": raw_logits, "calibrated_logits": cal_logits, "probs": probs, "opt_mask": opt_mask}


PINNED_MANIFEST_SPECS_PATH = _REPO_ROOT / "configs" / "herb_150m_ge2_graft_pinned_manifests_v1.json"


def _load_pinned_panel_manifest_specs() -> dict[str, dict[str, Any]]:
    if not PINNED_MANIFEST_SPECS_PATH.is_file():
        raise FileNotFoundError(f"Missing pinned panel manifest specs config: {PINNED_MANIFEST_SPECS_PATH}")
    raw = json.loads(PINNED_MANIFEST_SPECS_PATH.read_text(encoding="utf-8"))
    panels = raw.get("panels")
    if not isinstance(panels, Mapping) or not panels:
        raise ValueError(f"Invalid pinned panel manifest specs in {PINNED_MANIFEST_SPECS_PATH}")
    return {str(k): dict(v) for k, v in panels.items() if isinstance(v, Mapping)}


DEFAULT_PINNED_PANEL_MANIFEST_SPECS: dict[str, dict[str, Any]] = _load_pinned_panel_manifest_specs()


def _case_ids_sha256(case_ids: Sequence[str]) -> str:
    canonical = json.dumps(sorted(str(x) for x in case_ids), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _sha256_file_if_present(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def resolve_panel_media_path(
    raw_p: Any,
    rel_p: Any,
    base_dir: Path | None,
    *,
    fallback_subdir: str = "images",
) -> Path | None:
    """Unified canonical media path resolver shared across audit and all evaluators."""
    cands: list[Path] = []
    if base_dir is not None and rel_p is not None and str(rel_p).strip():
        cands.append(base_dir / str(rel_p).strip())
    if raw_p is not None and str(raw_p).strip():
        p = Path(str(raw_p).strip())
        if base_dir is not None and not p.is_absolute():
            cands.append(base_dir / p)
        cands.append(p)
        if base_dir is not None:
            cands.append(base_dir / fallback_subdir / p.name)
    for cand in cands:
        if cand.is_file():
            return cand
    return None


def _load_and_hash_media_bytes(path: Path | None) -> tuple[bytes | None, str | None]:
    if path is None or not path.is_file():
        return None, None
    try:
        raw = path.read_bytes()
    except OSError:
        return None, None
    return raw, hashlib.sha256(raw).hexdigest()


def extract_declared_image_spec(row: Mapping[str, Any]) -> tuple[bool, Any, Any]:
    """Return ``(has_declared_image, raw_path, rel_path)`` distinguishing intentional no-image rows."""
    raw_im = row.get("image_path") or row.get("image")
    rel_im = row.get("image_rel") or row.get("image_relpath")
    if (not raw_im or not str(raw_im).strip()) and isinstance(row.get("images"), Sequence) and not isinstance(
        row.get("images"), (str, bytes)
    ):
        imgs_seq = [x for x in row["images"] if x is not None and str(x).strip()]
        if imgs_seq:
            raw_im = imgs_seq[0]
    has_decl = bool(
        (raw_im is not None and str(raw_im).strip())
        or (rel_im is not None and str(rel_im).strip())
    )
    return has_decl, (raw_im if (raw_im is not None and str(raw_im).strip()) else None), (
        rel_im if (rel_im is not None and str(rel_im).strip()) else None
    )


def extract_declared_audio_spec(row: Mapping[str, Any]) -> tuple[bool, Any, Any]:
    """Return ``(has_declared_audio, raw_path, rel_path)`` for audio manifests."""
    raw_aud = row.get("audio_path") or row.get("audio")
    rel_aud = row.get("audio_rel") or row.get("audio_relpath")
    has_decl = bool(
        (raw_aud is not None and str(raw_aud).strip())
        or (rel_aud is not None and str(rel_aud).strip())
    )
    return has_decl, (raw_aud if (raw_aud is not None and str(raw_aud).strip()) else None), (
        rel_aud if (rel_aud is not None and str(rel_aud).strip()) else None
    )


def _resolve_panel_media_file(raw_p: Any, rel_p: Any, base_dir: Path | None, *, fallback_subdir: str = "images") -> Path | None:
    return resolve_panel_media_path(raw_p, rel_p, base_dir, fallback_subdir=fallback_subdir)


def compute_panel_content_identity_sha256(
    panel_name: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    base_dir: Path | None = None,
    processed_media_hashes: Mapping[str, Mapping[str, str | None]] | None = None,
    require_on_disk_media: bool = False,
) -> tuple[str, list[str]]:
    """Compute canonical content-identity SHA-256 binding IDs, labels/boxes, prompts, and media digests.

    When ``require_on_disk_media=True`` (used by all runtime evaluators), media hashes
    MUST come from the actual processed/on-disk bytes and NEVER fall back to
    manifest-declared hashes when bytes are absent or unreadable.
    Returns ``(content_identity_sha256, media_integrity_errors)``.
    """
    canonical_recs: list[tuple[str, dict[str, Any]]] = []
    media_errors: list[str] = []
    proc_map = processed_media_hashes or {}

    for i, r in enumerate(rows):
        rid = str(r.get("case_id") or r.get("item_id") or r.get("id") or f"{panel_name}_{i}").strip()
        proc_row = proc_map.get(rid) or {}
        if panel_name == "fixed1k":
            rec = {
                "id": rid,
                "family": r.get("family"),
                "state": r.get("state"),
                "questions": r.get("questions"),
                "expected": r.get("expected"),
            }
        elif panel_name in ("real_box_cert_v2", "multi_image_box_cert_v2"):
            sc_disk_sha = proc_row.get("scene_sha256")
            if sc_disk_sha is None and not proc_row:
                sc_p = resolve_panel_media_path(r.get("scene_path"), r.get("scene_rel"), base_dir, fallback_subdir="images")
                sc_disk_sha = _sha256_file_if_present(sc_p)
            ex_disk_sha = proc_row.get("exemplar_sha256")
            if ex_disk_sha is None and not proc_row:
                ex_p = resolve_panel_media_path(r.get("exemplar_path"), r.get("exemplar_rel"), base_dir, fallback_subdir="images")
                ex_disk_sha = _sha256_file_if_present(ex_p)
            sc_decl_sha = str(r.get("scene_raw_sha256") or "")
            ex_decl_sha = str(r.get("exemplar_raw_sha256") or "")
            if sc_disk_sha and sc_decl_sha and not hmac.compare_digest(sc_disk_sha, sc_decl_sha):
                media_errors.append(f"{rid}:scene_media_sha256_mismatch")
            if ex_disk_sha and ex_decl_sha and not hmac.compare_digest(ex_disk_sha, ex_decl_sha):
                media_errors.append(f"{rid}:exemplar_media_sha256_mismatch")
            if require_on_disk_media:
                if not sc_disk_sha:
                    media_errors.append(f"{rid}:missing_or_unreadable_scene_media")
                if not ex_disk_sha:
                    media_errors.append(f"{rid}:missing_or_unreadable_exemplar_media")
                sc_final = sc_disk_sha or "__MISSING_PROCESSED_MEDIA__"
                ex_final = ex_disk_sha or "__MISSING_PROCESSED_MEDIA__"
            else:
                sc_final = sc_disk_sha or sc_decl_sha
                ex_final = ex_disk_sha or ex_decl_sha
            rec = {
                "id": rid,
                "present": bool(r.get("present")),
                "gt_box": [round(float(x), 6) for x in r["gt_box"]] if r.get("gt_box") is not None else None,
                "instructions": r.get("instructions") or r.get("question"),
                "state": r.get("state"),
                "scene_rel": str(r.get("scene_rel") or ("images/" + Path(str(r.get("scene_path") or "")).name)),
                "exemplar_rel": str(r.get("exemplar_rel") or ("images/" + Path(str(r.get("exemplar_path") or "")).name)),
                "scene_sha256": sc_final,
                "exemplar_sha256": ex_final,
            }
        elif panel_name == "audio_decision_sealed_v1":
            has_decl_aud, raw_aud, rel_aud = extract_declared_audio_spec(r)
            aud_disk_sha = proc_row.get("audio_sha256")
            if aud_disk_sha is None and not proc_row and has_decl_aud:
                aud_p = resolve_panel_media_path(raw_aud, rel_aud, base_dir, fallback_subdir="wavs")
                aud_disk_sha = _sha256_file_if_present(aud_p)
            aud_decl_sha = str(r.get("audio_sha256") or "")
            if aud_disk_sha and aud_decl_sha and not hmac.compare_digest(aud_disk_sha, aud_decl_sha):
                media_errors.append(f"{rid}:audio_media_sha256_mismatch")
            if require_on_disk_media and (not has_decl_aud or not aud_disk_sha):
                media_errors.append(f"{rid}:missing_or_unreadable_audio")
                aud_final = "__MISSING_PROCESSED_MEDIA__"
            else:
                aud_final = aud_disk_sha or ("" if require_on_disk_media else aud_decl_sha)

            has_decl_img, raw_im, rel_im = extract_declared_image_spec(r)
            im_decl_sha = str(r.get("image_raw_sha256") or "") or None
            if not has_decl_img:
                im_rel_out: str | None = None
                im_final: str | None = None
            else:
                im_rel_out = str(rel_im or raw_im)
                im_disk_sha = proc_row.get("image_sha256")
                if im_disk_sha is None and not proc_row:
                    im_p = resolve_panel_media_path(raw_im, rel_im, base_dir, fallback_subdir="images")
                    im_disk_sha = _sha256_file_if_present(im_p)
                if im_disk_sha and im_decl_sha and not hmac.compare_digest(im_disk_sha, im_decl_sha):
                    media_errors.append(f"{rid}:audio_image_media_sha256_mismatch")
                if require_on_disk_media:
                    if not im_disk_sha:
                        media_errors.append(f"{rid}:missing_or_unreadable_declared_image")
                        im_final = "__MISSING_PROCESSED_MEDIA__"
                    else:
                        im_final = im_disk_sha
                else:
                    im_final = im_disk_sha or im_decl_sha

            opts = json.loads(r["options_json"]) if isinstance(r.get("options_json"), str) else (r.get("options_json") or r.get("options"))
            rec = {
                "id": rid,
                "family": r.get("family"),
                "task_type": r.get("task_type"),
                "question": r.get("question"),
                "options": opts,
                "gold_key": str(r.get("gold_key")),
                "gold_idx": int(r["gold_idx"]) if r.get("gold_idx") is not None else None,
                "audio_rel": str(rel_aud or raw_aud or ""),
                "image_rel": im_rel_out,
                "audio_sha256": aud_final,
                "image_sha256": im_final,
            }
        elif panel_name == "realworld_multimodal_v2":
            im_disk_sha = proc_row.get("image_sha256")
            if im_disk_sha is None and not proc_row:
                im_p = resolve_panel_media_path(r.get("image_path"), r.get("image_rel"), base_dir, fallback_subdir="images")
                im_disk_sha = _sha256_file_if_present(im_p)
            im_decl_sha = str(r.get("image_raw_sha256") or "")
            if im_disk_sha and im_decl_sha and not hmac.compare_digest(im_disk_sha, im_decl_sha):
                media_errors.append(f"{rid}:image_media_sha256_mismatch")
            if require_on_disk_media:
                if not im_disk_sha:
                    media_errors.append(f"{rid}:missing_or_unreadable_declared_image")
                im_final_rw = im_disk_sha or "__MISSING_PROCESSED_MEDIA__"
            else:
                im_final_rw = im_disk_sha or im_decl_sha
            rec = {
                "id": rid,
                "benchmark": r.get("benchmark"),
                "subtask": r.get("subtask"),
                "kind": r.get("kind"),
                "state": r.get("state"),
                "question": r.get("question"),
                "options": r.get("options"),
                "option_keys": r.get("option_keys"),
                "gold_label": r.get("gold_label"),
                "image_rel": str(r.get("image_rel") or ("images/" + Path(str(r.get("image_path") or "")).name)),
                "image_sha256": im_final_rw,
            }
        else:
            rec = {"id": rid, **{str(k): v for k, v in r.items()}}
        canonical_recs.append((rid, rec))

    canonical_recs.sort(key=lambda kv: kv[0])
    digest = hashlib.sha256(
        json.dumps([kv[1] for kv in canonical_recs], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return digest, media_errors


def audit_panel_manifest_coverage(
    evaluated_ids: Sequence[str],
    *,
    expected_ids: Sequence[str],
    panel_name: str,
    manifest_path: Path | None = None,
    content_identity_sha256: str | None = None,
    manifest_file_sha256: str | None = None,
    pinned_spec: Mapping[str, Any] | None = None,
    media_integrity_errors: Sequence[str] = (),
    missing_declared_media_count: int = 0,
) -> dict[str, Any]:
    """Audit evaluated IDs and immutable manifest identity digests against pinned production specs."""
    exp_list = [str(x).strip() for x in expected_ids if str(x).strip()]
    eval_list = [str(x).strip() for x in evaluated_ids if str(x).strip()]
    exp_set = set(exp_list)
    eval_set = set(eval_list)
    dup_eval = len(eval_list) - len(eval_set)
    dup_exp = len(exp_list) - len(exp_set)
    missing = sorted(exp_set - eval_set)
    extra = sorted(eval_set - exp_set)
    exp_sha = _case_ids_sha256(exp_list)
    eval_sha = _case_ids_sha256(eval_list)
    file_sha = manifest_file_sha256 if manifest_file_sha256 is not None else _sha256_file_if_present(manifest_path)

    missing_media_n = int(missing_declared_media_count)
    complete = bool(
        len(exp_list) > 0
        and len(eval_list) == len(exp_list)
        and dup_eval == 0
        and dup_exp == 0
        and not missing
        and not extra
        and missing_media_n == 0
        and hmac.compare_digest(exp_sha, eval_sha)
    )

    spec = pinned_spec if pinned_spec is not None else DEFAULT_PINNED_PANEL_MANIFEST_SPECS.get(panel_name)
    pinned_ids_sha = str(spec.get("expected_case_ids_sha256") or "") if isinstance(spec, Mapping) else ""
    pinned_content_sha = str(spec.get("expected_content_identity_sha256") or "") if isinstance(spec, Mapping) else ""
    pinned_file_sha = str(spec.get("expected_manifest_file_sha256") or "") if isinstance(spec, Mapping) else ""

    has_immutable_spec = len(pinned_ids_sha) == 64 and len(pinned_content_sha) == 64
    ids_match_pinned = has_immutable_spec and hmac.compare_digest(eval_sha, pinned_ids_sha)
    content_match_pinned = (
        has_immutable_spec
        and content_identity_sha256 is not None
        and len(content_identity_sha256) == 64
        and hmac.compare_digest(content_identity_sha256, pinned_content_sha)
    )
    file_match_pinned = (
        True
        if not pinned_file_sha
        else (file_sha is not None and len(file_sha) == 64 and hmac.compare_digest(file_sha, pinned_file_sha))
    )

    m_errs = list(media_integrity_errors)
    if missing_media_n > 0:
        pinned_identity_verified = False
        coverage_scope = "missing_declared_media"
    elif m_errs:
        pinned_identity_verified = False
        coverage_scope = "counterfeit_on_disk_media_mismatch"
    elif complete and has_immutable_spec and ids_match_pinned and content_match_pinned and file_match_pinned:
        pinned_identity_verified = True
        coverage_scope = "pinned_immutable_manifest_verified"
    elif complete:
        pinned_identity_verified = False
        coverage_scope = "coverage_against_supplied_manifest_only"
    else:
        pinned_identity_verified = False
        coverage_scope = "incomplete_against_supplied_manifest"

    return {
        "panel_name": panel_name,
        "manifest_path": str(manifest_path) if manifest_path is not None else None,
        "manifest_file_sha256": file_sha,
        "content_identity_sha256": content_identity_sha256,
        "expected_count": len(exp_list),
        "evaluated_count": len(eval_list),
        "unique_evaluated_count": len(eval_set),
        "duplicate_count": dup_eval,
        "missing_count": len(missing),
        "extra_count": len(extra),
        "missing_declared_media_count": missing_media_n,
        "missing_sample": missing[:10],
        "extra_sample": extra[:10],
        "expected_case_ids_sha256": exp_sha,
        "evaluated_case_ids_sha256": eval_sha,
        "coverage_complete": complete,
        "pinned_identity_verified": pinned_identity_verified,
        "coverage_scope": coverage_scope,
        "media_integrity_errors": m_errs[:10],
    }


DEFAULT_CALIBRATION_EXPECTED_COUNTS: dict[str, tuple[int, int]] = {
    "photo_box_dev": (120, 80),
    "dev_cal_v2": (120, 30),
}


def expected_synthetic_dev_calibration_spec(
    *,
    n_present: int = 120,
    n_absent: int = 30,
    split: str = "dev_cal_v2",
) -> tuple[list[str], int, int]:
    """Freeze deterministic synthetic calibration IDs and class counts before media generation."""
    exp_pos = int(n_present)
    exp_neg = int(n_absent)
    total = max(0, exp_pos) + max(0, exp_neg)
    return [f"mib_{split}_{idx:04d}" for idx in range(total)], exp_pos, exp_neg


def _record_calibration_fields_finite(rec: Mapping[str, Any]) -> bool:
    for key, min_v, max_v in (
        ("conf_logit", -1e6, 1e6),
        ("confidence", 0.0, 1.0),
    ):
        val = rec.get(key)
        if val is None or isinstance(val, bool):
            return False
        try:
            fv = float(val)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(fv) or fv < min_v or fv > max_v:
            return False
    if "present" not in rec or rec.get("present") is None:
        return False
    if "iou" in rec and rec.get("iou") is not None:
        try:
            if not math.isfinite(float(rec["iou"])):
                return False
        except (TypeError, ValueError):
            return False
    return True


def audit_calibration_completeness(
    panel_name: str,
    *,
    expected_selected_ids: Sequence[str],
    expected_pos_count: int,
    expected_neg_count: int,
    evaluated_records: Sequence[Mapping[str, Any]],
    undecodable_ids: Sequence[str] = (),
    missing_declared_media_count: int = 0,
    scorer_non_finite_count: int = 0,
) -> dict[str, Any]:
    """Audit pre-media selected calibration IDs and class counts against scored records before threshold fitting."""
    exp_ids_list = [str(x).strip() for x in expected_selected_ids if str(x).strip()]
    exp_ids_set = set(exp_ids_list)
    exp_dup = len(exp_ids_list) - len(exp_ids_set)
    exp_pos = int(expected_pos_count)
    exp_neg = int(expected_neg_count)

    valid_eval_ids: list[str] = []
    seen_pos: dict[str, bool] = {}
    class_conflict_ids: list[str] = []
    non_finite_ids: list[str] = []
    record_non_finite_count = 0

    for rec in evaluated_records:
        cid = str(rec.get("case_id") or "").strip()
        if not cid or not _record_calibration_fields_finite(rec):
            record_non_finite_count += 1
            if cid:
                non_finite_ids.append(cid)
            continue
        pres = bool(rec.get("present"))
        if cid in seen_pos and seen_pos[cid] != pres:
            class_conflict_ids.append(cid)
        seen_pos.setdefault(cid, pres)
        valid_eval_ids.append(cid)

    eval_unique_ids = sorted(seen_pos.keys())
    eval_set = set(eval_unique_ids)
    dup_count = len(valid_eval_ids) - len(eval_set)
    pos_count = sum(1 for cid in eval_unique_ids if seen_pos[cid])
    neg_count = sum(1 for cid in eval_unique_ids if not seen_pos[cid])
    missing_ids = sorted(exp_ids_set - eval_set)
    extra_ids = sorted(eval_set - exp_ids_set)

    undec_clean = sorted({str(x).strip() for x in undecodable_ids if str(x).strip()})
    total_undecodable_count = len(undec_clean) + int(missing_declared_media_count)
    total_non_finite_count = max(int(scorer_non_finite_count), record_non_finite_count)

    exp_sha = _case_ids_sha256(exp_ids_list)
    eval_sha = _case_ids_sha256(eval_unique_ids)

    completeness_ok = bool(
        exp_pos > 0
        and exp_neg > 0
        and exp_dup == 0
        and len(exp_ids_list) == (exp_pos + exp_neg)
        and dup_count == 0
        and not class_conflict_ids
        and eval_set == exp_ids_set
        and pos_count == exp_pos
        and neg_count == exp_neg
        and not missing_ids
        and not extra_ids
        and total_undecodable_count == 0
        and total_non_finite_count == 0
        and hmac.compare_digest(exp_sha, eval_sha)
    )
    return {
        "panel_name": panel_name,
        "selected_case_ids": exp_ids_list,
        "expected_selected_case_ids": exp_ids_list,
        "expected_selected_ids_sha256": exp_sha,
        "expected_count": len(exp_ids_list),
        "expected_pos_count": exp_pos,
        "expected_neg_count": exp_neg,
        "evaluated_unique_ids": eval_unique_ids,
        "evaluated_ids_sha256": eval_sha,
        "evaluated_count": len(valid_eval_ids),
        "evaluated_unique_count": len(eval_unique_ids),
        "pos_count": pos_count,
        "neg_count": neg_count,
        "evaluated_pos": pos_count,
        "evaluated_neg": neg_count,
        "missing_ids": missing_ids,
        "extra_ids": extra_ids,
        "duplicate_count": dup_count,
        "expected_duplicate_count": exp_dup,
        "class_conflict_ids": sorted(set(class_conflict_ids)),
        "undecodable_ids": undec_clean,
        "undecodable_count": total_undecodable_count,
        "non_finite_ids": sorted(set(non_finite_ids)),
        "non_finite_count": total_non_finite_count,
        "completeness_ok": completeness_ok,
        "fit_aborted_incomplete_calibration": not completeness_ok,
    }


def evaluate_synthetic_dev_transfer(
    *,
    dev_recs: Sequence[Mapping[str, Any]],
    target_recs: Sequence[Mapping[str, Any]],
    expected_selected_ids: Sequence[str] | None = None,
    expected_pos_count: int = 120,
    expected_neg_count: int = 30,
    dev_meta: Mapping[str, Any] | None = None,
    split: str = "dev_cal_v2",
) -> dict[str, Any]:
    """Verify synthetic calibration dev completeness BEFORE fitting threshold transfers."""
    if expected_selected_ids is None:
        exp_ids, exp_pos, exp_neg = expected_synthetic_dev_calibration_spec(
            n_present=expected_pos_count, n_absent=expected_neg_count, split=split
        )
    else:
        exp_ids = list(expected_selected_ids)
        exp_pos = int(expected_pos_count)
        exp_neg = int(expected_neg_count)

    cov_meta = (dev_meta or {}).get("manifest_coverage") if isinstance(dev_meta, Mapping) else None
    miss_media = max(
        int((dev_meta or {}).get("missing_declared_media_count", 0)),
        int((cov_meta or {}).get("missing_declared_media_count", 0)),
    )
    non_fin = int((dev_meta or {}).get("non_finite_count", 0))
    completeness = audit_calibration_completeness(
        "dev_cal_v2",
        expected_selected_ids=exp_ids,
        expected_pos_count=exp_pos,
        expected_neg_count=exp_neg,
        evaluated_records=dev_recs,
        missing_declared_media_count=miss_media,
        scorer_non_finite_count=non_fin,
    )
    if not completeness["completeness_ok"]:
        return {
            "fit_aborted_incomplete_calibration": True,
            "completeness_ok": False,
            "calibration_completeness": completeness,
            "dev_split_n": {"present": completeness["pos_count"], "absent": completeness["neg_count"]},
            "platt_params_fit_on_dev": None,
            "sealed_zero_leak_transfer": {
                "tau_dev_0fp_frozen": {
                    "threshold_logit": None,
                    "gated_acc50": None,
                    "absent_fp_count": None,
                    "absent_fp_rate": None,
                    "absent_fp_cp95_upper": None,
                    "pos_abstain_rate": None,
                }
            },
        }
    xfer = _augment_transfer_cp95(target_recs, fit_dev_and_transfer_to_sealed(dev_recs, target_recs))
    xfer["fit_aborted_incomplete_calibration"] = False
    xfer["completeness_ok"] = True
    xfer["calibration_completeness"] = completeness
    return xfer


def verify_safetensors_inventory(ckpt_dir: Path) -> dict[str, Any]:
    sf_path = ckpt_dir / "model.safetensors"
    cfg_path = ckpt_dir / "config.json"
    cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    with safe_open(str(sf_path), framework="pt") as fh:
        keys = list(fh.keys())
    counts = collections.Counter(k.split(".")[0] for k in keys)
    required = ["backbone", "gemma4_vision", "gemma4_audio", "vision_proj", "audio_proj", "box_head", "modality_cal", "head"]
    if bool(cfg_raw.get("has_mm_head")):
        required.append("mm_head")
    missing = [p for p in required if counts.get(p, 0) == 0]
    return {
        "single_safetensors_file": str(sf_path),
        "size_mb": round(sf_path.stat().st_size / (1024 * 1024), 2),
        "total_tensors": len(keys),
        "prefix_counts": dict(sorted(counts.items())),
        "missing_required_prefixes": missing,
        "has_mm_head": bool(cfg_raw.get("has_mm_head")),
        "inventory_ok": len(missing) == 0,
    }


@torch.inference_mode()
def verify_fixed1k_pure_text_invariance(
    graft: Herb150mGe2Graft,
    tokenizer: Any,
    *,
    herb150m_dir: Path,
    fixed1k_path: Path,
    device: torch.device,
    max_seq_len: int = 2048,
    eg2_proc: Any | None = None,
    cobatch_media_payloads: tuple[dict[str, Any], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fail-closed verifier: 0.000000 max abs diff across all rows + co-batched isolation & ref parity."""
    ref_bb, ref_head, ref_ca, ref_cb = _load_independent_herb150m_ref(herb150m_dir, device=device)

    rows: list[dict[str, Any]] = []
    opener = gzip.open if str(fixed1k_path).endswith(".gz") else open
    with opener(fixed1k_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))

    max_raw_diff = 0.0
    max_cal_diff = 0.0
    max_prob_diff = 0.0
    exact_top1_matches = 0
    total_questions = 0
    rows_checked = 0
    rows_skipped = 0
    questions_skipped = 0
    non_finite_count = 0
    cobatch_sample_items: list[dict[str, Any]] = []

    expected_ids = [str(r.get("id") or r.get("case_id") or f"row_{idx}") for idx, r in enumerate(rows)]
    evaluated_ids: list[str] = []

    t0 = time.perf_counter()
    for idx_r, r in enumerate(rows):
        row_id = expected_ids[idx_r]
        qs = r.get("questions") or {}
        if not isinstance(qs, Mapping) or not qs:
            rows_skipped += 1
            continue
        state_val = r.get("state")
        state_s = json.dumps(state_val, ensure_ascii=False, sort_keys=True) if isinstance(state_val, (dict, list)) else str(state_val or "")
        rows_checked += 1
        row_all_ok = True

        for qid, qspec in qs.items():
            kind = str(qspec.get("type") or "choice").strip().lower()
            crit = qspec.get("criteria")
            if kind == "noul" and (not isinstance(crit, Mapping) or not crit):
                crit = {"false": "No / False", "true": "Yes / True"}
            pairs = ordered_option_pairs(crit or {}, kind)
            if len(pairs) < 2:
                questions_skipped += 1
                row_all_ok = False
                continue
            q_txt = str(qspec.get("instructions") or qid)
            ids, q_sp, o_sps, _ = _tokenize_decision_sequence(
                tokenizer,
                state_text=state_s,
                question=q_txt,
                options=pairs,
                max_seq_len=max_seq_len,
                known_media_keys=(),
            )
            ids_dev = ids.to(device=device)
            mask_dev = torch.ones_like(ids_dev)
            qt_int = KIND_TO_TYPE_ID.get(kind, 0)
            qt_t = torch.tensor([qt_int], dtype=torch.long, device=device)

            g_out = graft.forward_decisions(
                input_ids=ids_dev,
                attention_mask=mask_dev,
                question_spans=[q_sp],
                option_spans=[o_sps],
                q_types=qt_t,
                apply_calibration=True,
            )
            r_out = _score_unwrapped_ref(
                ref_bb,
                ref_head,
                ref_ca,
                ref_cb,
                input_ids=ids_dev,
                attention_mask=mask_dev,
                question_span=q_sp,
                option_spans=o_sps,
                q_type=qt_int,
            )

            k_opt = len(pairs)
            finite_ok = (
                bool(torch.isfinite(g_out["raw_logits"][0, :k_opt]).all().item())
                and bool(torch.isfinite(g_out["calibrated_logits"][0, :k_opt]).all().item())
                and bool(torch.isfinite(g_out["probs"][0, :k_opt]).all().item())
                and bool(torch.isfinite(r_out["raw_logits"][0, :k_opt]).all().item())
                and bool(torch.isfinite(r_out["calibrated_logits"][0, :k_opt]).all().item())
                and bool(torch.isfinite(r_out["probs"][0, :k_opt]).all().item())
            )
            if not finite_ok:
                non_finite_count += 1
                total_questions += 1
                row_all_ok = False
                continue

            d_raw = float((g_out["raw_logits"][0, :k_opt].float() - r_out["raw_logits"][0, :k_opt].float()).abs().max().item())
            d_cal = float((g_out["calibrated_logits"][0, :k_opt].float() - r_out["calibrated_logits"][0, :k_opt].float()).abs().max().item())
            d_prob = float((g_out["probs"][0, :k_opt].float() - r_out["probs"][0, :k_opt].float()).abs().max().item())
            max_raw_diff = max(max_raw_diff, d_raw)
            max_cal_diff = max(max_cal_diff, d_cal)
            max_prob_diff = max(max_prob_diff, d_prob)
            if int(g_out["probs"][0, :k_opt].argmax().item()) == int(r_out["probs"][0, :k_opt].argmax().item()):
                exact_top1_matches += 1
            total_questions += 1

            if len(cobatch_sample_items) < 4:
                cobatch_sample_items.append(
                    {
                        "input_ids": ids_dev,
                        "attention_mask": mask_dev,
                        "question_span": q_sp,
                        "option_spans": o_sps,
                        "q_type": qt_int,
                    }
                )

        if row_all_ok:
            evaluated_ids.append(row_id)

        if rows_checked % 200 == 0 or rows_checked == len(rows):
            print(
                f"[fixed1k] {rows_checked}/{len(rows)} qs={total_questions} max_raw_diff={max_raw_diff} max_prob_diff={max_prob_diff}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0

    # Mixed co-batch invariance: interleave pure-text items with real vision & audio payloads!
    cobatch_checked = False
    cobatch_max_diff = float("inf")
    cobatch_ref_raw_diff = float("inf")
    cobatch_ref_cal_diff = float("inf")
    cobatch_ref_prob_diff = float("inf")
    cobatch_non_finite = 0

    media_vis: dict[str, Any] | None = None
    media_aud: dict[str, Any] | None = None
    if cobatch_media_payloads is not None:
        media_vis, media_aud = cobatch_media_payloads
    elif eg2_proc is not None:
        dummy_img = Image.new("RGB", (224, 224), color=(120, 140, 160))
        img_enc = eg2_proc.image_processor(images=[dummy_img], return_tensors="pt")
        aud_enc = eg2_proc.feature_extractor([np.zeros(16000, dtype=np.float32)], sampling_rate=16000, return_tensors="pt")
        m_dtype = next(graft.backbone.parameters()).dtype
        media_vis = {
            "pixel_values": img_enc["pixel_values"].to(device=device, dtype=m_dtype),
            "image_position_ids": img_enc["image_position_ids"].to(device=device),
        }
        media_aud = {
            "input_features": aud_enc["input_features"].to(device=device, dtype=m_dtype),
            "input_features_mask": aud_enc["input_features_mask"].to(device=device),
        }

    if media_vis is not None and media_aud is not None and len(cobatch_sample_items) >= 2:
        cobatch_checked = True
        mixed_items: list[dict[str, Any]] = [
            cobatch_sample_items[0],
            {
                "input_ids": cobatch_sample_items[1]["input_ids"],
                "question_span": cobatch_sample_items[1]["question_span"],
                "option_spans": cobatch_sample_items[1]["option_spans"],
                "q_type": cobatch_sample_items[1]["q_type"],
                **media_vis,
            },
            cobatch_sample_items[1],
            {
                "input_ids": cobatch_sample_items[0]["input_ids"],
                "question_span": cobatch_sample_items[0]["question_span"],
                "option_spans": cobatch_sample_items[0]["option_spans"],
                "q_type": cobatch_sample_items[0]["q_type"],
                **media_aud,
            },
        ]
        cb_out = graft.forward_cobatched_decisions(mixed_items, apply_calibration=True)
        pure_alone = graft.forward_cobatched_decisions([cobatch_sample_items[0], cobatch_sample_items[1]], apply_calibration=True)
        pad_id = int(getattr(getattr(graft.backbone, "config", None), "pad_token_id", 0) or 0)
        ref_batch = _score_unwrapped_ref_batch(
            ref_bb, ref_head, ref_ca, ref_cb, [cobatch_sample_items[0], cobatch_sample_items[1]], pad_token_id=pad_id
        )

        cobatch_max_diff = 0.0
        cobatch_ref_raw_diff = 0.0
        cobatch_ref_cal_diff = 0.0
        cobatch_ref_prob_diff = 0.0
        for pure_pos, standalone_pos in ((0, 0), (2, 1)):
            k_opt = len(cobatch_sample_items[standalone_pos]["option_spans"])
            cb_finite = (
                bool(torch.isfinite(cb_out["raw_logits"][pure_pos, :k_opt]).all().item())
                and bool(torch.isfinite(cb_out["calibrated_logits"][pure_pos, :k_opt]).all().item())
                and bool(torch.isfinite(cb_out["probs"][pure_pos, :k_opt]).all().item())
                and bool(torch.isfinite(ref_batch["raw_logits"][standalone_pos, :k_opt]).all().item())
                and bool(torch.isfinite(ref_batch["calibrated_logits"][standalone_pos, :k_opt]).all().item())
                and bool(torch.isfinite(ref_batch["probs"][standalone_pos, :k_opt]).all().item())
            )
            if not cb_finite:
                cobatch_non_finite += 1
                continue
            cobatch_max_diff = max(
                cobatch_max_diff,
                float((cb_out["probs"][pure_pos, :k_opt].float() - pure_alone["probs"][standalone_pos, :k_opt].float()).abs().max().item()),
            )
            cobatch_ref_raw_diff = max(
                cobatch_ref_raw_diff,
                float((cb_out["raw_logits"][pure_pos, :k_opt].float() - ref_batch["raw_logits"][standalone_pos, :k_opt].float()).abs().max().item()),
            )
            cobatch_ref_cal_diff = max(
                cobatch_ref_cal_diff,
                float((cb_out["calibrated_logits"][pure_pos, :k_opt].float() - ref_batch["calibrated_logits"][standalone_pos, :k_opt].float()).abs().max().item()),
            )
            cobatch_ref_prob_diff = max(
                cobatch_ref_prob_diff,
                float((cb_out["probs"][pure_pos, :k_opt].float() - ref_batch["probs"][standalone_pos, :k_opt].float()).abs().max().item()),
            )

    del ref_bb, ref_head
    if device.type == "cuda":
        torch.cuda.empty_cache()

    coverage_ok = (len(rows) > 0 and rows_checked == len(rows) and rows_skipped == 0 and total_questions > 0 and questions_skipped == 0)
    finite_pass = (non_finite_count == 0 and cobatch_non_finite == 0)
    cobatch_ok = (
        cobatch_checked
        and cobatch_max_diff == 0.0
        and cobatch_ref_raw_diff == 0.0
        and cobatch_ref_cal_diff == 0.0
        and cobatch_ref_prob_diff == 0.0
    )
    parity_pass = bool(
        coverage_ok
        and finite_pass
        and cobatch_ok
        and max_raw_diff == 0.0
        and max_cal_diff == 0.0
        and max_prob_diff == 0.0
    )

    f1k_content_sha, f1k_media_errs = compute_panel_content_identity_sha256("fixed1k", rows)
    manifest_cov = audit_panel_manifest_coverage(
        evaluated_ids,
        expected_ids=expected_ids,
        panel_name="fixed1k",
        manifest_path=fixed1k_path,
        content_identity_sha256=f1k_content_sha,
        media_integrity_errors=f1k_media_errs,
    )
    return {
        "rows_total": len(rows),
        "rows_checked": rows_checked,
        "rows_skipped": rows_skipped,
        "questions_checked": total_questions,
        "questions_skipped": questions_skipped,
        "non_finite_count": non_finite_count,
        "cobatch_non_finite_count": cobatch_non_finite,
        "coverage_ok": bool(coverage_ok and manifest_cov["coverage_complete"]),
        "manifest_coverage": manifest_cov,
        "cobatch_checked": cobatch_checked,
        "max_abs_diff_raw_logits": max_raw_diff,
        "max_abs_diff_calibrated_logits": max_cal_diff,
        "max_abs_diff_probs": max_prob_diff,
        "cobatched_pure_text_max_abs_diff_probs": cobatch_max_diff,
        "cobatched_ref_max_diff_raw_logits": cobatch_ref_raw_diff,
        "cobatched_ref_max_diff_calibrated_logits": cobatch_ref_cal_diff,
        "cobatched_ref_max_diff_probs": cobatch_ref_prob_diff,
        "exact_top1_agreement": round(exact_top1_matches / max(1, total_questions), 6) if total_questions > 0 else 0.0,
        "elapsed_s": round(elapsed, 2),
        "parity_pass": parity_pass,
    }


def fit_modality_calibrator_on_dev(
    graft: Herb150mGe2Graft,
    tokenizer: Any,
    eg2_proc: Any,
    *,
    vqa_kd_parquet: Path | None,
    audio_train_parquet: Path | None,
    device: torch.device,
    n_vqa: int = 400,
    n_audio: int = 240,
) -> dict[str, Any]:
    """Fit ONLY ``vision_cal_{a,b}`` & ``audio_cal_{a,b}`` on held-aside dev slices; text ``cal_a/b`` untouched."""
    import pyarrow.parquet as pq

    cal_a_before = graft.modality_cal.cal_a.detach().cpu().clone()
    cal_b_before = graft.modality_cal.cal_b.detach().cpu().clone()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    rng = random.Random(20261299)
    summary: dict[str, Any] = {}

    def _fit_ab(logits_list: list[torch.Tensor], targets_list: list[torch.Tensor], qt_list: list[int], qn_list: list[int]) -> tuple[list[float], list[float], float, float]:
        max_k = max(int(t.shape[-1]) for t in logits_list)
        n = len(logits_list)
        z = torch.full((n, max_k), -1e9, device=device, dtype=torch.float32)
        y = torch.zeros((n, max_k), device=device, dtype=torch.float32)
        m = torch.zeros((n, max_k), device=device, dtype=torch.bool)
        for i, (lg, tg) in enumerate(zip(logits_list, targets_list)):
            k = int(lg.shape[-1])
            z[i, :k] = lg.float()
            y[i, :k] = tg.float()
            m[i, :k] = True
        qt_t = torch.tensor(qt_list, device=device, dtype=torch.long)
        kn_t = torch.tensor(qn_list, device=device, dtype=torch.float32).clamp_min(2.0)

        def _nll(a_v: torch.Tensor, b_v: torch.Tensor) -> torch.Tensor:
            log_t = (a_v[qt_t] + b_v[qt_t] * torch.log(kn_t / 2.0)).clamp(-2.5, 2.5)
            scaled = (z / torch.exp(log_t).view(-1, 1)).masked_fill(~m, -1e9)
            lp = F.log_softmax(scaled, dim=-1)
            return -torch.where(m, y * lp, torch.zeros_like(lp)).sum(dim=-1).mean()

        with torch.no_grad():
            nll_before = float(_nll(torch.zeros(3, device=device), torch.zeros(3, device=device)).item())

        a_p = torch.nn.Parameter(torch.zeros(3, device=device, dtype=torch.float32))
        b_p = torch.nn.Parameter(torch.zeros(3, device=device, dtype=torch.float32))
        opt = torch.optim.LBFGS([a_p, b_p], lr=0.5, max_iter=50)

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            loss = _nll(a_p, b_p) + 1e-3 * (a_p.pow(2).sum() + b_p.pow(2).sum())
            loss.backward()
            return loss

        opt.step(_closure)
        with torch.no_grad():
            nll_after = float(_nll(a_p, b_p).item())
        return [round(float(x), 5) for x in a_p.detach().cpu().tolist()], [round(float(x), 5) for x in b_p.detach().cpu().tolist()], round(nll_before, 5), round(nll_after, 5)

    graft.eval()
    if vqa_kd_parquet is not None and vqa_kd_parquet.is_file():
        t_v = pq.read_table(str(vqa_kd_parquet))
        idxs = list(range(len(t_v)))
        rng.shuffle(idxs)
        logits_l, tg_l, qt_l, qn_l = [], [], [], []
        with torch.inference_mode():
            for idx in idxs:
                if len(logits_l) >= n_vqa:
                    break
                row = {c: t_v[c][idx].as_py() for c in t_v.column_names}
                row["_pack_dir"] = str(vqa_kd_parquet.parent)
                rec = qwen4_kd_row_to_vision_record(row, pack_dir=vqa_kd_parquet.parent)
                if rec is None:
                    continue
                imgs = _decode_pil_images(row)
                if not imgs:
                    continue
                kind = rec["kind"]
                pairs = ordered_option_pairs(rec["options"], kind)
                src_keys = [str(k) for k in (rec.get("opt_keys") or [k for k, _ in pairs])]
                key_idx = {k: i for i, k in enumerate(src_keys)}
                gold_probs = [float(rec["gold_probs"][key_idx[k]]) for k, _ in pairs]
                img_enc = eg2_proc.image_processor(images=imgs, return_tensors="pt")
                pv = img_enc["pixel_values"].to(device=device, dtype=dtype)
                ip = img_enc["image_position_ids"].to(device=device)
                st = json.dumps(rec.get("raw_state") or "") if isinstance(rec.get("raw_state"), Mapping) else str(rec.get("raw_state") or "")
                v_keys = [f"img_{i}" for i in range(len(imgs))]
                ids, q_sp, o_sps, ph = _tokenize_decision_sequence(
                    tokenizer, state_text=st, question=rec["question"], options=pairs, max_seq_len=1536, known_media_keys=v_keys
                )
                qt = KIND_TO_TYPE_ID.get(kind, 0)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = graft.forward_decisions(
                        input_ids=ids.to(device=device),
                        question_spans=[q_sp],
                        option_spans=[o_sps],
                        q_types=torch.tensor([qt], device=device),
                        pixel_values=pv,
                        image_position_ids=ip,
                        placeholder_spans=ph,
                        media_keys=v_keys,
                        apply_calibration=False,
                    )
                logits_l.append(out["raw_logits"][0].detach())
                tg_l.append(torch.tensor(gold_probs, device=device, dtype=torch.float32))
                qt_l.append(qt)
                qn_l.append(len(pairs))
        va, vb, nb, na = _fit_ab(logits_l, tg_l, qt_l, qn_l)
        with torch.no_grad():
            graft.modality_cal.vision_cal_a.copy_(torch.tensor(va, device=device, dtype=torch.float32))
            graft.modality_cal.vision_cal_b.copy_(torch.tensor(vb, device=device, dtype=torch.float32))
            graft.modality_cal.sync_to_config(graft.config)
        summary["vision_cal"] = {"n": len(logits_l), "a": va, "b": vb, "nll_before": nb, "nll_after": na}

    if audio_train_parquet is not None and audio_train_parquet.is_file():
        t_a = pq.read_table(str(audio_train_parquet))
        idxs = list(range(len(t_a)))
        rng.shuffle(idxs)
        logits_l, tg_l, qt_l, qn_l = [], [], [], []
        with torch.inference_mode():
            for idx in idxs:
                if len(logits_l) >= n_audio:
                    break
                row = {c: t_a[c][idx].as_py() for c in t_a.column_names}
                qs = _maybe_json_mapping(row.get("questions")) or {}
                gs = _maybe_json_mapping(row.get("gold")) or {}
                if not qs:
                    continue
                qid = next(iter(qs.keys()))
                rq, rg = qs[qid], gs.get(qid, {})
                kind = str(rq.get("type") or rq.get("kind") or "choice").lower()
                pairs = ordered_option_pairs(rq.get("criteria") or rq.get("options") or {}, kind)
                if len(pairs) < 2:
                    continue
                arr = row.get("audio_array")
                if arr is None:
                    continue
                wav_np = np.asarray(arr, dtype=np.float32).reshape(-1)
                a_in = eg2_proc.feature_extractor([wav_np], sampling_rate=16000, return_tensors="pt")
                av_imgs = _decode_pil_images(row)
                pv_av, ip_av = None, None
                m_keys = ["aud_0"]
                if av_imgs:
                    i_enc = eg2_proc.image_processor(images=av_imgs, return_tensors="pt")
                    pv_av = i_enc["pixel_values"].to(device=device, dtype=dtype)
                    ip_av = i_enc["image_position_ids"].to(device=device)
                    m_keys = [f"img_{i}" for i in range(len(av_imgs))] + ["aud_0"]
                ids, q_sp, o_sps, ph = _tokenize_decision_sequence(
                    tokenizer,
                    state_text=str(row.get("state") or ""),
                    question=str(rq.get("instructions") or rq.get("question") or ""),
                    options=pairs,
                    max_seq_len=1536,
                    known_media_keys=m_keys,
                )
                qt = KIND_TO_TYPE_ID.get(kind, 0)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = graft.forward_decisions(
                        input_ids=ids.to(device=device),
                        question_spans=[q_sp],
                        option_spans=[o_sps],
                        q_types=torch.tensor([qt], device=device),
                        pixel_values=pv_av,
                        image_position_ids=ip_av,
                        input_features=a_in["input_features"].to(device=device, dtype=dtype),
                        input_features_mask=(a_in["input_features_mask"].to(device=device) if "input_features_mask" in a_in else None),
                        placeholder_spans=ph,
                        media_keys=m_keys,
                        apply_calibration=False,
                    )
                lbl = str(rg.get("label", rg.get("choice", pairs[0][0])))
                kl = [k for k, _ in pairs]
                gi = kl.index(lbl) if lbl in kl else 0
                td = torch.zeros(len(pairs), device=device, dtype=torch.float32)
                td[gi] = 1.0
                logits_l.append(out["raw_logits"][0].detach())
                tg_l.append(td)
                qt_l.append(qt)
                qn_l.append(len(pairs))
        aa, ab, nb, na = _fit_ab(logits_l, tg_l, qt_l, qn_l)
        with torch.no_grad():
            graft.modality_cal.audio_cal_a.copy_(torch.tensor(aa, device=device, dtype=torch.float32))
            graft.modality_cal.audio_cal_b.copy_(torch.tensor(ab, device=device, dtype=torch.float32))
            graft.modality_cal.sync_to_config(graft.config)
        summary["audio_cal"] = {"n": len(logits_l), "a": aa, "b": ab, "nll_before": nb, "nll_after": na}

    assert torch.equal(cal_a_before, graft.modality_cal.cal_a.detach().cpu()), "Text cal_a mutated!"
    assert torch.equal(cal_b_before, graft.modality_cal.cal_b.detach().cpu()), "Text cal_b mutated!"
    summary["text_cal_preserved_exact"] = True
    return summary


@torch.inference_mode()
def score_graft_box_cases(
    graft: Herb150mGe2Graft,
    tokenizer: Any,
    eg2_proc: Any,
    cases: Sequence[Mapping[str, Any]],
    *,
    base_dir: Path,
    device: torch.device,
    log_every: int = 100,
    panel_name: str = "box_eval",
    manifest_path: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    graft.eval()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    preds: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    latencies: list[float] = []
    expected_ids = [str(c.get("case_id") or c.get("id") or f"case_{i}") for i, c in enumerate(cases)]
    evaluated_ids: list[str] = []
    non_finite_count = 0
    missing_declared_media_count = 0
    processed_media_hashes: dict[str, dict[str, str | None]] = {}

    for idx, c in enumerate(cases, 1):
        cid = str(c["case_id"])
        sc_p = resolve_panel_media_path(c.get("scene_path"), c.get("scene_rel"), base_dir, fallback_subdir="images")
        ex_p = resolve_panel_media_path(c.get("exemplar_path"), c.get("exemplar_rel"), base_dir, fallback_subdir="images")
        sc_bytes, sc_sha = _load_and_hash_media_bytes(sc_p)
        ex_bytes, ex_sha = _load_and_hash_media_bytes(ex_p)
        sc_im: Image.Image | None = None
        ex_im: Image.Image | None = None
        if sc_bytes is not None:
            try:
                with Image.open(io.BytesIO(sc_bytes)) as im:
                    sc_im = im.convert("RGB")
            except Exception:
                sc_im = None
        if ex_bytes is not None:
            try:
                with Image.open(io.BytesIO(ex_bytes)) as im:
                    ex_im = im.convert("RGB")
            except Exception:
                ex_im = None

        if sc_im is None or ex_im is None or sc_sha is None or ex_sha is None:
            missing_declared_media_count += 1
            processed_media_hashes[cid] = {
                "scene_sha256": sc_sha if sc_im is not None else None,
                "exemplar_sha256": ex_sha if ex_im is not None else None,
            }
            continue

        processed_media_hashes[cid] = {"scene_sha256": sc_sha, "exemplar_sha256": ex_sha}
        imgs = [sc_im, ex_im]
        keys = ["img_0", "img_1"]

        t0 = time.perf_counter()
        img_enc = eg2_proc.image_processor(images=imgs, return_tensors="pt")
        pv = img_enc["pixel_values"].to(device=device, dtype=dtype)
        ip_ids = img_enc["image_position_ids"].to(device=device)
        state_s = str(c.get("state") or "<scene_image>")
        q_txt = str(c.get("instructions") or c.get("question") or "Locate the item matching <ref_exemplar> inside <scene_image>.")
        ids, q_sp, _, ph = _tokenize_decision_sequence(
            tokenizer, state_text=state_s, question=q_txt, options=[], max_seq_len=1024, known_media_keys=keys
        )
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = graft.forward_box(
                input_ids=ids.to(device=device),
                pixel_values=pv,
                image_position_ids=ip_ids,
                placeholder_spans=ph,
                media_keys=keys,
                target_box_key="img_0",
                question_span=q_sp,
            )
        latencies.append((time.perf_counter() - t0) * 1000.0)

        pbox = [float(v) for v in out["box"].detach().cpu().tolist()]
        conf = float(out["confidence"].detach().cpu().item())
        conf_logit = float(out["conf_logit"].detach().cpu().item())
        mask_prob = out.get("mask_prob")
        mask_max = float(mask_prob.detach().cpu().max().item()) if mask_prob is not None else conf
        mask_mean = float(mask_prob.detach().cpu().mean().item()) if mask_prob is not None else conf
        row_finite = (
            len(pbox) == 4
            and all(math.isfinite(v) for v in pbox)
            and math.isfinite(conf)
            and math.isfinite(conf_logit)
            and math.isfinite(mask_max)
            and math.isfinite(mask_mean)
        )
        if row_finite:
            evaluated_ids.append(cid)
        else:
            non_finite_count += 1

        preds[cid] = {"box": pbox, "confidence": conf}
        present = bool(c["present"])
        gt = c.get("gt_box")
        iou = compute_box_iou(pbox, gt) if (present and gt is not None and row_finite) else 0.0
        pt_in = point_in_box(pbox, gt) if (present and gt is not None and row_finite) else False
        records.append(
            {
                "case_id": cid,
                "present": present,
                "difficulty": str(c.get("difficulty") or c.get("regime") or ("present" if present else "absent")),
                "iou": round(float(iou), 6),
                "point_in": bool(pt_in),
                "confidence": conf,
                "conf_logit": conf_logit,
                "mask_max": mask_max,
                "mask_mean": mask_mean,
            }
        )
        if log_every > 0 and (idx % log_every == 0 or idx == len(cases)):
            print(f"[graft_eval] box {idx}/{len(cases)} (median_ms={sorted(latencies)[len(latencies)//2]:.1f})", flush=True)

    summary = summarize_box_eval_outputs(
        cases,
        preds,
        records,
        latencies,
        errors=non_finite_count + missing_declared_media_count,
        log_prefix="[graft_eval]",
    )
    summary["non_finite_count"] = non_finite_count
    summary["missing_declared_media_count"] = missing_declared_media_count
    box_content_sha, box_media_errs = compute_panel_content_identity_sha256(
        panel_name,
        cases,
        base_dir=base_dir,
        processed_media_hashes=processed_media_hashes,
        require_on_disk_media=True,
    )
    summary["manifest_coverage"] = audit_panel_manifest_coverage(
        evaluated_ids,
        expected_ids=expected_ids,
        panel_name=panel_name,
        manifest_path=manifest_path,
        content_identity_sha256=box_content_sha,
        media_integrity_errors=box_media_errs,
        missing_declared_media_count=missing_declared_media_count,
    )
    summary["coverage_ok"] = bool(summary["manifest_coverage"]["coverage_complete"])
    return preds, records, summary


@torch.inference_mode()
def score_realworld_v2_graft(
    graft: Herb150mGe2Graft,
    tokenizer: Any,
    eg2_proc: Any,
    manifest_path: Path,
    *,
    device: torch.device,
    label: str,
) -> dict[str, Any]:
    graft.eval()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    raw_manifest_rows = [json.loads(ln) for ln in Path(manifest_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    expected_ids = [
        str(r.get("item_id") or r.get("id") or r.get("case_id") or f"rw_{idx}")
        for idx, r in enumerate(raw_manifest_rows)
    ]
    base_dir = Path(manifest_path).parent
    items: list[VisionOODItem] = []
    processed_media_hashes: dict[str, dict[str, str | None]] = {}
    missing_declared_media_count = 0
    for idx_r, r in enumerate(raw_manifest_rows):
        rid = expected_ids[idx_r]
        has_decl_img, raw_im, rel_im = extract_declared_image_spec(r)
        im_p = resolve_panel_media_path(raw_im, rel_im, base_dir, fallback_subdir="images") if has_decl_img else None
        im_bytes, im_sha = _load_and_hash_media_bytes(im_p)
        rgb: Image.Image | None = None
        if im_bytes is not None:
            try:
                with Image.open(io.BytesIO(im_bytes)) as im:
                    rgb = im.convert("RGB")
            except Exception:
                rgb = None
        if not has_decl_img or rgb is None or im_sha is None:
            missing_declared_media_count += 1
            processed_media_hashes[rid] = {"image_sha256": None}
            continue
        processed_media_hashes[rid] = {"image_sha256": im_sha}
        items.append(
            VisionOODItem(
                item_id=str(r["item_id"]),
                benchmark=str(r["benchmark"]),
                subtask=str(r["subtask"]),
                kind=str(r["kind"]),
                state=str(r["state"]),
                question=str(r["question"]),
                options=r.get("options"),
                option_keys=tuple(r["option_keys"]),
                gold_label=str(r["gold_label"]),
                image=rgb,
            )
        )
    n = len(items)

    def _run_imgs(imgs_list: Sequence[Image.Image]) -> list[dict[str, float]]:
        maps: list[dict[str, float]] = []
        for it, im in zip(items, imgs_list):
            opts = it.options if it.options is not None else {"false": "No / False", "true": "Yes / True"}
            pairs = ordered_option_pairs(opts, it.kind)
            img_enc = eg2_proc.image_processor(images=[im], return_tensors="pt")
            pv = img_enc["pixel_values"].to(device=device, dtype=dtype)
            ip = img_enc["image_position_ids"].to(device=device)
            ids, q_sp, o_sps, ph = _tokenize_decision_sequence(
                tokenizer, state_text=str(it.state or ""), question=str(it.question or ""), options=pairs, max_seq_len=1536, known_media_keys=["img_0"]
            )
            qt = torch.tensor([KIND_TO_TYPE_ID.get(it.kind, 0)], device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = graft.forward_decisions(
                    input_ids=ids.to(device=device),
                    question_spans=[q_sp],
                    option_spans=[o_sps],
                    q_types=qt,
                    pixel_values=pv,
                    image_position_ids=ip,
                    placeholder_spans=ph,
                    media_keys=["img_0"],
                    apply_calibration=True,
                )
            probs = out["probs"][0].detach().float().cpu().tolist()
            maps.append({k: float(p) for (k, _), p in zip(pairs, probs)})
        return maps

    if n == 0:
        rw_content_sha, rw_media_errs = compute_panel_content_identity_sha256(
            "realworld_multimodal_v2",
            raw_manifest_rows,
            base_dir=manifest_path.parent,
            processed_media_hashes=processed_media_hashes,
            require_on_disk_media=True,
        )
        cov = audit_panel_manifest_coverage(
            [],
            expected_ids=expected_ids,
            panel_name="realworld_multimodal_v2",
            manifest_path=manifest_path,
            content_identity_sha256=rw_content_sha,
            media_integrity_errors=rw_media_errs,
            missing_declared_media_count=missing_declared_media_count,
        )
        return {
            "n": 0,
            "real_acc": 0.0,
            "blank_acc": 0.0,
            "swap_acc": 0.0,
            "real_minus_blank_lift_pp": 0.0,
            "real_minus_swap_lift_pp": 0.0,
            "flip_rate": 0.0,
            "swap_flip_rate": 0.0,
            "non_finite_count": 0,
            "missing_declared_media_count": missing_declared_media_count,
            "coverage_ok": False,
            "manifest_coverage": cov,
        }

    real_maps = _run_imgs([it.image for it in items])
    blank_maps = _run_imgs([make_blank_control_image(it.image) for it in items])
    swap_maps = _run_imgs([items[(i + max(1, n // 3)) % n].image for i in range(n)])

    def _vec(it: VisionOODItem, pm: Mapping[str, float]) -> list[float]:
        return [float(pm.get(k, 0.0)) for k in it.option_keys]

    item_idx = {it.item_id: i for i, it in enumerate(items)}

    def _score_cached(it: VisionOODItem, img: Image.Image) -> list[float]:
        idx = item_idx[it.item_id]
        return _vec(it, real_maps[idx] if img is it.image else blank_maps[idx])

    rw_res = evaluate_realworld_demo(items, _score_cached, label=label)
    summarize_realworld_v2_report(rw_res, manifest_path)
    swap_hits = 0
    swap_flips = 0
    evaluated_ids: list[str] = []
    non_finite_count = 0
    for it, rm, bm, sm in zip(items, real_maps, blank_maps, swap_maps):
        rp, bp, sp = _vec(it, rm), _vec(it, bm), _vec(it, sm)
        if all(math.isfinite(v) for v in (*rp, *bp, *sp)):
            evaluated_ids.append(str(it.item_id))
        else:
            non_finite_count += 1
        ri = max(range(len(rp)), key=lambda i: rp[i])
        si = max(range(len(sp)), key=lambda i: sp[i])
        swap_hits += int(it.option_keys[si] == it.gold_label)
        swap_flips += int(ri != si)
    swap_acc = swap_hits / max(1, n)
    rw_res["swap_acc"] = round(swap_acc, 4)
    rw_res["real_minus_swap_lift_pp"] = round((float(rw_res["real_acc"]) - swap_acc) * 100.0, 2)
    rw_res["swap_flip_rate"] = round(swap_flips / max(1, n), 4)
    rw_res["non_finite_count"] = non_finite_count
    rw_res["missing_declared_media_count"] = missing_declared_media_count
    rw_content_sha, rw_media_errs = compute_panel_content_identity_sha256(
        "realworld_multimodal_v2",
        raw_manifest_rows,
        base_dir=manifest_path.parent,
        processed_media_hashes=processed_media_hashes,
        require_on_disk_media=True,
    )
    rw_res["manifest_coverage"] = audit_panel_manifest_coverage(
        evaluated_ids,
        expected_ids=expected_ids,
        panel_name="realworld_multimodal_v2",
        manifest_path=manifest_path,
        content_identity_sha256=rw_content_sha,
        media_integrity_errors=rw_media_errs,
        missing_declared_media_count=missing_declared_media_count,
    )
    rw_res["coverage_ok"] = bool(rw_res["manifest_coverage"]["coverage_complete"])
    return rw_res


@torch.inference_mode()
def score_audio_sealed_graft(
    graft: Herb150mGe2Graft,
    tokenizer: Any,
    eg2_proc: Any,
    audio_sealed_dir: Path,
    *,
    device: torch.device,
) -> dict[str, Any]:
    import pyarrow.parquet as pq

    graft.eval()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tbl = pq.read_table(str(audio_sealed_dir / "eval_sealed.parquet"))
    n = len(tbl)
    by_family: dict[str, dict[str, int]] = {}
    hits = 0
    brier_sum = 0.0
    latencies: list[float] = []
    expected_ids: list[str] = []
    evaluated_ids: list[str] = []
    non_finite_count = 0
    missing_declared_media_count = 0
    processed_media_hashes: dict[str, dict[str, str | None]] = {}
    aud_rows: list[dict[str, Any]] = []

    for i in range(n):
        row = {c: tbl[c][i].as_py() for c in tbl.column_names}
        aud_rows.append(row)
        rid = str(row.get("id") or row.get("case_id") or row.get("item_id") or f"aud_{i}")
        expected_ids.append(rid)
        fam = str(row.get("family") or row.get("source") or "audio")
        kind = str(row.get("task_type") or "choice").lower()
        opts = json.loads(row["options_json"]) if isinstance(row.get("options_json"), str) else row["options_json"]
        pairs = ordered_option_pairs(opts, kind)
        gold_key = str(row["gold_key"])

        has_decl_aud, raw_aud, rel_aud = extract_declared_audio_spec(row)
        aud_p = resolve_panel_media_path(raw_aud, rel_aud, audio_sealed_dir, fallback_subdir="wavs") if has_decl_aud else None
        aud_bytes, aud_sha = _load_and_hash_media_bytes(aud_p)
        wav_np = None
        if aud_bytes is not None:
            try:
                wav_arr, _sr = sf.read(io.BytesIO(aud_bytes), dtype="float32")
                wav_np = np.asarray(wav_arr, dtype=np.float32).reshape(-1)
            except Exception:
                wav_np = None

        has_decl_img, raw_im, rel_im = extract_declared_image_spec(row)
        img_im: Image.Image | None = None
        img_sha: str | None = None
        if has_decl_img:
            img_p = resolve_panel_media_path(raw_im, rel_im, audio_sealed_dir, fallback_subdir="images")
            img_bytes, img_sha = _load_and_hash_media_bytes(img_p)
            if img_bytes is not None:
                try:
                    with Image.open(io.BytesIO(img_bytes)) as im:
                        img_im = im.convert("RGB")
                except Exception:
                    img_im = None

        # Fail closed cleanly on missing/unreadable declared audio OR declared image (NEVER degrade to audio-only!)
        aud_ok = bool(has_decl_aud and wav_np is not None and wav_np.size > 0 and aud_sha is not None)
        img_ok = (not has_decl_img) or bool(img_im is not None and img_sha is not None)
        processed_media_hashes[rid] = {
            "audio_sha256": aud_sha if aud_ok else None,
            "image_sha256": (img_sha if img_im is not None else None) if has_decl_img else None,
        }
        if not aud_ok or not img_ok:
            missing_declared_media_count += 1
            continue

        t0 = time.perf_counter()
        assert wav_np is not None
        a_in = eg2_proc.feature_extractor([wav_np], sampling_rate=16000, return_tensors="pt")
        in_feat = a_in["input_features"].to(device=device, dtype=dtype)
        in_mask = a_in["input_features_mask"].to(device=device) if "input_features_mask" in a_in else None

        pv_av, ip_av = None, None
        m_keys = ["aud_0"]
        if has_decl_img and img_im is not None:
            i_enc = eg2_proc.image_processor(images=[img_im], return_tensors="pt")
            pv_av = i_enc["pixel_values"].to(device=device, dtype=dtype)
            ip_av = i_enc["image_position_ids"].to(device=device)
            m_keys = ["img_0", "aud_0"]

        st_aud = "<image> <audio>" if pv_av is not None else "<audio>"
        ids, q_sp, o_sps, ph = _tokenize_decision_sequence(
            tokenizer,
            state_text=st_aud,
            question=str(row["question"]),
            options=pairs,
            max_seq_len=1536,
            known_media_keys=m_keys,
        )
        qt = torch.tensor([KIND_TO_TYPE_ID.get(kind, 0)], device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = graft.forward_decisions(
                input_ids=ids.to(device=device),
                question_spans=[q_sp],
                option_spans=[o_sps],
                q_types=qt,
                pixel_values=pv_av,
                image_position_ids=ip_av,
                input_features=in_feat,
                input_features_mask=in_mask,
                placeholder_spans=ph,
                media_keys=m_keys,
                apply_calibration=True,
            )
        latencies.append((time.perf_counter() - t0) * 1000.0)
        probs = out["probs"][0].detach().float().cpu().tolist()
        if all(math.isfinite(p) for p in probs):
            evaluated_ids.append(rid)
        else:
            non_finite_count += 1
        keys_l = [k for k, _ in pairs]
        pred_key = keys_l[max(range(len(probs)), key=lambda idx: probs[idx])]
        ok = int(pred_key == gold_key)
        hits += ok
        gi = keys_l.index(gold_key) if gold_key in keys_l else 0
        brier_sum += sum((p - (1.0 if j == gi else 0.0)) ** 2 for j, p in enumerate(probs))
        grp = by_family.setdefault(fam, {"n": 0, "correct": 0})
        grp["n"] += 1
        grp["correct"] += ok

    aud_content_sha, aud_media_errs = compute_panel_content_identity_sha256(
        "audio_decision_sealed_v1",
        aud_rows,
        base_dir=audio_sealed_dir,
        processed_media_hashes=processed_media_hashes,
        require_on_disk_media=True,
    )
    cov = audit_panel_manifest_coverage(
        evaluated_ids,
        expected_ids=expected_ids,
        panel_name="audio_decision_sealed_v1",
        manifest_path=audio_sealed_dir / "eval_sealed.parquet",
        content_identity_sha256=aud_content_sha,
        media_integrity_errors=aud_media_errs,
        missing_declared_media_count=missing_declared_media_count,
    )
    return {
        "n": n,
        "correct": hits,
        "accuracy": round(hits / max(1, n), 4),
        "brier": round(brier_sum / max(1, n), 5),
        "median_ms": round(sorted(latencies)[len(latencies) // 2], 2) if latencies else 0.0,
        "non_finite_count": non_finite_count,
        "missing_declared_media_count": missing_declared_media_count,
        "coverage_ok": bool(cov["coverage_complete"]),
        "manifest_coverage": cov,
        "by_family": {k: {**v, "accuracy": round(v["correct"] / max(1, v["n"]), 4)} for k, v in sorted(by_family.items())},
    }


TOKENIZER_BUNDLE_FILENAMES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.model",
    "spiece.model",
    "vocab.txt",
    "vocab.json",
    "merges.txt",
    "configuration_ultrabert.py",
    "modeling_ultrabert.py",
)
REQUIRED_TOKENIZER_FILES: tuple[str, ...] = ("tokenizer.json", "tokenizer_config.json")
PROCESSOR_BUNDLE_FILENAMES: tuple[str, ...] = (
    "preprocessor_config.json",
    "processor_config.json",
    "image_processor_config.json",
    "feature_extractor_config.json",
    "video_preprocessor_config.json",
)
EG2_PROCESSOR_BUNDLE_FILENAMES: tuple[str, ...] = (
    "preprocessor_config.json",
    "processor_config.json",
    "image_processor_config.json",
    "feature_extractor_config.json",
    "video_preprocessor_config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "config.json",
)


def collect_runtime_versions() -> dict[str, str | None]:
    """Return pinned runtime dependency versions for processor and evaluation receipts."""
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for label, mod_name in (
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("tokenizers", "tokenizers"),
        ("pillow", "PIL"),
        ("soundfile", "soundfile"),
        ("scipy", "scipy"),
        ("torchaudio", "torchaudio"),
    ):
        try:
            mod = __import__(mod_name)
            versions[label] = str(getattr(mod, "__version__", "") or "") or None
        except Exception:
            versions[label] = None
    return versions


def collect_eg2_processor_bundle_hashes(
    eg2_proc_dir: str | Path,
    eg2_proc: Any = None,
) -> dict[str, Any]:
    """Collect canonical SHA-256 digests, asset-manifest provenance kind, and runtime versions for the EG2 AutoProcessor bundle."""
    src_str = str(eg2_proc_dir)
    proc_path: Path | None = None
    cands: list[Path] = []
    if src_str:
        cands.append(Path(src_str))
    for obj in (
        eg2_proc,
        getattr(eg2_proc, "image_processor", None) if eg2_proc is not None else None,
        getattr(eg2_proc, "feature_extractor", None) if eg2_proc is not None else None,
    ):
        nop = getattr(obj, "name_or_path", None)
        if nop:
            cands.append(Path(str(nop)))
    for c in cands:
        if c.is_dir():
            proc_path = c
            break
    if proc_path is None and src_str:
        try:
            from huggingface_hub import snapshot_download

            snap = snapshot_download(repo_id=src_str, local_files_only=True)
            if snap and Path(snap).is_dir():
                proc_path = Path(snap)
        except Exception:
            proc_path = None

    per_file: dict[str, str] = {}
    if proc_path is not None:
        for fname in sorted(EG2_PROCESSOR_BUNDLE_FILENAMES):
            fp = proc_path / fname
            if fp.is_file() and fp.stat().st_size > 0:
                sha = _sha256_file_if_present(fp)
                if sha:
                    per_file[fname] = sha

    has_nonempty_asset_manifest = bool(
        any(fname in per_file and bool(per_file[fname]) for fname in PROCESSOR_BUNDLE_FILENAMES)
    )
    provenance_kind = (
        "verified_nonempty_asset_manifest" if has_nonempty_asset_manifest else "fallback_source_string_only"
    )

    runtime_cfg: dict[str, Any] = {}
    if eg2_proc is not None:
        for attr in ("image_processor", "feature_extractor"):
            sub = getattr(eg2_proc, attr, None)
            if sub is not None and hasattr(sub, "to_dict"):
                try:
                    runtime_cfg[attr] = sub.to_dict()
                except Exception:
                    pass
    runtime_sha = (
        hashlib.sha256(json.dumps(runtime_cfg, sort_keys=True, default=str, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
        if runtime_cfg
        else None
    )

    if has_nonempty_asset_manifest and per_file:
        bundle_sha = hashlib.sha256(
            json.dumps(per_file, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
    elif runtime_sha is not None:
        bundle_sha = runtime_sha
    else:
        bundle_sha = hashlib.sha256(
            json.dumps({"eg2_processor_source": src_str}, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()

    resolved_dir_str = str(proc_path.resolve()) if proc_path is not None else None
    runtime_versions = collect_runtime_versions()
    snapshot_meta: dict[str, Any] = {
        "source": src_str,
        "resolved_dir": resolved_dir_str,
        "provenance_kind": provenance_kind,
        "asset_files_count": len(per_file),
        "asset_filenames": sorted(per_file.keys()),
    }

    return {
        "eg2_processor_source": src_str,
        "eg2_processor_resolved_dir": resolved_dir_str,
        "eg2_processor_provenance_kind": provenance_kind,
        "eg2_processor_snapshot": snapshot_meta,
        "eg2_processor_file_sha256s": per_file,
        "eg2_processor_runtime_sha256": runtime_sha,
        "eg2_processor_bundle_sha256": bundle_sha,
        "runtime_versions": runtime_versions,
    }


def collect_tokenizer_bundle_hashes(ckpt_dir: Path) -> tuple[dict[str, str], str | None]:
    """Return ``(per_file_sha256_map, canonical_tokenizer_bundle_sha256)`` for ``ckpt_dir``."""
    per_file: dict[str, str] = {}
    for fname in sorted(TOKENIZER_BUNDLE_FILENAMES):
        fp = ckpt_dir / fname
        if fp.is_file():
            sha = _sha256_file_if_present(fp)
            if sha is not None:
                per_file[fname] = sha
    if not per_file:
        return {}, None
    bundle_sha = hashlib.sha256(
        json.dumps(per_file, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return per_file, bundle_sha


def collect_checkpoint_artifact_hashes(
    ckpt_dir: Path,
    *,
    eg2_proc_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect canonical SHA-256 digests for a checkpoint directory without mutating it."""
    cfg_p = ckpt_dir / "config.json"
    sd_p = ckpt_dir / "model.safetensors"
    rec_p = ckpt_dir / "photo_box_split_receipt.json"
    rec_sha: str | None = None
    if rec_p.is_file():
        try:
            rec_sha = str(json.loads(rec_p.read_text(encoding="utf-8")).get("split_receipt_sha256") or "") or None
        except Exception:
            rec_sha = None
    tok_files, tok_bundle_sha = collect_tokenizer_bundle_hashes(ckpt_dir)
    out: dict[str, Any] = {
        "checkpoint_dir": str(ckpt_dir),
        "config_sha256": _sha256_file_if_present(cfg_p),
        "safetensors_sha256": _sha256_file_if_present(sd_p),
        "split_receipt_file_sha256": _sha256_file_if_present(rec_p),
        "split_receipt_sha256": rec_sha,
        "tokenizer_file_sha256s": tok_files,
        "tokenizer_bundle_sha256": tok_bundle_sha,
    }
    if isinstance(eg2_proc_info, Mapping):
        out["eg2_processor_source"] = eg2_proc_info.get("eg2_processor_source")
        out["eg2_processor_resolved_dir"] = eg2_proc_info.get("eg2_processor_resolved_dir")
        out["eg2_processor_provenance_kind"] = eg2_proc_info.get("eg2_processor_provenance_kind")
        out["eg2_processor_snapshot"] = dict(eg2_proc_info.get("eg2_processor_snapshot") or {})
        out["eg2_processor_file_sha256s"] = dict(eg2_proc_info.get("eg2_processor_file_sha256s") or {})
        out["eg2_processor_bundle_sha256"] = eg2_proc_info.get("eg2_processor_bundle_sha256")
        out["runtime_versions"] = dict(eg2_proc_info.get("runtime_versions") or {})
    return out


def _is_same_or_inside(child: Path, parent: Path) -> bool:
    c_res = child.resolve()
    p_res = parent.resolve()
    return c_res == p_res or p_res in c_res.parents


def acquire_single_writer_calibrated_dir(
    dest: Path,
    *,
    source_ckpt_dir: Path | None = None,
) -> Path:
    """Atomically claim a fresh exclusive directory via ``mkdir(exist_ok=False)``; fails closed on any race/pre-existing target."""
    if source_ckpt_dir is not None and _is_same_or_inside(dest, source_ckpt_dir):
        raise ValueError(
            f"Refusing in-place mutation: calibrated candidate dir ({dest}) cannot equal or sit inside source --ckpt-dir ({source_ckpt_dir})."
        )
    if dest.exists():
        raise FileExistsError(
            f"Refusing to stage calibrated candidate at existing destination {dest}: "
            f"single-writer atomic staging requires a fresh non-existent path."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=False, exist_ok=False)
    return dest


def _resolve_calibrated_out_dir(
    *,
    source_ckpt_dir: Path,
    calibrated_out_dir: Path | None,
    out_json: Path,
) -> Path:
    """Resolve a fresh, durable, unique disjoint destination for single-writer candidate staging."""
    if calibrated_out_dir is not None:
        if _is_same_or_inside(calibrated_out_dir, source_ckpt_dir):
            raise ValueError(
                f"--calibrated-out-dir ({calibrated_out_dir}) must NOT equal or reside inside read-only --ckpt-dir ({source_ckpt_dir})."
            )
        if calibrated_out_dir.exists():
            raise FileExistsError(
                f"Refusing to stage calibrated candidate at existing destination {calibrated_out_dir}: "
                f"single-writer atomic staging requires a fresh non-existent path."
            )
        return calibrated_out_dir

    out_parent = out_json.parent
    if _is_same_or_inside(out_parent, source_ckpt_dir):
        raise ValueError(
            f"Cannot derive a durable staged candidate directory inside read-only --ckpt-dir ({source_ckpt_dir}): "
            f"pass --calibrated-out-dir explicitly or place --out-json outside --ckpt-dir."
        )
    ckpt_label = source_ckpt_dir.resolve().name or "ckpt"
    ts_tag = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    uniq = f"{ts_tag}_p{os.getpid()}_{uuid.uuid4().hex[:8]}"
    default_dir = out_parent / f"{ckpt_label}_calibrated_candidate_{out_json.stem}_{uniq}"
    if _is_same_or_inside(default_dir, source_ckpt_dir):
        raise ValueError(
            f"Derived calibrated destination ({default_dir}) overlaps --ckpt-dir ({source_ckpt_dir})."
        )
    if default_dir.exists():
        raise FileExistsError(f"Derived calibrated destination already exists: {default_dir}")
    return default_dir


def _rebind_split_receipt_for_calibrated_ckpt(
    ckpt_dir: Path,
    *,
    source_ckpt_dir: Path | None = None,
    source_config_sha256: str | None = None,
    source_safetensors_sha256: str | None = None,
    eg2_proc_info: Mapping[str, Any] | None = None,
) -> None:
    """Refresh checkpoint binding & EG2 processor hashes on ``photo_box_split_receipt.json`` inside a staged candidate dir."""
    receipt_path = ckpt_dir / "photo_box_split_receipt.json"
    if not receipt_path.is_file():
        return
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    cfg_sha, sd_sha = _checkpoint_binding_digests(ckpt_dir)
    receipt["checkpoint_dir"] = str(ckpt_dir.resolve())
    receipt["checkpoint_config_sha256"] = cfg_sha
    receipt["checkpoint_safetensors_sha256"] = sd_sha
    if source_ckpt_dir is not None:
        receipt["source_checkpoint_dir"] = str(source_ckpt_dir.resolve())
    if source_config_sha256:
        receipt["source_config_sha256"] = str(source_config_sha256)
    if source_safetensors_sha256:
        receipt["source_safetensors_sha256"] = str(source_safetensors_sha256)
    if isinstance(eg2_proc_info, Mapping):
        receipt["eg2_processor_source"] = eg2_proc_info.get("eg2_processor_source")
        receipt["eg2_processor_resolved_dir"] = eg2_proc_info.get("eg2_processor_resolved_dir")
        receipt["eg2_processor_provenance_kind"] = eg2_proc_info.get("eg2_processor_provenance_kind")
        receipt["eg2_processor_snapshot"] = dict(eg2_proc_info.get("eg2_processor_snapshot") or {})
        receipt["eg2_processor_file_sha256s"] = dict(eg2_proc_info.get("eg2_processor_file_sha256s") or {})
        receipt["eg2_processor_bundle_sha256"] = eg2_proc_info.get("eg2_processor_bundle_sha256")
        receipt["runtime_versions"] = dict(eg2_proc_info.get("runtime_versions") or {})
    receipt["split_receipt_sha256"] = compute_split_receipt_sha256(receipt)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def stage_calibrated_candidate_artifact(
    *,
    source_ckpt_dir: Path,
    calibrated_out_dir: Path,
    graft: Herb150mGe2Graft,
    source_artifact_hashes: Mapping[str, Any] | None = None,
    eg2_proc_info: Mapping[str, Any] | None = None,
    dest_already_claimed: bool = False,
) -> dict[str, Any]:
    """Write calibrated candidate weights, source tokenizer bundle, and rebound receipt to an exclusive ``calibrated_out_dir``."""
    if _is_same_or_inside(calibrated_out_dir, source_ckpt_dir):
        raise ValueError(
            f"Refusing in-place mutation: calibrated candidate dir ({calibrated_out_dir}) cannot equal or sit inside source --ckpt-dir ({source_ckpt_dir})."
        )
    missing_tok = [f for f in REQUIRED_TOKENIZER_FILES if not (source_ckpt_dir / f).is_file()]
    if missing_tok:
        raise FileNotFoundError(
            f"Source checkpoint {source_ckpt_dir} lacks required tokenizer bundle file(s) for staging: {missing_tok}"
        )

    if dest_already_claimed:
        if not calibrated_out_dir.is_dir() or any(calibrated_out_dir.iterdir()):
            raise FileExistsError(
                f"Claimed staged destination {calibrated_out_dir} is missing or unexpectedly non-empty."
            )
    else:
        acquire_single_writer_calibrated_dir(calibrated_out_dir, source_ckpt_dir=source_ckpt_dir)

    # Save ONLY model weights & config (tokenizer_dir=None); tokenizer bundle MUST come strictly from source --ckpt-dir!
    graft.save_pretrained(calibrated_out_dir, tokenizer_dir=None)
    for fname in TOKENIZER_BUNDLE_FILENAMES + PROCESSOR_BUNDLE_FILENAMES:
        src_tok = source_ckpt_dir / fname
        dst_tok = calibrated_out_dir / fname
        if src_tok.is_file():
            shutil.copyfile(src_tok, dst_tok)

    src_receipt = source_ckpt_dir / "photo_box_split_receipt.json"
    src_hashes = dict(source_artifact_hashes or collect_checkpoint_artifact_hashes(source_ckpt_dir, eg2_proc_info=eg2_proc_info))
    if src_receipt.is_file():
        dst_receipt = calibrated_out_dir / "photo_box_split_receipt.json"
        dst_receipt.write_text(src_receipt.read_text(encoding="utf-8"), encoding="utf-8")
        _rebind_split_receipt_for_calibrated_ckpt(
            calibrated_out_dir,
            source_ckpt_dir=source_ckpt_dir,
            source_config_sha256=src_hashes.get("config_sha256"),
            source_safetensors_sha256=src_hashes.get("safetensors_sha256"),
            eg2_proc_info=eg2_proc_info,
        )
    ev_hashes = collect_checkpoint_artifact_hashes(calibrated_out_dir, eg2_proc_info=eg2_proc_info)
    src_tok_sha = src_hashes.get("tokenizer_bundle_sha256")
    ev_tok_sha = ev_hashes.get("tokenizer_bundle_sha256")
    if not src_tok_sha or ev_tok_sha != src_tok_sha:
        raise RuntimeError(
            f"Staged candidate tokenizer bundle hash mismatch vs source checkpoint: {ev_tok_sha} != {src_tok_sha}"
        )
    return ev_hashes


def evaluate_photo_box_dev_transfer(
    *,
    photo_box_dev_parquet: Path | None,
    photo_box_parquet: Path | None,
    real_cases: Sequence[Mapping[str, Any]],
    real_dir: Path,
    real_recs: Sequence[Mapping[str, Any]],
    scorer_fn: Any,
    ckpt_dir: Path | None = None,
    certification_mode: bool = True,
    dev_pos: int = 120,
    dev_neg: int = 80,
    seed: int = 20261219,
) -> dict[str, Any] | None:
    """Evaluate strictly disjoint ``photo_box_dev`` -> frozen ``tau_photo_dev_0fp`` -> ``real_box_cert_v2`` transfer.

    In ``certification_mode=True``, requires ``photo_box_dev_parquet`` backed by the
    checkpoint's training-produced ``photo_box_split_receipt.json`` (matching checkpoint
    binding, dev/train Parquet SHA-256s, and zero overlap with ``effective_train_family_hashes``),
    failing closed otherwise. Local re-carves or unreceipted dev splits are allowed ONLY
    when ``certification_mode=False`` and are flagged ``diagnostic_only_unverified_split=True``
    with ``cert_valid=False``.
    """
    import pyarrow.parquet as pq

    if photo_box_dev_parquet is None and photo_box_parquet is None:
        return None

    train_audit: dict[str, Any] | None = None
    dev_rows: list[dict[str, Any]] = []
    if certification_mode:
        if photo_box_dev_parquet is None or not photo_box_dev_parquet.is_file():
            raise ValueError(
                "Certification mode requires --photo-box-dev-parquet backed by checkpoint photo_box_split_receipt.json; "
                "local re-carving from --photo-box-parquet is diagnostic-only."
            )
        if ckpt_dir is None:
            raise ValueError(
                "Certification mode requires ckpt_dir containing training-produced photo_box_split_receipt.json."
            )
        t_dev = pq.read_table(str(photo_box_dev_parquet))
        for ridx in range(len(t_dev)):
            r = {c: t_dev[c][ridx].as_py() for c in t_dev.column_names}
            r["_pack_dir"] = str(photo_box_dev_parquet.parent)
            dev_rows.append(r)
        base_dir = photo_box_dev_parquet.parent
        dev_source = str(photo_box_dev_parquet)
        provenance = verify_checkpoint_photo_box_split_receipt(
            ckpt_dir=ckpt_dir,
            dev_parquet=photo_box_dev_parquet,
            dev_rows=dev_rows,
            dev_base_dir=base_dir,
            train_parquet=photo_box_parquet,
        )
        train_audit = {"mode": "checkpoint_split_receipt_verified", **provenance}
        cert_valid = True
        diagnostic_only = False
    else:
        cert_valid = False
        diagnostic_only = True
        if photo_box_dev_parquet is not None and photo_box_dev_parquet.is_file():
            t_dev = pq.read_table(str(photo_box_dev_parquet))
            for ridx in range(len(t_dev)):
                r = {c: t_dev[c][ridx].as_py() for c in t_dev.column_names}
                r["_pack_dir"] = str(photo_box_dev_parquet.parent)
                dev_rows.append(r)
            dev_source = str(photo_box_dev_parquet)
            base_dir = photo_box_dev_parquet.parent
            if photo_box_parquet is not None and photo_box_parquet.is_file():
                t_tr = pq.read_table(str(photo_box_parquet))
                train_rows = []
                for ridx in range(len(t_tr)):
                    r = {c: t_tr[c][ridx].as_py() for c in t_tr.column_names}
                    r["_pack_dir"] = str(photo_box_parquet.parent)
                    train_rows.append(r)
                train_audit = verify_photo_split_disjointness(
                    train_rows,
                    dev_rows,
                    name_a="photo_box_train",
                    name_b="photo_box_dev",
                    base_dir_a=photo_box_parquet.parent,
                    base_dir_b=base_dir,
                    raise_on_overlap=True,
                )
            reason = "unverified_standalone_dev_parquet_without_checkpoint_receipt"
        elif photo_box_parquet is not None and photo_box_parquet.is_file():
            t_all = pq.read_table(str(photo_box_parquet))
            all_rows = []
            for ridx in range(len(t_all)):
                r = {c: t_all[c][ridx].as_py() for c in t_all.column_names}
                r["_pack_dir"] = str(photo_box_parquet.parent)
                all_rows.append(r)
            _train_rows, dev_rows, split_audit = partition_photo_box_train_dev_disjoint(
                all_rows,
                dev_pos=int(dev_pos),
                dev_neg=int(dev_neg),
                seed=int(seed),
                base_dir=photo_box_parquet.parent,
                blocked_rows=real_cases,
                blocked_base_dir=real_dir,
            )
            train_audit = split_audit
            dev_source = f"diagnostic_recarve:{photo_box_parquet}"
            base_dir = photo_box_parquet.parent
            reason = "local_recarve_diagnostic_only_unverified_against_checkpoint_training"
        else:
            raise FileNotFoundError(
                f"Neither photo_box_dev_parquet ({photo_box_dev_parquet}) nor photo_box_parquet ({photo_box_parquet}) exists."
            )
        provenance = {
            "cert_valid": False,
            "diagnostic_only_unverified_split": True,
            "reason": reason,
        }

    cert_audit = verify_photo_split_disjointness(
        dev_rows,
        real_cases,
        name_a="photo_box_dev",
        name_b="real_box_cert_v2",
        base_dir_a=base_dir,
        base_dir_b=real_dir,
        raise_on_overlap=True,
    )

    pre_pos_rows: list[tuple[int, dict[str, Any], str]] = []
    pre_neg_rows: list[tuple[int, dict[str, Any], str]] = []
    rng = random.Random(int(seed))
    idxs = list(range(len(dev_rows)))
    rng.shuffle(idxs)
    for ridx in idxs:
        if len(pre_pos_rows) >= int(dev_pos) and len(pre_neg_rows) >= int(dev_neg):
            break
        r = dev_rows[ridx]
        pres = bool(r.get("present", r.get("gt_box") is not None))
        cid = str(r.get("id") or f"pdev_{ridx}")
        if pres and len(pre_pos_rows) < int(dev_pos):
            pre_pos_rows.append((ridx, r, cid))
        elif (not pres) and len(pre_neg_rows) < int(dev_neg):
            pre_neg_rows.append((ridx, r, cid))

    selected_pre_media = pre_pos_rows + pre_neg_rows
    expected_selected_ids = [cid for _, _, cid in selected_pre_media]
    undecodable_ids: list[str] = []
    selected_cases: list[dict[str, Any]] = []
    pdev_recs: list[dict[str, Any]] = []
    scorer_missing_media = 0
    scorer_non_finite = 0

    with tempfile.TemporaryDirectory() as tmpd:
        tmp_root = Path(tmpd)
        for ridx, r, cid in selected_pre_media:
            imgs_p = list(r.get("image_paths") or [])
            if len(imgs_p) < 2:
                pil_imgs = _decode_pil_images(r)
                if len(pil_imgs) < 2:
                    undecodable_ids.append(cid)
                    continue
                sc_p = tmp_root / f"pdev_{ridx}_sc.png"
                ex_p = tmp_root / f"pdev_{ridx}_ex.png"
                pil_imgs[0].save(sc_p)
                pil_imgs[1].save(ex_p)
                imgs_p = [str(sc_p), str(ex_p)]
            else:
                sc_resolved = resolve_panel_media_path(imgs_p[0], None, base_dir, fallback_subdir="images")
                ex_resolved = resolve_panel_media_path(imgs_p[1], None, base_dir, fallback_subdir="images")
                if sc_resolved is None or ex_resolved is None:
                    undecodable_ids.append(cid)
                    continue
            pres = bool(r.get("present", r.get("gt_box") is not None))
            selected_cases.append(
                {
                    "case_id": cid,
                    "scene_path": str(imgs_p[0]),
                    "exemplar_path": str(imgs_p[1]),
                    "state": str(r.get("state") or "<image> <image>"),
                    "instructions": str(r.get("question") or "Locate target."),
                    "present": pres,
                    "gt_box": r.get("gt_box"),
                    "difficulty": "photo_dev",
                }
            )

        if selected_cases:
            raw_scored = scorer_fn(selected_cases, base_dir)
            if isinstance(raw_scored, tuple) and len(raw_scored) == 3:
                _, pdev_recs, scorer_meta = raw_scored
                if isinstance(scorer_meta, Mapping):
                    cov_m = scorer_meta.get("manifest_coverage") if isinstance(scorer_meta.get("manifest_coverage"), Mapping) else {}
                    scorer_missing_media = max(
                        int(scorer_meta.get("missing_declared_media_count", 0)),
                        int((cov_m or {}).get("missing_declared_media_count", 0)),
                    )
                    scorer_non_finite = int(scorer_meta.get("non_finite_count", 0))
            else:
                pdev_recs = list(raw_scored)

    completeness = audit_calibration_completeness(
        "photo_box_dev",
        expected_selected_ids=expected_selected_ids,
        expected_pos_count=int(dev_pos),
        expected_neg_count=int(dev_neg),
        evaluated_records=pdev_recs,
        undecodable_ids=undecodable_ids,
        missing_declared_media_count=scorer_missing_media,
        scorer_non_finite_count=scorer_non_finite,
    )
    disjoint_blk = {
        "dev_source": dev_source,
        "vs_real_box_cert_v2": cert_audit,
        "vs_photo_box_train": train_audit,
    }
    if not completeness["completeness_ok"]:
        return {
            "cert_valid": cert_valid,
            "diagnostic_only_unverified_split": diagnostic_only,
            "fit_aborted_incomplete_calibration": True,
            "completeness_ok": False,
            "calibration_completeness": completeness,
            "provenance": provenance,
            "disjointness_audit": disjoint_blk,
            "dev_split_n": {"present": completeness["pos_count"], "absent": completeness["neg_count"]},
            "platt_params_fit_on_dev": None,
            "sealed_zero_leak_transfer": {
                "tau_dev_0fp_frozen": {
                    "threshold_logit": None,
                    "gated_acc50": None,
                    "present_recall_iou50": None,
                    "present_accept_rate": None,
                    "absent_fp_count": None,
                    "absent_fp_rate": None,
                    "absent_fp_cp95_upper": None,
                }
            },
            "tau_photo_dev_0fp_summary": {
                "cert_valid": cert_valid,
                "diagnostic_only_unverified_split": diagnostic_only,
                "fit_aborted_incomplete_calibration": True,
                "completeness_ok": False,
                "threshold_logit": None,
                "present_recall_iou50": None,
                "present_accept_rate": None,
                "absent_fp_count": None,
                "absent_fp_rate": None,
                "absent_fp_cp95_upper": None,
            },
        }

    xfer = _augment_transfer_cp95(real_recs, fit_dev_and_transfer_to_sealed(pdev_recs, real_recs))
    for blk in (xfer.get("sealed_zero_leak_transfer") or {}).values():
        if isinstance(blk, dict):
            blk["present_recall_iou50"] = blk["gated_acc50"]
            blk["present_accept_rate"] = round(1.0 - float(blk.get("pos_abstain_rate", 0.0)), 4)
    rxp = xfer["sealed_zero_leak_transfer"]["tau_dev_0fp_frozen"]
    xfer["cert_valid"] = cert_valid
    xfer["diagnostic_only_unverified_split"] = diagnostic_only
    xfer["fit_aborted_incomplete_calibration"] = False
    xfer["completeness_ok"] = True
    xfer["calibration_completeness"] = completeness
    xfer["provenance"] = provenance
    xfer["disjointness_audit"] = disjoint_blk
    xfer["tau_photo_dev_0fp_summary"] = {
        "cert_valid": cert_valid,
        "diagnostic_only_unverified_split": diagnostic_only,
        "fit_aborted_incomplete_calibration": False,
        "completeness_ok": True,
        "threshold_logit": rxp["threshold_logit"],
        "present_recall_iou50": rxp["gated_acc50"],
        "present_accept_rate": rxp["present_accept_rate"],
        "absent_fp_count": rxp["absent_fp_count"],
        "absent_fp_rate": rxp["absent_fp_rate"],
        "absent_fp_cp95_upper": rxp["absent_fp_cp95_upper"],
    }
    return xfer


DEFAULT_GRAFT_PROMOTION_GATES: dict[str, float] = {
    "min_photo_present_recall_iou50": 0.85,
    "max_photo_absent_fp_count": 0.0,
    "max_photo_absent_fp_cp95_upper": 0.01,
    "min_real_box_raw_acc50": 0.85,
    "min_multi_image_raw_acc50": 0.95,
    "max_multi_image_absent_fp_count": 0.0,
    "min_audio_sealed_acc": 0.88,
    "min_realworld_vqa_acc": 0.6251,
    "min_realworld_blank_lift_pp": 0.0,
    "min_realworld_swap_lift_pp": 0.0,
}

def _check_finite_range(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> tuple[float | None, str | None]:
    if val is None or isinstance(val, bool):
        return None, f"nonfinite_or_out_of_range:{name}={val!r}"
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None, f"nonfinite_or_out_of_range:{name}={val!r}"
    if not math.isfinite(fval):
        return None, f"nonfinite_or_out_of_range:{name}={val!r}"
    if (min_val is not None and fval < min_val) or (max_val is not None and fval > max_val):
        return None, f"nonfinite_or_out_of_range:{name}={fval}"
    return fval, None


def _check_ratio_pair(val: Any, name: str) -> tuple[tuple[int, int] | None, str | None]:
    if not isinstance(val, str) or "/" not in val:
        return None, f"invalid_ratio_pair:{name}={val!r}"
    parts = val.split("/", 1)
    try:
        num = int(parts[0].strip())
        den = int(parts[1].strip())
    except ValueError:
        return None, f"invalid_ratio_pair:{name}={val!r}"
    if den <= 0 or num < 0 or num > den:
        return None, f"invalid_ratio_pair:{name}={num}/{den}"
    return (num, den), None


def _check_panel_manifest_coverage(
    panel: Mapping[str, Any],
    panel_name: str,
    *,
    spec: Mapping[str, Any] | None,
    reported_n: int | None = None,
) -> list[str]:
    issues: list[str] = []
    nf_val = panel.get("non_finite_count", 0)
    nf_chk, nf_err = _check_finite_range(nf_val, f"{panel_name}.non_finite_count", min_val=0.0, max_val=0.0)
    if nf_err is not None or (nf_chk is not None and int(nf_chk) != 0):
        issues.append(nf_err or f"nonfinite_or_out_of_range:{panel_name}.non_finite_count={nf_val!r}")

    cov = panel.get("manifest_coverage")
    if not isinstance(cov, Mapping):
        miss_media_panel = int(panel.get("missing_declared_media_count", 0))
        if miss_media_panel != 0:
            issues.append(f"missing_declared_media:{panel_name}:count={miss_media_panel}")
        issues.append(f"coverage_missing:{panel_name}.manifest_coverage")
        return issues

    miss_media_n = int(cov.get("missing_declared_media_count", panel.get("missing_declared_media_count", 0)))
    if miss_media_n != 0:
        issues.append(f"missing_declared_media:{panel_name}:count={miss_media_n}")

    exp_cnt_raw = cov.get("expected_count")
    eval_cnt_raw = cov.get("evaluated_count")
    exp_cnt, exp_err = _check_finite_range(exp_cnt_raw, f"{panel_name}.expected_count", min_val=1.0)
    eval_cnt, eval_err = _check_finite_range(eval_cnt_raw, f"{panel_name}.evaluated_count", min_val=1.0)
    if exp_err is not None or eval_err is not None:
        if exp_err:
            issues.append(exp_err)
        if eval_err:
            issues.append(eval_err)
        return issues

    assert exp_cnt is not None and eval_cnt is not None
    exp_i = int(exp_cnt)
    eval_i = int(eval_cnt)
    if exp_i != exp_cnt or eval_i != eval_cnt:
        issues.append(f"coverage_non_integer:{panel_name}")
    if eval_i != exp_i:
        issues.append(f"coverage_truncated:{panel_name}:evaluated={eval_i}/expected={exp_i}")
    if reported_n is not None and (reported_n != exp_i or reported_n != eval_i):
        issues.append(f"coverage_count_mismatch:{panel_name}:reported={reported_n}/evaluated={eval_i}/expected={exp_i}")

    if int(cov.get("missing_count", 0)) != 0:
        issues.append(f"coverage_missing_cases:{panel_name}:missing={cov.get('missing_count')}")
    if int(cov.get("extra_count", 0)) != 0:
        issues.append(f"coverage_extra_cases:{panel_name}:extra={cov.get('extra_count')}")
    if int(cov.get("duplicate_count", 0)) != 0:
        issues.append(f"coverage_duplicate_cases:{panel_name}:dup={cov.get('duplicate_count')}")

    exp_sha = str(cov.get("expected_case_ids_sha256") or "")
    eval_sha = str(cov.get("evaluated_case_ids_sha256") or "")
    if len(exp_sha) != 64 or len(eval_sha) != 64 or not hmac.compare_digest(exp_sha, eval_sha):
        issues.append(f"coverage_digest_mismatch:{panel_name}")
    if not bool(cov.get("coverage_complete", False)):
        issues.append(f"coverage_incomplete:{panel_name}")

    if not isinstance(spec, Mapping):
        issues.append(f"counterfeit_or_unpinned_manifest:{panel_name}:missing_immutable_spec")
        return issues

    pinned_n = spec.get("expected_count")
    if pinned_n is not None and (exp_i != int(pinned_n) or eval_i != int(pinned_n)):
        issues.append(f"coverage_pinned_count_mismatch:{panel_name}:got={eval_i}/pinned={int(pinned_n)}")

    pinned_ids_sha = str(spec.get("expected_case_ids_sha256") or "")
    pinned_content_sha = str(spec.get("expected_content_identity_sha256") or "")
    pinned_file_sha = str(spec.get("expected_manifest_file_sha256") or "")
    if len(pinned_ids_sha) != 64 or len(pinned_content_sha) != 64:
        issues.append(f"counterfeit_or_unpinned_manifest:{panel_name}:unpinned_spec_digests")
        return issues

    if not eval_sha or not hmac.compare_digest(eval_sha, pinned_ids_sha):
        issues.append(f"counterfeit_or_unpinned_manifest:{panel_name}:case_ids_sha256_mismatch")

    content_sha = str(cov.get("content_identity_sha256") or "")
    if len(content_sha) != 64 or not hmac.compare_digest(content_sha, pinned_content_sha):
        issues.append(f"counterfeit_or_unpinned_manifest:{panel_name}:content_identity_sha256_mismatch")

    if pinned_file_sha:
        file_sha = str(cov.get("manifest_file_sha256") or "")
        if len(file_sha) != 64 or not hmac.compare_digest(file_sha, pinned_file_sha):
            issues.append(f"counterfeit_or_unpinned_manifest:{panel_name}:manifest_file_sha256_mismatch")

    if cov.get("media_integrity_errors"):
        issues.append(f"counterfeit_or_unpinned_manifest:{panel_name}:media_integrity_mismatch")

    scope = str(cov.get("coverage_scope") or "")
    if not bool(cov.get("pinned_identity_verified", False)) or scope != "pinned_immutable_manifest_verified":
        issues.append(f"counterfeit_or_unpinned_manifest:{panel_name}:{scope or 'unverified_scope'}")
    return issues


def _check_calibration_completeness_receipt(
    cal: Mapping[str, Any] | None,
    name: str,
    *,
    pinned_pos: int | None = None,
    pinned_neg: int | None = None,
) -> list[str]:
    issues: list[str] = []
    if not isinstance(cal, Mapping):
        return [f"calibration_completeness_missing:{name}"]
    if bool(cal.get("fit_aborted_incomplete_calibration", False)):
        issues.append(f"calibration_fit_aborted:{name}")
    if not bool(cal.get("completeness_ok", False)):
        issues.append(f"calibration_incomplete:{name}")

    exp_pos_v, err_ep = _check_finite_range(cal.get("expected_pos_count"), f"{name}.expected_pos_count", min_val=1.0)
    exp_neg_v, err_en = _check_finite_range(cal.get("expected_neg_count"), f"{name}.expected_neg_count", min_val=1.0)
    ev_pos_v, err_vp = _check_finite_range(cal.get("pos_count"), f"{name}.pos_count", min_val=0.0)
    ev_neg_v, err_vn = _check_finite_range(cal.get("neg_count"), f"{name}.neg_count", min_val=0.0)
    exp_cnt_v, err_ec = _check_finite_range(cal.get("expected_count"), f"{name}.expected_count", min_val=1.0)
    ev_cnt_v, err_vc = _check_finite_range(cal.get("evaluated_unique_count"), f"{name}.evaluated_unique_count", min_val=0.0)
    undec_v, err_u = _check_finite_range(cal.get("undecodable_count", 0), f"{name}.undecodable_count", min_val=0.0, max_val=0.0)
    nf_v, err_nf = _check_finite_range(cal.get("non_finite_count", 0), f"{name}.non_finite_count", min_val=0.0, max_val=0.0)
    dup_v, err_d = _check_finite_range(cal.get("duplicate_count", 0), f"{name}.duplicate_count", min_val=0.0, max_val=0.0)
    exp_dup_v, err_ed = _check_finite_range(
        cal.get("expected_duplicate_count", 0), f"{name}.expected_duplicate_count", min_val=0.0, max_val=0.0
    )
    for err in (err_ep, err_en, err_vp, err_vn, err_ec, err_vc, err_u, err_nf, err_d, err_ed):
        if err is not None:
            issues.append(err)

    if any(x is None for x in (exp_pos_v, exp_neg_v, ev_pos_v, ev_neg_v, exp_cnt_v, ev_cnt_v)):
        return issues

    exp_pos_i = int(exp_pos_v)
    exp_neg_i = int(exp_neg_v)
    ev_pos_i = int(ev_pos_v)
    ev_neg_i = int(ev_neg_v)
    exp_cnt_i = int(exp_cnt_v)
    ev_cnt_i = int(ev_cnt_v)

    if exp_cnt_i != (exp_pos_i + exp_neg_i):
        issues.append(f"calibration_expected_total_mismatch:{name}:{exp_cnt_i}!={exp_pos_i}+{exp_neg_i}")
    if ev_pos_i != exp_pos_i or ev_neg_i != exp_neg_i:
        issues.append(f"calibration_class_count_mismatch:{name}:{ev_pos_i}+{ev_neg_i}!={exp_pos_i}+{exp_neg_i}")
    if ev_cnt_i != exp_cnt_i:
        issues.append(f"calibration_unique_count_mismatch:{name}:{ev_cnt_i}!={exp_cnt_i}")
    if pinned_pos is not None and exp_pos_i != int(pinned_pos):
        issues.append(f"calibration_pinned_pos_mismatch:{name}:{exp_pos_i}!={int(pinned_pos)}")
    if pinned_neg is not None and exp_neg_i != int(pinned_neg):
        issues.append(f"calibration_pinned_neg_mismatch:{name}:{exp_neg_i}!={int(pinned_neg)}")

    if cal.get("missing_ids"):
        issues.append(f"calibration_missing_ids:{name}:count={len(cal['missing_ids'])}")
    if cal.get("extra_ids"):
        issues.append(f"calibration_extra_ids:{name}:count={len(cal['extra_ids'])}")
    if cal.get("class_conflict_ids"):
        issues.append(f"calibration_class_conflict_ids:{name}:count={len(cal['class_conflict_ids'])}")

    exp_sha = str(cal.get("expected_selected_ids_sha256") or "")
    ev_sha = str(cal.get("evaluated_ids_sha256") or "")
    if len(exp_sha) != 64 or len(ev_sha) != 64 or not hmac.compare_digest(exp_sha, ev_sha):
        issues.append(f"calibration_ids_digest_mismatch:{name}")

    sel_ids = cal.get("expected_selected_case_ids")
    if sel_ids is not None:
        sel_list = [str(x).strip() for x in sel_ids if str(x).strip()]
        if len(sel_list) != exp_cnt_i or not hmac.compare_digest(_case_ids_sha256(sel_list), exp_sha):
            issues.append(f"calibration_selected_list_digest_mismatch:{name}")
    ev_ids = cal.get("evaluated_unique_ids")
    if ev_ids is not None:
        ev_list = [str(x).strip() for x in ev_ids if str(x).strip()]
        if len(ev_list) != ev_cnt_i or not hmac.compare_digest(_case_ids_sha256(ev_list), ev_sha):
            issues.append(f"calibration_evaluated_list_digest_mismatch:{name}")
    return issues


def build_graft_eval_verdicts(
    *,
    inv: Mapping[str, Any],
    fixed1k_res: Mapping[str, Any],
    real_meta: Mapping[str, Any] | None,
    photo_dev_xfer: Mapping[str, Any] | None,
    proc_meta: Mapping[str, Any] | None,
    proc_xfer: Mapping[str, Any] | None,
    audio_res: Mapping[str, Any] | None,
    rw_res: Mapping[str, Any] | None,
    real_xfer: Mapping[str, Any] | None = None,
    gates: Mapping[str, float] | None = None,
    pinned_manifest_specs: Mapping[str, Mapping[str, Any]] | None = None,
    photo_calibration_completeness: Mapping[str, Any] | None = None,
    synthetic_calibration_completeness: Mapping[str, Any] | None = None,
    dev_meta: Mapping[str, Any] | None = None,
    eg2_proc_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute strictly separated structural, provenance, and promotion verdicts.

    Structural invariants and split provenance can never emit ``PROMOTE_ELIGIBLE`` when
    any required evaluation panel or calibration fit is missing, truncated, incomplete,
    non-finite/out-of-range, or below its quality threshold.
    """
    g = {**DEFAULT_GRAFT_PROMOTION_GATES, **(dict(gates) if gates is not None else {})}
    specs = DEFAULT_PINNED_PANEL_MANIFEST_SPECS if pinned_manifest_specs is None else dict(pinned_manifest_specs)
    use_default_pinned_cal = pinned_manifest_specs is None
    blockers: list[str] = []

    inv_ok = bool(inv.get("inventory_ok", False))
    parity_ok = bool(fixed1k_res.get("parity_pass", False))
    cobatch_ok = bool(fixed1k_res.get("cobatch_checked", False))
    coverage_ok = bool(fixed1k_res.get("coverage_ok", False))
    finite_ok = int(fixed1k_res.get("non_finite_count", 0)) == 0 and int(fixed1k_res.get("cobatch_non_finite_count", 0)) == 0
    rows_tot = int(fixed1k_res.get("rows_total", fixed1k_res.get("rows_checked", 0)))
    rows_chk = int(fixed1k_res.get("rows_checked", 0))
    rows_skip = int(fixed1k_res.get("rows_skipped", 0))
    qs_skip = int(fixed1k_res.get("questions_skipped", 0))

    f1k_metric_errs: list[str] = []
    for k in (
        "max_abs_diff_raw_logits",
        "max_abs_diff_calibrated_logits",
        "max_abs_diff_probs",
        "cobatched_pure_text_max_abs_diff_probs",
    ):
        if k in fixed1k_res:
            fv, fe = _check_finite_range(fixed1k_res.get(k), f"fixed1k.{k}", min_val=0.0, max_val=0.0)
            if fe is not None or fv != 0.0:
                f1k_metric_errs.append(fe or f"nonfinite_or_out_of_range:fixed1k.{k}={fixed1k_res.get(k)!r}")
    if "exact_top1_agreement" in fixed1k_res:
        _, te = _check_finite_range(fixed1k_res.get("exact_top1_agreement"), "fixed1k.exact_top1_agreement", min_val=0.0, max_val=1.0)
        if te is not None:
            f1k_metric_errs.append(te)

    f1k_cov_errs = _check_panel_manifest_coverage(
        fixed1k_res,
        "fixed1k",
        spec=specs.get("fixed1k"),
        reported_n=rows_chk,
    )
    if rows_tot <= 0 or rows_chk != rows_tot or rows_skip != 0 or qs_skip != 0:
        f1k_cov_errs.append(f"fixed1k:incomplete_rows(checked={rows_chk}/total={rows_tot},skipped_r={rows_skip},skipped_q={qs_skip})")

    structural_checks_pass = bool(
        inv_ok and parity_ok and cobatch_ok and coverage_ok and finite_ok and (not f1k_metric_errs) and (not f1k_cov_errs)
    )

    if not inv_ok:
        blockers.append("structural:inventory_not_ok")
    if not parity_ok:
        blockers.append("structural:fixed1k_parity_failed")
    if not cobatch_ok:
        blockers.append("structural:fixed1k_cobatch_not_checked")
    if not coverage_ok:
        blockers.append("structural:fixed1k_incomplete_coverage")
    if not finite_ok:
        blockers.append("structural:fixed1k_non_finite_outputs")
    blockers.extend(f1k_metric_errs)
    blockers.extend(f1k_cov_errs)

    # Provenance status for Photo Box dev transfer
    if photo_dev_xfer is None:
        photo_provenance_status = "MISSING_OR_NOT_RUN"
        blockers.append("missing_panel:photo_box_dev_transfer")
    elif bool(photo_dev_xfer.get("diagnostic_only_unverified_split", False)):
        photo_provenance_status = "DIAGNOSTIC_ONLY_UNVERIFIED_SPLIT"
        blockers.append("photo_provenance:DIAGNOSTIC_ONLY_UNVERIFIED_SPLIT")
    elif bool(photo_dev_xfer.get("cert_valid", False)):
        photo_provenance_status = "VERIFIED"
    else:
        photo_provenance_status = "FAILED"
        blockers.append("photo_provenance:FAILED")

    if photo_dev_xfer is not None:
        rxp = photo_dev_xfer.get("tau_photo_dev_0fp_summary") or {}
        _, tau_err = _check_finite_range(rxp.get("threshold_logit"), "photo_box.threshold_logit", min_val=-1e6, max_val=1e6)
        if tau_err:
            blockers.append(tau_err)

        recall_v, recall_err = _check_finite_range(
            rxp.get("present_recall_iou50"), "photo_box.present_recall_iou50", min_val=0.0, max_val=1.0
        )
        if recall_err is not None:
            blockers.append(recall_err)
        elif recall_v < g["min_photo_present_recall_iou50"]:
            blockers.append(f"photo_box:present_recall_iou50={recall_v:.4f}<{g['min_photo_present_recall_iou50']}")

        _, accept_err = _check_finite_range(
            rxp.get("present_accept_rate"), "photo_box.present_accept_rate", min_val=0.0, max_val=1.0
        )
        if accept_err is not None:
            blockers.append(accept_err)

        fp_pair, fp_err = _check_ratio_pair(rxp.get("absent_fp_count"), "photo_box.absent_fp_count")
        if fp_err is not None:
            blockers.append(fp_err)
        elif fp_pair[0] > int(g["max_photo_absent_fp_count"]):
            blockers.append(
                f"photo_box:absent_fp_count={fp_pair[0]}/{fp_pair[1]}>{int(g['max_photo_absent_fp_count'])}"
            )

        fp_rate_v, fp_rate_err = _check_finite_range(rxp.get("absent_fp_rate"), "photo_box.absent_fp_rate", min_val=0.0, max_val=1.0)
        if fp_rate_err is not None:
            blockers.append(fp_rate_err)
        elif fp_pair is not None and abs(fp_rate_v - (fp_pair[0] / fp_pair[1])) > 0.005:
            blockers.append(f"nonfinite_or_out_of_range:photo_box.absent_fp_rate={fp_rate_v}_vs_{fp_pair[0]}/{fp_pair[1]}")

        cp95_v, cp95_err = _check_finite_range(
            rxp.get("absent_fp_cp95_upper"), "photo_box.absent_fp_cp95_upper", min_val=0.0, max_val=1.0
        )
        if cp95_err is not None:
            blockers.append(cp95_err)
        elif cp95_v > g["max_photo_absent_fp_cp95_upper"]:
            blockers.append(f"photo_box:absent_fp_cp95_upper={cp95_v:.4f}>{g['max_photo_absent_fp_cp95_upper']}")

    if real_meta is None:
        blockers.append("missing_panel:real_box_cert_v2")
    else:
        rm = real_meta.get("raw_metrics") or {}
        rp_i = int(rm.get("n_present", 0))
        ra_i = int(rm.get("n_absent", 0))
        rb_spec = specs.get("real_box_cert_v2") or {}
        if rp_i <= 0 or ra_i <= 0:
            blockers.append("real_box_cert_v2:incomplete_counts")
        elif (
            (rb_spec.get("expected_n_present") is not None and rp_i != int(rb_spec["expected_n_present"]))
            or (rb_spec.get("expected_n_absent") is not None and ra_i != int(rb_spec["expected_n_absent"]))
        ):
            blockers.append(
                f"real_box_cert_v2:split_count_mismatch({rp_i}+{ra_i} vs {rb_spec.get('expected_n_present')}+{rb_spec.get('expected_n_absent')})"
            )
        if int(real_meta.get("errors", 0)) != 0:
            blockers.append(f"real_box_cert_v2:errors={real_meta.get('errors')}")
        blockers.extend(
            _check_panel_manifest_coverage(
                real_meta,
                "real_box_cert_v2",
                spec=specs.get("real_box_cert_v2"),
                reported_n=rp_i + ra_i,
            )
        )
        r_acc50, r_acc_err = _check_finite_range(rm.get("acc50"), "real_box_cert_v2.raw_acc50", min_val=0.0, max_val=1.0)
        if r_acc_err is not None:
            blockers.append(r_acc_err)
        elif r_acc50 < g["min_real_box_raw_acc50"]:
            blockers.append(f"real_box_cert_v2:raw_acc50={r_acc50:.4f}<{g['min_real_box_raw_acc50']}")
        for mkey in ("point_acc", "miou"):
            if mkey in rm:
                _, me = _check_finite_range(rm.get(mkey), f"real_box_cert_v2.{mkey}", min_val=0.0, max_val=1.0)
                if me is not None:
                    blockers.append(me)
        if "auroc" in real_meta:
            _, ae = _check_finite_range(real_meta.get("auroc"), "real_box_cert_v2.auroc", min_val=0.0, max_val=1.0)
            if ae is not None:
                blockers.append(ae)
        if real_xfer is not None:
            rx = (real_xfer.get("sealed_zero_leak_transfer") or {}).get("tau_dev_0fp_frozen") or {}
            _, rxg_err = _check_finite_range(rx.get("gated_acc50"), "real_box_cert_v2.tau_dev_0fp.gated_acc50", min_val=0.0, max_val=1.0)
            if rxg_err is not None:
                blockers.append(rxg_err)
            _, rxf_err = _check_ratio_pair(rx.get("absent_fp_count"), "real_box_cert_v2.tau_dev_0fp.absent_fp_count")
            if rxf_err is not None:
                blockers.append(rxf_err)

    if proc_meta is None or proc_xfer is None:
        blockers.append("missing_panel:multi_image_box_cert_v2")
    else:
        pm = proc_meta.get("raw_metrics") or {}
        pp_i = int(pm.get("n_present", 0))
        pa_i = int(pm.get("n_absent", 0))
        mb_spec = specs.get("multi_image_box_cert_v2") or {}
        if pp_i <= 0 or pa_i <= 0:
            blockers.append("multi_image_box_cert_v2:incomplete_counts")
        elif (
            (mb_spec.get("expected_n_present") is not None and pp_i != int(mb_spec["expected_n_present"]))
            or (mb_spec.get("expected_n_absent") is not None and pa_i != int(mb_spec["expected_n_absent"]))
        ):
            blockers.append(
                f"multi_image_box_cert_v2:split_count_mismatch({pp_i}+{pa_i} vs {mb_spec.get('expected_n_present')}+{mb_spec.get('expected_n_absent')})"
            )
        if int(proc_meta.get("errors", 0)) != 0:
            blockers.append(f"multi_image_box_cert_v2:errors={proc_meta.get('errors')}")
        blockers.extend(
            _check_panel_manifest_coverage(
                proc_meta,
                "multi_image_box_cert_v2",
                spec=specs.get("multi_image_box_cert_v2"),
                reported_n=pp_i + pa_i,
            )
        )
        m_acc50, m_acc_err = _check_finite_range(pm.get("acc50"), "multi_image_box_cert_v2.raw_acc50", min_val=0.0, max_val=1.0)
        if m_acc_err is not None:
            blockers.append(m_acc_err)
        elif m_acc50 < g["min_multi_image_raw_acc50"]:
            blockers.append(f"multi_image_box_cert_v2:raw_acc50={m_acc50:.4f}<{g['min_multi_image_raw_acc50']}")
        for mkey in ("point_acc", "miou"):
            if mkey in pm:
                _, me = _check_finite_range(pm.get(mkey), f"multi_image_box_cert_v2.{mkey}", min_val=0.0, max_val=1.0)
                if me is not None:
                    blockers.append(me)
        if "auroc" in proc_meta:
            _, ae = _check_finite_range(proc_meta.get("auroc"), "multi_image_box_cert_v2.auroc", min_val=0.0, max_val=1.0)
            if ae is not None:
                blockers.append(ae)

        px = (proc_xfer.get("sealed_zero_leak_transfer") or {}).get("tau_dev_0fp_frozen") or {}
        _, pxg_err = _check_finite_range(px.get("gated_acc50"), "multi_image_box_cert_v2.tau_dev_0fp.gated_acc50", min_val=0.0, max_val=1.0)
        if pxg_err is not None:
            blockers.append(pxg_err)
        m_fp, m_fp_err = _check_ratio_pair(px.get("absent_fp_count"), "multi_image_box_cert_v2.absent_fp_count")
        if m_fp_err is not None:
            blockers.append(m_fp_err)
        elif m_fp[0] > int(g["max_multi_image_absent_fp_count"]):
            blockers.append(
                f"multi_image_box_cert_v2:absent_fp_count={m_fp[0]}/{m_fp[1]}>{int(g['max_multi_image_absent_fp_count'])}"
            )

    if audio_res is None:
        blockers.append("missing_panel:audio_decision_sealed_v1")
    else:
        aud_n, aud_n_err = _check_finite_range(audio_res.get("n"), "audio_decision_sealed_v1.n", min_val=1.0)
        if aud_n_err is not None:
            blockers.append(aud_n_err)
        else:
            aud_n_i = int(aud_n)
            if "correct" in audio_res:
                _, corr_err = _check_finite_range(
                    audio_res.get("correct"), "audio_decision_sealed_v1.correct", min_val=0.0, max_val=float(aud_n_i)
                )
                if corr_err is not None:
                    blockers.append(corr_err)
            blockers.extend(
                _check_panel_manifest_coverage(
                    audio_res,
                    "audio_decision_sealed_v1",
                    spec=specs.get("audio_decision_sealed_v1"),
                    reported_n=aud_n_i,
                )
            )
            aud_acc, aud_acc_err = _check_finite_range(
                audio_res.get("accuracy"), "audio_decision_sealed_v1.accuracy", min_val=0.0, max_val=1.0
            )
            if aud_acc_err is not None:
                blockers.append(aud_acc_err)
            elif aud_acc < g["min_audio_sealed_acc"]:
                blockers.append(f"audio_decision_sealed_v1:accuracy={aud_acc:.4f}<{g['min_audio_sealed_acc']}")
            if "brier" in audio_res:
                _, br_err = _check_finite_range(audio_res.get("brier"), "audio_decision_sealed_v1.brier", min_val=0.0, max_val=2.0)
                if br_err is not None:
                    blockers.append(br_err)

    if rw_res is None:
        blockers.append("missing_panel:realworld_multimodal_v2")
    else:
        rw_n, rw_n_err = _check_finite_range(rw_res.get("n"), "realworld_multimodal_v2.n", min_val=1.0)
        if rw_n_err is not None:
            blockers.append(rw_n_err)
        else:
            rw_n_i = int(rw_n)
            blockers.extend(
                _check_panel_manifest_coverage(
                    rw_res,
                    "realworld_multimodal_v2",
                    spec=specs.get("realworld_multimodal_v2"),
                    reported_n=rw_n_i,
                )
            )
            rw_acc, rw_acc_err = _check_finite_range(
                rw_res.get("real_acc"), "realworld_multimodal_v2.real_acc", min_val=0.0, max_val=1.0
            )
            if rw_acc_err is not None:
                blockers.append(rw_acc_err)
            elif rw_acc < g["min_realworld_vqa_acc"]:
                blockers.append(f"realworld_multimodal_v2:real_acc={rw_acc:.4f}<{g['min_realworld_vqa_acc']}")

            for opt_rate in ("blank_acc", "swap_acc", "flip_rate"):
                if opt_rate in rw_res:
                    _, rate_err = _check_finite_range(
                        rw_res.get(opt_rate), f"realworld_multimodal_v2.{opt_rate}", min_val=0.0, max_val=1.0
                    )
                    if rate_err is not None:
                        blockers.append(rate_err)

            bl_lift, bl_err = _check_finite_range(
                rw_res.get("real_minus_blank_lift_pp"),
                "realworld_multimodal_v2.real_minus_blank_lift_pp",
                min_val=-100.0,
                max_val=100.0,
            )
            if bl_err is not None:
                blockers.append(bl_err)
            elif bl_lift <= g["min_realworld_blank_lift_pp"]:
                blockers.append(f"realworld_multimodal_v2:blank_lift_pp={bl_lift}<={g['min_realworld_blank_lift_pp']}")

            sw_lift, sw_err = _check_finite_range(
                rw_res.get("real_minus_swap_lift_pp"),
                "realworld_multimodal_v2.real_minus_swap_lift_pp",
                min_val=-100.0,
                max_val=100.0,
            )
            if sw_err is not None:
                blockers.append(sw_err)
            elif sw_lift <= g["min_realworld_swap_lift_pp"]:
                blockers.append(f"realworld_multimodal_v2:swap_lift_pp={sw_lift}<={g['min_realworld_swap_lift_pp']}")

    # Explicit calibration completeness verification for both Photo Box dev and Synthetic dev
    photo_cal = (
        photo_calibration_completeness
        if photo_calibration_completeness is not None
        else ((photo_dev_xfer or {}).get("calibration_completeness") if isinstance(photo_dev_xfer, Mapping) else None)
    )
    syn_cal = synthetic_calibration_completeness
    if syn_cal is None:
        for cand in (proc_xfer, real_xfer, dev_meta):
            if isinstance(cand, Mapping) and cand.get("calibration_completeness") is not None:
                syn_cal = cand.get("calibration_completeness")
                break

    p_spec = specs.get("photo_box_dev") if isinstance(specs.get("photo_box_dev"), Mapping) else None
    p_pin_pos = (
        int(p_spec["expected_n_present"])
        if (p_spec is not None and p_spec.get("expected_n_present") is not None)
        else (DEFAULT_CALIBRATION_EXPECTED_COUNTS["photo_box_dev"][0] if use_default_pinned_cal else None)
    )
    p_pin_neg = (
        int(p_spec["expected_n_absent"])
        if (p_spec is not None and p_spec.get("expected_n_absent") is not None)
        else (DEFAULT_CALIBRATION_EXPECTED_COUNTS["photo_box_dev"][1] if use_default_pinned_cal else None)
    )
    s_spec = specs.get("dev_cal_v2") if isinstance(specs.get("dev_cal_v2"), Mapping) else None
    s_pin_pos = (
        int(s_spec["expected_n_present"])
        if (s_spec is not None and s_spec.get("expected_n_present") is not None)
        else (DEFAULT_CALIBRATION_EXPECTED_COUNTS["dev_cal_v2"][0] if use_default_pinned_cal else None)
    )
    s_pin_neg = (
        int(s_spec["expected_n_absent"])
        if (s_spec is not None and s_spec.get("expected_n_absent") is not None)
        else (DEFAULT_CALIBRATION_EXPECTED_COUNTS["dev_cal_v2"][1] if use_default_pinned_cal else None)
    )

    if isinstance(photo_dev_xfer, Mapping) and bool(photo_dev_xfer.get("fit_aborted_incomplete_calibration", False)):
        blockers.append("calibration_fit_aborted:photo_box_dev")
    blockers.extend(
        _check_calibration_completeness_receipt(photo_cal, "photo_box_dev", pinned_pos=p_pin_pos, pinned_neg=p_pin_neg)
    )

    for xfer_lbl, xfer_blk in (("multi_image_box_cert_v2", proc_xfer), ("real_box_cert_v2", real_xfer)):
        if isinstance(xfer_blk, Mapping) and bool(xfer_blk.get("fit_aborted_incomplete_calibration", False)):
            blockers.append(f"calibration_fit_aborted:dev_cal_v2:{xfer_lbl}")
        if isinstance(xfer_blk, Mapping) and isinstance(xfer_blk.get("calibration_completeness"), Mapping):
            if not bool(xfer_blk["calibration_completeness"].get("completeness_ok", False)):
                blockers.append(f"calibration_incomplete:dev_cal_v2:{xfer_lbl}")
    blockers.extend(
        _check_calibration_completeness_receipt(syn_cal, "dev_cal_v2", pinned_pos=s_pin_pos, pinned_neg=s_pin_neg)
    )

    eg2_prov_kind: str | None = None
    if isinstance(eg2_proc_info, Mapping):
        eg2_prov_kind = str(eg2_proc_info.get("eg2_processor_provenance_kind") or "fallback_source_string_only")
        if eg2_prov_kind != "verified_nonempty_asset_manifest":
            blockers.append("eg2_processor_fallback_only")

    # Deduplicate blockers while preserving deterministic order
    blockers = list(dict.fromkeys(blockers))

    promotion_eligible = len(blockers) == 0
    promotion_verdict = "PROMOTE_ELIGIBLE" if promotion_eligible else "HOLD_DO_NOT_PROMOTE"
    return {
        "structural_checks_pass": structural_checks_pass,
        "photo_provenance_status": photo_provenance_status,
        "eg2_processor_provenance_kind": eg2_prov_kind,
        "photo_calibration_completeness": dict(photo_cal) if isinstance(photo_cal, Mapping) else None,
        "synthetic_calibration_completeness": dict(syn_cal) if isinstance(syn_cal, Mapping) else None,
        "promotion_verdict": promotion_verdict,
        "promotion_eligible": promotion_eligible,
        "promotion_blockers": blockers,
        "promotion_gates": g,
        "pinned_manifest_specs": specs,
    }


def _fmt_frozen_transfer_summary(xfer: Mapping[str, Any] | None) -> str:
    if not isinstance(xfer, Mapping):
        return "`tau_dev_0fp` MISSING"
    tau = ((xfer.get("sealed_zero_leak_transfer") or {}).get("tau_dev_0fp_frozen") or {})
    if bool(xfer.get("fit_aborted_incomplete_calibration", False)) or tau.get("gated_acc50") is None:
        return "`tau_dev_0fp` ABORTED_INCOMPLETE_CALIBRATION (`threshold_logit=None`)"
    return (
        f"`tau_dev_0fp` Gated Acc@50 `{tau['gated_acc50']*100:.2f}%`, "
        f"Absent FP `{tau['absent_fp_count']}` (`CP95 UB={tau['absent_fp_cp95_upper']*100:.2f}%`)"
    )


def format_graft_eval_markdown(report: Mapping[str, Any]) -> str:
    """Format a human-readable Markdown receipt from a structured graft eval report."""
    inv = report["safetensors_inventory"]
    fixed1k_res = report["fixed1k_pure_text_invariance"]
    real_meta = report["real_box_cert_v2"]
    real_xfer = real_meta["disjoint_dev_transfer"]
    photo_dev_xfer = real_meta.get("disjoint_photo_dev_transfer")
    proc_meta = report["multi_image_box_cert_v2"]
    proc_xfer = proc_meta["disjoint_dev_transfer"]
    comb_xfer = report["combined_box_cert_v2"]["disjoint_dev_transfer"]
    audio_res = report["audio_decision_sealed_v1"]
    rw_res = report["realworld_multimodal_v2"]

    rb = real_meta["raw_metrics"]
    rx_p_str = ""
    if photo_dev_xfer is not None:
        rxp = photo_dev_xfer["tau_photo_dev_0fp_summary"]
        prov_status = str(report.get("photo_provenance_status") or "UNKNOWN")
        if bool(photo_dev_xfer.get("fit_aborted_incomplete_calibration", False)) or rxp.get("threshold_logit") is None:
            rx_p_str = f" | `tau_photo_dev_0fp` [PROVENANCE_{prov_status}] ABORTED_INCOMPLETE_CALIBRATION (`threshold_logit=None`)"
        else:
            rx_p_str = (
                f" | `tau_photo_dev_0fp` [PROVENANCE_{prov_status}] (`{rxp['threshold_logit']:.3f}`) "
                f"PresentRecall@IoU50 `{rxp['present_recall_iou50']*100:.2f}%`, "
                f"PresentAccept `{rxp['present_accept_rate']*100:.2f}%`, "
                f"Absent FP `{rxp['absent_fp_count']}` (`CP95 UB={rxp['absent_fp_cp95_upper']*100:.2f}%`)"
            )
    pb = proc_meta["raw_metrics"]
    rx_str = _fmt_frozen_transfer_summary(real_xfer)
    px_str = _fmt_frozen_transfer_summary(proc_xfer)
    cx_str = _fmt_frozen_transfer_summary(comb_xfer)
    blockers = list(report.get("promotion_blockers") or [])
    src_h = report.get("source_artifact_hashes")
    ev_h = report.get("evaluated_artifact_hashes")
    artifact_lines: list[str] = []
    eg2_prov_kind = report.get("eg2_processor_provenance_kind") or (
        (report.get("eg2_processor_bundle") or {}).get("eg2_processor_provenance_kind")
        if isinstance(report.get("eg2_processor_bundle"), Mapping)
        else None
    )
    if isinstance(src_h, Mapping) and isinstance(ev_h, Mapping):
        artifact_lines.append(
            f"- **Artifacts:** Source `{(src_h.get('safetensors_sha256') or '')[:12]}` "
            f"(`cfg={(src_h.get('config_sha256') or '')[:12]}`, `tok={(src_h.get('tokenizer_bundle_sha256') or '')[:12]}`, `eg2_proc={(src_h.get('eg2_processor_bundle_sha256') or '')[:12]}`) -> "
            f"Evaluated `{(ev_h.get('safetensors_sha256') or '')[:12]}` "
            f"(`cfg={(ev_h.get('config_sha256') or '')[:12]}`, `tok={(ev_h.get('tokenizer_bundle_sha256') or '')[:12]}`, `eg2_proc={(ev_h.get('eg2_processor_bundle_sha256') or '')[:12]}`, `prov={eg2_prov_kind}`, `dir={ev_h.get('checkpoint_dir')}`)"
        )
    rv = report.get("runtime_versions")
    if isinstance(rv, Mapping) and rv:
        rv_str = ", ".join(f"{k}={v}" for k, v in sorted(rv.items()) if v)
        if rv_str:
            artifact_lines.append(f"- **Runtime Versions:** `{rv_str}`")
    md_lines = [
        f"# Single-Checkpoint Graft Eval Receipt — `{report['model_label']}`",
        "",
        f"- **Timestamp:** `{report['timestamp_utc']}` | **Structural Pass:** `{report['structural_checks_pass']}` | **Photo Provenance:** `{report['photo_provenance_status']}` | **Promotion Verdict:** `{report['promotion_verdict']}` (`promotion_eligible={report['promotion_eligible']}`)",
        *artifact_lines,
        *(
            [f"- **Promotion Blockers ({len(blockers)}):** `{'`, `'.join(blockers)}`"]
            if blockers
            else []
        ),
        f"- **Single Safetensors:** `{inv['size_mb']} MB`, `{inv['total_tensors']}` tensors (`inventory_ok={inv['inventory_ok']}`, `has_mm_head={inv['has_mm_head']}`)",
        f"- **`fixed-1k` Pure-Text Bit-Invariance (`{fixed1k_res['rows_checked']}` rows, `{fixed1k_res['questions_checked']}` Qs):** `max_raw_diff={fixed1k_res['max_abs_diff_raw_logits']}`, `max_cal_diff={fixed1k_res['max_abs_diff_calibrated_logits']}`, `max_prob_diff={fixed1k_res['max_abs_diff_probs']}`, `cobatch_max_diff={fixed1k_res['cobatched_pure_text_max_abs_diff_probs']}`, `top1_agree={fixed1k_res['exact_top1_agreement']*100:.2f}%` (`parity_pass={fixed1k_res['parity_pass']}`)",
        f"- **`real_box_cert_v2` (`{rb['n_present']}+{rb['n_absent']}`):** Raw Acc@50 `{rb['acc50']*100:.2f}%`, PointAcc `{rb['point_acc']*100:.2f}%`, mIoU `{rb['miou']:.4f}`, AUROC `{real_meta['auroc']:.5f}` | {rx_str}{rx_p_str}",
        f"- **`multi_image_box_cert_v2` (`{pb['n_present']}+{pb['n_absent']}`):** Raw Acc@50 `{pb['acc50']*100:.2f}%`, PointAcc `{pb['point_acc']*100:.2f}%`, mIoU `{pb['miou']:.4f}`, AUROC `{proc_meta['auroc']:.5f}` | {px_str}",
        f"- **Combined Box (`tau_dev_0fp`):** {cx_str.replace('`tau_dev_0fp` ', '')}",
        f"- **`audio_decision_sealed_v1` (`{audio_res['n']}`):** Accuracy `{audio_res['accuracy']*100:.2f}%`, Brier `{audio_res['brier']:.5f}`, Families `{audio_res['by_family']}`",
        f"- **`realworld_multimodal_v2` (`{rw_res['n']}` paired):** Real `{rw_res['real_acc']*100:.2f}%` vs Blank `{rw_res['blank_acc']*100:.2f}%` (Lift `{rw_res['real_minus_blank_lift_pp']:+.2f}pp`, Flip `{rw_res['flip_rate']*100:.1f}%`) vs Swap `{rw_res['swap_acc']*100:.2f}%` (Lift `{rw_res['real_minus_swap_lift_pp']:+.2f}pp`)",
    ]
    return "\n".join(md_lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--herb150m-dir", type=Path, required=True)
    ap.add_argument("--eg2-proc-dir", type=str, required=True)
    ap.add_argument("--fixed1k", type=Path, required=True)
    ap.add_argument("--cert-dir", type=Path, required=True)
    ap.add_argument("--audio-sealed-dir", type=Path, required=True)
    ap.add_argument("--vqa-kd-parquet", type=Path, default=None)
    ap.add_argument("--audio-train-parquet", type=Path, default=None)
    ap.add_argument("--photo-box-parquet", type=Path, default=None)
    ap.add_argument("--photo-box-dev-parquet", type=Path, default=None)
    ap.add_argument(
        "--allow-diagnostic-recarve",
        action="store_true",
        default=False,
        help="Allow unverified diagnostic Photo Box dev split/re-carve (photo_provenance_status=DIAGNOSTIC_ONLY_UNVERIFIED_SPLIT; HOLD_DO_NOT_PROMOTE).",
    )
    ap.add_argument(
        "--require-promotion-eligible",
        action="store_true",
        default=False,
        help="Exit with code 2 unless promotion_verdict == PROMOTE_ELIGIBLE.",
    )
    ap.add_argument("--fit-calibrators", action="store_true", default=False)
    ap.add_argument(
        "--calibrated-out-dir",
        type=Path,
        default=None,
        help="Separate output directory for staged calibrated candidate artifact when --fit-calibrators is set (source --ckpt-dir is never modified).",
    )
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    ap.add_argument("--model-label", type=str, default="herb_150m_ge2_graft")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32

    source_ckpt_dir = args.ckpt_dir
    inv = verify_safetensors_inventory(source_ckpt_dir)
    graft = Herb150mGe2Graft.from_pretrained(source_ckpt_dir, device=dev, dtype=dtype).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(source_ckpt_dir), trust_remote_code=True, local_files_only=True)
    eg2_proc = AutoProcessor.from_pretrained(args.eg2_proc_dir)
    eg2_proc_info = collect_eg2_processor_bundle_hashes(args.eg2_proc_dir, eg2_proc)
    source_artifact_hashes = collect_checkpoint_artifact_hashes(source_ckpt_dir, eg2_proc_info=eg2_proc_info)

    evaluated_ckpt_dir = source_ckpt_dir
    evaluated_artifact_hashes = dict(source_artifact_hashes)
    cal_summary: dict[str, Any] = {"fitted": False, "staged_candidate_dir": None}

    if args.fit_calibrators:
        staged_dir = _resolve_calibrated_out_dir(
            source_ckpt_dir=source_ckpt_dir,
            calibrated_out_dir=args.calibrated_out_dir,
            out_json=args.out_json,
        )
        missing_tok = [f for f in REQUIRED_TOKENIZER_FILES if not (source_ckpt_dir / f).is_file()]
        if missing_tok:
            raise FileNotFoundError(
                f"Source checkpoint {source_ckpt_dir} lacks required tokenizer bundle file(s) for staging: {missing_tok}"
            )
        # Verify any Photo Box split receipt against the read-only source checkpoint BEFORE claiming destination or fitting
        if (args.photo_box_dev_parquet is not None) and (not args.allow_diagnostic_recarve):
            import pyarrow.parquet as pq

            t_dev_pre = pq.read_table(str(args.photo_box_dev_parquet))
            dev_rows_pre = [{c: t_dev_pre[c][i].as_py() for c in t_dev_pre.column_names} for i in range(len(t_dev_pre))]
            for r in dev_rows_pre:
                r["_pack_dir"] = str(args.photo_box_dev_parquet.parent)
            verify_checkpoint_photo_box_split_receipt(
                ckpt_dir=source_ckpt_dir,
                dev_parquet=args.photo_box_dev_parquet,
                dev_rows=dev_rows_pre,
                dev_base_dir=args.photo_box_dev_parquet.parent,
                train_parquet=args.photo_box_parquet,
            )
        acquire_single_writer_calibrated_dir(staged_dir, source_ckpt_dir=source_ckpt_dir)
        cal_summary = fit_modality_calibrator_on_dev(
            graft,
            tokenizer,
            eg2_proc,
            vqa_kd_parquet=args.vqa_kd_parquet,
            audio_train_parquet=args.audio_train_parquet,
            device=dev,
        )
        cal_summary["fitted"] = True
        cal_summary["staged_candidate_dir"] = str(staged_dir)
        evaluated_artifact_hashes = stage_calibrated_candidate_artifact(
            source_ckpt_dir=source_ckpt_dir,
            calibrated_out_dir=staged_dir,
            graft=graft,
            source_artifact_hashes=source_artifact_hashes,
            eg2_proc_info=eg2_proc_info,
            dest_already_claimed=True,
        )
        evaluated_ckpt_dir = staged_dir
        inv = verify_safetensors_inventory(evaluated_ckpt_dir)
        # Reload directly from the exact staged candidate artifact intended for release & verify EG2 processor consistency
        graft = Herb150mGe2Graft.from_pretrained(evaluated_ckpt_dir, device=dev, dtype=dtype).eval()
        tokenizer = AutoTokenizer.from_pretrained(str(evaluated_ckpt_dir), trust_remote_code=True, local_files_only=True)
        eg2_proc_reload_info = collect_eg2_processor_bundle_hashes(args.eg2_proc_dir, eg2_proc)
        if eg2_proc_reload_info.get("eg2_processor_bundle_sha256") != evaluated_artifact_hashes.get("eg2_processor_bundle_sha256"):
            raise RuntimeError(
                f"EG2 processor bundle hash mismatch on candidate reload: "
                f"{eg2_proc_reload_info.get('eg2_processor_bundle_sha256')} != {evaluated_artifact_hashes.get('eg2_processor_bundle_sha256')}"
            )

    fixed1k_res = verify_fixed1k_pure_text_invariance(
        graft,
        tokenizer,
        herb150m_dir=args.herb150m_dir,
        fixed1k_path=args.fixed1k,
        device=dev,
        eg2_proc=eg2_proc,
    )

    syn_expected_ids, syn_exp_pos, syn_exp_neg = expected_synthetic_dev_calibration_spec(
        n_present=120, n_absent=30, split="dev_cal_v2"
    )
    with tempfile.TemporaryDirectory() as tmpd:
        dev_dir = Path(tmpd) / "dev_cal_v2"
        dev_cases = [
            c.to_dict()
            for c in generate_multi_image_box_suite(dev_dir, n_present=120, n_absent=30, seed=20261209, split="dev_cal_v2")
        ]
        _, dev_recs, dev_meta = score_graft_box_cases(
            graft, tokenizer, eg2_proc, dev_cases, base_dir=dev_dir, device=dev, log_every=150, panel_name="dev_cal_v2"
        )

    real_dir = args.cert_dir / "real_box_cert_v2"
    real_manifest = real_dir / "manifest_cert_v2.jsonl"
    real_cases = [json.loads(ln) for ln in real_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    _, real_recs, real_meta = score_graft_box_cases(
        graft, tokenizer, eg2_proc, real_cases, base_dir=real_dir, device=dev, panel_name="real_box_cert_v2", manifest_path=real_manifest
    )
    real_xfer = evaluate_synthetic_dev_transfer(
        dev_recs=dev_recs,
        target_recs=real_recs,
        expected_selected_ids=syn_expected_ids,
        expected_pos_count=syn_exp_pos,
        expected_neg_count=syn_exp_neg,
        dev_meta=dev_meta,
    )

    photo_dev_xfer = evaluate_photo_box_dev_transfer(
        photo_box_dev_parquet=args.photo_box_dev_parquet,
        photo_box_parquet=args.photo_box_parquet,
        real_cases=real_cases,
        real_dir=real_dir,
        real_recs=real_recs,
        ckpt_dir=evaluated_ckpt_dir,
        certification_mode=not bool(args.allow_diagnostic_recarve),
        scorer_fn=lambda cases, bdir: score_graft_box_cases(
            graft, tokenizer, eg2_proc, cases, base_dir=bdir, device=dev, log_every=200, panel_name="photo_box_dev"
        ),
    )

    proc_dir = args.cert_dir / "multi_image_box_cert_v2"
    proc_manifest = proc_dir / "manifest_cert_v2.jsonl"
    proc_cases = [json.loads(ln) for ln in proc_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    _, proc_recs, proc_meta = score_graft_box_cases(
        graft, tokenizer, eg2_proc, proc_cases, base_dir=proc_dir, device=dev, panel_name="multi_image_box_cert_v2", manifest_path=proc_manifest
    )
    proc_xfer = evaluate_synthetic_dev_transfer(
        dev_recs=dev_recs,
        target_recs=proc_recs,
        expected_selected_ids=syn_expected_ids,
        expected_pos_count=syn_exp_pos,
        expected_neg_count=syn_exp_neg,
        dev_meta=dev_meta,
    )

    comb_recs = real_recs + proc_recs
    comb_xfer = evaluate_synthetic_dev_transfer(
        dev_recs=dev_recs,
        target_recs=comb_recs,
        expected_selected_ids=syn_expected_ids,
        expected_pos_count=syn_exp_pos,
        expected_neg_count=syn_exp_neg,
        dev_meta=dev_meta,
    )
    dev_meta["calibration_completeness"] = real_xfer["calibration_completeness"]

    audio_res = score_audio_sealed_graft(graft, tokenizer, eg2_proc, args.audio_sealed_dir, device=dev)
    rw_res = score_realworld_v2_graft(
        graft, tokenizer, eg2_proc, args.cert_dir / "realworld_multimodal_v2" / "manifest.jsonl", device=dev, label=args.model_label
    )

    verdicts = build_graft_eval_verdicts(
        inv=inv,
        fixed1k_res=fixed1k_res,
        real_meta=real_meta,
        photo_dev_xfer=photo_dev_xfer,
        proc_meta=proc_meta,
        proc_xfer=proc_xfer,
        audio_res=audio_res,
        rw_res=rw_res,
        real_xfer=real_xfer,
        photo_calibration_completeness=(
            photo_dev_xfer.get("calibration_completeness") if photo_dev_xfer is not None else None
        ),
        synthetic_calibration_completeness=proc_xfer["calibration_completeness"],
        dev_meta=dev_meta,
        eg2_proc_info=eg2_proc_info,
    )
    report = {
        "schema_version": "herb_150m_ge2_graft_cert_v2",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "structural_checks_pass": verdicts["structural_checks_pass"],
        "photo_provenance_status": verdicts["photo_provenance_status"],
        "eg2_processor_provenance_kind": eg2_proc_info.get("eg2_processor_provenance_kind"),
        "photo_calibration_completeness": verdicts["photo_calibration_completeness"],
        "synthetic_calibration_completeness": verdicts["synthetic_calibration_completeness"],
        "promotion_verdict": verdicts["promotion_verdict"],
        "promotion_eligible": verdicts["promotion_eligible"],
        "promotion_blockers": verdicts["promotion_blockers"],
        "promotion_gates": verdicts["promotion_gates"],
        "model_label": args.model_label,
        "checkpoint_dir": str(source_ckpt_dir),
        "evaluated_checkpoint_dir": str(evaluated_ckpt_dir),
        "eg2_processor_bundle": eg2_proc_info,
        "runtime_versions": eg2_proc_info.get("runtime_versions") or collect_runtime_versions(),
        "source_artifact_hashes": source_artifact_hashes,
        "evaluated_artifact_hashes": evaluated_artifact_hashes,
        "safetensors_inventory": inv,
        "modality_calibration": cal_summary,
        "fixed1k_pure_text_invariance": fixed1k_res,
        "dev_cal_v2": dev_meta,
        "real_box_cert_v2": {
            **real_meta,
            "disjoint_dev_transfer": real_xfer,
            **({"disjoint_photo_dev_transfer": photo_dev_xfer} if photo_dev_xfer is not None else {}),
        },
        "multi_image_box_cert_v2": {**proc_meta, "disjoint_dev_transfer": proc_xfer},
        "combined_box_cert_v2": {"disjoint_dev_transfer": comb_xfer},
        "audio_decision_sealed_v1": audio_res,
        "realworld_multimodal_v2": rw_res,
    }

    md_text = format_graft_eval_markdown(report)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)

    prov_ok = verdicts["photo_provenance_status"] in ("VERIFIED", "MISSING_OR_NOT_RUN")
    gate_ok = (not args.require_promotion_eligible) or bool(verdicts["promotion_eligible"])
    return 0 if (verdicts["structural_checks_pass"] and prov_ok and gate_ok) else 2


if __name__ == "__main__":
    raise SystemExit(main())
