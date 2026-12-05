#!/usr/bin/env python3
"""8-GPU DDP Pure Text-Only Cross-Basin Born-Again KD + Proper Scoring Trainer for HerbEmbeddingGemma2.

Designed for Cluster 1 (`8x RTX PRO 6000 S 96 GB`) Stage 2.2 (`HER-28`) sprint:
  - Initializes from Stage 2.1 winner (`2c_contrastive_only`, `a051f022d764bf6d...`).
  - Freezes `vision_tower`, `audio_tower`, `box_head`, and `span_head` so Stage 2.1 multimodal
    encoders & localization head remain 100% intact for downstream WiSE-FT crossover.
  - Trains `language_model` (24L bidirectional trunk) + `HybridSetAttentionHead` on English-primary
    high-signal Decision Index packs (`v19`, `v20`, Stage 3 core + `v54`/`v55` 380M soft-target
    Karpo-KD packs, `replay_longctx`, `entity_other_v1`, `failure_family_pack_v1`) with strict
    `seed=9115` 300-row/file & sealed-eval exclusion.
  - Combines Track 1A's `CE + 0.5*Brier + 0.25*RPS` proper scoring rule with Born-Again
    temperature-scaled KL against `herb-380m` soft targets and 2-view permutation JS consistency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run_cross_basin_ba_kd import (  # noqa: E402
    STAGE3_FILES,
    _load_entity_other_jsonl,
    _sample_parquet_rows,
    _split_disjoint,
)
from testforge.core.types import KIND_TO_TYPE_ID  # noqa: E402
from testforge.eval.di_herb_eg2_engine import resolve_eg2_processor, resolve_eg2_processor_source  # noqa: E402
from testforge.modeling.heads import HybridSetAttentionHead  # noqa: E402
from testforge.modeling.herb_embeddinggemma2 import (  # noqa: E402
    HerbEmbeddingGemma2,
    build_eg2_param_groups,
    load_eg2_checkpoint,
    move_model_inputs,
    ordered_option_pairs,
    prepare_eg2_decision_batch,
    save_eg2_checkpoint,
)
from testforge.training.losses import (  # noqa: E402
    _resolve_teacher_logits_and_probs,
    audit_zero_wd_names,
    stable_forward_kl_from_log_probs,
    typed_proper_scoring_loss,
    wsd_lr_multiplier,
)
from testforge.training.qwen4_kd_recipe import (  # noqa: E402
    DEFAULT_HOLDOUT_MANIFEST_PATHS,
    add_holdout_firewall_args,
    build_mandatory_holdout_probe_from_args,
    build_preflight_audit_report,
    has_explicit_holdout_override,
    load_qwen4_kd_parquet_rows,
    resolve_configured_holdout_specs,
)
from testforge.training.train_from_scratch import parse_tern_parquet_row  # noqa: E402


EXTRA_KD_FILES: tuple[tuple[str, str], ...] = (
    ("v55_allow380_500k", "v55_gen4_v47_alltypes_allow380_500k.parquet"),
    ("v54_allow380_460k", "v54_gen3_v46_alltypes_allow380_460k.parquet"),
    ("v21_longctx", "v21_longctx_16k_32k_karpo_kd.parquet"),
)

HERB380_V2_FILES: tuple[tuple[str, str], ...] = (
    ("h380v2_comm", "herb_380m_v2_pack/herb_380m_v2_commercial_clean.parquet"),
    ("h380v2_kd", "herb_380m_v2_pack/herb_380m_v2_research_kd.parquet"),
)


def is_english_text_row(raw_row: Mapping[str, Any], prompt: str, state_text: str) -> bool:
    """Filter out explicit non-English rows so gradient capacity stays English-primary."""
    for key in ("lang", "language", "locale"):
        v = raw_row.get(key)
        if v is not None:
            s = str(v).strip().lower()
            if s and s not in ("en", "en-us", "en_us", "en-gb", "us", "english"):
                return False
    md = raw_row.get("metadata")
    if isinstance(md, Mapping):
        for key in ("lang", "language", "locale"):
            v = md.get(key)
            if v is not None:
                s = str(v).strip().lower()
                if s and s not in ("en", "en-us", "en_us", "en-gb", "us", "english"):
                    return False

    probe = f"{state_text[:600]} {prompt[:400]}"
    alpha_chars = [c for c in probe if c.isalpha()]
    if len(alpha_chars) >= 24:
        non_latin = sum(1 for c in alpha_chars if ord(c) >= 0x0590)
        if (non_latin / float(len(alpha_chars))) > 0.15:
            return False
    return True


def configure_eg2_text_only_trainable(model: HerbEmbeddingGemma2) -> dict[str, int]:
    """Train ONLY text `language_model` + `HybridSetAttentionHead`; freeze towers, box, span."""
    for p in model.parameters():
        p.requires_grad_(False)

    for p in model.backbone.language_model.parameters():
        p.requires_grad_(True)
    for p in model.head.parameters():
        p.requires_grad_(True)

    counts = {
        "trainable_text_backbone": sum(p.numel() for p in model.backbone.language_model.parameters() if p.requires_grad),
        "trainable_head": sum(p.numel() for p in model.head.parameters() if p.requires_grad),
        "frozen_total": sum(p.numel() for p in model.parameters() if not p.requires_grad),
    }
    return counts


def configure_leverA_architecture(
    model: HerbEmbeddingGemma2,
    *,
    sliding_window: int = 0,
    head_width: int = 0,
    sab_heads: int = 0,
    sab_ffn: int = 0,
    scalar_mix_stride: int = 0,
    per_type_scalar_mix: bool | None = None,
) -> dict[str, Any]:
    """Opt-in Lever A sliding-window expansion and HybridSetAttentionHead capacity upgrade with warm-start."""
    info: dict[str, Any] = {"sliding_window_updated": False, "head_rebuilt": False}
    lm = model.backbone.language_model

    sw = int(sliding_window)
    if sw > 0:
        lm.config.sliding_window = sw
        if hasattr(model.backbone.config, "text_config") and model.backbone.config.text_config is not None:
            model.backbone.config.text_config.sliding_window = sw
        elif hasattr(model.backbone.config, "sliding_window"):
            model.backbone.config.sliding_window = sw
        layer_types = list(getattr(lm.config, "layer_types", []) or [])
        for idx, layer in enumerate(lm.layers):
            ltype = layer_types[idx] if idx < len(layer_types) else None
            if ltype == "sliding_attention":
                layer.self_attn.sliding_window = sw + 1
            else:
                layer.self_attn.sliding_window = None
        info["sliding_window_updated"] = True
        info["sliding_window"] = sw

    t_width = int(head_width) if int(head_width) > 0 else int(model.config.head_width)
    t_heads = int(sab_heads) if int(sab_heads) > 0 else int(model.config.sab_heads)
    t_ffn = int(sab_ffn) if int(sab_ffn) > 0 else int(model.config.sab_ffn)
    t_stride = int(scalar_mix_stride) if int(scalar_mix_stride) > 0 else int(model.config.scalar_mix_stride)
    t_per_type = bool(per_type_scalar_mix) if per_type_scalar_mix is not None else bool(model.config.per_type_scalar_mix)

    needs_rebuild = (
        t_width != int(model.config.head_width)
        or t_heads != int(model.config.sab_heads)
        or t_ffn != int(model.config.sab_ffn)
        or t_stride != int(model.config.scalar_mix_stride)
        or t_per_type != bool(model.config.per_type_scalar_mix)
    )
    if needs_rebuild:
        old_head = model.head
        dev = next(model.parameters()).device
        new_head = HybridSetAttentionHead(
            hidden_size=int(model.config.text_hidden_size),
            num_layers=int(model.config.num_hidden_layers),
            width=t_width,
            sab_heads=t_heads,
            sab_ffn=t_ffn,
            scalar_mix_stride=t_stride,
            use_scalar_mix=bool(model.config.use_scalar_mix),
            per_type_scalar_mix=t_per_type,
            init_scale=float(model.config.init_scale),
        ).to(device=dev, dtype=torch.float32)

        copied_norm_indices: list[int] = []
        copied_tensors: list[str] = []
        remapped_tensors: list[str] = []
        reset_tensors: list[str] = []
        old_params = dict(old_head.named_parameters())
        new_params = dict(new_head.named_parameters())
        with torch.no_grad():
            for name, dst_p in new_params.items():
                if name.startswith("scalar_mix."):
                    continue
                src_p = old_params.get(name)
                if src_p is not None and src_p.shape == dst_p.shape:
                    dst_p.copy_(src_p.to(device=dev, dtype=torch.float32))
                    copied_tensors.append(name)
                else:
                    reset_tensors.append(name)

            old_mix = getattr(old_head, "scalar_mix", None)
            new_mix = getattr(new_head, "scalar_mix", None)
            if old_mix is not None and new_mix is not None:
                old_selected = [int(x) for x in old_mix.selected_indices]
                new_selected = [int(x) for x in new_mix.selected_indices]
                old_idx_map = {lidx: i for i, lidx in enumerate(old_selected)}
                exact_mix_layout = old_selected == new_selected and bool(old_mix.per_type) == bool(new_mix.per_type)

                for new_i, lidx in enumerate(new_selected):
                    norm_key = f"scalar_mix.norms.{new_i}.weight"
                    if lidx in old_idx_map:
                        old_i = old_idx_map[lidx]
                        old_n = old_mix.norms[old_i]
                        new_n = new_mix.norms[new_i]
                        if old_n.weight.shape == new_n.weight.shape:
                            new_n.weight.copy_(old_n.weight.to(device=dev, dtype=torch.float32))
                            copied_norm_indices.append(lidx)
                            if old_selected == new_selected:
                                copied_tensors.append(norm_key)
                            else:
                                remapped_tensors.append(norm_key)
                        else:
                            reset_tensors.append(norm_key)
                    else:
                        reset_tensors.append(norm_key)

                matched_pairs = [
                    (new_i, old_idx_map[lidx])
                    for new_i, lidx in enumerate(new_selected)
                    if lidx in old_idx_map
                ]
                if not matched_pairs:
                    reset_tensors.append("scalar_mix.layer_logits")
                elif exact_mix_layout and old_mix.layer_logits.shape == new_mix.layer_logits.shape:
                    new_mix.layer_logits.copy_(old_mix.layer_logits.to(device=dev, dtype=torch.float32))
                    copied_tensors.append("scalar_mix.layer_logits")
                else:
                    old_logits = old_mix.layer_logits.to(device=dev, dtype=torch.float32)
                    if (not old_mix.per_type) and (not new_mix.per_type):
                        for new_i, old_i in matched_pairs:
                            new_mix.layer_logits[new_i].copy_(old_logits[old_i])
                    elif old_mix.per_type and new_mix.per_type:
                        for new_i, old_i in matched_pairs:
                            new_mix.layer_logits[:, new_i].copy_(old_logits[:, old_i])
                    elif (not old_mix.per_type) and new_mix.per_type:
                        for new_i, old_i in matched_pairs:
                            new_mix.layer_logits[:, new_i].copy_(old_logits[old_i])
                    else:
                        for new_i, old_i in matched_pairs:
                            new_mix.layer_logits[new_i].copy_(old_logits[:, old_i].mean())
                    remapped_tensors.append("scalar_mix.layer_logits")

                if bool(old_mix.per_type) == bool(new_mix.per_type) and old_mix.gamma.shape == new_mix.gamma.shape:
                    new_mix.gamma.copy_(old_mix.gamma.to(device=dev, dtype=torch.float32))
                    copied_tensors.append("scalar_mix.gamma")
                else:
                    reset_tensors.append("scalar_mix.gamma")
            else:
                for name in new_params:
                    if name.startswith("scalar_mix."):
                        reset_tensors.append(name)

        model.head = new_head
        model.config.head_width = t_width
        model.config.sab_heads = t_heads
        model.config.sab_ffn = t_ffn
        model.config.scalar_mix_stride = t_stride
        model.config.per_type_scalar_mix = t_per_type
        info["head_rebuilt"] = True
        info["head_width"] = t_width
        info["sab_heads"] = t_heads
        info["sab_ffn"] = t_ffn
        info["scalar_mix_stride"] = t_stride
        info["per_type_scalar_mix"] = t_per_type
        info["copied_scalar_mix_norm_layers"] = copied_norm_indices
        info["head_tensor_transfer"] = {
            "copied": copied_tensors,
            "remapped": remapped_tensors,
            "reset": reset_tensors,
        }
        info["copied_tensors"] = copied_tensors
        info["remapped_tensors"] = remapped_tensors
        info["reset_tensors"] = reset_tensors
        info["old_head_params"] = sum(p.numel() for p in old_head.parameters())
        info["new_head_params"] = sum(p.numel() for p in new_head.parameters())

    return info


def parsed_example_to_eg2_item(
    ex: Mapping[str, Any],
    *,
    max_state_chars: int = 8000,
) -> dict[str, Any] | None:
    """Convert a `parse_tern_parquet_row` output dict into an EG2 training item with keyed maps."""
    dq = ex["question"]
    options = {str(opt.id): str(opt.description or opt.id) for opt in dq.options}
    if len(options) < 2 or len(options) > 135:
        return None
    gold_map = {str(opt.id): float(p) for opt, p in zip(dq.options, dq.target_probs)}

    tmap: dict[str, float] | None = None
    tl_map: dict[str, float] | None = None
    t_probs = ex.get("teacher_probs")
    t_logits = ex.get("teacher_logits")
    if isinstance(t_probs, Sequence) and len(t_probs) == len(dq.options):
        vec = [max(0.0, float(x)) for x in t_probs]
        tot = sum(vec)
        if tot > 1e-8 and all(math.isfinite(x) for x in vec):
            tmap = {str(opt.id): x / tot for opt, x in zip(dq.options, vec)}
    if isinstance(t_logits, Sequence) and len(t_logits) == len(dq.options):
        if all(math.isfinite(float(x)) for x in t_logits):
            tl_map = {str(opt.id): float(x) for opt, x in zip(dq.options, t_logits)}
            if tmap is None:
                arr = np.asarray(t_logits, dtype=np.float64)
                arr = arr - np.max(arr)
                e = np.exp(arr)
                tot = float(np.sum(e))
                if math.isfinite(tot) and tot > 0.0:
                    probs = (e / tot).tolist()
                    tmap = {str(opt.id): float(p) for opt, p in zip(dq.options, probs)}

    raw_state = ex.get("raw_state")
    state = raw_state if raw_state is not None else ex.get("state_text", "")
    st_len = len(state) if isinstance(state, str) else len(json.dumps(state, ensure_ascii=False))
    hard_cap = max(24000, int(max_state_chars) * 2) if max_state_chars > 0 else 0
    if hard_cap > 0 and st_len > hard_cap:
        return None

    item: dict[str, Any] = {
        "state": state,
        "question": str(dq.prompt),
        "kind": str(dq.kind),
        "options": options,
        "gold_map": gold_map,
        "teacher_map": tmap,
        "source": str(ex.get("source", "unknown")),
        "approx_chars": st_len + len(str(dq.prompt)) + sum(len(v) for v in options.values()),
    }
    if tl_map is not None:
        item["teacher_logits_map"] = tl_map
    if ex.get("row_id"):
        item["id"] = str(ex["row_id"])
    return item


def _align_map_to_opt_keys(m: Mapping[str, float], kind: str, opt_keys: Sequence[str]) -> list[float]:
    if kind == "noul":
        low = {str(k).strip().lower(): float(v) for k, v in m.items()}
        p_true = float(low.get("true", low.get("yes", low.get("1", 0.5))))
        p_false = 1.0 - p_true
        vec = [
            p_true if str(k).strip().lower() in ("true", "yes", "1") else p_false
            for k in opt_keys
        ]
    else:
        vec = [float(m.get(str(k), 0.0)) for k in opt_keys]
    tot = sum(vec)
    if tot > 1e-9:
        return [v / tot for v in vec]
    return [1.0 / max(1, len(opt_keys)) for _ in opt_keys]


def _align_logit_map_to_opt_keys(m: Mapping[str, float], kind: str, opt_keys: Sequence[str]) -> list[float]:
    if kind == "noul":
        low = {str(k).strip().lower(): float(v) for k, v in m.items()}
        l_true = float(low.get("true", low.get("yes", low.get("1", 0.0))))
        l_false = float(low.get("false", low.get("no", low.get("0", 0.0))))
        return [l_true if str(k).strip().lower() in ("true", "yes", "1") else l_false for k in opt_keys]
    return [float(m.get(str(k), -30.0)) for k in opt_keys]


def _maybe_shuffle_state_dict(state: Any, rng: random.Random, *, force: bool = False) -> Any:
    """Permute top-level dict keys so EG2 learns state-key-order invariance across all kinds."""
    if not isinstance(state, Mapping) or len(state) < 2:
        return state
    if not force and rng.random() >= 0.50:
        return state
    keys = list(state.keys())
    if force and len(keys) >= 2:
        first = keys[0]
        rng.shuffle(keys)
        if keys[0] == first:
            keys.append(keys.pop(0))
    else:
        rng.shuffle(keys)
    return {k: state[k] for k in keys}


def _maybe_permute_choice_item(item: Mapping[str, Any], rng: random.Random, *, force: bool = False) -> dict[str, Any]:
    out = dict(item)
    out["state"] = _maybe_shuffle_state_dict(out.get("state"), rng, force=force)
    if out["kind"] != "choice" or len(out["options"]) < 2:
        out["preserve_option_order"] = False
        return out
    if not force and rng.random() >= 0.50:
        out["preserve_option_order"] = False
        return out
    keys = list(out["options"].keys())
    rng.shuffle(keys)
    out["options"] = {k: out["options"][k] for k in keys}
    out["preserve_option_order"] = True
    return out


def compute_kd_kl_loss(
    student_logits: torch.Tensor,
    teacher_probs: torch.Tensor,
    opt_mask: torch.Tensor,
    valid_teacher_mask: torch.Tensor,
    *,
    tau: float = 1.5,
) -> torch.Tensor:
    """Temperature-scaled Born-Again KL(P_teacher(tau) || P_student(tau)) * tau^2."""
    if not bool(valid_teacher_mask.any()):
        return student_logits.sum() * 0.0
    z = student_logits[valid_teacher_mask].float()
    t_p = teacher_probs[valid_teacher_mask].float().clamp_min(1e-8)
    vm = opt_mask[valid_teacher_mask]
    t = max(0.25, float(tau))

    t_p = torch.where(vm, t_p ** (1.0 / t), torch.zeros_like(t_p))
    t_p = t_p / t_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    log_pt = torch.where(vm, torch.log(t_p.clamp_min(1e-8)), torch.zeros_like(t_p))

    neg_inf = torch.tensor(-1e9, device=z.device, dtype=torch.float32)
    log_ps = F.log_softmax(torch.where(vm, z / t, neg_inf), dim=-1)
    kl = torch.where(vm, t_p * (log_pt - log_ps), torch.zeros_like(t_p)).sum(dim=-1) * (t * t)
    return kl.mean()


def compute_permutation_js_loss(
    model: nn.Module,
    processor: Any,
    choice_items: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    rng: random.Random,
    max_seq_len: int,
) -> torch.Tensor:
    """2-view option-permutation JS consistency aligned strictly by option key."""
    if not choice_items:
        return torch.zeros((), device=device, dtype=torch.float32)

    view1: list[dict[str, Any]] = []
    view2: list[dict[str, Any]] = []
    for it in choice_items:
        v1 = dict(it)
        v1["preserve_option_order"] = False
        v2 = _maybe_permute_choice_item(it, rng, force=True)
        view1.append(v1)
        view2.append(v2)

    batch = prepare_eg2_decision_batch(processor, view1 + view2, max_seq_len=max_seq_len)
    dev_in = move_model_inputs(batch["model_inputs"], device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model(
            mode="decisions",
            model_inputs=dev_in,
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=batch["q_types"].to(device=device),
        )
    logits = out["logits"].float()
    opt_mask = out["opt_mask"]
    n = len(choice_items)

    js_terms: list[torch.Tensor] = []
    for i in range(n):
        keys1 = batch["opt_keys"][i]
        keys2 = batch["opt_keys"][i + n]
        k = len(keys1)
        if k < 2 or set(keys1) != set(keys2):
            continue
        l1 = logits[i, :k].masked_fill(~opt_mask[i, :k], -1e4)
        l2 = logits[i + n, :k].masked_fill(~opt_mask[i + n, :k], -1e4)
        p1 = F.softmax(l1, dim=-1).clamp_min(1e-7)
        p2_raw = F.softmax(l2, dim=-1).clamp_min(1e-7)
        pos_in_2 = {str(key): idx for idx, key in enumerate(keys2)}
        perm_idx = torch.tensor([pos_in_2[str(key)] for key in keys1], device=device, dtype=torch.long)
        p2 = p2_raw[perm_idx]
        m = (0.5 * (p1 + p2)).detach().clamp_min(1e-7)
        js = 0.5 * (
            (p1 * (torch.log(p1) - torch.log(m))).sum()
            + (p2 * (torch.log(p2) - torch.log(m))).sum()
        )
        js_terms.append(js)
    return torch.stack(js_terms).mean() if js_terms else torch.zeros((), device=device, dtype=torch.float32)


def upsample_text_kd_items(
    items: Sequence[dict[str, Any]],
    *,
    longctx_repeat: int = 1,
    high_k_repeat: int = 1,
) -> list[dict[str, Any]]:
    """Upsample `v21_longctx`/`replay_longctx` and high-K (>=8-way choice) training items."""
    l_rep = max(1, int(longctx_repeat))
    k_rep = max(1, int(high_k_repeat))
    if l_rep == 1 and k_rep == 1:
        return list(items)
    out: list[dict[str, Any]] = []
    for it in items:
        tag = str(it.get("pack_tag") or it.get("source") or "")
        is_longctx = ("v21_longctx" in tag) or ("replay_longctx" in tag)
        is_high_k = (str(it.get("kind") or "").strip().lower() == "choice") and (len(it.get("options") or {}) >= 8)
        copies = max(l_rep if is_longctx else 1, k_rep if is_high_k else 1)
        out.append(it)
        for _ in range(copies - 1):
            out.append(dict(it))
    return out


def load_english_text_kd_corpus(
    data_root: Path | None,
    *,
    rng: random.Random,
    rank: int,
    world_size: int,
    max_per_source: int = 24000,
    max_state_chars: int = 8000,
    filter_english: bool = True,
    include_herb380_v2: bool = False,
    require_kd: bool = True,
    longctx_repeat: int = 1,
    high_k_repeat: int = 1,
    kd_parquets: Sequence[Path | str] = (),
    disagreement_policy: str = "wclip",
    min_valid_mass: float = 0.95,
    blocked_eval_index: Any | None = None,
    blocked_ids: Sequence[str] | None = None,
    blocked_hashes: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load English-primary Stage 1/2/3/allow380/h380v2/Qwen4-KD + Entity + FailureFamily sharded per rank."""
    items: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    # Use identical shard-order RNG across DDP ranks so `(seen_valid % world_size) == rank` stays disjoint
    shared_rng = random.Random(20261203)
    w_size = max(1, int(world_size))

    def _stream_pq(tag: str, p: Path, limit: int, *, exclude_seed9115: bool = False) -> None:
        if not p.is_file() or limit <= 0:
            return
        pf = pq.ParquetFile(p)
        total = int(pf.metadata.num_rows)
        if total <= 0:
            return
        holdout_idx: set[int] = set()
        if exclude_seed9115:
            idx = list(range(total))
            random.Random(9115).shuffle(idx)
            holdout_idx = set(idx[: min(300, total)])
        rg_counts = [int(pf.metadata.row_group(i).num_rows) for i in range(pf.num_row_groups)]
        rg_starts: list[int] = []
        cur = 0
        for c in rg_counts:
            rg_starts.append(cur)
            cur += c
        rg_order = list(range(pf.num_row_groups))
        if limit < total:
            shared_rng.shuffle(rg_order)
        rank_cap = math.ceil(float(limit) / float(w_size))
        rank_kept = 0
        seen_valid = 0
        for rg_idx in rg_order:
            base_row = rg_starts[rg_idx]
            n_rg = rg_counts[rg_idx]
            row_indices = list(range(n_rg))
            if limit < total:
                shared_rng.shuffle(row_indices)
            keep_local: list[int] = []
            for local_i in row_indices:
                global_i = base_row + local_i
                if global_i in holdout_idx:
                    continue
                if (seen_valid % w_size) == rank:
                    keep_local.append(local_i)
                    rank_kept += 1
                seen_valid += 1
                if rank_kept >= rank_cap:
                    break
            if keep_local:
                rg_tbl = pf.read_row_group(rg_idx)
                rg_rows = rg_tbl.take(keep_local).to_pylist()
                for raw in rg_rows:
                    parsed, _ = parse_tern_parquet_row(raw, render_format="compact")
                    for ex in parsed:
                        if filter_english and not is_english_text_row(raw, ex["question"].prompt, ex["state_text"]):
                            continue
                        item = parsed_example_to_eg2_item(ex, max_state_chars=max_state_chars)
                        if item is None:
                            continue
                        if require_kd and item.get("teacher_map") is None:
                            continue
                        raw_src_id = raw.get("id") or raw.get("example_id") or (raw.get("_evaluation") or {}).get("run_id")
                        if raw_src_id is not None and str(raw_src_id).strip():
                            item["source_id"] = str(raw_src_id)
                        item["pack_tag"] = tag
                        items.append(item)
                        source_counts[tag] = source_counts.get(tag, 0) + 1
            if rank_kept >= rank_cap:
                return

    def _load_ff_jsonl(p: Path) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for raw_ln in p.read_text(encoding="utf-8").splitlines():
            if not raw_ln.strip():
                continue
            r = json.loads(raw_ln)
            opts = r.get("options")
            if not isinstance(opts, Mapping) or len(opts) < 2:
                continue
            kind = str(r.get("kind") or "choice").strip().lower()
            gold_slot = r.get("gold_slot")
            if gold_slot is None:
                continue
            gold_probs = {str(k): (1.0 if str(k) == str(gold_slot) else 0.0) for k in opts.keys()}
            t_map: dict[str, float] | None = None
            p_o4 = r.get("p_o4") or r.get("p_o4_base")
            s2c = r.get("slot_to_choice_id")
            if isinstance(p_o4, Mapping) and isinstance(s2c, Mapping):
                t_vec = {str(k): max(0.0, float(p_o4.get(str(s2c.get(str(k), k)), 0.0))) for k in opts.keys()}
                if sum(t_vec.values()) > 1e-8:
                    t_map = t_vec
            row_dict: dict[str, Any] = {
                "id": str(r.get("id") or f"ff_{len(rows)}"),
                "source_family": str(r.get("slice") or r.get("source") or "failure_family_step_b"),
                "state": r.get("state"),
                "questions": json.dumps(
                    {
                        "q0": {
                            "type": kind,
                            "instructions": str(r.get("question") or ""),
                            "criteria": {str(k): v for k, v in opts.items()},
                        }
                    },
                    ensure_ascii=False,
                ),
                "gold": json.dumps({"q0": {"type": kind, "probabilities": gold_probs}}, ensure_ascii=False),
            }
            if t_map is not None:
                row_dict["teacher_probs"] = json.dumps({"q0": t_map}, ensure_ascii=False)
            rows.append(row_dict)
        return rows

    def _stream_jsonl(tag: str, p: Path, repeat: int = 1, *, use_ff: bool = False) -> None:
        if not p.is_file():
            return
        rows = _load_ff_jsonl(p) if use_ff else _load_entity_other_jsonl(p)
        seen = 0
        for _ in range(max(1, repeat)):
            for raw in rows:
                if (seen % w_size) == rank:
                    parsed, _ = parse_tern_parquet_row(raw, render_format="compact")
                    for ex in parsed:
                        if filter_english and not is_english_text_row(raw, ex["question"].prompt, ex["state_text"]):
                            continue
                        item = parsed_example_to_eg2_item(ex, max_state_chars=max_state_chars)
                        if item is None:
                            continue
                        if require_kd and item.get("teacher_map") is None:
                            continue
                        raw_src_id = raw.get("id") or raw.get("example_id") or (raw.get("_evaluation") or {}).get("run_id")
                        if raw_src_id is not None and str(raw_src_id).strip():
                            item["source_id"] = str(raw_src_id)
                        item["pack_tag"] = tag
                        items.append(item)
                        source_counts[tag] = source_counts.get(tag, 0) + 1
                seen += 1

    if data_root is not None:
        _stream_pq("stage1_v19", data_root / "stage1/v19_stage1_820k_karpo_kd.parquet", max_per_source)
        _stream_pq("stage2_v20", data_root / "stage2_ready/v20_stage2_260k_karpo_kd.parquet", max_per_source)
        for tag, fn in STAGE3_FILES:
            _stream_pq(f"stage3_{tag}", data_root / "stage3_ready" / fn, max(4000, max_per_source // 3), exclude_seed9115=True)
        for tag, fn in EXTRA_KD_FILES:
            _stream_pq(tag, data_root / "stage3_ready" / fn, max_per_source, exclude_seed9115=True)
        if include_herb380_v2:
            for tag, fn in HERB380_V2_FILES:
                _stream_pq(tag, data_root / fn, max_per_source, exclude_seed9115=True)
        _stream_pq("replay_longctx", data_root / "replay/replay_longctx_48000.parquet", max_per_source // 2)

        _stream_jsonl("entity_other", data_root / "data_packs/entity_other_v1/train.jsonl", repeat=2)
        _stream_jsonl("failure_family_step_b", data_root / "failure_family_her20_step_b_v1/train.jsonl", repeat=2, use_ff=True)

    if kd_parquets:
        q4_rows, _ = load_qwen4_kd_parquet_rows(
            kd_parquets,
            modality="text",
            disagreement_policy=disagreement_policy,
            min_valid_mass=min_valid_mass,
            max_rows=max_per_source if int(max_per_source) > 0 else 0,
            seed=20261204,
            blocked_eval_index=blocked_eval_index,
            blocked_ids=blocked_ids,
            blocked_hashes=blocked_hashes,
        )
        seen_q4 = 0
        for raw in q4_rows:
            if (seen_q4 % w_size) == rank:
                parsed, _ = parse_tern_parquet_row(raw, render_format="compact")
                for ex in parsed:
                    if filter_english and not is_english_text_row(raw, ex["question"].prompt, ex["state_text"]):
                        continue
                    item = parsed_example_to_eg2_item(ex, max_state_chars=max_state_chars)
                    if item is None:
                        continue
                    if require_kd and item.get("teacher_map") is None:
                        continue
                    raw_src_id = raw.get("id") or raw.get("example_id")
                    if raw_src_id is not None and str(raw_src_id).strip():
                        item["source_id"] = str(raw_src_id)
                    item["pack_tag"] = "qwen4_kd"
                    items.append(item)
                    source_counts["qwen4_kd"] = source_counts.get("qwen4_kd", 0) + 1
            seen_q4 += 1

    items = upsample_text_kd_items(
        items,
        longctx_repeat=int(longctx_repeat),
        high_k_repeat=int(high_k_repeat),
    )
    rng.shuffle(items)
    return items, source_counts


def build_length_bucketed_batches(
    items: Sequence[dict[str, Any]],
    *,
    rng: random.Random,
    short_bs: int = 16,
    med_bs: int = 8,
    long_bs: int = 4,
    max_batch_tokens: int = 9600,
    max_seq_len: int = 2048,
) -> list[list[dict[str, Any]]]:
    """Length-sort with jitter and greedily pack batches under a strict token budget."""
    cap_bs = max(1, int(short_bs))
    tok_budget = max(512, int(max_batch_tokens))
    jittered = sorted(items, key=lambda it: int(it["approx_chars"]) + rng.randint(0, 160))

    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_max_tok = 0
    for it in jittered:
        # Conservative ~2.2 chars/token + 96 prompt/option tokens so code/JSON never bursts VRAM
        est_tok = min(int(max_seq_len), max(64, int(it["approx_chars"] // 2 + 96)))
        if est_tok > tok_budget:
            if cur:
                batches.append(cur)
                cur = []
                cur_max_tok = 0
            batches.append([it])
            continue
        row_cap = cap_bs if est_tok <= 640 else (max(1, int(med_bs)) if est_tok <= 1280 else max(1, int(long_bs)))
        new_max = max(cur_max_tok, est_tok)
        new_len = len(cur) + 1
        if cur and (new_len > row_cap or (new_len * new_max) > tok_budget):
            batches.append(cur)
            cur = [it]
            cur_max_tok = est_tok
        else:
            cur.append(it)
            cur_max_tok = new_max
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


def compute_text_kd_step_loss(
    model: nn.Module,
    processor: Any,
    chunk: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    rng: random.Random,
    max_seq_len: int,
    beta_kd: float = 0.55,
    tau_kd: float = 1.5,
    brier_weight: float = 0.50,
    rps_weight: float = 0.25,
    js_weight: float = 0.35,
    js_pairs: int = 4,
    backward_scale: float | None = None,
    max_fwd_tokens: int = 12000,
    use_wclip: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Track 1A proper scoring + Born-Again KL (logits/probs + optional W-Clip) + JS consistency."""
    prepped_items = [_maybe_permute_choice_item(it, rng) for it in chunk]
    batch = prepare_eg2_decision_batch(processor, prepped_items, max_seq_len=max_seq_len)
    cur_bs, cur_seq = batch["model_inputs"]["input_ids"].shape
    if (
        backward_scale is not None
        and cur_bs > 1
        and (int(cur_bs) * int(cur_seq)) > int(max_fwd_tokens)
    ):
        mid = len(chunk) // 2
        left_chunk = chunk[:mid]
        right_chunk = chunk[mid:]
        w_l = float(len(left_chunk)) / float(len(chunk))
        w_r = float(len(right_chunk)) / float(len(chunk))
        loss_l, st_l = compute_text_kd_step_loss(
            model,
            processor,
            left_chunk,
            device=device,
            rng=rng,
            max_seq_len=max_seq_len,
            beta_kd=beta_kd,
            tau_kd=tau_kd,
            brier_weight=brier_weight,
            rps_weight=rps_weight,
            js_weight=js_weight,
            js_pairs=js_pairs,
            backward_scale=float(backward_scale) * w_l,
            max_fwd_tokens=max_fwd_tokens,
            use_wclip=use_wclip,
        )
        loss_r, st_r = compute_text_kd_step_loss(
            model,
            processor,
            right_chunk,
            device=device,
            rng=rng,
            max_seq_len=max_seq_len,
            beta_kd=beta_kd,
            tau_kd=tau_kd,
            brier_weight=brier_weight,
            rps_weight=rps_weight,
            js_weight=js_weight,
            js_pairs=js_pairs,
            backward_scale=float(backward_scale) * w_r,
            max_fwd_tokens=max_fwd_tokens,
            use_wclip=use_wclip,
        )
        merged_stats = {k: (w_l * st_l[k] + w_r * st_r[k]) for k in st_l}
        return (w_l * loss_l + w_r * loss_r), merged_stats

    dev_in = move_model_inputs(batch["model_inputs"], device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model(
            mode="decisions",
            model_inputs=dev_in,
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=batch["q_types"].to(device=device),
        )
    logits = out["logits"].float()
    opt_mask = out["opt_mask"]
    q_types = out["q_types"]
    bsz, k_max = logits.shape

    gold_t = torch.zeros((bsz, k_max), dtype=torch.float32, device=device)
    teacher_t = torch.zeros((bsz, k_max), dtype=torch.float32, device=device)
    has_teacher = torch.zeros((bsz,), dtype=torch.bool, device=device)
    teacher_l_t = torch.zeros((bsz, k_max), dtype=torch.float32, device=device)
    has_teacher_l = torch.zeros((bsz,), dtype=torch.bool, device=device)

    for bi, (it, keys) in enumerate(zip(prepped_items, batch["opt_keys"])):
        k = len(keys)
        gv = _align_map_to_opt_keys(it["gold_map"], it["kind"], keys)
        gold_t[bi, :k] = torch.tensor(gv, dtype=torch.float32, device=device)
        tmap = it.get("teacher_map")
        if tmap is not None:
            tv = _align_map_to_opt_keys(tmap, it["kind"], keys)
            teacher_t[bi, :k] = torch.tensor(tv, dtype=torch.float32, device=device)
            has_teacher[bi] = True
        tlmap = it.get("teacher_logits_map")
        if tlmap is not None:
            tlv = _align_logit_map_to_opt_keys(tlmap, it["kind"], keys)
            teacher_l_t[bi, :k] = torch.tensor(tlv, dtype=torch.float32, device=device)
            has_teacher_l[bi] = True

    psr, _ = typed_proper_scoring_loss(
        logits,
        gold_t,
        opt_mask,
        q_types,
        out["q_num_opts"],
        w_rps=float(rps_weight),
        w_brier=float(brier_weight),
        reduction="mean",
    )
    if bool(use_wclip) or bool(has_teacher_l.any().item()):
        z_t, _p_t, has_t, _t_st = _resolve_teacher_logits_and_probs(
            opt_mask=opt_mask,
            gold_targets=gold_t,
            teacher_probs=teacher_t,
            has_teacher_probs=has_teacher,
            teacher_logits=teacher_l_t,
            has_teacher_logits=has_teacher_l,
            use_wclip=bool(use_wclip),
            wclip_eta=0.50,
            wclip_margin=0.70,
        )
        if bool(has_t.any().item()):
            t = max(0.25, float(tau_kd))
            z_src = z_t[has_t].masked_fill(~opt_mask[has_t], -1e9)
            z_s = logits[has_t].float().masked_fill(~opt_mask[has_t], -1e9)
            kl_rows = (t * t) * stable_forward_kl_from_log_probs(
                F.log_softmax(z_src / t, dim=-1),
                F.log_softmax(z_s / t, dim=-1),
                opt_mask[has_t],
            )
            kd = kl_rows.mean()
        else:
            kd = logits.sum() * 0.0
        kd_frac = float(has_t.float().mean().item())
    else:
        kd = compute_kd_kl_loss(logits, teacher_t, opt_mask, has_teacher, tau=float(tau_kd))
        kd_frac = float(has_teacher.float().mean().item())

    eff_beta = float(beta_kd) * kd_frac
    main_loss = (1.0 - eff_beta) * psr + eff_beta * kd
    stats = {"psr": float(psr.item()), "kd": float(kd.item()), "js": 0.0, "kd_frac": kd_frac}

    if backward_scale is not None:
        (main_loss * float(backward_scale)).backward()
        total = main_loss.detach()
    else:
        total = main_loss

    if float(js_weight) > 0.0 and int(js_pairs) > 0:
        cands_choice = [it for it in chunk if it["kind"] == "choice" and len(it["options"]) >= 2 and int(it.get("approx_chars", 0)) <= 4000][: int(js_pairs)]
        cands_state = [
            it
            for it in chunk
            if it["kind"] in ("score", "noul") and isinstance(it.get("state"), Mapping) and len(it["state"]) >= 2 and int(it.get("approx_chars", 0)) <= 4000
        ][: max(1, int(js_pairs) // 2)]
        cands = cands_choice + cands_state
        if cands:
            for j_start in range(0, len(cands), 2):
                sub_cands = cands[j_start : j_start + 2]
                l_js = compute_permutation_js_loss(
                    model,
                    processor,
                    sub_cands,
                    device=device,
                    rng=rng,
                    max_seq_len=max_seq_len,
                )
                sub_w = float(len(sub_cands)) / float(len(cands))
                stats["js"] += float(l_js.item()) * sub_w
                scaled_js = float(js_weight) * sub_w * l_js
                if backward_scale is not None:
                    (scaled_js * float(backward_scale)).backward()
                    total = total + scaled_js.detach()
                else:
                    total = total + scaled_js

    return total, stats


def compute_lr_multiplier(
    step_zero_idx: int,
    *,
    total_steps: int,
    warmup_steps: int,
    lr_schedule: str = "wsd",
    min_lr_ratio: float = 0.10,
) -> float:
    """Compute LR multiplier for `wsd` (default) or warmup + `cosine` decay."""
    warmup_frac = min(0.25, float(max(1, int(warmup_steps))) / float(max(1, int(total_steps))))
    sched = str(lr_schedule).strip().lower()
    if sched == "wsd":
        return wsd_lr_multiplier(
            step_zero_idx,
            total_steps=int(total_steps),
            warmup_frac=warmup_frac,
            stable_frac=0.65,
            min_lr_ratio=float(min_lr_ratio),
        )
    if sched == "cosine":
        return wsd_lr_multiplier(
            step_zero_idx,
            total_steps=int(total_steps),
            warmup_frac=warmup_frac,
            stable_frac=0.0,
            cooldown_profile="cosine",
            min_lr_ratio=float(min_lr_ratio),
        )
    raise ValueError(f"Unsupported lr_schedule: {lr_schedule!r} (expected 'wsd' or 'cosine')")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-ckpt", type=Path, required=True)
    p.add_argument("--processor-path", type=str, default=None)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--kd-parquet", type=Path, action="append", default=[], help="Optional Qwen4 KD Parquet path/glob.")
    p.add_argument("--kd-disagreement-policy", default="wclip", choices=("wclip", "keep_all", "require_agree", "gold_fallback"))
    p.add_argument("--kd-min-valid-mass", type=float, default=0.95)
    p.add_argument("--wclip", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dry-run-config", action="store_true", help="Audit `--kd-parquet` compatibility and exit 0 without GPU training.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--short-bs", type=int, default=16)
    p.add_argument("--med-bs", type=int, default=8)
    p.add_argument("--long-bs", type=int, default=4)
    p.add_argument("--max-batch-tokens", type=int, default=9600)
    p.add_argument("--max-fwd-tokens", type=int, default=12000)
    p.add_argument("--max-seq-len", type=int, default=3072)
    p.add_argument("--max-state-chars", type=int, default=9000)
    p.add_argument("--max-per-source", type=int, default=24000)
    p.add_argument("--lr-trunk", type=float, default=2.5e-5)
    p.add_argument("--llrd", type=float, default=1.0)
    p.add_argument("--embed-lr-mult", type=float, default=-1.0)
    p.add_argument("--lr-head", type=float, default=4.0e-4)
    p.add_argument("--lr-schedule", type=str, default="wsd", choices=("wsd", "cosine"))
    p.add_argument("--min-lr-ratio", type=float, default=0.10)
    p.add_argument("--warmup-steps", type=int, default=120)
    p.add_argument("--max-wall-seconds", type=float, default=0.0)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--beta-kd", type=float, default=0.55)
    p.add_argument("--tau-kd", type=float, default=1.5)
    p.add_argument("--brier-weight", type=float, default=0.50)
    p.add_argument("--rps-weight", type=float, default=0.25)
    p.add_argument("--js-weight", type=float, default=0.35)
    p.add_argument("--js-pairs", type=int, default=4)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--include-non-english", action="store_true")
    p.add_argument("--include-herb380-v2", action="store_true")
    p.add_argument("--allow-non-kd", action="store_true")
    p.add_argument("--sliding-window", type=int, default=0)
    p.add_argument("--head-width", type=int, default=0)
    p.add_argument("--sab-heads", type=int, default=0)
    p.add_argument("--sab-ffn", type=int, default=0)
    p.add_argument("--scalar-mix-stride", type=int, default=0)
    p.add_argument("--per-type-scalar-mix", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--longctx-repeat", type=int, default=1)
    p.add_argument("--high-k-repeat", type=int, default=1)
    add_holdout_firewall_args(
        p,
        default_cert_manifests=(DEFAULT_HOLDOUT_MANIFEST_PATHS["cert_suite_v2_needle_32k"],),
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.preflight_audit:
        fw_probe, fw_registries = build_mandatory_holdout_probe_from_args(args)
        unprotected = bool(args.allow_unprotected_no_firewall)
        if not args.kd_parquet and not unprotected:
            raise FileNotFoundError("Preflight audit on train_eg2_text_kd.py requires --kd-parquet.")
        q4_audit: dict[str, Any] | None = None
        input_files: list[str] = []
        gate_failures: list[str] = []
        if args.kd_parquet:
            q4_rows, q4_audit = load_qwen4_kd_parquet_rows(
                args.kd_parquet,
                modality="text",
                disagreement_policy=args.kd_disagreement_policy,
                min_valid_mass=args.kd_min_valid_mass,
                max_rows=int(args.max_per_source) if int(args.max_per_source) > 0 else 0,
                seed=20261204,
                blocked_eval_index=fw_probe,
                blocked_ids=args.blocked_id,
                blocked_hashes=args.blocked_hash,
            )
            input_files.extend(q4_audit["files"])
            if not q4_rows:
                gate_failures.append("zero_qwen4_text_rows_survived_exclusion")
        else:
            gate_failures.append("missing_kd_parquet_files")
        report = build_preflight_audit_report(
            entry_point="scripts/train_eg2_text_kd.py",
            input_files=input_files,
            firewall_registries=fw_registries,
            stream_audits={"qwen4_text": q4_audit},
            allow_unprotected_no_firewall=unprotected,
            gate_failure_reasons=gate_failures,
            extra={
                "beta_kd": float(args.beta_kd),
                "tau_kd": float(args.tau_kd),
                "wclip": bool(args.wclip),
                "qwen4_text_audit": q4_audit,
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
        audit = (
            load_qwen4_kd_parquet_rows(
                args.kd_parquet,
                modality="text",
                disagreement_policy=args.kd_disagreement_policy,
                min_valid_mass=args.kd_min_valid_mass,
                max_rows=int(args.max_per_source) if int(args.max_per_source) > 0 else 0,
                seed=20261204,
                blocked_eval_index=fw_probe,
                blocked_ids=args.blocked_id,
                blocked_hashes=args.blocked_hash,
            )[1]
            if args.kd_parquet
            else None
        )
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "beta_kd": float(args.beta_kd),
                    "tau_kd": float(args.tau_kd),
                    "wclip": bool(args.wclip),
                    "firewall_registries": fw_registries,
                    "qwen4_text_audit": audit,
                },
                indent=2,
            )
        )
        return 0
    if args.data_root is None and not args.kd_parquet:
        raise ValueError("Provide --data-root and/or at least one --kd-parquet")

    fw_probe_live = None
    if args.kd_parquet:
        fw_probe_live, _ = build_mandatory_holdout_probe_from_args(args)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_dist = world_size > 1
    if is_dist and not dist.is_initialized():
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    rank = dist.get_rank() if is_dist else 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    rng = random.Random(int(args.seed) + rank)
    torch.manual_seed(int(args.seed) + rank)

    init_dir = args.init_ckpt.expanduser().resolve()
    fallback_proc = resolve_eg2_processor_source(str(init_dir), processor_path=args.processor_path)
    model, processor = load_eg2_checkpoint(
        init_dir,
        fallback_backbone_path=fallback_proc,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        device=device,
    )
    if (args.processor_path or "").strip():
        processor = resolve_eg2_processor(
            str(init_dir),
            processor_path=args.processor_path,
            backbone_model_id=model.config.backbone_name_or_path,
        )

    # Keep calibration zeros during training; monotone post-hoc thermometer calibration fits after
    model.config.cal_a = [0.0, 0.0, 0.0]
    model.config.cal_b = [0.0, 0.0, 0.0]

    leverA_arch = configure_leverA_architecture(
        model,
        sliding_window=int(args.sliding_window),
        head_width=int(args.head_width),
        sab_heads=int(args.sab_heads),
        sab_ffn=int(args.sab_ffn),
        scalar_mix_stride=int(args.scalar_mix_stride),
        per_type_scalar_mix=args.per_type_scalar_mix,
    )

    if args.grad_checkpoint and hasattr(model.backbone.language_model, "gradient_checkpointing_enable"):
        model.backbone.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model.backbone.language_model, "config"):
            model.backbone.language_model.config.use_cache = False

    param_counts = configure_eg2_text_only_trainable(model)
    param_groups = build_eg2_param_groups(
        model,
        lr_trunk=float(args.lr_trunk),
        lr_towers=0.0,
        lr_head=float(args.lr_head),
        weight_decay=float(args.weight_decay),
        llrd=float(args.llrd),
        embed_lr_mult=(None if float(args.embed_lr_mult) < 0.0 else float(args.embed_lr_mult)),
    )
    leaked = audit_zero_wd_names(param_groups)
    if leaked:
        raise AssertionError(f"Zero-WD audit failed on: {leaked}")

    for pg in param_groups:
        pg["base_lr"] = float(pg["lr"])
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-6)

    if is_dist:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

    items, source_counts = load_english_text_kd_corpus(
        args.data_root.expanduser() if args.data_root is not None else None,
        rng=rng,
        rank=rank,
        world_size=world_size,
        max_per_source=int(args.max_per_source),
        max_state_chars=int(args.max_state_chars),
        filter_english=not bool(args.include_non_english),
        include_herb380_v2=bool(args.include_herb380_v2),
        require_kd=not bool(args.allow_non_kd),
        longctx_repeat=int(args.longctx_repeat),
        high_k_repeat=int(args.high_k_repeat),
        kd_parquets=[Path(p).expanduser() for p in (args.kd_parquet or [])],
        disagreement_policy=str(args.kd_disagreement_policy),
        min_valid_mass=float(args.kd_min_valid_mass),
        blocked_eval_index=fw_probe_live,
        blocked_ids=args.blocked_id,
        blocked_hashes=args.blocked_hash,
    )
    if not items:
        raise RuntimeError(f"Rank {rank}: loaded zero English training items from {args.data_root}")

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[eg2_text_kd] world={world_size} rank0_items={len(items)} trainable={param_counts} "
            f"leverA_arch={leverA_arch} sources={source_counts}",
            flush=True,
        )

    batches = build_length_bucketed_batches(
        items,
        rng=rng,
        short_bs=int(args.short_bs),
        med_bs=int(args.med_bs),
        long_bs=int(args.long_bs),
        max_batch_tokens=int(args.max_batch_tokens),
        max_seq_len=int(args.max_seq_len),
    )
    b_idx = 0
    t0 = time.perf_counter()
    model.train()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    completed_steps = 0
    stopped_early = False

    for step in range(1, int(args.steps) + 1):
        mult = compute_lr_multiplier(
            step - 1,
            total_steps=int(args.steps),
            warmup_steps=int(args.warmup_steps),
            lr_schedule=str(args.lr_schedule),
            min_lr_ratio=float(args.min_lr_ratio),
        )
        for pg in optimizer.param_groups:
            pg["lr"] = float(pg["base_lr"]) * mult

        optimizer.zero_grad(set_to_none=True)
        agg_stats = {"psr": 0.0, "kd": 0.0, "js": 0.0, "kd_frac": 0.0}
        accum = max(1, int(args.grad_accum))

        for _ in range(accum):
            if b_idx >= len(batches):
                batches = build_length_bucketed_batches(
                    items,
                    rng=rng,
                    short_bs=int(args.short_bs),
                    med_bs=int(args.med_bs),
                    long_bs=int(args.long_bs),
                    max_batch_tokens=int(args.max_batch_tokens),
                    max_seq_len=int(args.max_seq_len),
                )
                b_idx = 0
            chunk = batches[b_idx]
            b_idx += 1

            _loss, st = compute_text_kd_step_loss(
                model,
                processor,
                chunk,
                device=device,
                rng=rng,
                max_seq_len=int(args.max_seq_len),
                beta_kd=float(args.beta_kd),
                tau_kd=float(args.tau_kd),
                brier_weight=float(args.brier_weight),
                rps_weight=float(args.rps_weight),
                js_weight=float(args.js_weight),
                js_pairs=int(args.js_pairs),
                backward_scale=1.0 / float(accum),
                max_fwd_tokens=int(args.max_fwd_tokens),
                use_wclip=bool(args.wclip),
            )
            for k in agg_stats:
                agg_stats[k] += st[k] / float(accum)

        if is_dist:
            for p in trainable_params:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad.div_(float(world_size))

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        completed_steps = step

        wall_hit = float(args.max_wall_seconds) > 0.0 and (time.perf_counter() - t0) >= float(args.max_wall_seconds)
        if is_dist:
            stop_flag = torch.tensor([1 if wall_hit else 0], device=device, dtype=torch.int32)
            dist.broadcast(stop_flag, src=0)
            wall_hit = bool(int(stop_flag.item()))

        if rank == 0 and (step == 1 or step % int(args.log_every) == 0 or step == int(args.steps) or wall_hit):
            elapsed = time.perf_counter() - t0
            rate = step / max(elapsed, 1e-3)
            eta = (int(args.steps) - step) / max(rate, 1e-6)
            lr_by_name = {str(pg.get("name", "")): float(pg["lr"]) for pg in optimizer.param_groups}
            trunk_lrs = [float(pg["lr"]) for pg in optimizer.param_groups if str(pg.get("name", "")).startswith("trunk")]
            t_lr = max(trunk_lrs) if trunk_lrs else float(optimizer.param_groups[0]["lr"])
            h_lr = lr_by_name.get("head_decay", float(optimizer.param_groups[0]["lr"]))
            print(
                f"[eg2_text_kd] step {step}/{args.steps} lr_trunk={t_lr:.2e} lr_head={h_lr:.2e} "
                f"psr={agg_stats['psr']:.4f} kd={agg_stats['kd']:.4f} js={agg_stats['js']:.4f} "
                f"kd_frac={agg_stats['kd_frac']:.2f} ({rate:.2f} step/s, eta={eta:.0f}s)",
                flush=True,
            )

        if int(args.save_every) > 0 and step % int(args.save_every) == 0 and step < int(args.steps) and not wall_hit:
            if rank == 0:
                save_eg2_checkpoint(model, args.out_dir / f"ckpt_step_{step}")
            if is_dist:
                dist.barrier()

        if wall_hit:
            stopped_early = True
            if rank == 0:
                print(
                    f"[eg2_text_kd] Stopping gracefully at step {step}/{args.steps} after "
                    f"{time.perf_counter() - t0:.1f}s (max_wall_seconds={float(args.max_wall_seconds):.1f}s).",
                    flush=True,
                )
            break

    if rank == 0:
        final_dir = save_eg2_checkpoint(model, args.out_dir / "checkpoint")
        summary = {
            "init_ckpt": str(init_dir),
            "target_steps": int(args.steps),
            "steps_completed": int(completed_steps),
            "steps": int(completed_steps),
            "stopped_early_wall_limit": bool(stopped_early),
            "lr_schedule": str(args.lr_schedule),
            "min_lr_ratio": float(args.min_lr_ratio),
            "max_wall_seconds": float(args.max_wall_seconds),
            "world_size": world_size,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "trainable_counts": param_counts,
            "leverA_arch": leverA_arch,
            "rank0_items": len(items),
            "rank0_sources": source_counts,
            "final_stats": agg_stats,
            "checkpoint": str(final_dir),
        }
        (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[eg2_text_kd] COMPLETE in {summary['elapsed_sec']}s -> {final_dir}", flush=True)

    if is_dist:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
