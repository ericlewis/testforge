#!/usr/bin/env python3
"""3-Level Online Herb-380M -> HerbEmbeddingGemma2 (EG2) Cross-Tokenizer Super-Teacher KD.

Distills frozen ``ericlewis/herb-380m`` (1024-d Ultrabert backbone, stride-4 scalar mix,
512-d HybridSetAttentionHead) online into trainable ``HerbEmbeddingGemma2`` initialized from a
warm checkpoint (e.g. ``c1_v4_final_12648``, 512-d text backbone, stride-2 scalar mix,
384-d HybridSetAttentionHead) across three semantically aligned levels:

1. Calibrated menu-logit KL (``alpha_logit=0.70``, ``tau=1.8``) with gold-gated proper-scoring
   fallback when the teacher disagrees with gold, plus a ground-truth ``typed_proper_scoring_loss``
   anchor so probability calibration stays grounded.
2. 6-layer span-pooled hidden-state alignment (``alpha_hid=0.15``) over depth-matched layers
   ``(3, 7, 11, 15, 19, 23)`` via a training-only ``LayerHiddenProjector(student_dim -> teacher_dim)``
   that aligns ``[question, opt_0, ..., opt_{K-1}]`` vectors 1:1 across tokenizers and is discarded
   on ``save_eg2_checkpoint`` (zero inference overhead).
3. Post-SAB pairwise option cosine-relation alignment (``alpha_rel=0.15``) reordered strictly by
   canonical option key so ``noul``, ``score``, and permuted ``choice`` align identically.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from testforge.eval.di_herb_engine import apply_spark_triton_guard  # noqa: E402

apply_spark_triton_guard()

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from scripts.train_eg2_text_kd import (  # noqa: E402
    _align_map_to_opt_keys,
    _maybe_permute_choice_item,
    build_length_bucketed_batches,
    compute_lr_multiplier,
    compute_permutation_js_loss,
    configure_eg2_text_only_trainable,
    is_english_text_row,
    load_english_text_kd_corpus,
    parsed_example_to_eg2_item,
    upsample_text_kd_items,
)
from testforge.eval.di_herb_eg2_engine import (  # noqa: E402
    resolve_eg2_processor,
    resolve_eg2_processor_source,
)
from testforge.eval.eval_firewall import check_source_path_and_split  # noqa: E402
from testforge.modeling.herb_embeddinggemma2 import (  # noqa: E402
    KIND_TO_TYPE_ID,
    build_eg2_param_groups,
    load_eg2_checkpoint,
    move_model_inputs,
    prepare_eg2_decision_batch,
    save_eg2_checkpoint,
)
from testforge.training.herb_380m_kd import SameFamilySuperTeacherKD  # noqa: E402
from testforge.training.losses import audit_zero_wd_names, typed_proper_scoring_loss  # noqa: E402
from testforge.training.train_from_scratch import parse_tern_parquet_row  # noqa: E402

DEFAULT_TEACHER_MODEL_ID = "ericlewis/herb-380m"
DEFAULT_TARGET_LAYERS: tuple[int, ...] = (3, 7, 11, 15, 19, 23)
_NOUL_TRUE_ALIASES: frozenset[str] = frozenset({"true", "yes", "1", "t", "y"})
_NOUL_FALSE_ALIASES: frozenset[str] = frozenset({"false", "no", "0", "f", "n"})
_PROTECTED_SEED9115_RE = re.compile(
    r"(?:^|[/_\-])(?:stage3|allow380|herb_380m_v2|longctx|v(?:2[1-9]|[3-9]\d))",
    re.IGNORECASE,
)


def _normalize_noul_key(key: Any) -> str:
    """Canonicalize Boolean/binary noul alias keys (`no`/`yes`, `False`/`True`) to `false`/`true`."""
    low = str(key).strip().lower()
    if low in _NOUL_TRUE_ALIASES:
        return "true"
    if low in _NOUL_FALSE_ALIASES:
        return "false"
    return low


def _normalize_noul_mapping(options: Any) -> Any:
    """Map Boolean-aliased noul option/label mappings onto canonical `true`/`false` keys."""
    if not isinstance(options, Mapping):
        return options
    out: dict[str, Any] = {}
    for k, v in options.items():
        out[_normalize_noul_key(k)] = v
    return out


def _is_protected_seed9115_pack(path: Path) -> bool:
    """Return True when `path` matches Stage 3 / allow380 / v21+ protected `seed=9115` holdout packs."""
    return bool(_PROTECTED_SEED9115_RE.search(str(path)))


def save_superteacher_student_checkpoint(
    student: nn.Module,
    out_dir: Path | str,
    *,
    extra_meta: Mapping[str, Any] | None = None,
) -> Path:
    """Save EG2 checkpoint and explicitly persist `backbone/` weights even when trunk is frozen."""
    raw = _unwrap_module(student)
    ckpt_dir = save_eg2_checkpoint(raw, out_dir, extra_meta=extra_meta)
    bb_dir = ckpt_dir / "backbone"
    has_bb_weights = bb_dir.is_dir() and any(bb_dir.glob("*.safetensors"))
    if not has_bb_weights:
        raw.backbone.save_pretrained(str(bb_dir))
    return ckpt_dir


def reduce_fixed_trainable_grads(
    student: nn.Module,
    kd_module: nn.Module,
    *,
    world_size: int,
    is_dist: bool,
) -> list[nn.Parameter]:
    """Coordinate missing grads and all-reduce a fixed ordered trainable parameter list across ranks."""
    raw = _unwrap_module(student)
    trainable_params = [p for p in (*raw.parameters(), *kd_module.parameters()) if p.requires_grad]
    if not trainable_params:
        return []

    local_has_grad = any(p.grad is not None for p in trainable_params)
    if not is_dist or int(world_size) <= 1:
        return [p for p in trainable_params if p.grad is not None] if local_has_grad else []

    ref_dev = trainable_params[0].device
    has_grad_flag = torch.tensor([1 if local_has_grad else 0], dtype=torch.int32, device=ref_dev)
    dist.all_reduce(has_grad_flag, op=dist.ReduceOp.SUM)
    if int(has_grad_flag.item()) == 0:
        return []

    w_scale = 1.0 / float(world_size)
    for p in trainable_params:
        if p.grad is None:
            p.grad = torch.zeros_like(p.data)
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad.mul_(w_scale)
    return trainable_params


def _unwrap_module(mod: nn.Module) -> nn.Module:
    return getattr(mod, "module", mod)


def resolve_matched_tap_layers(
    student: nn.Module,
    teacher_layers: Sequence[int] | None = None,
    requested: Sequence[int] = DEFAULT_TARGET_LAYERS,
) -> tuple[int, ...]:
    """Return sorted depth-matched layer indices shared by student and teacher scalar mixes."""
    s_raw = _unwrap_module(student)
    s_mix = getattr(getattr(s_raw, "head", None), "scalar_mix", None)
    s_indices = set(int(i) for i in getattr(s_mix, "selected_indices", requested))
    t_indices = set(int(i) for i in (teacher_layers if teacher_layers is not None else requested))
    req_set = set(int(i) for i in requested)
    shared = sorted(s_indices & t_indices & req_set)
    if shared:
        return tuple(shared)
    fallback = sorted(s_indices & t_indices)
    if fallback:
        return tuple(fallback)
    raise ValueError(
        f"Student selected_indices={sorted(s_indices)} and teacher layers={sorted(t_indices)} share no matched taps."
    )


def _mean_pool_span(seq_hidden: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """Mean-pool `[L, H]` token states over `[start, end)` in FP32 with safe clamping."""
    seq_len = int(seq_hidden.shape[0])
    if seq_len <= 0:
        return seq_hidden.new_zeros((int(seq_hidden.shape[-1]),), dtype=torch.float32)
    s = max(0, min(int(start), seq_len - 1))
    e = max(s + 1, min(int(end), seq_len))
    return seq_hidden[s:e].float().mean(dim=0)


def _pool_spans_for_item(
    seq_hidden: torch.Tensor,
    q_span: tuple[int, int],
    o_spans: Sequence[tuple[int, int]],
) -> torch.Tensor:
    """Pool `[q_span, *o_spans]` from `[L, H]` into `[1 + K, H]` float32 vectors."""
    vecs = [_mean_pool_span(seq_hidden, q_span[0], q_span[1])]
    for os_i, oe_i in o_spans:
        vecs.append(_mean_pool_span(seq_hidden, os_i, oe_i))
    return torch.stack(vecs, dim=0)


def _reorder_indices_by_key(src_keys: Sequence[str], dst_keys: Sequence[str]) -> list[int]:
    """Return permutation indices picking `src_keys` elements in exact `dst_keys` order."""
    pos_by_key: dict[str, int] = {}
    for idx, key in enumerate(src_keys):
        pos_by_key.setdefault(str(key), idx)
    out: list[int] = []
    for key in dst_keys:
        k_str = str(key)
        if k_str not in pos_by_key:
            raise KeyError(f"Key {k_str!r} missing from teacher keys {list(src_keys)!r}")
        out.append(pos_by_key[k_str])
    return out


def extract_student_taps_and_sab(
    student: nn.Module,
    batch: Mapping[str, Any],
    *,
    device: torch.device,
    tap_layers: Sequence[int],
    no_grad: bool = False,
) -> dict[str, Any]:
    """Run one EG2 decision forward pass capturing `[1+K]` layer taps and post-SAB option vectors."""
    raw = _unwrap_module(student)
    head = raw.head
    scalar_mix = getattr(head, "scalar_mix", None)
    if scalar_mix is None:
        raise ValueError("Student HerbEmbeddingGemma2 head must have `scalar_mix` for depth-matched taps.")

    captured_raw: dict[int, torch.Tensor] = {}
    captured_sab: list[torch.Tensor] = []

    def _on_scalar_mix_pre(_mod: nn.Module, args: tuple[Any, ...]) -> None:
        layer_map = args[0]
        for idx in tap_layers:
            if idx in layer_map:
                captured_raw[idx] = layer_map[idx]

    def _on_sab(_mod: nn.Module, _args: tuple[Any, ...], output: torch.Tensor) -> None:
        captured_sab.append(output)

    h_mix = scalar_mix.register_forward_pre_hook(_on_scalar_mix_pre)
    h_sab = head.sab.register_forward_hook(_on_sab)
    grad_ctx = torch.no_grad() if no_grad else nullcontext()
    amp_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )
    try:
        dev_in = move_model_inputs(batch["model_inputs"], device)
        with grad_ctx:
            with amp_ctx:
                out = student(
                    mode="decisions",
                    model_inputs=dev_in,
                    question_spans=batch["question_spans"],
                    option_spans=batch["option_spans"],
                    q_types=batch["q_types"].to(device=device),
                )
    finally:
        h_mix.remove()
        h_sab.remove()

    if len(captured_raw) != len(tap_layers):
        missing = sorted(set(int(i) for i in tap_layers) - set(captured_raw.keys()))
        raise RuntimeError(f"Student scalar_mix did not capture requested tap layers {missing}.")
    if not captured_sab:
        raise RuntimeError("Student head.sab hook did not fire during decisions forward.")

    q_spans = batch["question_spans"]
    o_spans = batch["option_spans"]
    layer_taps: dict[int, torch.Tensor] = {}
    for idx in tap_layers:
        layer_seq = captured_raw.pop(idx)
        item_vecs = [
            _pool_spans_for_item(layer_seq[bi], q_spans[bi], o_spans[bi])
            for bi in range(len(q_spans))
        ]
        layer_taps[int(idx)] = torch.cat(item_vecs, dim=0)

    return {
        "logits": out["logits"].float(),
        "opt_mask": out["opt_mask"],
        "layer_taps": layer_taps,
        "sab_opt_vecs": captured_sab[0].float(),
    }


def _extract_choice_pass_keys(meta: Mapping[str, Any], pass_idx: int) -> list[str]:
    return [str(k) for k in meta["perm_keys"][pass_idx]]


class Herb380MSuperTeacherAdapter:
    """Online frozen Herb-380M teacher extractor emitting key-aligned logits, taps, and SAB vectors."""

    def __init__(
        self,
        teacher_model: nn.Module,
        *,
        tap_layers: Sequence[int] = DEFAULT_TARGET_LAYERS,
        max_seq_len: int = 4096,
        teacher_orders: int = 1,
        teacher_batch_size: int = 16,
    ) -> None:
        self.model = teacher_model
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.tap_layers = tuple(int(i) for i in tap_layers)
        self.max_seq_len = max(128, int(max_seq_len))
        self.teacher_orders = max(1, int(teacher_orders))
        self.teacher_batch_size = max(1, int(teacher_batch_size))

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_path: str = DEFAULT_TEACHER_MODEL_ID,
        *,
        device: torch.device,
        dtype: torch.dtype,
        tap_layers: Sequence[int] = DEFAULT_TARGET_LAYERS,
        max_seq_len: int = 4096,
        teacher_orders: int = 1,
        teacher_batch_size: int = 16,
        local_files_only: bool = False,
    ) -> "Herb380MSuperTeacherAdapter":
        from transformers import AutoModelForMultipleChoice

        is_local = Path(model_id_or_path).expanduser().is_dir()
        teacher = AutoModelForMultipleChoice.from_pretrained(
            model_id_or_path,
            trust_remote_code=True,
            local_files_only=bool(local_files_only or is_local),
            dtype=dtype,
        ).to(device=device)
        teacher.eval()
        return cls(
            teacher,
            tap_layers=tap_layers,
            max_seq_len=max_seq_len,
            teacher_orders=teacher_orders,
            teacher_batch_size=teacher_batch_size,
        )

    @property
    def hidden_size(self) -> int:
        return int(getattr(self.model.head, "hidden_size", 1024))

    @property
    def sab_width(self) -> int:
        return int(getattr(self.model.head, "width", 512))

    @property
    def selected_indices(self) -> tuple[int, ...]:
        scalar_mix = getattr(self.model.head, "scalar_mix", None)
        if scalar_mix is None:
            return ()
        return tuple(int(i) for i in scalar_mix.selected_indices)

    def _prepare_passes_for_items(
        self,
        items: Sequence[Mapping[str, Any]],
        student_opt_keys: Sequence[Sequence[str]],
    ) -> tuple[
        list[tuple[Sequence[int], int, tuple[int, int], Sequence[tuple[int, int]], int]],
        list[dict[str, Any]],
        list[bool],
    ]:
        all_passes: list[tuple[Sequence[int], int, tuple[int, int], Sequence[tuple[int, int]], int]] = []
        pass_records: list[dict[str, Any]] = []
        item_valid: list[bool] = []

        for bi, it in enumerate(items):
            kind = str(it.get("kind") or "choice").strip().lower()
            raw_keys = [str(k) for k in student_opt_keys[bi]]
            target_keys = [_normalize_noul_key(k) for k in raw_keys] if kind == "noul" else raw_keys
            orders = self.teacher_orders if (kind == "choice" and len(target_keys) >= 2) else 1
            try:
                raw_state_ids = self.model._tokenize_state(it.get("state"))
                if kind == "score":
                    spec_kwargs: dict[str, Any] = {"levels": it["options"]}
                elif kind == "noul":
                    spec_kwargs = {"options": _normalize_noul_mapping(it["options"])}
                else:
                    spec_kwargs = {"options": it["options"]}
                inferred, meta, passes = self.model._prepare_question_spec(
                    raw_state_ids,
                    question=it["question"],
                    kind=kind,
                    orders=orders,
                    max_seq_len=self.max_seq_len,
                    on_overflow="truncate",
                    warn_on_truncate=False,
                    **spec_kwargs,
                )
            except Exception:
                item_valid.append(False)
                continue

            item_ok = True
            pending_passes: list[dict[str, Any]] = []
            for p_idx, p_tuple in enumerate(passes):
                if inferred == "choice":
                    src_keys = _extract_choice_pass_keys(meta, p_idx)
                elif inferred == "noul":
                    src_keys = ["true", "false"]
                else:
                    src_keys = [str(k) for k in meta["keys"]]
                try:
                    gather_idx = _reorder_indices_by_key(src_keys, target_keys)
                except KeyError:
                    item_ok = False
                    break
                pending_passes.append(
                    {
                        "item_idx": bi,
                        "is_primary": p_idx == 0,
                        "pass_tuple": p_tuple,
                        "gather_idx": gather_idx,
                    }
                )
            if not item_ok or not pending_passes:
                item_valid.append(False)
                continue
            item_valid.append(True)
            for rec in pending_passes:
                all_passes.append(rec["pass_tuple"])
                pass_records.append(rec)

        return all_passes, pass_records, item_valid

    @torch.no_grad()
    def extract_batch(
        self,
        items: Sequence[Mapping[str, Any]],
        student_opt_keys: Sequence[Sequence[str]],
        *,
        device: torch.device,
    ) -> dict[str, Any]:
        """Compute key-aligned teacher logits, 6-layer span taps, and post-SAB option vectors."""
        batch_sz = len(items)
        max_k = max((len(k) for k in student_opt_keys), default=1)
        t_logits_out = torch.full((batch_sz, max_k), -1e4, dtype=torch.float32, device=device)
        t_sab_out = torch.zeros((batch_sz, max_k, self.sab_width), dtype=torch.float32, device=device)
        t_opt_mask = torch.zeros((batch_sz, max_k), dtype=torch.bool, device=device)

        all_passes, pass_records, item_valid = self._prepare_passes_for_items(items, student_opt_keys)
        per_item_taps: list[dict[int, torch.Tensor] | None] = [None] * batch_sz
        per_item_primary_logits: list[torch.Tensor | None] = [None] * batch_sz
        per_item_probs_sum: list[torch.Tensor | None] = [None] * batch_sz
        per_item_prob_cnt = [0] * batch_sz

        scalar_mix = self.model.head.scalar_mix
        sab = self.model.head.sab
        for start in range(0, len(all_passes), self.teacher_batch_size):
            end = min(len(all_passes), start + self.teacher_batch_size)
            sub_passes = all_passes[start:end]
            sub_recs = pass_records[start:end]

            captured_raw: dict[int, torch.Tensor] = {}
            captured_sab: list[torch.Tensor] = []

            def _on_mix_pre(_mod: nn.Module, args: tuple[Any, ...]) -> None:
                lmap = args[0]
                for idx in self.tap_layers:
                    if idx in lmap:
                        captured_raw[idx] = lmap[idx]

            def _on_sab(_mod: nn.Module, _args: tuple[Any, ...], output: torch.Tensor) -> None:
                captured_sab.append(output)

            h_mix = scalar_mix.register_forward_pre_hook(_on_mix_pre)
            h_sab = sab.register_forward_hook(_on_sab)
            try:
                logits_list = self.model._score_spans_batch(sub_passes, calibrate=True)
            finally:
                h_mix.remove()
                h_sab.remove()

            if not captured_sab:
                raise RuntimeError("Herb380M teacher head.sab hook did not fire.")
            sab_tensor = captured_sab[0].float().to(device=device)

            for sub_i, (rec, pass_logits) in enumerate(zip(sub_recs, logits_list)):
                bi = int(rec["item_idx"])
                gather_idx = rec["gather_idx"]
                k_i = len(gather_idx)
                idx_t = torch.tensor(gather_idx, dtype=torch.long, device=device)

                aligned_logits = pass_logits.detach().float().to(device=device)[idx_t]
                probs_i = F.softmax(aligned_logits, dim=-1)
                if per_item_probs_sum[bi] is None:
                    per_item_probs_sum[bi] = probs_i
                else:
                    per_item_probs_sum[bi] = per_item_probs_sum[bi] + probs_i
                per_item_prob_cnt[bi] += 1

                if rec["is_primary"]:
                    per_item_primary_logits[bi] = aligned_logits
                    t_opt_mask[bi, :k_i] = True
                    t_sab_out[bi, :k_i] = sab_tensor[sub_i, :len(gather_idx)][idx_t]
                    _, _, q_sp, o_sps, _ = rec["pass_tuple"]
                    reordered_o = [o_sps[g] for g in gather_idx]
                    item_taps_bi: dict[int, torch.Tensor] = {}
                    for layer_idx in self.tap_layers:
                        seq_h = captured_raw[layer_idx][sub_i]
                        item_taps_bi[layer_idx] = _pool_spans_for_item(seq_h, q_sp, reordered_o).to(device=device)
                    per_item_taps[bi] = item_taps_bi

            captured_raw.clear()

        valid_mask = torch.tensor(
            [bool(item_valid[bi] and per_item_taps[bi] is not None and per_item_prob_cnt[bi] > 0) for bi in range(batch_sz)],
            dtype=torch.bool,
            device=device,
        )
        for bi in range(batch_sz):
            if not bool(valid_mask[bi].item()):
                continue
            k_i = len(student_opt_keys[bi])
            if per_item_prob_cnt[bi] == 1 and per_item_primary_logits[bi] is not None:
                t_logits_out[bi, :k_i] = per_item_primary_logits[bi]
            else:
                mean_p = (per_item_probs_sum[bi] / float(per_item_prob_cnt[bi])).clamp_min(1e-7)  # type: ignore[operator]
                t_logits_out[bi, :k_i] = torch.log(mean_p)

        return {
            "logits": t_logits_out,
            "opt_mask": t_opt_mask,
            "per_item_taps": per_item_taps,
            "sab_opt_vecs": t_sab_out,
            "valid_mask": valid_mask,
        }


def configure_eg2_kd_phase(
    model: nn.Module,
    kd_module: SameFamilySuperTeacherKD,
    *,
    warmup_only: bool,
) -> dict[str, int]:
    """Configure stage-1 projector warmup (freeze EG2 trunk+head) vs stage-2 joint training."""
    raw = _unwrap_module(model)
    kd_module.requires_grad_(True)
    if warmup_only:
        for param in raw.parameters():
            param.requires_grad_(False)
        n_proj = sum(p.numel() for p in kd_module.parameters() if p.requires_grad)
        n_frozen = sum(p.numel() for p in raw.parameters())
        return {
            "trainable_text_backbone": 0,
            "trainable_head": 0,
            "trainable_projector": int(n_proj),
            "frozen_total": int(n_frozen),
        }

    counts = configure_eg2_text_only_trainable(raw)
    counts["trainable_projector"] = int(sum(p.numel() for p in kd_module.parameters() if p.requires_grad))
    return counts


def build_superteacher_kd_param_groups(
    model: nn.Module,
    kd_module: SameFamilySuperTeacherKD,
    *,
    lr_trunk: float,
    lr_head: float,
    lr_projector: float,
    weight_decay: float = 0.01,
    llrd: float = 0.95,
    embed_lr_mult: float | None = None,
) -> list[dict[str, Any]]:
    """Build EG2 trunk/head LLRD param groups plus decay/no-decay projector groups."""
    raw = _unwrap_module(model)
    prev_req = [p.requires_grad for p in raw.parameters()]
    try:
        # Ensure LLRD sees the full stage-2 trainable topology even if initialized during warmup.
        configure_eg2_text_only_trainable(raw)
        groups = build_eg2_param_groups(
            raw,
            lr_trunk=float(lr_trunk),
            lr_towers=0.0,
            lr_head=float(lr_head),
            weight_decay=float(weight_decay),
            llrd=float(llrd),
            embed_lr_mult=embed_lr_mult,
        )
    finally:
        for param, req in zip(raw.parameters(), prev_req):
            param.requires_grad_(req)

    proj_decay: list[nn.Parameter] = []
    proj_no_decay: list[nn.Parameter] = []
    proj_decay_names: list[str] = []
    proj_no_decay_names: list[str] = []
    for name, param in kd_module.named_parameters():
        low = name.lower()
        if param.ndim < 2 or low.endswith(".bias") or "norm" in low:
            proj_no_decay.append(param)
            proj_no_decay_names.append(f"kd_module.{name}")
        else:
            proj_decay.append(param)
            proj_decay_names.append(f"kd_module.{name}")

    if proj_decay:
        groups.append(
            {
                "name": "projector_decay",
                "params": proj_decay,
                "param_names": proj_decay_names,
                "lr": float(lr_projector),
                "weight_decay": float(weight_decay),
            }
        )
    if proj_no_decay:
        groups.append(
            {
                "name": "projector_no_decay",
                "params": proj_no_decay,
                "param_names": proj_no_decay_names,
                "lr": float(lr_projector),
                "weight_decay": 0.0,
            }
        )

    for pg in groups:
        pg["base_lr"] = float(pg["lr"])
    return groups


def _build_gold_tensors(
    chunk: Sequence[Mapping[str, Any]],
    opt_keys_all: Sequence[Sequence[str]],
    *,
    max_k: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build gold probability matrix, argmax index (`-1` when absent), valid mask, types, and counts."""
    bsz = len(chunk)
    gold_targets = torch.zeros((bsz, max_k), dtype=torch.float32, device=device)
    gold_idx = torch.full((bsz,), -1, dtype=torch.long, device=device)
    has_gold = torch.zeros((bsz,), dtype=torch.bool, device=device)
    q_types = torch.zeros((bsz,), dtype=torch.long, device=device)
    q_num_opts = torch.zeros((bsz,), dtype=torch.long, device=device)

    for bi, (it, keys) in enumerate(zip(chunk, opt_keys_all)):
        kind = str(it.get("kind") or "choice").strip().lower()
        q_types[bi] = KIND_TO_TYPE_ID.get(kind, 0)
        k_i = len(keys)
        q_num_opts[bi] = k_i
        raw_gold = it.get("gold_map")
        if raw_gold and kind == "noul":
            norm_gold = _normalize_noul_mapping(raw_gold)
            norm_keys = [_normalize_noul_key(k) for k in keys]
            g_vec = _align_map_to_opt_keys(norm_gold, kind, norm_keys)
        else:
            g_vec = _align_map_to_opt_keys(raw_gold, kind, keys) if raw_gold else None
        if g_vec is not None and k_i > 0:
            t = torch.tensor(g_vec, dtype=torch.float32, device=device)
            gold_targets[bi, :k_i] = t
            if float(t.max().item()) > 0.0:
                gold_idx[bi] = int(torch.argmax(t).item())
                has_gold[bi] = True

    return gold_targets, gold_idx, has_gold, q_types, q_num_opts


def _gather_valid_taps(
    items_idx: Sequence[int],
    student_item_lens: Sequence[int],
    student_taps: Mapping[int, torch.Tensor],
    teacher_per_item_taps: Sequence[Mapping[int, torch.Tensor] | None],
    tap_layers: Sequence[int],
) -> tuple[list[torch.Tensor], list[torch.Tensor]] | None:
    """Slice concatenated batch taps so only rows with valid teacher supervision align 1:1."""
    if not items_idx:
        return None
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for ln in student_item_lens:
        offsets.append((cursor, cursor + ln))
        cursor += ln

    s_list: list[torch.Tensor] = []
    t_list: list[torch.Tensor] = []
    for layer_idx in tap_layers:
        s_chunks = [student_taps[layer_idx][offsets[bi][0] : offsets[bi][1]] for bi in items_idx]
        t_chunks = [teacher_per_item_taps[bi][layer_idx].detach() for bi in items_idx]  # type: ignore[index]
        s_list.append(torch.cat(s_chunks, dim=0))
        t_list.append(torch.cat(t_chunks, dim=0))
    return s_list, t_list


def compute_superteacher_kd_step(
    student: nn.Module,
    processor: Any,
    teacher_fn: Callable[[Sequence[Mapping[str, Any]], Sequence[Sequence[str]], torch.device], dict[str, Any]],
    kd_module: SameFamilySuperTeacherKD,
    chunk: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    rng: random.Random,
    tap_layers: Sequence[int],
    max_seq_len: int = 4096,
    warmup_only: bool = False,
    alpha_logit: float = 0.70,
    tau: float = 1.8,
    alpha_hid: float = 0.15,
    alpha_rel: float = 0.15,
    psr_anchor_weight: float = 0.25,
    brier_weight: float = 0.50,
    rps_weight: float = 0.25,
    js_weight: float = 0.0,
    js_pairs: int = 2,
    backward_scale: float | None = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run one online 3-level cross-tokenizer Super-Teacher KD step."""
    # Randomize choice option order on student + teacher input copy identically so keys match.
    step_items = [
        _maybe_permute_choice_item(it, rng, force=False) if not warmup_only else dict(it)
        for it in chunk
    ]
    batch = prepare_eg2_decision_batch(processor, step_items, max_seq_len=max_seq_len)
    opt_keys_all: list[list[str]] = batch["opt_keys"]
    bsz = len(step_items)

    s_out = extract_student_taps_and_sab(
        student,
        batch,
        device=device,
        tap_layers=tap_layers,
        no_grad=warmup_only,
    )
    t_out = teacher_fn(step_items, opt_keys_all, device)

    s_logits = s_out["logits"]
    opt_mask = s_out["opt_mask"]
    s_sab = s_out["sab_opt_vecs"]
    max_k = int(s_logits.shape[1])

    gold_targets, gold_idx, has_gold, q_types, q_num_opts = _build_gold_tensors(
        step_items,
        opt_keys_all,
        max_k=max_k,
        device=device,
    )

    valid_teacher = t_out["valid_mask"]
    valid_indices = [bi for bi in range(bsz) if bool(valid_teacher[bi].item())]
    span_lens = [1 + len(opt_keys_all[bi]) for bi in range(bsz)]

    kd_metrics = {"total": 0.0, "logit": 0.0, "hidden": 0.0, "relation": 0.0, "teacher_agree_rate": 0.0}
    if valid_indices:
        v_idx_t = torch.tensor(valid_indices, dtype=torch.long, device=device)
        taps_pair = _gather_valid_taps(
            valid_indices,
            span_lens,
            s_out["layer_taps"],
            t_out["per_item_taps"],
            tap_layers,
        )
        s_taps_arg = taps_pair[0] if taps_pair is not None else None
        t_taps_arg = taps_pair[1] if taps_pair is not None else None
        kd_loss, kd_metrics = kd_module.compute_super_teacher_kd_loss(
            s_logits[v_idx_t],
            t_out["logits"][v_idx_t].detach(),
            gold_idx=gold_idx[v_idx_t],
            gold_probs=gold_targets[v_idx_t],
            student_taps=s_taps_arg,
            teacher_taps=t_taps_arg,
            student_opt_vecs=s_sab[v_idx_t],
            teacher_opt_vecs=t_out["sab_opt_vecs"][v_idx_t].detach(),
            opt_mask=opt_mask[v_idx_t] & t_out["opt_mask"][v_idx_t],
            tau=float(tau),
            alpha_logit=float(alpha_logit),
            alpha_hid=float(alpha_hid),
            alpha_rel=float(alpha_rel),
        )
    else:
        kd_loss = torch.zeros((), dtype=torch.float32, device=device)

    psr_loss = torch.zeros((), dtype=torch.float32, device=device)
    if not warmup_only and float(psr_anchor_weight) > 0.0 and bool(has_gold.any().item()):
        g_mask = has_gold
        psr_loss, _ = typed_proper_scoring_loss(
            s_logits[g_mask],
            gold_targets[g_mask],
            opt_mask[g_mask],
            q_types[g_mask],
            q_num_opts[g_mask],
            w_rps=float(rps_weight),
            w_brier=float(brier_weight),
            reduction="mean",
        )

    js_loss = torch.zeros((), dtype=torch.float32, device=device)
    if not warmup_only and float(js_weight) > 0.0 and int(js_pairs) > 0:
        choice_pool = [it for it in step_items if it["kind"] == "choice" and len(it["options"]) >= 2]
        if choice_pool:
            chosen = rng.sample(choice_pool, min(int(js_pairs), len(choice_pool)))
            js_loss = compute_permutation_js_loss(
                student,
                processor,
                chosen,
                device=device,
                rng=rng,
                max_seq_len=max_seq_len,
            )

    if warmup_only:
        total_loss = kd_loss
    else:
        total_loss = kd_loss + float(psr_anchor_weight) * psr_loss + float(js_weight) * js_loss

    if backward_scale is not None and total_loss.requires_grad:
        (total_loss * float(backward_scale)).backward()

    stats = {
        "total": float(total_loss.detach().item()),
        "kd": float(kd_loss.detach().item()),
        "logit": float(kd_metrics["logit"]),
        "hidden": float(kd_metrics["hidden"]),
        "relation": float(kd_metrics["relation"]),
        "psr": float(psr_loss.detach().item()),
        "js": float(js_loss.detach().item()),
        "teacher_agree_rate": float(kd_metrics["teacher_agree_rate"]),
        "teacher_valid_frac": float(len(valid_indices)) / float(max(1, bsz)),
    }
    return total_loss, stats


def load_superteacher_training_items(
    data_root: Path | None,
    *,
    extra_parquet_dirs: Sequence[Path] = (),
    rng: random.Random,
    rank: int = 0,
    world_size: int = 1,
    max_per_source: int = 8000,
    max_state_chars: int = 12000,
    filter_english: bool = True,
    include_herb380_v2: bool = False,
    require_offline_kd: bool = False,
    longctx_repeat: int = 1,
    high_k_repeat: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load English training items from `--data-root` and optional extra parquet directories."""
    items: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}

    if data_root is not None and Path(data_root).expanduser().exists():
        root_items, root_counts = load_english_text_kd_corpus(
            Path(data_root).expanduser(),
            rng=rng,
            rank=rank,
            world_size=world_size,
            max_per_source=int(max_per_source),
            max_state_chars=int(max_state_chars),
            filter_english=bool(filter_english),
            include_herb380_v2=bool(include_herb380_v2),
            require_kd=bool(require_offline_kd),
            longctx_repeat=1,
            high_k_repeat=1,
        )
        items.extend(root_items)
        for k, v in root_counts.items():
            source_counts[k] = source_counts.get(k, 0) + int(v)

    w_size = max(1, int(world_size))
    shared_rng = random.Random(20261203)
    if extra_parquet_dirs:
        import pyarrow.parquet as pq

        for raw_dir in extra_parquet_dirs:
            d = Path(raw_dir).expanduser()
            for candidate_dir in (str(d), str(d.resolve())):
                ok_d, reason_d = check_source_path_and_split(candidate_dir)
                if not ok_d:
                    raise ValueError(f"Blocked --extra-parquet-dir by eval firewall ({d}): {reason_d}")
            if not d.is_dir():
                continue
            for pq_path in sorted(d.rglob("*.parquet")):
                for candidate_p in (str(pq_path), str(pq_path.resolve())):
                    ok_p, reason_p = check_source_path_and_split(candidate_p)
                    if not ok_p:
                        raise ValueError(f"Blocked source path by eval firewall ({pq_path}): {reason_p}")
                pf = pq.ParquetFile(str(pq_path))
                total = int(pf.metadata.num_rows)
                if total <= 0:
                    continue
                holdout_idx: set[int] = set()
                if _is_protected_seed9115_pack(pq_path):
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
                limit = max(0, int(max_per_source))
                if limit < total:
                    shared_rng.shuffle(rg_order)
                rank_cap = math.ceil(float(limit) / float(w_size))
                tag = pq_path.stem
                rank_kept = 0
                seen_valid = 0
                taken = 0
                for rg_idx in rg_order:
                    if limit <= 0 or rank_kept >= rank_cap or taken >= rank_cap:
                        break
                    base_row = rg_starts[rg_idx]
                    row_indices = list(range(rg_counts[rg_idx]))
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
                        rg_rows = pf.read_row_group(rg_idx).take(keep_local).to_pylist()
                        for raw in rg_rows:
                            parsed, _ = parse_tern_parquet_row(raw, render_format="compact")
                            for ex in parsed:
                                if filter_english and not is_english_text_row(raw, ex["question"].prompt, ex["state_text"]):
                                    continue
                                item = parsed_example_to_eg2_item(ex, max_state_chars=max_state_chars)
                                if item is None:
                                    continue
                                if require_offline_kd and item.get("teacher_map") is None:
                                    continue
                                item["pack_tag"] = tag
                                items.append(item)
                                taken += 1
                                if taken >= rank_cap:
                                    break
                            if taken >= rank_cap:
                                break
                if taken > 0:
                    source_counts[tag] = source_counts.get(tag, 0) + taken

    items = upsample_text_kd_items(
        items,
        longctx_repeat=int(longctx_repeat),
        high_k_repeat=int(high_k_repeat),
    )
    rng.shuffle(items)
    return items, source_counts


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-ckpt", type=Path, required=True)
    p.add_argument("--teacher-model", type=str, default=DEFAULT_TEACHER_MODEL_ID)
    p.add_argument("--teacher-local-only", action="store_true")
    p.add_argument("--teacher-orders", type=int, default=1)
    p.add_argument("--teacher-batch-size", type=int, default=16)
    p.add_argument("--processor-path", type=str, default=None)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--extra-parquet-dir", type=Path, action="append", default=[])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--projector-warmup-steps", type=int, default=150)
    p.add_argument("--joint-warmup-steps", type=int, default=60)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--short-bs", type=int, default=8)
    p.add_argument("--med-bs", type=int, default=4)
    p.add_argument("--long-bs", type=int, default=2)
    p.add_argument("--max-batch-tokens", type=int, default=8192)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--max-state-chars", type=int, default=12000)
    p.add_argument("--max-per-source", type=int, default=8000)
    p.add_argument("--lr-trunk", type=float, default=3.0e-5)
    p.add_argument("--llrd", type=float, default=0.95)
    p.add_argument("--embed-lr-mult", type=float, default=-1.0)
    p.add_argument("--lr-head", type=float, default=1.5e-4)
    p.add_argument("--lr-projector", type=float, default=3.0e-4)
    p.add_argument("--lr-schedule", type=str, default="wsd", choices=("wsd", "cosine"))
    p.add_argument("--min-lr-ratio", type=float, default=0.10)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--alpha-logit", type=float, default=0.70)
    p.add_argument("--tau", type=float, default=1.8)
    p.add_argument("--alpha-hid", type=float, default=0.15)
    p.add_argument("--alpha-rel", type=float, default=0.15)
    p.add_argument("--psr-anchor-weight", type=float, default=0.25)
    p.add_argument("--brier-weight", type=float, default=0.50)
    p.add_argument("--rps-weight", type=float, default=0.25)
    p.add_argument("--js-weight", type=float, default=0.0)
    p.add_argument("--js-pairs", type=int, default=2)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--max-wall-seconds", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--include-non-english", action="store_true")
    p.add_argument("--include-herb380-v2", action="store_true")
    p.add_argument("--require-offline-kd", action="store_true")
    p.add_argument("--longctx-repeat", type=int, default=1)
    p.add_argument("--high-k-repeat", type=int, default=1)
    return p


def _step_lr_schedule(
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
    total_steps: int,
    projector_warmup_steps: int,
    joint_warmup_steps: int,
    lr_schedule: str,
    min_lr_ratio: float,
) -> tuple[bool, float, float]:
    """Update param group LRs for warmup-only vs joint 3-level WSD/cosine phase."""
    warmup_only = step <= int(projector_warmup_steps)
    if warmup_only:
        ramp = min(1.0, float(step) / float(max(1, min(20, int(projector_warmup_steps)))))
        proj_lr = 0.0
        for pg in optimizer.param_groups:
            if str(pg.get("name", "")).startswith("projector"):
                pg["lr"] = float(pg["base_lr"]) * ramp
                proj_lr = float(pg["lr"])
            else:
                pg["lr"] = 0.0
        return True, 0.0, proj_lr

    joint_steps = max(1, int(total_steps) - int(projector_warmup_steps))
    joint_idx = step - int(projector_warmup_steps) - 1
    mult = compute_lr_multiplier(
        joint_idx,
        total_steps=joint_steps,
        warmup_steps=int(joint_warmup_steps),
        lr_schedule=lr_schedule,
        min_lr_ratio=float(min_lr_ratio),
    )
    max_trunk_lr = 0.0
    proj_lr = 0.0
    for pg in optimizer.param_groups:
        pg["lr"] = float(pg["base_lr"]) * mult
        name = str(pg.get("name", ""))
        if name.startswith("trunk"):
            max_trunk_lr = max(max_trunk_lr, float(pg["lr"]))
        elif name.startswith("projector"):
            proj_lr = float(pg["lr"])
    return False, max_trunk_lr, proj_lr


def main(argv: list[str] | None = None) -> int:
    apply_spark_triton_guard()
    args = build_arg_parser().parse_args(argv)
    if args.data_root is None and not args.extra_parquet_dir:
        raise ValueError("Provide --data-root and/or at least one --extra-parquet-dir.")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_dist = world_size > 1
    if is_dist and not dist.is_initialized():
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    rank = dist.get_rank() if is_dist else 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    model_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    rng = random.Random(int(args.seed) + rank)
    torch.manual_seed(int(args.seed) + rank)

    init_dir = args.init_ckpt.expanduser().resolve()
    fallback_proc = resolve_eg2_processor_source(str(init_dir), processor_path=args.processor_path)
    student, processor = load_eg2_checkpoint(
        init_dir,
        fallback_backbone_path=fallback_proc,
        dtype=model_dtype,
        device=device,
    )
    if (args.processor_path or "").strip():
        processor = resolve_eg2_processor(
            str(init_dir),
            processor_path=args.processor_path,
            backbone_model_id=student.config.backbone_name_or_path,
        )
    # Keep training logits uncalibrated; post-hoc calibrator can be fit afterwards.
    student.config.cal_a = [0.0, 0.0, 0.0]
    student.config.cal_b = [0.0, 0.0, 0.0]

    teacher = Herb380MSuperTeacherAdapter.from_pretrained(
        args.teacher_model,
        device=device,
        dtype=model_dtype,
        tap_layers=DEFAULT_TARGET_LAYERS,
        max_seq_len=int(args.max_seq_len),
        teacher_orders=int(args.teacher_orders),
        teacher_batch_size=int(args.teacher_batch_size),
        local_files_only=bool(args.teacher_local_only),
    )
    tap_layers = resolve_matched_tap_layers(student, teacher.selected_indices, DEFAULT_TARGET_LAYERS)
    teacher.tap_layers = tap_layers

    kd_module = SameFamilySuperTeacherKD(
        num_taps=len(tap_layers),
        student_dim=int(student.config.text_hidden_size),
        teacher_dim=int(teacher.hidden_size),
    ).to(device=device, dtype=torch.float32)

    if args.grad_checkpoint and hasattr(student.backbone.language_model, "gradient_checkpointing_enable"):
        student.backbone.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        if hasattr(student.backbone.language_model, "config"):
            student.backbone.language_model.config.use_cache = False

    in_warmup = int(args.projector_warmup_steps) > 0
    param_counts = configure_eg2_kd_phase(student, kd_module, warmup_only=in_warmup)
    param_groups = build_superteacher_kd_param_groups(
        student,
        kd_module,
        lr_trunk=float(args.lr_trunk),
        lr_head=float(args.lr_head),
        lr_projector=float(args.lr_projector),
        weight_decay=float(args.weight_decay),
        llrd=float(args.llrd),
        embed_lr_mult=(None if float(args.embed_lr_mult) < 0.0 else float(args.embed_lr_mult)),
    )
    leaked = audit_zero_wd_names(param_groups)
    if leaked:
        raise AssertionError(f"Zero-WD audit failed on: {leaked}")
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-6)

    if is_dist:
        for p in student.parameters():
            dist.broadcast(p.data, src=0)
        for p in kd_module.parameters():
            dist.broadcast(p.data, src=0)

    items, source_counts = load_superteacher_training_items(
        args.data_root,
        extra_parquet_dirs=args.extra_parquet_dir,
        rng=rng,
        rank=rank,
        world_size=world_size,
        max_per_source=int(args.max_per_source),
        max_state_chars=int(args.max_state_chars),
        filter_english=not bool(args.include_non_english),
        include_herb380_v2=bool(args.include_herb380_v2),
        require_offline_kd=bool(args.require_offline_kd),
        longctx_repeat=int(args.longctx_repeat),
        high_k_repeat=int(args.high_k_repeat),
    )
    if not items:
        raise RuntimeError(f"Rank {rank}: loaded zero English training items.")

    resident_gb = (torch.cuda.memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[eg2_superteacher_kd] world={world_size} rank0_items={len(items)} tap_layers={list(tap_layers)} "
            f"resident_gb={resident_gb:.3f} counts={param_counts} sources={source_counts}",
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
    completed_steps = 0
    stopped_early = False
    phase_was_warmup = in_warmup
    student.train()
    kd_module.train()
    agg_stats: dict[str, float] = {}
    history: list[dict[str, float]] = []

    for step in range(1, int(args.steps) + 1):
        warmup_only = step <= int(args.projector_warmup_steps)
        if phase_was_warmup and not warmup_only:
            param_counts = configure_eg2_kd_phase(student, kd_module, warmup_only=False)
            phase_was_warmup = False
            if rank == 0:
                print(f"[eg2_superteacher_kd] Unfreezing EG2 trunk+head at step {step}: {param_counts}", flush=True)

        _, t_lr, proj_lr = _step_lr_schedule(
            optimizer,
            step=step,
            total_steps=int(args.steps),
            projector_warmup_steps=int(args.projector_warmup_steps),
            joint_warmup_steps=int(args.joint_warmup_steps),
            lr_schedule=str(args.lr_schedule),
            min_lr_ratio=float(args.min_lr_ratio),
        )
        optimizer.zero_grad(set_to_none=True)

        stat_keys = ("total", "kd", "logit", "hidden", "relation", "psr", "js", "teacher_agree_rate", "teacher_valid_frac")
        agg_stats = {k: 0.0 for k in stat_keys}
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
            _loss, st = compute_superteacher_kd_step(
                student,
                processor,
                lambda its, keys, dev: teacher.extract_batch(its, keys, device=dev),
                kd_module,
                chunk,
                device=device,
                rng=rng,
                tap_layers=tap_layers,
                max_seq_len=int(args.max_seq_len),
                warmup_only=warmup_only,
                alpha_logit=float(args.alpha_logit),
                tau=float(args.tau),
                alpha_hid=float(args.alpha_hid),
                alpha_rel=float(args.alpha_rel),
                psr_anchor_weight=float(args.psr_anchor_weight),
                brier_weight=float(args.brier_weight),
                rps_weight=float(args.rps_weight),
                js_weight=float(args.js_weight),
                js_pairs=int(args.js_pairs),
                backward_scale=1.0 / float(accum),
            )
            for k in stat_keys:
                agg_stats[k] += st[k] / float(accum)

        active_params = reduce_fixed_trainable_grads(
            student,
            kd_module,
            world_size=world_size,
            is_dist=is_dist,
        )
        if active_params:
            torch.nn.utils.clip_grad_norm_(active_params, 1.0)
            optimizer.step()
        completed_steps = step

        wall_hit = float(args.max_wall_seconds) > 0.0 and (time.perf_counter() - t0) >= float(args.max_wall_seconds)
        if is_dist:
            flag = torch.tensor([1 if wall_hit else 0], device=device, dtype=torch.int32)
            dist.broadcast(flag, src=0)
            wall_hit = bool(int(flag.item()))

        if rank == 0 and (step == 1 or step % int(args.log_every) == 0 or step == int(args.steps) or wall_hit):
            elapsed = time.perf_counter() - t0
            rate = step / max(elapsed, 1e-3)
            eta = (int(args.steps) - step) / max(rate, 1e-6)
            peak_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
            phase_tag = "warmup" if warmup_only else "joint"
            print(
                f"[eg2_superteacher_kd] step {step}/{args.steps} [{phase_tag}] "
                f"lr_trunk={t_lr:.2e} lr_proj={proj_lr:.2e} "
                f"tot={agg_stats['total']:.4f} logit={agg_stats['logit']:.4f} "
                f"hid={agg_stats['hidden']:.4f} rel={agg_stats['relation']:.4f} "
                f"psr={agg_stats['psr']:.4f} agree={agg_stats['teacher_agree_rate']:.3f} "
                f"peak_gb={peak_gb:.2f} ({rate:.2f} step/s, eta={eta:.0f}s)",
                flush=True,
            )
            history.append({"step": float(step), "lr_trunk": t_lr, "lr_proj": proj_lr, "peak_gb": peak_gb, **agg_stats})

        if int(args.save_every) > 0 and step % int(args.save_every) == 0 and step < int(args.steps) and not wall_hit:
            if rank == 0:
                save_superteacher_student_checkpoint(student, args.out_dir / f"ckpt_step_{step}")
            if is_dist:
                dist.barrier()

        if wall_hit:
            stopped_early = True
            break

    if rank == 0:
        ckpt_dir = save_superteacher_student_checkpoint(
            student,
            args.out_dir / "checkpoint",
            extra_meta={
                "superteacher_kd": {
                    "teacher_model": str(args.teacher_model),
                    "tap_layers": list(tap_layers),
                    "projector_warmup_steps": int(args.projector_warmup_steps),
                    "steps_completed": int(completed_steps),
                    "zero_inference_overhead": True,
                }
            },
        )
        peak_gb = (torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0
        summary = {
            "init_ckpt": str(init_dir),
            "teacher_model": str(args.teacher_model),
            "tap_layers": list(tap_layers),
            "target_steps": int(args.steps),
            "steps_completed": int(completed_steps),
            "projector_warmup_steps": int(args.projector_warmup_steps),
            "joint_warmup_steps": int(args.joint_warmup_steps),
            "stopped_early_wall_limit": bool(stopped_early),
            "lr_trunk": float(args.lr_trunk),
            "lr_head": float(args.lr_head),
            "lr_projector": float(args.lr_projector),
            "llrd": float(args.llrd),
            "alpha_logit": float(args.alpha_logit),
            "tau": float(args.tau),
            "alpha_hid": float(args.alpha_hid),
            "alpha_rel": float(args.alpha_rel),
            "psr_anchor_weight": float(args.psr_anchor_weight),
            "resident_gb": round(resident_gb, 3),
            "peak_gb": round(peak_gb, 3),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "rank0_items": len(items),
            "rank0_sources": source_counts,
            "final_stats": agg_stats,
            "history": history,
            "checkpoint": str(ckpt_dir),
        }
        (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[eg2_superteacher_kd] Saved zero-overhead checkpoint -> {ckpt_dir}", flush=True)

    if is_dist:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
