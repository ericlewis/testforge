#!/usr/bin/env python3
"""Benchmark for Frozen-Activation Reuse in Repeated Frozen-Head Sweeps (`HER-30`).

Scope: Strictly evaluates repeated **frozen-head hyperparameter sweeps** where the
backbone is frozen and only the lightweight readout head is trained/evaluated.
Does NOT claim a general full-backbone training speedup.

Measures on GPU (`buttercup` GB10) and synthetic CPU smoke:
  1. Keyed cache lifecycle with explicit 4-axis invalidation keys
     (`checkpoint`, `tokenizer_rendering`, `sequence_attention`, `extraction_precision`),
     separately timing extraction, disk materialization, hydration, and validation
     in wall-clock seconds and Spark-hours (`sec / 3600`).
  2. Exact numerical fidelity (`max_abs_diff`) between uncached live-backbone
     `model(mode="decisions")` and cached suffix activations across forward logits,
     proper scoring loss, head gradients, 1-step AdamW weights, and post-step eval.
  3. Matched-step frozen-head sweep comparison (identical config order, seed,
     ordered batches, and optimizer steps) comparing held-out metrics (`acc`, `loss`,
     `brier`, `rps_score`, max logit diff) plus cold E2E vs warm reuse cost, with
     explicit stop checks for same-step quality drift or cold E2E cost loss.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from diag_eg2_stage2_c import extract_suffix_layer_cache  # noqa: E402
from testforge.core.types import KIND_TO_TYPE_ID  # noqa: E402
from testforge.eval.di_herb_engine import apply_spark_triton_guard  # noqa: E402
from testforge.modeling.herb_embeddinggemma2 import (  # noqa: E402
    DEFAULT_EG2_MODEL_ID,
    HybridSetAttentionHead,
    format_eg2_prompt,
    load_eg2_checkpoint,
    move_model_inputs,
    ordered_option_pairs,
    prepare_eg2_decision_batch,
)
from testforge.training.losses import typed_proper_scoring_loss  # noqa: E402

RENDER_PIPELINE_VERSION = "eg2_decision_render_v2"
FROZEN_CACHE_SCHEMA_VERSION = "frozen_activation_cache_v2"
BENCHMARK_SCHEMA_VERSION = "frozen_activation_benchmark_v2"

DEFAULT_FROZEN_HEAD_SWEEP: tuple[dict[str, Any], ...] = (
    {"name": "lr5e4_wd1e2", "lr": 5e-4, "weight_decay": 0.01},
    {"name": "lr2e4_wd1e2", "lr": 2e-4, "weight_decay": 0.01},
)


class CacheInvalidationError(ValueError):
    """Raised when a frozen-activation cache fails validation against expected keys."""


def _stable_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _resolve_dtype(dtype: torch.dtype | None, default_cuda: torch.dtype, dev: torch.device) -> torch.dtype:
    if dtype is not None:
        return dtype
    return default_cuda if dev.type == "cuda" else torch.float32


def _spark_hours(seconds: float) -> float:
    return round(float(seconds) / 3600.0, 6)


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _peak_mb(dev: torch.device) -> float:
    if dev.type == "cuda":
        return round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 2)
    return 0.0


def _checkpoint_axis_spec(model: Any, ckpt_dir: Path | None) -> dict[str, Any]:
    disk_files: list[dict[str, Any]] = []
    if ckpt_dir is not None and Path(ckpt_dir).exists():
        root = Path(ckpt_dir).resolve()
        candidates = [
            root / "herb_eg2_config.json",
            root / "herb_eg2_heads.safetensors",
            root / "backbone" / "config.json",
            *(sorted((root / "backbone").glob("*.safetensors*")) if (root / "backbone").is_dir() else []),
        ]
        seen: set[Path] = set()
        for fpath in candidates:
            if not fpath.is_file() or fpath in seen:
                continue
            seen.add(fpath)
            h = hashlib.sha256()
            with fpath.open("rb") as fh:
                h.update(hashlib.file_digest(fh, "sha256").digest())
            disk_files.append(
                {
                    "relpath": str(fpath.relative_to(root)),
                    "size_bytes": int(fpath.stat().st_size),
                    "sha256": h.hexdigest(),
                }
            )

    param_sig: list[dict[str, Any]] = []
    with torch.no_grad():
        for name, param in model.backbone.named_parameters():
            flat = param.detach().reshape(-1)
            head_vals = [float(x) for x in flat[: min(8, flat.numel())].float().cpu().tolist()]
            tail_vals = [float(x) for x in flat[max(0, flat.numel() - 4) :].float().cpu().tolist()]
            param_sig.append(
                {
                    "name": name,
                    "shape": list(param.shape),
                    "dtype": str(param.dtype),
                    "sum": round(float(flat.float().sum().item()), 6),
                    "l2_sq": round(float(flat.float().square().sum().item()), 6),
                    "sample": [round(v, 7) for v in (head_vals + tail_vals)],
                }
            )

    bb_cfg = model.backbone.config.to_dict() if hasattr(model.backbone.config, "to_dict") else {}
    return {
        "ckpt_dir": str(Path(ckpt_dir).resolve()) if ckpt_dir is not None else None,
        "disk_files": disk_files,
        "backbone_config_sha256": _stable_sha256(bb_cfg),
        "backbone_weights_sha256": _stable_sha256(param_sig),
    }


def _tokenizer_rendering_axis_spec(
    processor: Any,
    items: Sequence[Mapping[str, Any]],
    *,
    sandwich: bool,
) -> dict[str, Any]:
    tok = getattr(processor, "tokenizer", processor)
    vocab_sha256 = "none"
    if hasattr(tok, "get_vocab"):
        try:
            vocab_items = sorted((str(k), int(v)) for k, v in tok.get_vocab().items())
            vocab_sha256 = _stable_sha256(vocab_items)
        except Exception:
            vocab_sha256 = "unavailable"
    render_src = "\n".join(
        inspect.getsource(fn) for fn in (ordered_option_pairs, format_eg2_prompt, prepare_eg2_decision_batch)
    )
    canonical_items = [
        {
            "id": str(it.get("id", "")),
            "target_len": int(it.get("target_len", 0)),
            "kind": str(it.get("kind", "")),
            "question": str(it.get("question", "")),
            "opt_keys": list(it.get("opt_keys", [])),
            "options": it.get("options", {}),
            "gold_key": str(it.get("gold_key", "")),
            "state": str(it.get("state", "")),
            "target": list(it.get("target", [])),
        }
        for it in items
    ]
    return {
        "render_version": RENDER_PIPELINE_VERSION,
        "render_code_sha256": hashlib.sha256(render_src.encode("utf-8")).hexdigest(),
        "sandwich": bool(sandwich),
        "processor_class": type(processor).__name__,
        "tokenizer_class": type(tok).__name__,
        "tokenizer_name_or_path": str(getattr(tok, "name_or_path", "") or getattr(processor, "name_or_path", "")),
        "vocab_size": int(len(tok)) if hasattr(tok, "__len__") else int(getattr(tok, "vocab_size", 0) or 0),
        "vocab_sha256": vocab_sha256,
        "special_tokens_map": dict(getattr(tok, "special_tokens_map", {}) or {}),
        "n_items": len(items),
        "items_sha256": _stable_sha256(canonical_items),
    }


def _sequence_attention_axis_spec(
    model: Any,
    items: Sequence[Mapping[str, Any]],
    *,
    max_seq_len: int | None,
) -> dict[str, Any]:
    bb_cfg = model.backbone.config
    tcfg = getattr(bb_cfg, "text_config", bb_cfg)
    layers = model.backbone.language_model.layers
    n_layers = int(len(layers))
    selected_mix = (
        [int(i) for i in model.head.scalar_mix.selected_indices]
        if getattr(model.head, "scalar_mix", None) is not None
        else [n_layers - 1]
    )
    attn_impl = getattr(bb_cfg, "_attn_implementation", None) or getattr(tcfg, "_attn_implementation", None) or "default"
    return {
        "max_seq_len_rule": int(max_seq_len) if max_seq_len is not None else "max(512,target_len+256)",
        "target_lens": [int(it.get("target_len", 0)) for it in items],
        "num_hidden_layers": n_layers,
        "hooked_layer_indices": list(range(n_layers)),
        "selected_scalar_mix_indices": selected_mix,
        "use_scalar_mix": bool(model.config.use_scalar_mix),
        "per_type_scalar_mix": bool(model.config.per_type_scalar_mix),
        "scalar_mix_stride": int(model.config.scalar_mix_stride),
        "attn_implementation": str(attn_impl),
        "sliding_window": getattr(tcfg, "sliding_window", None),
        "layer_types": list(getattr(tcfg, "layer_types", []) or []),
        "per_layer_config": getattr(tcfg, "per_layer_config", None),
    }


def _extraction_precision_axis_spec(
    model: Any,
    *,
    device: torch.device,
    extract_dtype: torch.dtype | None,
    storage_dtype: torch.dtype,
    head_autocast_dtype: torch.dtype | None,
) -> dict[str, Any]:
    ext_dt = _resolve_dtype(extract_dtype, torch.bfloat16, device)
    head_dt = _resolve_dtype(head_autocast_dtype, torch.bfloat16, device)
    first_bb_param = next(model.backbone.parameters(), None)
    return {
        "device_type": str(device.type),
        "backbone_param_dtype": str(first_bb_param.dtype) if first_bb_param is not None else "unknown",
        "extract_autocast_dtype": str(ext_dt),
        "cache_storage_dtype": str(storage_dtype),
        "head_autocast_dtype": str(head_dt),
    }


def build_frozen_cache_key(
    model: Any,
    processor: Any,
    items: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    ckpt_dir: Path | None = None,
    sandwich: bool = False,
    max_seq_len: int | None = None,
    extract_dtype: torch.dtype | None = None,
    storage_dtype: torch.dtype = torch.bfloat16,
    head_autocast_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Build deterministic 4-axis cache-invalidation key for frozen suffix activations."""
    axes = {
        "checkpoint": _checkpoint_axis_spec(model, ckpt_dir),
        "tokenizer_rendering": _tokenizer_rendering_axis_spec(processor, items, sandwich=sandwich),
        "sequence_attention": _sequence_attention_axis_spec(model, items, max_seq_len=max_seq_len),
        "extraction_precision": _extraction_precision_axis_spec(
            model,
            device=device,
            extract_dtype=extract_dtype,
            storage_dtype=storage_dtype,
            head_autocast_dtype=head_autocast_dtype,
        ),
    }
    axis_sha256 = {axis: _stable_sha256(spec) for axis, spec in axes.items()}
    return {
        "schema_version": FROZEN_CACHE_SCHEMA_VERSION,
        "cache_key_sha256": _stable_sha256(axis_sha256),
        "axis_sha256": axis_sha256,
        "axes": axes,
    }


def validate_frozen_cache_bundle(
    bundle: Mapping[str, Any],
    expected_key: Mapping[str, Any],
    expected_items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate hydrated cache bundle against expected 4-axis key and item tensors; fail closed."""
    t0 = time.perf_counter()
    if str(bundle.get("schema_version", "")) != FROZEN_CACHE_SCHEMA_VERSION:
        raise CacheInvalidationError(
            f"Unsupported cache schema_version={bundle.get('schema_version')!r}; expected {FROZEN_CACHE_SCHEMA_VERSION!r}"
        )
    got_key = bundle.get("cache_key")
    if not isinstance(got_key, Mapping):
        raise CacheInvalidationError("Missing cache_key metadata in frozen-activation bundle")

    exp_axes = dict(expected_key.get("axis_sha256", {}))
    got_axes = dict(got_key.get("axis_sha256", {}))
    mismatched_axes = [
        axis for axis in ("checkpoint", "tokenizer_rendering", "sequence_attention", "extraction_precision")
        if got_axes.get(axis) != exp_axes.get(axis)
    ]
    if mismatched_axes or got_key.get("cache_key_sha256") != expected_key.get("cache_key_sha256"):
        raise CacheInvalidationError(
            f"Frozen-activation cache invalidated on axes={mismatched_axes or ['cache_key_sha256']}: "
            f"expected={expected_key.get('cache_key_sha256')}, got={got_key.get('cache_key_sha256')}"
        )

    cached_items = bundle.get("items")
    if not isinstance(cached_items, list) or len(cached_items) != len(expected_items):
        raise CacheInvalidationError(
            f"Cached item count mismatch: expected={len(expected_items)}, got={len(cached_items) if isinstance(cached_items, list) else None}"
        )

    exp_storage_dtype = str(expected_key["axes"]["extraction_precision"]["cache_storage_dtype"])
    for idx, (exp_it, cit) in enumerate(zip(expected_items, cached_items)):
        if str(cit.get("id", "")) != str(exp_it.get("id", "")):
            raise CacheInvalidationError(f"Cached item id mismatch at index {idx}: {cit.get('id')!r} != {exp_it.get('id')!r}")
        hs = cit.get("layers_hs")
        if not isinstance(hs, torch.Tensor) or hs.ndim != 3 or hs.numel() == 0:
            raise CacheInvalidationError(f"Invalid layers_hs tensor at index {idx}")
        if str(hs.dtype) != exp_storage_dtype:
            raise CacheInvalidationError(f"Cached storage dtype mismatch at index {idx}: {hs.dtype} != {exp_storage_dtype}")
        if not torch.isfinite(hs.float()).all():
            raise CacheInvalidationError(f"Non-finite cached tensor values at index {idx}")

    val_sec = time.perf_counter() - t0
    return {
        "valid": True,
        "validation_sec": round(val_sec, 6),
        "validation_spark_hours": _spark_hours(val_sec),
        "n_items": len(cached_items),
        "cache_key_sha256": str(expected_key["cache_key_sha256"]),
    }


def save_frozen_activation_cache(
    path: Path,
    cached_items: Sequence[Mapping[str, Any]],
    cache_key: Mapping[str, Any],
) -> dict[str, Any]:
    """Serialize keyed suffix activation cache bundle to disk and time materialization."""
    t0 = time.perf_counter()
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "schema_version": FROZEN_CACHE_SCHEMA_VERSION,
        "cache_key": dict(cache_key),
        "items": list(cached_items),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(bundle, tmp)
    tmp.replace(path)
    save_sec = time.perf_counter() - t0
    return {
        "path": str(path),
        "file_size_mb": round(float(path.stat().st_size) / (1024.0 * 1024.0), 3),
        "materialize_save_sec": round(save_sec, 4),
        "materialize_save_spark_hours": _spark_hours(save_sec),
    }


def load_frozen_activation_cache(
    path: Path,
    expected_key: Mapping[str, Any],
    expected_items: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Hydrate keyed suffix activation cache bundle from disk and validate fail-closed."""
    t0 = time.perf_counter()
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    hydration_sec = time.perf_counter() - t0
    val_info = validate_frozen_cache_bundle(bundle, expected_key, expected_items)
    meta = {
        "hydration_sec": round(hydration_sec, 4),
        "hydration_spark_hours": _spark_hours(hydration_sec),
        **val_info,
    }
    return list(bundle["items"]), meta


def forward_head_from_cached_item(
    head: HybridSetAttentionHead,
    cached: Mapping[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run exact `HybridSetAttentionHead` forward over cached suffix layer activations `[N_layers, L_suf, H]`."""
    layers_hs = cached["layers_hs"].to(device=device)
    n_layers = int(layers_hs.shape[0])
    qt = torch.tensor([int(cached["q_type"])], dtype=torch.long, device=device)

    if head.scalar_mix is not None:
        captured = {
            idx: layers_hs[idx].unsqueeze(0)
            for idx in head.scalar_mix.selected_indices
            if 0 <= idx < n_layers
        }
        mixed = head.scalar_mix(
            captured,
            q_types=qt if head.per_type_scalar_mix else None,
        ).float()[0]
    else:
        mixed = layers_hs[n_layers - 1].float()

    q_sp = cached["q_span"]
    o_sps = cached["o_spans"]
    q_vec = head.span_pool.pool_spans(mixed, [q_sp], role="question")[0].unsqueeze(0)
    o_vecs = head.span_pool.pool_spans(mixed, o_sps, role="option").unsqueeze(0)
    k = len(o_sps)
    opt_mask = torch.ones((1, k), dtype=torch.bool, device=device)
    q_num_opts = torch.tensor([k], dtype=torch.long, device=device)
    logits = head.score_pooled(q_vec, o_vecs, opt_mask, qt, q_num_opts)
    return logits, opt_mask


def _forward_uncached_item(
    model: Any,
    processor: Any,
    item: Mapping[str, Any],
    device: torch.device,
    *,
    head_autocast_dtype: torch.dtype,
    max_seq_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    req_len = int(max_seq_len) if max_seq_len is not None else max(512, int(item.get("target_len", 256)) + 256)
    batch = prepare_eg2_decision_batch(processor, [item], max_seq_len=req_len)
    dev_in = move_model_inputs(batch["model_inputs"], device)
    qt = batch["q_types"].to(device=device)
    use_ac = device.type == "cuda" and head_autocast_dtype in (torch.bfloat16, torch.float16)
    with torch.autocast(device_type=device.type, dtype=head_autocast_dtype, enabled=use_ac):
        out = model(
            mode="decisions",
            model_inputs=dev_in,
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=qt,
        )
    return out["logits"].float(), out["opt_mask"], qt


def _forward_cached_item(
    head: HybridSetAttentionHead,
    cached: Mapping[str, Any],
    device: torch.device,
    *,
    head_autocast_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    qt = torch.tensor([int(cached["q_type"])], dtype=torch.long, device=device)
    use_ac = device.type == "cuda" and head_autocast_dtype in (torch.bfloat16, torch.float16)
    with torch.autocast(device_type=device.type, dtype=head_autocast_dtype, enabled=use_ac):
        logits, om = forward_head_from_cached_item(head, cached, device)
    return logits.float(), om, qt


def _item_loss(
    logits: torch.Tensor,
    om: torch.Tensor,
    qt: torch.Tensor,
    target: Sequence[float],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    k = int(logits.shape[1])
    tgt = torch.tensor(target, dtype=torch.float32, device=device).unsqueeze(0)
    qn = torch.tensor([k], dtype=torch.long, device=device)
    return typed_proper_scoring_loss(logits, tgt, om, qt, qn, w_rps=0.5, w_brier=0.5)


def verify_frozen_cache_fidelity(
    model: Any,
    processor: Any,
    items: Sequence[Mapping[str, Any]],
    cached_items: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    lr: float = 5e-4,
    head_autocast_dtype: torch.dtype | None = None,
    max_seq_len: int | None = None,
) -> dict[str, Any]:
    """Verify forward logits, loss, gradients, 1-step AdamW weights, and post-step eval parity."""
    assert len(items) == len(cached_items) and len(items) >= 1
    head_ac = _resolve_dtype(head_autocast_dtype, torch.bfloat16, device)
    ref_head = copy.deepcopy(model.head).to(device).float()
    cac_head = copy.deepcopy(model.head).to(device).float()

    for p in model.backbone.parameters():
        p.requires_grad_(False)
    model.head = ref_head
    model.eval()
    cac_head.eval()

    fwd_logit_diffs: list[float] = []
    loss_diffs: list[float] = []
    per_item_fwd: list[dict[str, Any]] = []

    with torch.no_grad():
        for it, cit in zip(items, cached_items):
            u_logits, u_om, u_qt = _forward_uncached_item(
                model, processor, it, device, head_autocast_dtype=head_ac, max_seq_len=max_seq_len
            )
            c_logits, c_om, c_qt = _forward_cached_item(cac_head, cit, device, head_autocast_dtype=head_ac)
            k = int(u_logits.shape[1])
            diff = float((u_logits[:, :k] - c_logits[:, :k]).abs().max().item())
            fwd_logit_diffs.append(diff)
            ul, _ = _item_loss(u_logits, u_om, u_qt, it["target"], device)
            cl, _ = _item_loss(c_logits, c_om, c_qt, it["target"], device)
            ld = abs(float(ul.item()) - float(cl.item()))
            loss_diffs.append(ld)
            per_item_fwd.append(
                {
                    "id": str(it.get("id", "")),
                    "target_len": int(it.get("target_len", 0)),
                    "actual_tokens": int(cit.get("actual_tokens", 0)),
                    "logit_max_abs_diff": round(diff, 7),
                    "loss_abs_diff": round(ld, 7),
                }
            )

    ref_head.train()
    cac_head.train()
    ref_opt = torch.optim.AdamW(ref_head.parameters(), lr=lr, weight_decay=0.01)
    cac_opt = torch.optim.AdamW(cac_head.parameters(), lr=lr, weight_decay=0.01)
    ref_opt.zero_grad(set_to_none=True)
    cac_opt.zero_grad(set_to_none=True)

    ref_losses: list[torch.Tensor] = []
    cac_losses: list[torch.Tensor] = []
    for it, cit in zip(items, cached_items):
        ul_logits, u_om, u_qt = _forward_uncached_item(
            model, processor, it, device, head_autocast_dtype=head_ac, max_seq_len=max_seq_len
        )
        ul, _ = _item_loss(ul_logits, u_om, u_qt, it["target"], device)
        ref_losses.append(ul)

        cl_logits, c_om, c_qt = _forward_cached_item(cac_head, cit, device, head_autocast_dtype=head_ac)
        cl, _ = _item_loss(cl_logits, c_om, c_qt, it["target"], device)
        cac_losses.append(cl)

    torch.stack(ref_losses).mean().backward()
    torch.stack(cac_losses).mean().backward()

    grad_diffs = [
        float((p1.grad.float() - p2.grad.float()).abs().max().item())
        for (_, p1), (_, p2) in zip(ref_head.named_parameters(), cac_head.named_parameters())
        if p1.grad is not None and p2.grad is not None
    ]

    ref_opt.step()
    cac_opt.step()

    weight_diffs = [
        float((p1.detach().float() - p2.detach().float()).abs().max().item())
        for p1, p2 in zip(ref_head.parameters(), cac_head.parameters())
    ]

    ref_head.eval()
    cac_head.eval()
    post_step_logit_diffs: list[float] = []
    with torch.no_grad():
        for it, cit in zip(items, cached_items):
            u_logits, _, _ = _forward_uncached_item(
                model, processor, it, device, head_autocast_dtype=head_ac, max_seq_len=max_seq_len
            )
            c_logits, _, _ = _forward_cached_item(cac_head, cit, device, head_autocast_dtype=head_ac)
            post_step_logit_diffs.append(float((u_logits - c_logits).abs().max().item()))

    return {
        "n_items": len(items),
        "head_autocast_dtype": str(head_ac),
        "forward_logit_max_abs_diff": round(max(fwd_logit_diffs), 7),
        "forward_logit_mean_abs_diff": round(sum(fwd_logit_diffs) / len(fwd_logit_diffs), 7),
        "loss_max_abs_diff": round(max(loss_diffs), 7),
        "grad_max_abs_diff": round(max(grad_diffs) if grad_diffs else 0.0, 7),
        "post_adamw_param_max_abs_diff": round(max(weight_diffs), 7),
        "post_adamw_logit_max_abs_diff": round(max(post_step_logit_diffs), 7),
        "per_item_sample": per_item_fwd[:6],
    }


def _evaluate_heldout(
    eval_source: Sequence[Mapping[str, Any]],
    forward_fn: Callable[[Mapping[str, Any]], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> tuple[dict[str, float], list[torch.Tensor]]:
    hits = 0
    losses: list[float] = []
    briers: list[float] = []
    rpss: list[float] = []
    logits_list: list[torch.Tensor] = []
    with torch.no_grad():
        for item in eval_source:
            logits, om, qt = forward_fn(item)
            loss, stats = _item_loss(logits, om, qt, item["target"], device)
            pred_idx = int(logits[0].argmax().item())
            hits += int(item["opt_keys"][pred_idx] == item["gold_key"])
            losses.append(float(loss.item()))
            briers.append(float(stats["brier"]))
            if int(qt.item()) == 1:
                rpss.append(float(stats["rps_score"]))
            logits_list.append(logits.detach().cpu())
    n = max(1, len(eval_source))
    metrics = {
        "eval_acc": round(hits / n, 6),
        "eval_mean_loss": round(sum(losses) / n, 6),
        "eval_mean_brier": round(sum(briers) / n, 6),
        "eval_mean_rps_score": round(sum(rpss) / max(1, len(rpss)), 6) if rpss else 0.0,
    }
    return metrics, logits_list


def _run_sweep_leg(
    *,
    sweep_configs: Sequence[Mapping[str, Any]],
    epochs_per_config: int,
    ordered_batches_per_cfg: Sequence[Sequence[Sequence[int]]],
    train_source: Sequence[Mapping[str, Any]],
    eval_source: Sequence[Mapping[str, Any]],
    reset_head_fn: Callable[[], HybridSetAttentionHead],
    forward_fn_factory: Callable[[HybridSetAttentionHead], Callable[[Mapping[str, Any]], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    device: torch.device,
) -> dict[str, Any]:
    epoch_train_secs: list[float] = []
    epoch_eval_secs: list[float] = []
    records: list[dict[str, Any]] = []
    eval_logits_by_epoch: list[list[torch.Tensor]] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    global_step = 0
    for cfg_idx, cfg in enumerate(sweep_configs):
        torch.manual_seed(int(cfg.get("seed", 20261203)) + cfg_idx)
        head = reset_head_fn()
        opt = torch.optim.AdamW(
            head.parameters(),
            lr=float(cfg["lr"]),
            weight_decay=float(cfg.get("weight_decay", 0.01)),
        )
        fwd = forward_fn_factory(head)
        for ep in range(epochs_per_config):
            head.train()
            _sync(device)
            ts = time.perf_counter()
            step_losses: list[float] = []
            for batch_indices in ordered_batches_per_cfg[cfg_idx][ep]:
                opt.zero_grad(set_to_none=True)
                bloss: list[torch.Tensor] = []
                for idx in batch_indices:
                    it = train_source[idx]
                    logits, om, qt = fwd(it)
                    loss, _ = _item_loss(logits, om, qt, it["target"], device)
                    bloss.append(loss)
                mean_loss = torch.stack(bloss).mean()
                mean_loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opt.step()
                global_step += 1
                step_losses.append(round(float(mean_loss.item()), 6))
            _sync(device)
            tr_sec = time.perf_counter() - ts
            epoch_train_secs.append(tr_sec)

            head.eval()
            _sync(device)
            te = time.perf_counter()
            eval_metrics, eval_logits = _evaluate_heldout(eval_source, fwd, device)
            _sync(device)
            ev_sec = time.perf_counter() - te
            epoch_eval_secs.append(ev_sec)
            eval_logits_by_epoch.append(eval_logits)

            records.append(
                {
                    "config_name": str(cfg["name"]),
                    "lr": float(cfg["lr"]),
                    "weight_decay": float(cfg.get("weight_decay", 0.01)),
                    "epoch": int(ep + 1),
                    "optimizer_steps_cum": int(global_step),
                    "step_losses": step_losses,
                    "train_sec": round(tr_sec, 4),
                    "eval_sec": round(ev_sec, 4),
                    **eval_metrics,
                }
            )

    return {
        "total_optimizer_steps": int(global_step),
        "epoch_train_secs": epoch_train_secs,
        "epoch_eval_secs": epoch_eval_secs,
        "total_train_eval_sec": sum(epoch_train_secs) + sum(epoch_eval_secs),
        "peak_vram_mb": _peak_mb(device),
        "records": records,
        "eval_logits_by_epoch": eval_logits_by_epoch,
    }


def run_frozen_activation_benchmark(
    model: Any,
    processor: Any,
    train_items: Sequence[Mapping[str, Any]],
    eval_items: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    ckpt_dir: Path | None = None,
    cache_dir: Path | None = None,
    sweep_configs: Sequence[Mapping[str, Any]] = DEFAULT_FROZEN_HEAD_SWEEP,
    epochs_per_config: int = 2,
    batch_size: int = 6,
    seed: int = 20261203,
    extract_dtype: torch.dtype | None = None,
    storage_dtype: torch.dtype = torch.bfloat16,
    head_autocast_dtype: torch.dtype | None = None,
    max_seq_len: int | None = None,
    quality_acc_tol: float = 0.0,
    quality_loss_tol: float = 1e-3,
    fail_on_stop: bool = False,
) -> dict[str, Any]:
    """Run matched-step frozen-head sweep comparing live uncached vs keyed frozen-cache reuse."""
    for p in model.backbone.parameters():
        p.requires_grad_(False)
    base_head_proto = copy.deepcopy(model.head).cpu()
    base_head_sd = copy.deepcopy(base_head_proto.state_dict())

    def _reset_head() -> HybridSetAttentionHead:
        h = copy.deepcopy(base_head_proto)
        h.load_state_dict(copy.deepcopy(base_head_sd))
        return h.to(device).float()

    ext_dt = _resolve_dtype(extract_dtype, torch.bfloat16, device)
    head_ac = _resolve_dtype(head_autocast_dtype, torch.bfloat16, device)

    # 1. Build explicit 4-axis cache keys, extract once, save to disk, hydrate, and validate
    t_key0 = time.perf_counter()
    train_key = build_frozen_cache_key(
        model,
        processor,
        train_items,
        device=device,
        ckpt_dir=ckpt_dir,
        sandwich=False,
        max_seq_len=max_seq_len,
        extract_dtype=ext_dt,
        storage_dtype=storage_dtype,
        head_autocast_dtype=head_ac,
    )
    eval_key = build_frozen_cache_key(
        model,
        processor,
        eval_items,
        device=device,
        ckpt_dir=ckpt_dir,
        sandwich=False,
        max_seq_len=max_seq_len,
        extract_dtype=ext_dt,
        storage_dtype=storage_dtype,
        head_autocast_dtype=head_ac,
    )
    key_build_sec = time.perf_counter() - t_key0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _sync(device)
    t0_ext = time.perf_counter()
    raw_train_cache = extract_suffix_layer_cache(
        model, processor, train_items, device=device, sandwich=False, extract_dtype=ext_dt, storage_dtype=storage_dtype
    )
    raw_eval_cache = extract_suffix_layer_cache(
        model, processor, eval_items, device=device, sandwich=False, extract_dtype=ext_dt, storage_dtype=storage_dtype
    )
    _sync(device)
    extract_sec = time.perf_counter() - t0_ext
    extract_peak_vram_mb = _peak_mb(device)

    with tempfile.TemporaryDirectory(prefix="eg2_frozen_cache_") as tmp_dir:
        cdir = Path(cache_dir) if cache_dir is not None else Path(tmp_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        train_save_meta = save_frozen_activation_cache(cdir / "train_cache.pt", raw_train_cache, train_key)
        eval_save_meta = save_frozen_activation_cache(cdir / "eval_cache.pt", raw_eval_cache, eval_key)
        train_cache, train_load_meta = load_frozen_activation_cache(cdir / "train_cache.pt", train_key, train_items)
        eval_cache, eval_load_meta = load_frozen_activation_cache(cdir / "eval_cache.pt", eval_key, eval_items)

    materialize_save_sec = float(train_save_meta["materialize_save_sec"] + eval_save_meta["materialize_save_sec"])
    hydration_sec = float(train_load_meta["hydration_sec"] + eval_load_meta["hydration_sec"])
    validation_sec = float(key_build_sec + train_load_meta["validation_sec"] + eval_load_meta["validation_sec"])
    cache_bytes = sum(int(c["layers_hs"].numel() * c["layers_hs"].element_size()) for c in train_cache + eval_cache)

    # 2. Numerical Fidelity Verification (subset across lengths)
    fidelity = verify_frozen_cache_fidelity(
        model,
        processor,
        list(train_items[: min(6, len(train_items))]),
        list(train_cache[: min(6, len(train_cache))]),
        device=device,
        lr=float(sweep_configs[0]["lr"]),
        head_autocast_dtype=head_ac,
        max_seq_len=max_seq_len,
    )

    # 3. Pre-generate identical deterministic ordered batches per config & epoch
    n_tr = len(train_items)
    ordered_batches_per_cfg: list[list[list[int]]] = []
    for cfg_idx in range(len(sweep_configs)):
        rng = random.Random(seed + cfg_idx)
        ep_batches: list[list[int]] = []
        for _ in range(epochs_per_config):
            indices = list(range(n_tr))
            rng.shuffle(indices)
            ep_batches.append([indices[s : s + batch_size] for s in range(0, n_tr, batch_size)])
        ordered_batches_per_cfg.append(ep_batches)

    # 4. Run Matched-Step Cached Sweep vs Live Uncached Sweep
    cached_leg = _run_sweep_leg(
        sweep_configs=sweep_configs,
        epochs_per_config=epochs_per_config,
        ordered_batches_per_cfg=ordered_batches_per_cfg,
        train_source=train_cache,
        eval_source=eval_cache,
        reset_head_fn=_reset_head,
        forward_fn_factory=lambda h: (lambda cit: _forward_cached_item(h, cit, device, head_autocast_dtype=head_ac)),
        device=device,
    )

    def _uncached_fwd_factory(h: HybridSetAttentionHead):
        model.head = h
        return lambda it: _forward_uncached_item(
            model, processor, it, device, head_autocast_dtype=head_ac, max_seq_len=max_seq_len
        )

    uncached_leg = _run_sweep_leg(
        sweep_configs=sweep_configs,
        epochs_per_config=epochs_per_config,
        ordered_batches_per_cfg=ordered_batches_per_cfg,
        train_source=train_items,
        eval_source=eval_items,
        reset_head_fn=_reset_head,
        forward_fn_factory=_uncached_fwd_factory,
        device=device,
    )

    # 5. Pairwise Held-Out Quality & Timing Parity Audit
    paired_epochs: list[dict[str, Any]] = []
    max_acc_diff = 0.0
    max_loss_diff = 0.0
    max_train_loss_diff = 0.0
    max_eval_logit_diff = 0.0
    for idx, (u_rec, c_rec, u_log, c_log) in enumerate(
        zip(
            uncached_leg["records"],
            cached_leg["records"],
            uncached_leg["eval_logits_by_epoch"],
            cached_leg["eval_logits_by_epoch"],
        )
    ):
        assert u_rec["config_name"] == c_rec["config_name"]
        assert u_rec["epoch"] == c_rec["epoch"]
        assert u_rec["optimizer_steps_cum"] == c_rec["optimizer_steps_cum"]
        acc_diff = abs(float(u_rec["eval_acc"]) - float(c_rec["eval_acc"]))
        loss_diff = abs(float(u_rec["eval_mean_loss"]) - float(c_rec["eval_mean_loss"]))
        tr_diffs = [abs(a - b) for a, b in zip(u_rec["step_losses"], c_rec["step_losses"])]
        lg_diffs = [float((ul - cl).abs().max().item()) for ul, cl in zip(u_log, c_log)]
        max_acc_diff = max(max_acc_diff, acc_diff)
        max_loss_diff = max(max_loss_diff, loss_diff)
        max_train_loss_diff = max(max_train_loss_diff, max(tr_diffs) if tr_diffs else 0.0)
        max_eval_logit_diff = max(max_eval_logit_diff, max(lg_diffs) if lg_diffs else 0.0)
        paired_epochs.append(
            {
                "config_name": u_rec["config_name"],
                "epoch": u_rec["epoch"],
                "optimizer_steps_cum": u_rec["optimizer_steps_cum"],
                "uncached_eval_acc": u_rec["eval_acc"],
                "cached_eval_acc": c_rec["eval_acc"],
                "eval_acc_abs_diff": round(acc_diff, 6),
                "uncached_eval_mean_loss": u_rec["eval_mean_loss"],
                "cached_eval_mean_loss": c_rec["eval_mean_loss"],
                "eval_loss_abs_diff": round(loss_diff, 6),
                "eval_logit_max_abs_diff": round(max(lg_diffs) if lg_diffs else 0.0, 7),
                "uncached_eval_brier": u_rec["eval_mean_brier"],
                "cached_eval_brier": c_rec["eval_mean_brier"],
                "uncached_eval_rps_score": u_rec["eval_mean_rps_score"],
                "cached_eval_rps_score": c_rec["eval_mean_rps_score"],
                "uncached_epoch_s": round(float(u_rec["train_sec"] + u_rec["eval_sec"]), 4),
                "cached_epoch_s": round(float(c_rec["train_sec"] + c_rec["eval_sec"]), 4),
            }
        )

    n_eps = max(1, len(uncached_leg["epoch_train_secs"]))
    unc_ep_train_s = sum(uncached_leg["epoch_train_secs"]) / n_eps
    unc_ep_eval_s = sum(uncached_leg["epoch_eval_secs"]) / n_eps
    unc_ep_s = unc_ep_train_s + unc_ep_eval_s
    cac_ep_train_s = sum(cached_leg["epoch_train_secs"]) / n_eps
    cac_ep_eval_s = sum(cached_leg["epoch_eval_secs"]) / n_eps
    cac_ep_s = cac_ep_train_s + cac_ep_eval_s
    per_epoch_speedup = unc_ep_s / max(1e-6, cac_ep_s)

    setup_total_sec = extract_sec + materialize_save_sec
    hydrate_validate_sec = hydration_sec + validation_sec
    uncached_sweep_sec = float(uncached_leg["total_train_eval_sec"])
    cached_sweep_sec = float(cached_leg["total_train_eval_sec"])
    cached_cold_e2e_sec = setup_total_sec + hydrate_validate_sec + cached_sweep_sec
    cached_warm_reuse_sec = hydrate_validate_sec + cached_sweep_sec
    break_even_epochs = (setup_total_sec + hydrate_validate_sec) / max(1e-6, (unc_ep_s - cac_ep_s))

    quality_drift = (
        max_acc_diff > quality_acc_tol
        or max_loss_diff > quality_loss_tol
        or max_train_loss_diff > quality_loss_tol
    )
    cold_e2e_lost = cached_cold_e2e_sec >= uncached_sweep_sec
    stop_reasons: list[str] = []
    if quality_drift:
        stop_reasons.append(
            f"quality_drift(max_acc_diff={max_acc_diff:.6f}, max_loss_diff={max_loss_diff:.6f}, max_train_loss_diff={max_train_loss_diff:.6f})"
        )
    if cold_e2e_lost:
        stop_reasons.append(
            f"cold_e2e_cost_lost(cached_cold_s={cached_cold_e2e_sec:.3f} >= uncached_s={uncached_sweep_sec:.3f})"
        )

    report = {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "scope": "repeated_frozen_head_sweeps_only",
        "not_a_general_training_speedup": True,
        "open_gates": {
            "two_host_lease": "OPEN",
            "one_vs_two_spark": "OPEN",
        },
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(device),
        "n_train": len(train_items),
        "n_eval": len(eval_items),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "cache_key": {
            "invalidation_axes": ["checkpoint", "tokenizer_rendering", "sequence_attention", "extraction_precision"],
            "train_cache_key_sha256": train_key["cache_key_sha256"],
            "eval_cache_key_sha256": eval_key["cache_key_sha256"],
            "train_axis_sha256": train_key["axis_sha256"],
            "eval_axis_sha256": eval_key["axis_sha256"],
            "extraction_precision": train_key["axes"]["extraction_precision"],
        },
        "cache_extraction": {
            "extract_sec": round(extract_sec, 4),
            "extract_spark_hours": _spark_hours(extract_sec),
            "items_per_sec": round((len(train_items) + len(eval_items)) / max(1e-6, extract_sec), 3),
            "suffix_cache_ram_mb": round(cache_bytes / (1024.0 * 1024.0), 3),
            "cache_disk_mb": round(train_save_meta["file_size_mb"] + eval_save_meta["file_size_mb"], 3),
            "extract_peak_vram_mb": extract_peak_vram_mb,
        },
        "cache_lifecycle": {
            "extract_sec": round(extract_sec, 4),
            "materialize_save_sec": round(materialize_save_sec, 4),
            "setup_total_sec": round(setup_total_sec, 4),
            "setup_total_spark_hours": _spark_hours(setup_total_sec),
            "hydration_sec": round(hydration_sec, 4),
            "validation_sec": round(validation_sec, 4),
            "hydrate_validate_sec": round(hydrate_validate_sec, 4),
            "hydrate_validate_spark_hours": _spark_hours(hydrate_validate_sec),
        },
        "steady_state_per_epoch": {
            "uncached_train_s": round(unc_ep_train_s, 4),
            "uncached_eval_s": round(unc_ep_eval_s, 4),
            "uncached_total_epoch_s": round(unc_ep_s, 4),
            "cached_train_s": round(cac_ep_train_s, 4),
            "cached_eval_s": round(cac_ep_eval_s, 4),
            "cached_total_epoch_s": round(cac_ep_s, 4),
            "steady_state_epoch_speedup_x": round(per_epoch_speedup, 2),
            "break_even_epochs": round(break_even_epochs, 2),
        },
        "vram_comparison_mb": {
            "uncached_peak_vram_mb": uncached_leg["peak_vram_mb"],
            "cached_train_peak_vram_mb": cached_leg["peak_vram_mb"],
            "extract_peak_vram_mb": extract_peak_vram_mb,
        },
        "matched_sweep": {
            "sweep_configs": [dict(c) for c in sweep_configs],
            "epochs_per_config": int(epochs_per_config),
            "total_epochs_matched": int(len(sweep_configs) * epochs_per_config),
            "total_optimizer_steps_matched": int(uncached_leg["total_optimizer_steps"]),
            "uncached_total_sec": round(uncached_sweep_sec, 4),
            "uncached_spark_hours": _spark_hours(uncached_sweep_sec),
            "cached_sweep_train_eval_sec": round(cached_sweep_sec, 4),
            "cached_sweep_train_eval_spark_hours": _spark_hours(cached_sweep_sec),
            "cached_cold_e2e_sec": round(cached_cold_e2e_sec, 4),
            "cached_cold_e2e_spark_hours": _spark_hours(cached_cold_e2e_sec),
            "cached_warm_reuse_sec": round(cached_warm_reuse_sec, 4),
            "cached_warm_reuse_spark_hours": _spark_hours(cached_warm_reuse_sec),
            "cold_e2e_speedup_x": round(uncached_sweep_sec / max(1e-6, cached_cold_e2e_sec), 2),
            "warm_reuse_speedup_x": round(uncached_sweep_sec / max(1e-6, cached_warm_reuse_sec), 2),
            "max_eval_acc_abs_diff": round(max_acc_diff, 6),
            "max_eval_loss_abs_diff": round(max_loss_diff, 6),
            "max_train_step_loss_abs_diff": round(max_train_loss_diff, 6),
            "max_eval_logit_abs_diff": round(max_eval_logit_diff, 7),
            "paired_epochs": paired_epochs,
        },
        "fidelity": fidelity,
        "stop_checks": {
            "quality_drift_detected": bool(quality_drift),
            "cold_e2e_cost_lost": bool(cold_e2e_lost),
            "overall_status": "STOP" if stop_reasons else "PASS",
            "stop_reasons": stop_reasons,
        },
    }
    if fail_on_stop and stop_reasons:
        raise RuntimeError(f"HER-30 stop condition triggered: {'; '.join(stop_reasons)}")
    return report


def format_benchmark_markdown(doc: Mapping[str, Any]) -> str:
    ex = doc["cache_extraction"]
    lc = doc["cache_lifecycle"]
    st = doc["steady_state_per_epoch"]
    vr = doc["vram_comparison_mb"]
    sw = doc["matched_sweep"]
    fi = doc["fidelity"]
    sc = doc["stop_checks"]
    lines = [
        "# Frozen-Activation Reuse Benchmark — Repeated Frozen-Head Sweeps Only (`HER-30`)",
        "",
        f"- **Scope:** `{doc['scope']}` (**not** a general full-backbone training claim)",
        f"- **Open Gates:** two-host lease=`{doc['open_gates']['two_host_lease']}`, 1-vs-2-Spark=`{doc['open_gates']['one_vs_two_spark']}`",
        f"- **Device & Workload:** `{doc['device']}` | `{doc['n_train']}` train + `{doc['n_eval']}` eval | `batch_size={doc['batch_size']}`, `seed={doc['seed']}`",
        f"- **4-Axis Cache Keys:** `{', '.join(doc['cache_key']['invalidation_axes'])}` (`train_sha={doc['cache_key']['train_cache_key_sha256'][:12]}`, `eval_sha={doc['cache_key']['eval_cache_key_sha256'][:12]}`)",
        "",
        "## Cache Materialization, Hydration & Validation Cost",
        f"- **Extract (`extract_suffix_layer_cache`):** `{lc['extract_sec']:.3f}s` (`{lc['extract_sec']/3600:.5f}` Spark-hr, `{ex['items_per_sec']:.2f}` items/s, RAM `{ex['suffix_cache_ram_mb']:.2f} MB`, peak VRAM `{ex['extract_peak_vram_mb']:.1f} MB`)",
        f"- **Materialize to Disk (`torch.save`):** `{lc['materialize_save_sec']:.3f}s` (`{ex['cache_disk_mb']:.2f} MB`, `{lc['materialize_save_sec']/3600:.6f}` Spark-hr)",
        f"- **Hydration + 4-Axis Validation (`torch.load` + key/tensor checks):** `hydrate={lc['hydration_sec']:.3f}s` + `validate={lc['validation_sec']:.4f}s` = **`{lc['hydrate_validate_sec']:.3f}s`** (`{lc['hydrate_validate_spark_hours']:.6f}` Spark-hr)",
        f"- **Steady-State Per-Epoch Train+Eval:** Uncached `{st['uncached_total_epoch_s']:.3f}s` vs Cached **`{st['cached_total_epoch_s']:.4f}s`** (`{st['steady_state_epoch_speedup_x']:.1f}×` steady-state, break-even `{st['break_even_epochs']:.2f}` epochs; Peak VRAM `{vr['uncached_peak_vram_mb']:.1f} MB` -> `{vr['cached_train_peak_vram_mb']:.1f} MB`)",
        "",
        f"## Matched-Step Frozen-Head Sweep (`{len(sw['sweep_configs'])}` configs × `{sw['epochs_per_config']}` epochs = `{sw['total_optimizer_steps_matched']}` matched steps)",
        f"- **Stop Gate (`{sc['overall_status']}`):** `quality_drift={sc['quality_drift_detected']}`, `cold_e2e_cost_lost={sc['cold_e2e_cost_lost']}`",
        f"- **Held-Out Parity Across All Matched Steps:** `max_eval_acc_diff={sw['max_eval_acc_abs_diff']:.6f}`, `max_eval_loss_diff={sw['max_eval_loss_abs_diff']:.6f}`, `max_train_step_loss_diff={sw['max_train_step_loss_abs_diff']:.6f}`, `max_eval_logit_diff={sw['max_eval_logit_abs_diff']:.7f}`",
        f"- **Total Elapsed Time & Spark-Hours:** Uncached `{sw['uncached_total_sec']:.2f}s` (`{sw['uncached_spark_hours']:.5f}` Spark-hr) vs Cached Cold E2E (incl. extract + save + hydrate + validate) **`{sw['cached_cold_e2e_sec']:.2f}s`** (`{sw['cached_cold_e2e_spark_hours']:.5f}` Spark-hr -> **`{sw['cold_e2e_speedup_x']:.2f}×`**) | Cached Warm Reuse `{sw['cached_warm_reuse_sec']:.2f}s` (`{sw['cached_warm_reuse_spark_hours']:.5f}` Spark-hr -> **`{sw['warm_reuse_speedup_x']:.1f}×`**)",
        "",
        "| Config | Ep | Steps | Uncached Acc / Loss | Cached Acc / Loss | Max Logit Diff | Uncached (s) | Cached (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sw["paired_epochs"]:
        lines.append(
            f"| `{row['config_name']}` | {row['epoch']} | {row['optimizer_steps_cum']} | {row['uncached_eval_acc']:.4f} / {row['uncached_eval_mean_loss']:.4f} | {row['cached_eval_acc']:.4f} / {row['cached_eval_mean_loss']:.4f} | {row['eval_logit_max_abs_diff']:.7f} | {row['uncached_epoch_s']:.2f} | {row['cached_epoch_s']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Numerical Fidelity (`Uncached Backbone-Live` vs `Frozen Cached Activations`)",
            f"- **Forward Logits `max_abs_diff`:** `{fi['forward_logit_max_abs_diff']:.7f}` (mean `{fi['forward_logit_mean_abs_diff']:.7f}`)",
            f"- **Proper Scoring Loss `max_abs_diff`:** `{fi['loss_max_abs_diff']:.7f}`",
            f"- **Backward Parameter Gradients `max_abs_diff`:** `{fi['grad_max_abs_diff']:.7f}`",
            f"- **Post-AdamW 1-Step Weight / Logit `max_abs_diff`:** `{fi['post_adamw_param_max_abs_diff']:.7f}` / `{fi['post_adamw_logit_max_abs_diff']:.7f}`",
        ]
    )
    return "\n".join(lines) + "\n"


def _run_synthetic_smoke() -> dict[str, Any]:
    from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import EmbeddingGemma2Model
    from train_embeddinggemma2_omni import _SyntheticMultimodalProcessor, _build_tiny_eg2_config
    from testforge.modeling.herb_embeddinggemma2 import HerbEmbeddingGemma2, HerbEmbeddingGemma2Config

    torch.manual_seed(7)
    hf_cfg = _build_tiny_eg2_config()
    bb = EmbeddingGemma2Model(hf_cfg)
    proc = _SyntheticMultimodalProcessor(hf_cfg)
    cfg = HerbEmbeddingGemma2Config.from_backbone_config(
        hf_cfg, head_width=32, sab_heads=2, sab_ffn=64, box_head_dim=32, scalar_mix_stride=2
    )
    model = HerbEmbeddingGemma2(bb, cfg)
    items = [
        {
            "id": f"s_{i}",
            "target_len": 128,
            "pos_idx": 0,
            "pos_frac": 0.1,
            "pos_bucket": "start",
            "kind": "choice",
            "state": f"Fact marker alpha={i} plus filler " + ("token " * 12),
            "question": "Pick alpha?",
            "options": {"A": "Yes", "B": "No"},
            "opt_keys": ["A", "B"],
            "gold_key": "A" if i % 2 == 0 else "B",
            "target": [1.0, 0.0] if i % 2 == 0 else [0.0, 1.0],
        }
        for i in range(4)
    ]
    return run_frozen_activation_benchmark(
        model,
        proc,
        items[:2],
        items[2:],
        device=torch.device("cpu"),
        epochs_per_config=1,
        batch_size=2,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Frozen-Activation Reuse for Repeated Frozen-Head Sweeps (HER-30)")
    ap.add_argument("--smoke-synthetic", action="store_true")
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--fallback-backbone", type=str, default=DEFAULT_EG2_MODEL_ID)
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/frozen_activation_benchmark.json"))
    ap.add_argument("--out-md", type=Path, default=Path("/tmp/frozen_activation_benchmark.md"))
    ap.add_argument("--lengths", type=str, default="2048,8192,16384")
    ap.add_argument("--n-per-len-train", type=int, default=6)
    ap.add_argument("--n-per-len-eval", type=int, default=6)
    ap.add_argument("--epochs-per-config", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--fail-on-stop", action="store_true")
    args = ap.parse_args()

    if args.smoke_synthetic:
        res = _run_synthetic_smoke()
        print(json.dumps(res, indent=2))
        return 0

    apply_spark_triton_guard()
    from diag_eg2_stage2_c import build_dense_needle_grid

    if args.ckpt_dir is None:
        raise SystemExit("--ckpt-dir is required unless --smoke-synthetic is passed")
    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    model, proc = load_eg2_checkpoint(args.ckpt_dir, fallback_backbone_path=args.fallback_backbone, dtype=dtype, device=dev)

    lens = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    train_items = build_dense_needle_grid(
        proc,
        lengths=lens,
        num_positions=args.n_per_len_train,
        examples_per_pos=1,
        split="train",
        seed=int(args.seed),
    )
    eval_items = build_dense_needle_grid(
        proc,
        lengths=lens,
        num_positions=args.n_per_len_eval,
        examples_per_pos=1,
        split="eval",
        seed=int(args.seed) + 96,
    )

    res = run_frozen_activation_benchmark(
        model,
        proc,
        train_items,
        eval_items,
        device=dev,
        ckpt_dir=args.ckpt_dir,
        cache_dir=args.cache_dir,
        epochs_per_config=int(args.epochs_per_config),
        batch_size=int(args.batch_size),
        seed=int(args.seed),
        fail_on_stop=bool(args.fail_on_stop),
    )
    args.out_json.expanduser().parent.mkdir(parents=True, exist_ok=True)
    args.out_md.expanduser().parent.mkdir(parents=True, exist_ok=True)
    args.out_json.expanduser().write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    md_text = format_benchmark_markdown(res)
    args.out_md.expanduser().write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
