#!/usr/bin/env python3
"""Formal End-to-End & Numerical-Fidelity Benchmark for Frozen-Activation Reuse (`HER-30`).

Measures on real GPU (`buttercup` GB10) and synthetic CPU smoke:
  1. Exact numerical parity (`max_abs_diff`) between live uncached `model.forward_decisions`
     and frozen cached suffix activations (`extract_suffix_layer_cache`) across:
     - Forward logits, proper scoring loss, head gradients, 1-step AdamW parameters,
       and post-step evaluation logits.
  2. Real end-to-end wall-clock & peak GPU VRAM comparison:
     - One-time `extract_suffix_layer_cache` cost vs per-epoch / per-sweep cached head
       training+eval vs uncached live-backbone training+eval (`2K / 8K / 16K` mix).
     - Reports actual directly timed epochs (`uncached` & `cached`), break-even count,
       and both cold (extract + train/eval) and warm-cache multi-epoch / multi-sweep speedups.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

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
    load_eg2_checkpoint,
    move_model_inputs,
    prepare_eg2_decision_batch,
)
from testforge.training.losses import typed_proper_scoring_loss  # noqa: E402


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


def verify_frozen_cache_fidelity(
    model: Any,
    processor: Any,
    items: Sequence[Mapping[str, Any]],
    cached_items: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    lr: float = 5e-4,
) -> dict[str, Any]:
    """Verify forward logits, loss, gradients, 1-step AdamW weights, and post-step eval parity."""
    assert len(items) == len(cached_items) and len(items) >= 1
    ref_head = copy.deepcopy(model.head).to(device).float()
    cac_head = copy.deepcopy(model.head).to(device).float()

    # Freeze backbone identically to head_only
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
            max_len = max(512, int(it.get("target_len", 256)) + 256)
            batch = prepare_eg2_decision_batch(processor, [it], max_seq_len=max_len)
            dev_in = move_model_inputs(batch["model_inputs"], device)
            qt = batch["q_types"].to(device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                u_out = model(
                    mode="decisions",
                    model_inputs=dev_in,
                    question_spans=batch["question_spans"],
                    option_spans=batch["option_spans"],
                    q_types=qt,
                )
            u_logits = u_out["logits"].detach().float()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                c_logits, om = forward_head_from_cached_item(cac_head, cit, device)
            c_logits = c_logits.float()
            k = int(u_logits.shape[1])
            diff = float((u_logits[:, :k] - c_logits[:, :k]).abs().max().item())
            fwd_logit_diffs.append(diff)

            tgt = torch.tensor(it["target"], dtype=torch.float32, device=device).unsqueeze(0)
            qn = torch.tensor([k], dtype=torch.long, device=device)
            ul, _ = typed_proper_scoring_loss(u_logits, tgt, om, qt, qn, w_rps=0.5, w_brier=0.5)
            cl, _ = typed_proper_scoring_loss(c_logits, tgt, om, qt, qn, w_rps=0.5, w_brier=0.5)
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

    # 1-step backward + AdamW update parity over all probe items
    ref_head.train()
    cac_head.train()
    ref_opt = torch.optim.AdamW(ref_head.parameters(), lr=lr, weight_decay=0.01)
    cac_opt = torch.optim.AdamW(cac_head.parameters(), lr=lr, weight_decay=0.01)
    ref_opt.zero_grad(set_to_none=True)
    cac_opt.zero_grad(set_to_none=True)

    ref_losses: list[torch.Tensor] = []
    cac_losses: list[torch.Tensor] = []
    for it, cit in zip(items, cached_items):
        max_len = max(512, int(it.get("target_len", 256)) + 256)
        batch = prepare_eg2_decision_batch(processor, [it], max_seq_len=max_len)
        dev_in = move_model_inputs(batch["model_inputs"], device)
        qt = batch["q_types"].to(device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            u_out = model(
                mode="decisions",
                model_inputs=dev_in,
                question_spans=batch["question_spans"],
                option_spans=batch["option_spans"],
                q_types=qt,
            )
        k = int(u_out["logits"].shape[1])
        tgt = torch.tensor(it["target"], dtype=torch.float32, device=device).unsqueeze(0)
        qn = torch.tensor([k], dtype=torch.long, device=device)
        om = torch.ones((1, k), dtype=torch.bool, device=device)
        ul, _ = typed_proper_scoring_loss(u_out["logits"], tgt, om, qt, qn, w_rps=0.5, w_brier=0.5)
        ref_losses.append(ul)

        cl_logits, c_om = None, None
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            cl_logits, c_om = forward_head_from_cached_item(cac_head, cit, device)
        cl, _ = typed_proper_scoring_loss(cl_logits.float(), tgt, c_om, qt, qn, w_rps=0.5, w_brier=0.5)
        cac_losses.append(cl)

    torch.stack(ref_losses).mean().backward()
    torch.stack(cac_losses).mean().backward()

    grad_diffs = []
    for (n1, p1), (n2, p2) in zip(ref_head.named_parameters(), cac_head.named_parameters()):
        assert n1 == n2
        if p1.grad is not None and p2.grad is not None:
            grad_diffs.append(float((p1.grad.float() - p2.grad.float()).abs().max().item()))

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
            max_len = max(512, int(it.get("target_len", 256)) + 256)
            batch = prepare_eg2_decision_batch(processor, [it], max_seq_len=max_len)
            dev_in = move_model_inputs(batch["model_inputs"], device)
            qt = batch["q_types"].to(device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                u_out = model(
                    mode="decisions",
                    model_inputs=dev_in,
                    question_spans=batch["question_spans"],
                    option_spans=batch["option_spans"],
                    q_types=qt,
                )
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                c_logits, _ = forward_head_from_cached_item(cac_head, cit, device)
            post_step_logit_diffs.append(float((u_out["logits"].float() - c_logits.float()).abs().max().item()))

    return {
        "n_items": len(items),
        "forward_logit_max_abs_diff": round(max(fwd_logit_diffs), 7),
        "forward_logit_mean_abs_diff": round(sum(fwd_logit_diffs) / len(fwd_logit_diffs), 7),
        "loss_max_abs_diff": round(max(loss_diffs), 7),
        "grad_max_abs_diff": round(max(grad_diffs) if grad_diffs else 0.0, 7),
        "post_adamw_param_max_abs_diff": round(max(weight_diffs), 7),
        "post_adamw_logit_max_abs_diff": round(max(post_step_logit_diffs), 7),
        "per_item_sample": per_item_fwd[:6],
    }


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _peak_mb(dev: torch.device) -> float:
    if dev.type == "cuda":
        return round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0), 2)
    return 0.0


def run_frozen_activation_benchmark(
    model: Any,
    processor: Any,
    train_items: Sequence[Mapping[str, Any]],
    eval_items: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    uncached_epochs: int = 2,
    cached_epochs: int = 10,
    batch_size: int = 6,
    lr: float = 5e-4,
    seed: int = 20261203,
) -> dict[str, Any]:
    """Run timed apples-to-apples benchmark: uncached backbone-live vs frozen-activation reuse."""
    for p in model.backbone.parameters():
        p.requires_grad_(False)
    base_head_sd = copy.deepcopy(model.head.state_dict())

    def _reset_head() -> HybridSetAttentionHead:
        h = copy.deepcopy(model.head)
        h.load_state_dict(copy.deepcopy(base_head_sd))
        h = h.to(device).float()
        return h

    # 1. Measure One-Time Frozen Suffix Activation Extraction
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _sync(device)
    t0_ext = time.perf_counter()
    train_cache = extract_suffix_layer_cache(model, processor, train_items, device=device, sandwich=False)
    eval_cache = extract_suffix_layer_cache(model, processor, eval_items, device=device, sandwich=False)
    _sync(device)
    extract_sec = time.perf_counter() - t0_ext
    extract_peak_vram_mb = _peak_mb(device)

    cache_bytes = sum(int(c["layers_hs"].numel() * c["layers_hs"].element_size()) for c in train_cache + eval_cache)

    # 2. Numerical Fidelity Verification (subset of 6 items across all lengths)
    fidelity_pairs = [(train_items[i], train_cache[i]) for i in range(min(6, len(train_items)))]
    fidelity = verify_frozen_cache_fidelity(
        model,
        processor,
        [x[0] for x in fidelity_pairs],
        [x[1] for x in fidelity_pairs],
        device=device,
        lr=lr,
    )

    # 3. Cached Head Training + Eval (directly executed for `cached_epochs`)
    cac_head = _reset_head()
    cac_opt = torch.optim.AdamW(cac_head.parameters(), lr=lr, weight_decay=0.01)
    rng_c = random.Random(seed)
    n_tr = len(train_cache)
    cached_epoch_train_secs: list[float] = []
    cached_epoch_eval_secs: list[float] = []
    cached_eval_acc = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for ep in range(cached_epochs):
        indices = list(range(n_tr))
        rng_c.shuffle(indices)
        cac_head.train()
        _sync(device)
        ts = time.perf_counter()
        for start in range(0, n_tr, batch_size):
            cac_opt.zero_grad(set_to_none=True)
            bloss = []
            for idx in indices[start : start + batch_size]:
                cit = train_cache[idx]
                logits, om = forward_head_from_cached_item(cac_head, cit, device)
                k = len(cit["target"])
                tgt = torch.tensor(cit["target"], dtype=torch.float32, device=device).unsqueeze(0)
                qt = torch.tensor([cit["q_type"]], dtype=torch.long, device=device)
                qn = torch.tensor([k], dtype=torch.long, device=device)
                l, _ = typed_proper_scoring_loss(logits, tgt, om, qt, qn, w_rps=0.5, w_brier=0.5)
                bloss.append(l)
            torch.stack(bloss).mean().backward()
            torch.nn.utils.clip_grad_norm_(cac_head.parameters(), 1.0)
            cac_opt.step()
        _sync(device)
        cached_epoch_train_secs.append(time.perf_counter() - ts)

        cac_head.eval()
        _sync(device)
        te = time.perf_counter()
        hits = 0
        with torch.no_grad():
            for cit in eval_cache:
                logits, _ = forward_head_from_cached_item(cac_head, cit, device)
                pred_idx = int(logits[0].argmax().item())
                hits += int(cit["opt_keys"][pred_idx] == cit["gold_key"])
        _sync(device)
        cached_epoch_eval_secs.append(time.perf_counter() - te)
        cached_eval_acc = hits / max(1, len(eval_cache))

    cached_train_peak_vram_mb = _peak_mb(device)

    # 4. Uncached Live-Backbone Training + Eval (directly executed for `uncached_epochs`)
    model.head = _reset_head()
    unc_opt = torch.optim.AdamW(model.head.parameters(), lr=lr, weight_decay=0.01)
    rng_u = random.Random(seed)
    uncached_epoch_train_secs: list[float] = []
    uncached_epoch_eval_secs: list[float] = []
    uncached_eval_acc = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for ep in range(uncached_epochs):
        indices = list(range(len(train_items)))
        rng_u.shuffle(indices)
        model.head.train()
        _sync(device)
        ts = time.perf_counter()
        for start in range(0, len(train_items), batch_size):
            unc_opt.zero_grad(set_to_none=True)
            bloss = []
            for idx in indices[start : start + batch_size]:
                it = train_items[idx]
                max_len = max(512, int(it.get("target_len", 256)) + 256)
                batch = prepare_eg2_decision_batch(processor, [it], max_seq_len=max_len)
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
                k = int(out["logits"].shape[1])
                tgt = torch.tensor(it["target"], dtype=torch.float32, device=device).unsqueeze(0)
                qn = torch.tensor([k], dtype=torch.long, device=device)
                l, _ = typed_proper_scoring_loss(out["logits"], tgt, out["opt_mask"], qt, qn, w_rps=0.5, w_brier=0.5)
                bloss.append(l)
            torch.stack(bloss).mean().backward()
            torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1.0)
            unc_opt.step()
        _sync(device)
        uncached_epoch_train_secs.append(time.perf_counter() - ts)

        model.head.eval()
        _sync(device)
        te = time.perf_counter()
        hits = 0
        with torch.no_grad():
            for it in eval_items:
                max_len = max(512, int(it.get("target_len", 256)) + 256)
                batch = prepare_eg2_decision_batch(processor, [it], max_seq_len=max_len)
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
                pred_idx = int(out["logits"][0].argmax().item())
                hits += int(it["opt_keys"][pred_idx] == it["gold_key"])
        _sync(device)
        uncached_epoch_eval_secs.append(time.perf_counter() - te)
        uncached_eval_acc = hits / max(1, len(eval_items))

    uncached_peak_vram_mb = _peak_mb(device)

    unc_ep_s = sum(uncached_epoch_train_secs) / max(1, len(uncached_epoch_train_secs)) + sum(uncached_epoch_eval_secs) / max(1, len(uncached_epoch_eval_secs))
    cac_ep_s = sum(cached_epoch_train_secs) / max(1, len(cached_epoch_train_secs)) + sum(cached_epoch_eval_secs) / max(1, len(cached_epoch_eval_secs))
    per_epoch_speedup = unc_ep_s / max(1e-6, cac_ep_s)
    break_even_epochs = extract_sec / max(1e-6, (unc_ep_s - cac_ep_s))

    # Cold & warm totals across K=1, 5, 10, 20 epochs / configs
    horizon_table = {}
    for k_ep in (1, 5, 10, 20):
        t_unc = k_ep * unc_ep_s
        t_cac_cold = extract_sec + k_ep * cac_ep_s
        t_cac_warm = k_ep * cac_ep_s
        horizon_table[f"{k_ep}_epochs_or_sweeps"] = {
            "uncached_s": round(t_unc, 2),
            "cached_cold_incl_extract_s": round(t_cac_cold, 2),
            "cached_warm_reuse_s": round(t_cac_warm, 2),
            "cold_speedup_x": round(t_unc / max(1e-6, t_cac_cold), 2),
            "warm_speedup_x": round(t_unc / max(1e-6, t_cac_warm), 2),
        }

    return {
        "schema_version": "frozen_activation_benchmark_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(device),
        "n_train": len(train_items),
        "n_eval": len(eval_items),
        "uncached_epochs_timed": uncached_epochs,
        "cached_epochs_timed": cached_epochs,
        "cache_extraction": {
            "extract_sec": round(extract_sec, 3),
            "items_per_sec": round((len(train_items) + len(eval_items)) / max(1e-6, extract_sec), 3),
            "suffix_cache_ram_mb": round(cache_bytes / (1024.0 * 1024.0), 3),
            "extract_peak_vram_mb": extract_peak_vram_mb,
        },
        "steady_state_per_epoch": {
            "uncached_train_s": round(sum(uncached_epoch_train_secs) / len(uncached_epoch_train_secs), 3),
            "uncached_eval_s": round(sum(uncached_epoch_eval_secs) / len(uncached_epoch_eval_secs), 3),
            "uncached_total_epoch_s": round(unc_ep_s, 3),
            "cached_train_s": round(sum(cached_epoch_train_secs) / len(cached_epoch_train_secs), 4),
            "cached_eval_s": round(sum(cached_epoch_eval_secs) / len(cached_epoch_eval_secs), 4),
            "cached_total_epoch_s": round(cac_ep_s, 4),
            "steady_state_epoch_speedup_x": round(per_epoch_speedup, 2),
            "break_even_epochs": round(break_even_epochs, 2),
        },
        "vram_comparison_mb": {
            "uncached_peak_vram_mb": uncached_peak_vram_mb,
            "cached_train_peak_vram_mb": cached_train_peak_vram_mb,
            "extract_peak_vram_mb": extract_peak_vram_mb,
        },
        "eval_accuracy_check": {
            "uncached_eval_acc_after_k": round(uncached_eval_acc, 4),
            "cached_eval_acc_after_k": round(cached_eval_acc, 4),
        },
        "fidelity": fidelity,
        "horizon_comparisons": horizon_table,
    }


def format_benchmark_markdown(doc: Mapping[str, Any]) -> str:
    ex = doc["cache_extraction"]
    st = doc["steady_state_per_epoch"]
    vr = doc["vram_comparison_mb"]
    fi = doc["fidelity"]
    lines = [
        "# Frozen-Activation Reuse Benchmark (`HER-30`)",
        "",
        f"- **Device:** `{doc['device']}` | **Workload:** `{doc['n_train']}` train + `{doc['n_eval']}` eval (`uncached_epochs={doc['uncached_epochs_timed']}`, `cached_epochs={doc['cached_epochs_timed']}`)",
        f"- **One-Time Cache Extraction (`extract_suffix_layer_cache`):** `{ex['extract_sec']:.2f}s` (`{ex['items_per_sec']:.2f}` items/s, RAM `{ex['suffix_cache_ram_mb']:.2f} MB`, peak VRAM `{ex['extract_peak_vram_mb']:.1f} MB`)",
        f"- **Steady-State Per-Epoch Train+Eval:** Uncached `{st['uncached_total_epoch_s']:.3f}s` (`train={st['uncached_train_s']:.3f}s`, `eval={st['uncached_eval_s']:.3f}s`) vs Cached **`{st['cached_total_epoch_s']:.4f}s`** (`train={st['cached_train_s']:.4f}s`, `eval={st['cached_eval_s']:.4f}s`) -> **`{st['steady_state_epoch_speedup_x']:.1f}×`** steady-state speedup (`break-even = {st['break_even_epochs']:.2f}` epochs/sweeps)",
        f"- **Peak GPU VRAM:** Uncached `{vr['uncached_peak_vram_mb']:.1f} MB` vs Cached Head Train `{vr['cached_train_peak_vram_mb']:.1f} MB`",
        "",
        "## Numerical Fidelity (`Uncached Backbone-Live` vs `Frozen Cached Activations`)",
        f"- **Forward Logits `max_abs_diff`:** `{fi['forward_logit_max_abs_diff']:.7f}` (mean `{fi['forward_logit_mean_abs_diff']:.7f}`)",
        f"- **Proper Scoring Loss `max_abs_diff`:** `{fi['loss_max_abs_diff']:.7f}`",
        f"- **Backward Parameter Gradients `max_abs_diff`:** `{fi['grad_max_abs_diff']:.7f}`",
        f"- **Post-AdamW 1-Step Weight `max_abs_diff` / Post-Step Logit `max_abs_diff`:** `{fi['post_adamw_param_max_abs_diff']:.7f}` / `{fi['post_adamw_logit_max_abs_diff']:.7f}`",
        "",
        "## End-to-End & Warm-Cache Horizon Speedup",
        "| Epochs / Sweep Runs | Uncached Total | Cached Cold (Extract + Train) | Cached Warm (Reuse Only) | Cold Speedup | Warm Speedup |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, row in doc["horizon_comparisons"].items():
        lines.append(
            f"| `{label}` | {row['uncached_s']:.2f}s ({row['uncached_s']/60:.2f}m) | {row['cached_cold_incl_extract_s']:.2f}s ({row['cached_cold_incl_extract_s']/60:.2f}m) | {row['cached_warm_reuse_s']:.2f}s | **{row['cold_speedup_x']:.2f}×** | **{row['warm_speedup_x']:.1f}×** |"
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
        uncached_epochs=1,
        cached_epochs=2,
        batch_size=2,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Frozen-Activation Reuse vs Uncached Head Training")
    ap.add_argument("--smoke-synthetic", action="store_true")
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--fallback-backbone", type=str, default=DEFAULT_EG2_MODEL_ID)
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/frozen_activation_benchmark.json"))
    ap.add_argument("--out-md", type=Path, default=Path("/tmp/frozen_activation_benchmark.md"))
    ap.add_argument("--lengths", type=str, default="2048,8192,16384")
    ap.add_argument("--n-per-len-train", type=int, default=6)
    ap.add_argument("--n-per-len-eval", type=int, default=6)
    ap.add_argument("--uncached-epochs", type=int, default=2)
    ap.add_argument("--cached-epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--device", type=str, default="cuda")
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
        seed=20261203,
    )
    eval_items = build_dense_needle_grid(
        proc,
        lengths=lens,
        num_positions=args.n_per_len_eval,
        examples_per_pos=1,
        split="eval",
        seed=20261299,
    )

    res = run_frozen_activation_benchmark(
        model,
        proc,
        train_items,
        eval_items,
        device=dev,
        uncached_epochs=int(args.uncached_epochs),
        cached_epochs=int(args.cached_epochs),
        batch_size=int(args.batch_size),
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
