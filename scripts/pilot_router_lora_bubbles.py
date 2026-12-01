#!/usr/bin/env python3
"""Founder Track #2 Spark Pilot: ContextVar-Gated `router_lora.safetensors` on Frozen Herb-150M v1.1.4.

Trains a standalone `r=32, alpha=32.0` (`~17.7 MB` BF16) ContextVar-gated `TaskLoRALinear`
adapter (`adapter_name="router"`) end-to-end through Herb-150M v1.1.4's **100% frozen**
backbone and **100% frozen** `HybridSetAttentionHead`, using strictly commercial CLEAR
`train.jsonl` slices from `vllm-sr/router-signal-suite` (excluding ODC-BY, CC-BY-SA,
gated, research-only, and hard-forbidding any `dev`/`test`/`hold`/`fresh` split).

Guarantees & Receipts:
  1. Verifies exact `0.000000` max abs logit diff when `task_lora_context(None)`!
  2. Exports flat Candle-ready `adapters/router_lora.safetensors` (`backbone.layers.{i}.*.lora_{A,B}`).
  3. Runs paired head-to-head `hold-*` evaluation (`task_lora_context(None)` vs `"router"`)
     with paired bootstrap 95% CIs across top-headroom (`hazard`, `pii`, `domain`, `fact_check`)
     and preservation (`tool_need`, `jailbreak`, `safety`, `hallucination`) signals!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

# DGX Spark guard: disable Triton _native op overrides & flex_attention (no python3.12-dev headers).
if (
    hasattr(torch, "_native")
    and hasattr(torch._native, "registry")
    and hasattr(torch._native.registry, "deregister_op_overrides")
):
    torch._native.registry.deregister_op_overrides(disable_dsl_names=["triton"])

import testforge.modeling.decision_model as _dm  # noqa: E402

_dm._has_flex_attn = lambda: False

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_router_signal_suite import (  # noqa: E402
    SIGNAL_SPECS,
    compare_signal_arms_paired,
    discover_suite_files,
    format_signal_state,
    load_gold_split_rows,
    predict_signal_rows,
    run_license_audit_cli,
    score_signal_predictions,
)
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402
from testforge.modeling.span_head import (  # noqa: E402
    TaskLoRALinear,
    export_span_adapter_state_dict,
    load_span_adapter_state_dict,
    task_lora_context,
    wrap_linears_with_task_lora,
)
from testforge.modeling.decision_model import TypedDecisionModel  # noqa: E402
from testforge.training.lwf_lab import (  # noqa: E402
    pack_length_bucketed_batches,
    resolve_collate_attention_mode,
)
from testforge.training.train_from_scratch import (  # noqa: E402
    collate_tree_batch,
    parse_tern_parquet_row,
    pretokenize_examples,
    resolve_prepend_bos,
    resolve_sep_token_id,
)
from train_task_lora_adapter import (  # noqa: E402
    TARGET_LINEAR_SUFFIXES,
    assert_only_task_lora_and_head_trainable,
    assert_train_only_path,
    freeze_base_and_enable_task_lora,
)

# Headroom-weighted per-signal training caps (aligned with #259 zero-shot headroom audit).
DEFAULT_SIGNAL_CAPS: dict[str, int] = {
    "hazard": 4800,         # 100% CLEAR, +20-34pp headroom (expanded to ~3 noul qs/row)
    "pii": 5000,            # 100% CLEAR, +11-25pp headroom
    "domain": 5000,         # Strict CLEAR (webinstruct/kth8/k-qa), +7-33pp headroom
    "fact_check": 3500,     # All 4 strict CLEAR sources, +4-18pp headroom
    "safety": 2000,         # Replay preservation
    "jailbreak": 1500,      # Replay preservation
    "hallucination": 1500,  # Replay preservation
    "tool_need": 1500,      # Replay preservation
    "modality": 1500,       # Replay preservation
    "feedback": 401,        # Strict CLEAR (mt-bench-101)
}

DEFAULT_HOLD_EVAL_TARGETS: tuple[tuple[str, str], ...] = (
    # Top-headroom targets (#259)
    ("hazard", "hold-ailuminate"),
    ("hazard", "hold-aya-redteaming"),
    ("hazard", "hold-beavertails-eval"),
    ("pii", "hold-kaggle-essays"),
    ("pii", "hold-pii-prompts"),
    ("pii", "hold-wildchat"),
    ("domain", "hold-arena-expert"),
    ("domain", "hold-mmlu-pro"),
    ("fact_check", "hold-simpleqa"),
    ("fact_check", "hold-shipped-factcheck"),
    # Preservation sentinels where zero-shot herb-150m already beats 0.6B/Vela 2.0
    ("tool_need", "hold-bfcl"),
    ("jailbreak", "hold-bipia"),
    ("safety", "hold-orbench-hard"),
    ("hallucination", "hold-summedits"),
)


def _suite_row_to_tern_rows(
    signal: str,
    row: Mapping[str, Any],
    rng: random.Random,
    *,
    hazard_neg_per_row: int = 2,
) -> list[dict[str, Any]]:
    """Convert one `router-signal-suite` train row into Herb `parse_tern_parquet_row` dict(s)."""
    spec = SIGNAL_SPECS[signal]
    kind = spec["kind"]
    state = format_signal_state(signal, row)
    row_id = str(row.get("id") or "")
    source = str(row.get("source") or signal)

    if kind == "multilabel":
        # `hazard`: 12 binary `noul` questions; sample all positive labels (up to 2) + random negatives
        pos_set = set(row.get("labels") or [])
        all_labels = list(spec["labels"])
        pos_labels = [c for c in all_labels if c in pos_set]
        neg_labels = [c for c in all_labels if c not in pos_set]
        rng.shuffle(pos_labels)
        rng.shuffle(neg_labels)
        chosen = pos_labels[:2] + neg_labels[: max(1, hazard_neg_per_row)]
        out: list[dict[str, Any]] = []
        for c in chosen:
            is_pos = c in pos_set
            q_text = spec["question"].format(text=spec["texts"][c])
            out.append(
                {
                    "id": f"{row_id}__{c}",
                    "source": source,
                    "state": state,
                    "questions": {
                        "q0": {
                            "type": "noul",
                            "instructions": q_text,
                            "criteria": {"false": spec["false"], "true": spec["true"]},
                        }
                    },
                    "gold": {
                        "q0": {
                            "probabilities": {
                                "false": 0.0 if is_pos else 1.0,
                                "true": 1.0 if is_pos else 0.0,
                            }
                        }
                    },
                }
            )
        return out

    raw_label = str(row.get("label") or "").strip()
    if kind == "noul":
        pos_label = str(spec["positive"])
        is_pos = raw_label == pos_label
        return [
            {
                "id": row_id,
                "source": source,
                "state": state,
                "questions": {
                    "q0": {
                        "type": "noul",
                        "instructions": spec["question"],
                        "criteria": {"false": spec["false"], "true": spec["true"]},
                    }
                },
                "gold": {
                    "q0": {
                        "probabilities": {
                            "false": 0.0 if is_pos else 1.0,
                            "true": 1.0 if is_pos else 0.0,
                        }
                    }
                },
            }
        ]

    # Choice signal (`domain`, `feedback`, `modality`)
    opts = dict(spec["options"])
    if signal == "modality" and raw_label == "BOTH":
        raw_label = "DIFFUSION"
    if raw_label not in opts:
        return []
    return [
        {
            "id": row_id,
            "source": source,
            "state": state,
            "questions": {
                "q0": {
                    "type": "choice",
                    "instructions": spec["question"],
                    "criteria": opts,
                }
            },
            "gold": {
                "q0": {
                    "probabilities": {k: (1.0 if k == raw_label else 0.0) for k in opts}
                }
            },
        }
    ]


def build_strict_clear_router_train_rows(
    suite_repo: str = "vllm-sr/router-signal-suite",
    *,
    signal_caps: Mapping[str, int] = DEFAULT_SIGNAL_CAPS,
    include_odc_by: bool = False,
    seed: int = 20261201,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Download & convert strictly CLEAR commercial `train.jsonl` slices (zero eval leakage)."""
    audit = run_license_audit_cli(suite_repo)
    slices = audit["permissive_train_slices"]
    by_signal: dict[str, list[dict[str, Any]]] = defaultdict(list)
    used_files: list[str] = []

    for sl in slices:
        if (not include_odc_by) and sl.get("is_odc_by"):
            continue
        repo_path = str(sl["repo_path"])
        assert_train_only_path(Path(repo_path))
        task = str(sl["task"])
        if task not in signal_caps or int(signal_caps[task]) <= 0:
            continue
        local_p = Path(hf_hub_download(suite_repo, repo_path, repo_type="dataset"))
        used_files.append(repo_path)
        with local_p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                by_signal[task].append(json.loads(line))

    rng = random.Random(seed)
    tern_rows: list[dict[str, Any]] = []
    counts: dict[str, dict[str, int]] = {}
    for sig, cap in signal_caps.items():
        pool = by_signal.get(sig, [])
        rng.shuffle(pool)
        # For hazard, each source row expands to ~3 noul examples, so cap source rows cleanly
        src_cap = max(1, cap // 3) if sig == "hazard" else cap
        chosen = pool[:src_cap]
        sig_rows: list[dict[str, Any]] = []
        for r in chosen:
            sig_rows.extend(_suite_row_to_tern_rows(sig, r, rng))
        tern_rows.extend(sig_rows)
        counts[sig] = {"raw_pool": len(pool), "sampled_src": len(chosen), "tern_examples": len(sig_rows)}

    rng.shuffle(tern_rows)
    return tern_rows, {"used_train_files": sorted(used_files), "per_signal": counts, "total_tern_examples": len(tern_rows)}


def _eval_hold_splits(
    model: Any,
    suite_repo: str,
    targets: Sequence[tuple[str, str]],
    text_index: Mapping[tuple[str, str], Sequence[str]],
    *,
    adapter_name: str | None,
    max_per_split: int,
    batch_size: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Run held-out `hold-*` evaluation under `task_lora_context(adapter_name)`."""
    results: dict[str, dict[str, Any]] = {}
    with task_lora_context(adapter_name):
        for sig, split_name in targets:
            tpaths = text_index.get((sig, split_name))
            if not tpaths:
                continue
            rows = load_gold_split_rows(
                suite_repo,
                sig,
                split_name,
                tpaths,
                max_per_split=max_per_split,
                seed=seed,
            )
            if not rows:
                continue
            preds = predict_signal_rows(
                model,
                sig,
                rows,
                prompt_style="suite",
                orders=1,
                batch_size=batch_size,
                calibrate=True,
            )
            sc = score_signal_predictions(sig, rows, preds)
            results[f"{sig}/{split_name}"] = {
                "signal": sig,
                "split": split_name,
                "metric": sc.get("headline_metric", SIGNAL_SPECS[sig]["headline_metric"]),
                "score": round(float(sc["headline_value"]), 5) if sc.get("headline_value") is not None else None,
                "n": int(sc.get("n", len(rows))),
                "preds": preds,
                "rows": rows,
            }
    return results


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Spark Pilot: Gated router_lora.safetensors on Herb-150M v1.1.4")
    ap.add_argument("--model-ref", type=str, default="ericlewis/herb-150m", help="HF repo or local path to Herb-150M v1.1.4")
    ap.add_argument("--revision", type=str, default="6bff1d3c61164c958b8fb79771b16278b7862b41")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory (e.g. ~/bucket/research/router_lora_v1)")
    ap.add_argument("--suite-repo", type=str, default="vllm-sr/router-signal-suite")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--eval-max-per-split", type=int, default=600)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("[RouterLoRA] 1. Loading strictly CLEAR commercial train.jsonl slices...", flush=True)
    tern_rows, data_meta = build_strict_clear_router_train_rows(
        args.suite_repo,
        include_odc_by=False,
        seed=args.seed,
    )
    print(f"[RouterLoRA] Prepared {len(tern_rows)} Herb decision examples from {len(data_meta['used_train_files'])} CLEAR train files", flush=True)
    print(json.dumps(data_meta["per_signal"], indent=2), flush=True)

    load_kw: dict[str, Any] = {"trust_remote_code": True}
    if not Path(args.model_ref).exists() and args.revision:
        from huggingface_hub import snapshot_download
        local_model_dir = Path(snapshot_download(args.model_ref, revision=args.revision))
    else:
        local_model_dir = Path(args.model_ref)
    print(f"[RouterLoRA] 2. Loading frozen Herb-150M v1.1.4 from {local_model_dir}...", flush=True)
    from transformers import AutoModelForMultipleChoice, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(local_model_dir), trust_remote_code=True)
    try:
        model = TypedDecisionModel.from_hf_pretrained(
            str(local_model_dir), trust_remote_code=True, attn_implementation="sdpa"
        ).to(device)
    except TypeError:
        model = TypedDecisionModel.from_hf_pretrained(
            str(local_model_dir), trust_remote_code=True
        ).to(device)
    model.eval()

    # Load baseline zero-shot ref outputs BEFORE wrapping/training for exact 0.000000 parity proof
    parity_probes = [
        {
            "state": {"invoice_id": "INV-418", "status": "paid", "method": "ACH"},
            "question": "Is invoice INV-418 still unpaid?",
            "options": {"false": "No, it is paid.", "true": "Yes, it is unpaid."},
            "kind": "noul",
        },
        {
            "state": "Customer reports duplicate charge on March invoice and requests refund.",
            "question": "Which team should handle this ticket?",
            "options": {"billing": "Billing & refunds", "support": "Technical support", "sales": "Sales & pricing", "other": "Other"},
            "kind": "choice",
        },
    ]
    eval_model_ref = AutoModelForMultipleChoice.from_pretrained(
        str(local_model_dir), trust_remote_code=True, dtype=torch.bfloat16
    ).to(device).eval()
    with torch.no_grad():
        base_parity_before = eval_model_ref.decide_batch(parity_probes, calibrate=True)
    del eval_model_ref
    torch.cuda.empty_cache()
    print("[RouterLoRA] Baseline parity probe:", json.dumps(base_parity_before), flush=True)

    # Wrap ONLY model.backbone linears with ContextVar-gated TaskLoRALinear ("router")
    wrapped = wrap_linears_with_task_lora(
        model.backbone,
        target_suffixes=TARGET_LINEAR_SUFFIXES,
        adapter_names=("router",),
        rank=args.rank,
        alpha=args.alpha,
    )
    trainable = freeze_base_and_enable_task_lora(model, "router", head=None)
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[RouterLoRA] Wrapped {len(wrapped)} backbone linears | trainable={n_train:,} / {n_total:,} ({100.0*n_train/n_total:.2f}%)", flush=True)

    # Pretokenize with exact Herb render format
    dc = model.decision_config
    render_format = str(getattr(dc, "render_format", "lean_start") or "lean_start")
    layout = str(getattr(dc, "layout", "state_first") or "state_first")
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    sep_id = resolve_sep_token_id(tokenizer, model.backbone_spec.model_type)
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.cls_token_id
    need_bos = resolve_prepend_bos(model.backbone_spec.model_type, render_format)

    exs: list[dict[str, Any]] = []
    for r in tern_rows:
        parsed, _ = parse_tern_parquet_row(r, render_format=render_format)
        exs.extend(parsed)
    pt_items, _ = pretokenize_examples(
        exs,
        tokenizer,
        max_seq_len=args.max_seq_len,
        pad_token_id=pad_id,
        sep_token_id=sep_id,
        bos_token_id=bos_id,
        render_format=render_format,
        layout=layout,
        permute_choice_options=True,
        perm_consistency_frac=0.0,
        seed=args.seed,
        prepend_bos=need_bos,
    )
    print(f"[RouterLoRA] Pretokenized {len(pt_items)} examples (render_format={render_format})", flush=True)

    # Train through REAL frozen HybridSetAttentionHead
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    win = model.backbone_spec.local_window_radius
    allow_s2q = bool(getattr(dc, "allow_state_to_single_q", False))
    batch_attn_mode = resolve_collate_attention_mode(str(getattr(dc, "sequence", "sequential")))

    combined = [(it, False) for it in pt_items]
    epoch_idx = 0
    packed = pack_length_bucketed_batches(
        combined, max_batch_size=args.batch_size, max_tokens_per_batch=12288, seed=args.seed
    )
    b_ptr = 0
    warmup_steps = max(10, int(0.06 * args.max_steps))

    model.train()
    # Keep frozen backbone norms/dropout deterministic while training LoRA
    model.backbone.eval()
    if hasattr(model, "joint_head"):
        model.joint_head.eval()

    t_tr = time.perf_counter()
    losses: list[float] = []
    optimizer.zero_grad(set_to_none=True)
    for step in range(args.max_steps):
        if step == 0 or step == args.max_steps - 1:
            assert_only_task_lora_and_head_trainable(model, "router", head=None)

        # Cosine LR schedule
        if step < warmup_steps:
            lr_mult = float(step + 1) / float(warmup_steps)
        else:
            prog = float(step - warmup_steps) / float(max(1, args.max_steps - warmup_steps))
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in optimizer.param_groups:
            g["lr"] = args.lr * lr_mult

        step_loss = 0.0
        for _ in range(args.grad_accum):
            if b_ptr >= len(packed):
                epoch_idx += 1
                packed = pack_length_bucketed_batches(
                    combined, max_batch_size=args.batch_size, max_tokens_per_batch=12288, seed=args.seed + epoch_idx
                )
                b_ptr = 0
            chunk = [p[0] for p in packed[b_ptr]]
            b_ptr += 1
            batch = collate_tree_batch(
                chunk,
                local_window_radius=win,
                pad_token_id=pad_id,
                pad_multiple=64,
                option_pad_multiple=4,
                allow_state_to_single_q=allow_s2q,
                attention_mode=batch_attn_mode,
                skip_dense_masks=False,
                device=device,
            )
            with torch.autocast("cuda", dtype=torch.bfloat16), task_lora_context("router"):
                out_m = model(batch)
                logits_m = out_m[0] if isinstance(out_m, tuple) else out_m
                # Cross-entropy against soft/one-hot target_probs with valid_option_mask
                logits_f = logits_m.float()
                v_mask = batch["option_valid_mask"].bool()
                logits_f = logits_f.masked_fill(~v_mask, -1e9)
                log_p = F.log_softmax(logits_f, dim=-1)
                tgt = batch["target_probs"].float()
                # Safe multiply (avoid 0 * -1e9)
                loss = -(tgt * log_p.masked_fill(~v_mask, 0.0)).sum(dim=-1).mean() / float(args.grad_accum)
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(step_loss)
        if (step + 1) % 50 == 0 or step == 0:
            avg50 = float(np.mean(losses[-50:]))
            print(f"[RouterLoRA] step {step+1}/{args.max_steps} loss={step_loss:.4f} avg50={avg50:.4f} lr={args.lr*lr_mult:.2e} ({time.perf_counter()-t_tr:.1f}s)", flush=True)

    train_s = round(time.perf_counter() - t_tr, 1)
    model.eval()

    # 3. Export standalone BF16 Candle-ready `adapters/router_lora.safetensors`
    adapter_path = args.out_dir / "adapters" / "router_lora.safetensors"
    adapter_path.parent.mkdir(parents=True, exist_ok=True)
    sd = export_span_adapter_state_dict(model, "router", head=None, dtype=torch.bfloat16)
    from safetensors.torch import save_file

    save_file(sd, str(adapter_path))
    size_mb = adapter_path.stat().st_size / (1024 * 1024)
    print(f"[RouterLoRA] Exported {len(sd)} BF16 tensors ({size_mb:.2f} MB) -> {adapter_path}", flush=True)

    # Free training model, reload production AutoModelForMultipleChoice + load adapter_path for end-to-end proof!
    del model, optimizer
    torch.cuda.empty_cache()

    eval_model = AutoModelForMultipleChoice.from_pretrained(
        str(local_model_dir), trust_remote_code=True, dtype=torch.bfloat16
    ).to(device).eval()
    wrap_linears_with_task_lora(
        eval_model.backbone,
        target_suffixes=TARGET_LINEAR_SUFFIXES,
        adapter_names=("router",),
        rank=args.rank,
        alpha=args.alpha,
    )
    loaded_k = load_span_adapter_state_dict(eval_model, "router", adapter_path)
    eval_model.to(device).eval()
    print(f"[RouterLoRA] Reloaded {len(loaded_k)} adapter tensors into AutoModelForMultipleChoice", flush=True)

    # 4. Verify EXACT 0.000000 text-only parity when adapter is OFF (None)
    with torch.no_grad(), task_lora_context(None):
        base_parity_after = eval_model.decide_batch(parity_probes, calibrate=True)
    max_parity_diff = 0.0
    for b0, b1 in zip(base_parity_before, base_parity_after):
        p0 = b0.get("probabilities", {})
        p1 = b1.get("probabilities", {})
        for k in p0:
            max_parity_diff = max(max_parity_diff, abs(float(p0[k]) - float(p1[k])))
    print(f"[RouterLoRA] ZERO-REGRESSION PARITY CHECK (adapter=None): max_abs_prob_diff={max_parity_diff:.8f}", flush=True)
    if max_parity_diff != 0.0:
        raise RuntimeError(f"Base model drifted! max_abs_prob_diff={max_parity_diff}")

    # 5. Paired head-to-head evaluation on strictly held-out `hold-*` splits!
    print("[RouterLoRA] 5. Evaluating zero-shot (None) vs gated ('router') on 14 held-out hold-* splits...", flush=True)
    repo_files = HfApi().list_repo_files(args.suite_repo, repo_type="dataset")
    eval_sigs = sorted({s for s, _ in DEFAULT_HOLD_EVAL_TARGETS})
    text_index, _ = discover_suite_files(repo_files, eval_sigs, ("hold",))

    base_hold = _eval_hold_splits(
        eval_model,
        args.suite_repo,
        DEFAULT_HOLD_EVAL_TARGETS,
        text_index,
        adapter_name=None,
        max_per_split=args.eval_max_per_split,
        batch_size=args.eval_batch_size,
        seed=args.seed,
    )
    lora_hold = _eval_hold_splits(
        eval_model,
        args.suite_repo,
        DEFAULT_HOLD_EVAL_TARGETS,
        text_index,
        adapter_name="router",
        max_per_split=args.eval_max_per_split,
        batch_size=args.eval_batch_size,
        seed=args.seed,
    )

    summary_rows: list[dict[str, Any]] = []
    for key in base_hold:
        b = base_hold[key]
        l = lora_hold[key]
        sig = b["signal"]
        metric_name, ci, n_aligned = compare_signal_arms_paired(
            sig,
            b["rows"],
            l["preds"],
            b["preds"],
            n_resamples=1000,
            seed=args.seed,
        )
        row_out = {
            "split": key,
            "metric": metric_name,
            "n": int(n_aligned),
            "base_v114": round(float(ci.metric_b), 5) if ci is not None else b["score"],
            "router_lora": round(float(ci.metric_a), 5) if ci is not None else l["score"],
            "delta": round(float(ci.diff), 5) if ci is not None else None,
            "ci_lo": round(float(ci.ci_low), 5) if ci is not None else None,
            "ci_hi": round(float(ci.ci_high), 5) if ci is not None else None,
            "outcome": ci.outcome if ci is not None else None,
        }
        summary_rows.append(row_out)
        if ci is not None:
            print(
                f"HOLD_AB {key:32s} ({metric_name:9s} n={n_aligned:3d}): base={ci.metric_b:.4f} -> router_lora={ci.metric_a:.4f} "
                f"(Δ={ci.diff:+.4f}, 95%CI=[{ci.ci_low:+.4f}, {ci.ci_high:+.4f}] [{ci.outcome}])",
                flush=True,
            )

    report = {
        "adapter_path": str(adapter_path),
        "adapter_size_mb": round(size_mb, 2),
        "num_tensors": len(sd),
        "rank": args.rank,
        "alpha": args.alpha,
        "steps": args.max_steps,
        "train_elapsed_s": train_s,
        "total_elapsed_s": round(time.perf_counter() - t0, 1),
        "final_loss_avg50": round(float(np.mean(losses[-50:])), 5),
        "max_abs_base_diff": max_parity_diff,
        "data_meta": data_meta,
        "hold_ab_results": summary_rows,
    }
    (args.out_dir / "router_lora_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[RouterLoRA] ALL DONE in {report['total_elapsed_s']}s -> {args.out_dir / 'router_lora_report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
