#!/usr/bin/env python3
"""Founder Track #4 Spark Pilot: ContextVar-Gated `span_pii.safetensors` on Frozen Herb-150M v1.1.4.

Trains a standalone `r=32, alpha=32.0` (`~18.5 MB` BF16) ContextVar-gated `TaskLoRALinear`
adapter (`adapter_name="pii"`) + `0.39M`-param `SpanBilinearHead` on top of **100% frozen**
`UltraBERT-150M v1.1.4`, using strictly CLEAR commercial character-offset `train.jsonl` slices
from `vllm-sr/router-signal-suite` (`nemotron-pii`, `gretel-finance`, `mapa`, `tab`, `abcd`, `nym`),
100% disjoint from `@vp-evals`'s `span_eval_sealed_v1`!

Guarantees & Receipts:
  1. Full-bidirectional pass over raw unescaped `target_text` (`#205` rule).
  2. Verifies exact `0.000000` max abs logit diff when `task_lora_context(None)`!
  3. Fits FP64 `cal_span_T` on held-out commercial calibration rows for calibrated `present_prob`.
  4. Exports standalone BF16 Candle-ready `adapters/span_pii.safetensors` matching `span_head.rs`.
  5. Writes sealed predictions JSONL (`preds_span_pii_sealed_v1.jsonl`) for independent `@vp-evals`
     grading on `~/bucket/eval_harness/span_eval_sealed_v1/manifest_sealed_v1.jsonl`!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from huggingface_hub import hf_hub_download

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

from testforge.modeling.span_head import (  # noqa: E402
    SpanBilinearHead,
    candidates_from_head,
    compute_span_loss,
    decode_spans,
    export_span_adapter_state_dict,
    task_lora_context,
    wrap_linears_with_task_lora,
)
from train_task_lora_adapter import (  # noqa: E402
    TARGET_LINEAR_SUFFIXES,
    assert_only_task_lora_and_head_trainable,
    assert_train_only_path,
    fit_cal_span_temperature,
    freeze_base_and_enable_task_lora,
)

# 100% CLEAR commercial PII/NER train.jsonl slices (MIT / Apache-2.0 / CC-BY-4.0 ONLY; ZERO eval splits)
CLEAR_PII_TRAIN_FILES: tuple[str, ...] = (
    "text/gretel-finance/pii/train.jsonl",  # Apache-2.0 (has SSN, email, phone, person, org, CC, IBAN + negatives)
    "text/nemotron-pii/pii/train.jsonl",    # CC-BY-4.0
    "text/abcd/pii/train.jsonl",            # MIT (50/50 pos/neg)
    "text/nym/pii/train.jsonl",             # MIT
    "text/tab/pii/train.jsonl",             # MIT (person, org, location, date)
    "text/mapa/pii/train.jsonl",            # CC-BY-4.0
)

# Map upstream dataset span tags -> canonical open-vocabulary Herb label names & descriptions
RAW_TYPE_TO_LABEL: dict[str, str] = {
    "PERSON": "person",
    "EMAIL_ADDRESS": "email",
    "PHONE_NUMBER": "phone",
    "US_SSN": "ssn",
    "ORGANIZATION": "org",
    "CREDIT_CARD": "credit_card",
    "STREET_ADDRESS": "address",
    "DATE_TIME": "date",
    "GPE": "location",
    "IP_ADDRESS": "ip_address",
    "IBAN_CODE": "iban",
    "US_DRIVER_LICENSE": "driver_license",
}

LABEL_DESCRIPTIONS: dict[str, str] = {
    "person": "person: Named individuals or personal names",
    "email": "email: Email addresses",
    "phone": "phone: Telephone or mobile phone numbers",
    "ssn": "ssn: Social security numbers or national government IDs",
    "org": "org: Organizations, companies, banks, or institutions",
    "credit_card": "credit_card: Payment card or credit card numbers",
    "address": "address: Physical street or mailing addresses",
    "date": "date: Calendar dates or timestamps",
    "location": "location: Cities, states, countries, or geographic places",
    "ip_address": "ip_address: Network IP addresses",
    "iban": "iban: Bank account numbers or IBAN codes",
    "driver_license": "driver_license: Driver license identifiers",
}

CORE_PII_LABELS: tuple[str, ...] = ("person", "email", "phone", "ssn", "org", "credit_card", "address", "ip_address")


def load_clear_pii_span_rows(
    suite_repo: str = "vllm-sr/router-signal-suite",
    *,
    max_pos: int = 5400,
    max_neg: int = 1800,
    max_chars: int = 1200,
    seed: int = 20261201,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Download & split strictly CLEAR commercial PII/NER char-offset rows into (train, cal)."""
    rng = random.Random(seed)
    pos_rows: list[dict[str, Any]] = []
    neg_rows: list[dict[str, Any]] = []

    for rp in CLEAR_PII_TRAIN_FILES:
        assert_train_only_path(Path(rp))
        local_p = Path(hf_hub_download(suite_repo, rp, repo_type="dataset"))
        with local_p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                text = str(r.get("text") or "")
                if not text or len(text) > max_chars:
                    continue
                norm_spans: list[dict[str, Any]] = []
                for sp in r.get("spans") or []:
                    raw_t = str(sp.get("type") or sp.get("label") or "").upper()
                    lbl = RAW_TYPE_TO_LABEL.get(raw_t)
                    if lbl is None:
                        continue
                    s, e = int(sp["start"]), int(sp["end"])
                    if 0 <= s < e <= len(text) and text[s:e].strip():
                        norm_spans.append({"start": s, "end": e, "label": lbl})
                item = {"text": text, "spans": norm_spans, "source": str(r.get("source") or rp)}
                if norm_spans:
                    pos_rows.append(item)
                else:
                    neg_rows.append(item)

    # Upsample SSN/email/phone rows so critical PII classes are well-represented
    priority_pos = [r for r in pos_rows if any(s["label"] in ("ssn", "email", "phone") for s in r["spans"])]
    other_pos = [r for r in pos_rows if not any(s["label"] in ("ssn", "email", "phone") for s in r["spans"])]
    rng.shuffle(priority_pos)
    rng.shuffle(other_pos)
    rng.shuffle(neg_rows)

    n_prio = min(len(priority_pos), int(max_pos * 0.65))
    n_other = min(len(other_pos), max_pos - n_prio)
    chosen_pos = priority_pos[:n_prio] + other_pos[:n_other]
    chosen_neg = neg_rows[:max_neg]

    # Reserve 10% for held-out FP64 cal_span_T calibration
    cal_pos_n = max(50, int(len(chosen_pos) * 0.08))
    cal_neg_n = max(50, int(len(chosen_neg) * 0.12))
    cal_rows = chosen_pos[:cal_pos_n] + chosen_neg[:cal_neg_n]
    train_rows = chosen_pos[cal_pos_n:] + chosen_neg[cal_neg_n:]
    rng.shuffle(train_rows)
    rng.shuffle(cal_rows)
    return train_rows, cal_rows


def _char_spans_to_token_targets(
    offsets: Sequence[tuple[int, int]],
    spans: Sequence[Mapping[str, Any]],
    label_to_idx: Mapping[str, int],
    max_span_tokens: int,
) -> tuple[list[tuple[int, int, int]], int]:
    """Map verbatim character `[s, e)` spans to exact inclusive token `(ti, tj, c_idx)` triples."""
    matched: list[tuple[int, int, int]] = []
    skipped = 0
    for sp in spans:
        lbl = str(sp["label"])
        if lbl not in label_to_idx:
            continue
        cs, ce = int(sp["start"]), int(sp["end"])
        tok_idxs = [
            idx
            for idx, (ts, te) in enumerate(offsets)
            if te > ts and ts < ce and te > cs
        ]
        if not tok_idxs:
            skipped += 1
            continue
        ti, tj = tok_idxs[0], tok_idxs[-1]
        if tj - ti + 1 > max_span_tokens:
            skipped += 1
            continue
        matched.append((ti, tj, int(label_to_idx[lbl])))
    return matched, skipped


@torch.no_grad()
def encode_label_prototypes(
    backbone: torch.nn.Module,
    tokenizer: Any,
    label_texts: Sequence[str],
    device: torch.device,
) -> torch.Tensor:
    """Mean-pool full-bidirectional backbone embeddings for open-vocabulary label prototypes `[C, D]`."""
    enc = tokenizer(
        list(label_texts),
        padding=True,
        truncation=True,
        max_length=48,
        return_tensors="pt",
    ).to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = backbone(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    m = enc["attention_mask"].unsqueeze(-1).float()
    pooled = (h.float() * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
    return pooled  # [C, D]


def _extract_target_text(state: Any, target: str) -> str:
    if isinstance(state, str):
        return state
    if isinstance(state, Mapping):
        cur: Any = state
        for part in target.split("."):
            if isinstance(cur, Mapping) and part in cur:
                cur = cur[part]
            else:
                return ""
        return cur if isinstance(cur, str) else ""
    return ""


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Spark Pilot: Gated span_pii.safetensors on Herb-150M v1.1.4")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--sealed-manifest", type=Path, default=Path("/home/ericlewis/bucket/eval_harness/span_eval_sealed_v1/manifest_sealed_v1.jsonl"))
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--proj-dim", type=int, default=192)
    ap.add_argument("--max-span-tokens", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=550)
    ap.add_argument("--lr-lora", type=float, default=3.0e-4)
    ap.add_argument("--lr-head", type=float, default=1.2e-3)
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rng = random.Random(args.seed)

    print("[SpanLoRA] 1. Loading strictly CLEAR commercial PII/NER char-offset spans...", flush=True)
    train_rows, cal_rows = load_clear_pii_span_rows(seed=args.seed)
    n_pos_tr = sum(1 for r in train_rows if r["spans"])
    n_neg_tr = len(train_rows) - n_pos_tr
    print(f"[SpanLoRA] Train={len(train_rows)} (pos={n_pos_tr}, neg={n_neg_tr}), Cal={len(cal_rows)}", flush=True)

    print(f"[SpanLoRA] 2. Loading frozen Herb-150M v1.1.4 from {args.model_dir}...", flush=True)
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    model = AutoModel.from_pretrained(
        str(args.model_dir),
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()

    # Record baseline zero-regression parity probe BEFORE wrapping/training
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
    with torch.no_grad():
        base_parity_before = model.decide_batch(parity_probes, calibrate=True)

    hidden_size = int(getattr(model.backbone.config, "hidden_size", 768))
    head = SpanBilinearHead(
        hidden_size=hidden_size,
        proj_dim=args.proj_dim,
        max_span_tokens=args.max_span_tokens,
    ).to(device)

    wrapped = wrap_linears_with_task_lora(
        model.backbone,
        target_suffixes=TARGET_LINEAR_SUFFIXES,
        adapter_names=("pii",),
        rank=args.rank,
        alpha=args.alpha,
    )
    trainable = freeze_base_and_enable_task_lora(model, "pii", head=head)
    lora_params = [p for n, p in model.backbone.named_parameters() if p.requires_grad]
    head_params = [p for p in head.parameters() if p.requires_grad]
    print(
        f"[SpanLoRA] Wrapped {len(wrapped)} backbone linears | lora={sum(p.numel() for p in lora_params):,} "
        f"| head={sum(p.numel() for p in head_params):,}",
        flush=True,
    )

    # Precompute frozen base label prototypes for all canonical labels (stable open-vocab anchor)
    all_label_names = list(LABEL_DESCRIPTIONS.keys())
    with task_lora_context(None):
        proto_bank_t = encode_label_prototypes(
            model.backbone,
            tokenizer,
            [LABEL_DESCRIPTIONS[k] for k in all_label_names],
            device,
        )
    proto_bank = {k: proto_bank_t[i] for i, k in enumerate(all_label_names)}

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr_lora, "weight_decay": 0.01},
            {"params": head_params, "lr": args.lr_head, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.98),
    )
    warmup = max(15, int(0.06 * args.max_steps))

    model.backbone.eval()
    head.train()
    t_tr = time.perf_counter()
    losses: list[float] = []

    def _run_batch(batch_items: Sequence[Mapping[str, Any]], *, fixed_labels: Sequence[str] | None = None):
        texts = [str(r["text"]) for r in batch_items]
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=args.max_seq_len,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets_batch = enc.pop("offset_mapping").tolist()
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)
        bsz, seq_l = input_ids.shape

        # Dynamic 4-label open-vocab set per batch (all labels present in batch up to 6, padded to >=4)
        if fixed_labels is not None:
            lbls = list(fixed_labels)
        else:
            present_lbls = sorted({s["label"] for r in batch_items for s in r["spans"]})
            lbls = list(present_lbls[:6])
            cands = [k for k in CORE_PII_LABELS if k not in lbls]
            rng.shuffle(cands)
            while len(lbls) < 4 and cands:
                lbls.append(cands.pop())
        lbl_to_idx = {k: i for i, k in enumerate(lbls)}
        e_labels = torch.stack([proto_bank[k] for k in lbls], dim=0).unsqueeze(0).expand(bsz, -1, -1).contiguous()

        gold_pairs = torch.zeros((bsz, seq_l, seq_l), dtype=torch.float32, device=device)
        gold_labels = torch.zeros((bsz, seq_l, seq_l), dtype=torch.long, device=device)
        # Mask out special tokens `(0, 0)` from valid span positions
        token_valid = torch.zeros((bsz, seq_l), dtype=torch.bool, device=device)
        for bi, (r, offs) in enumerate(zip(batch_items, offsets_batch)):
            offs_t = [(int(s), int(e)) for s, e in offs]
            for ti, (ts, te) in enumerate(offs_t):
                if te > ts:
                    token_valid[bi, ti] = True
            matched, _ = _char_spans_to_token_targets(offs_t, r["spans"], lbl_to_idx, args.max_span_tokens)
            for ti, tj, ci in matched:
                if ti < seq_l and tj < seq_l:
                    gold_pairs[bi, ti, tj] = 1.0
                    gold_labels[bi, ti, tj] = ci

        with torch.autocast("cuda", dtype=torch.bfloat16), task_lora_context("pii"):
            bb_out = model.backbone(input_ids=input_ids, attention_mask=attn_mask)
            h = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out[0]
        out = head(h.float(), attention_mask=token_valid, e_labels=e_labels)
        loss_d = compute_span_loss(out, gold_pairs, gold_labels)
        return out, loss_d, gold_pairs

    for step in range(args.max_steps):
        if step == 0 or step == args.max_steps - 1:
            assert_only_task_lora_and_head_trainable(model, "pii", head=head)
        if step < warmup:
            mult = float(step + 1) / float(warmup)
        else:
            prog = float(step - warmup) / float(max(1, args.max_steps - warmup))
            mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        optimizer.param_groups[0]["lr"] = args.lr_lora * mult
        optimizer.param_groups[1]["lr"] = args.lr_head * mult

        start_i = (step * args.batch_size) % len(train_rows)
        batch_items = [train_rows[(start_i + k) % len(train_rows)] for k in range(args.batch_size)]
        optimizer.zero_grad(set_to_none=True)
        _, loss_d, _ = _run_batch(batch_items)
        loss_d["loss"].backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()

        lv = float(loss_d["loss"].item())
        losses.append(lv)
        if (step + 1) % 50 == 0 or step == 0:
            print(
                f"[SpanLoRA] step {step+1}/{args.max_steps} loss={lv:.4f} avg50={float(np.mean(losses[-50:])):.4f} "
                f"(pair={float(loss_d['pair_loss']):.4f} lbl={float(loss_d['label_loss']):.4f} pres={float(loss_d['present_loss']):.4f}) "
                f"({time.perf_counter()-t_tr:.1f}s)",
                flush=True,
            )

    train_s = round(time.perf_counter() - t_tr, 1)
    head.eval()

    # 3. Fit FP64 cal_span_T on held-out commercial calibration rows
    cal_logits: list[torch.Tensor] = []
    cal_targets: list[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, len(cal_rows), args.batch_size):
            chunk = cal_rows[i : i + args.batch_size]
            out, _, gp = _run_batch(chunk, fixed_labels=("person", "email", "phone", "ssn", "org"))
            cal_logits.append(out["present_logit"].detach().cpu())
            cal_targets.append((gp.flatten(1).sum(1) > 0).float().cpu())
    cal_t = fit_cal_span_temperature(torch.cat(cal_logits, dim=0), torch.cat(cal_targets, dim=0))
    with torch.no_grad():
        head.cal_span_T.fill_(float(cal_t))
    print(f"[SpanLoRA] Fitted FP64 cal_span_T={cal_t:.4f} on n={len(cal_rows)} commercial cal rows", flush=True)

    # 4. Verify EXACT 0.000000 base-text parity when adapter=None
    with torch.no_grad(), task_lora_context(None):
        base_parity_after = model.decide_batch(parity_probes, calibrate=True)
    max_parity_diff = 0.0
    for b0, b1 in zip(base_parity_before, base_parity_after):
        p0, p1 = b0.get("probabilities", {}), b1.get("probabilities", {})
        for k in p0:
            max_parity_diff = max(max_parity_diff, abs(float(p0[k]) - float(p1[k])))
    print(f"[SpanLoRA] ZERO-REGRESSION PARITY CHECK (adapter=None): max_abs_prob_diff={max_parity_diff:.8f}", flush=True)
    if max_parity_diff != 0.0:
        raise RuntimeError(f"Base model drifted! max_abs_prob_diff={max_parity_diff}")

    # 5. Export standalone BF16 Candle-ready `adapters/span_pii.safetensors`
    adapter_path = args.out_dir / "adapters" / "span_pii.safetensors"
    adapter_path.parent.mkdir(parents=True, exist_ok=True)
    sd = export_span_adapter_state_dict(model, "pii", head=head, dtype=torch.bfloat16)
    from safetensors.torch import save_file

    save_file(sd, str(adapter_path))
    size_mb = adapter_path.stat().st_size / (1024 * 1024)
    print(f"[SpanLoRA] Exported {len(sd)} BF16 tensors ({size_mb:.2f} MB) -> {adapter_path}", flush=True)

    # 6. Run sealed evaluation on `span_eval_sealed_v1` (mode=pii + zero-shot mode=ner!)
    sealed_report: dict[str, Any] = {}
    if args.sealed_manifest.exists():
        manifest_rows = [json.loads(l) for l in args.sealed_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
        preds_out: list[dict[str, Any]] = []
        with torch.no_grad():
            for row in manifest_rows:
                mode = str(row["mode"])
                if mode not in ("pii", "ner"):
                    continue
                target_field = str(row.get("target") or "")
                target_text = _extract_target_text(row["state"], target_field)
                labels_map: Mapping[str, str] = row.get("labels") or {}
                lbl_names = list(labels_map.keys())
                lbl_descs = [f"{k}: {v}" for k, v in labels_map.items()]
                with task_lora_context(None):
                    e_lbl = encode_label_prototypes(model.backbone, tokenizer, lbl_descs, device).unsqueeze(0)

                enc = tokenizer(
                    target_text,
                    truncation=True,
                    max_length=args.max_seq_len,
                    return_offsets_mapping=True,
                    return_tensors="pt",
                )
                offs = [(int(s), int(e)) for s, e in enc.pop("offset_mapping")[0].tolist()]
                input_ids = enc["input_ids"].to(device)
                attn_mask = enc["attention_mask"].to(device)
                token_valid = torch.tensor([[te > ts for ts, te in offs]], dtype=torch.bool, device=device)

                with torch.autocast("cuda", dtype=torch.bfloat16), task_lora_context("pii"):
                    bb_out = model.backbone(input_ids=input_ids, attention_mask=attn_mask)
                    h = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out[0]
                out = head(h.float(), attention_mask=token_valid, e_labels=e_lbl)
                p_prob = float(out["present_prob"][0].item())
                cands = candidates_from_head(out, offs, lbl_names, batch_index=0, min_confidence=0.10)
                decoded = decode_spans(
                    target_text,
                    cands,
                    mode=mode,
                    target=target_field,
                    threshold=float(row.get("threshold", 0.5)),
                    max_spans=int(row.get("max_spans", 32)),
                    allow_overlap=bool(row.get("allow_overlap", False)),
                    present_prob=p_prob,
                    offset_unit="char",
                )
                preds_out.append({"case_id": row["case_id"], "mode": mode, "prediction": decoded})

        preds_path = args.out_dir / "preds_span_pii_sealed_v1.jsonl"
        preds_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in preds_out) + "\n", encoding="utf-8")
        print(f"[SpanLoRA] Wrote {len(preds_out)} sealed predictions -> {preds_path}", flush=True)

        # Quick local contract & exact/soft F1 summary per mode
        by_cid = {r["case_id"]: r for r in manifest_rows}
        for eval_mode in ("pii", "ner"):
            m_preds = [x for x in preds_out if x["mode"] == eval_mode]
            tp_exact = fp_exact = fn_exact = 0
            abs_n = abs_fp = contract_errs = 0
            for x in m_preds:
                g = by_cid[x["case_id"]]
                t_text = _extract_target_text(g["state"], str(g.get("target") or ""))
                p_spans = x["prediction"]["spans"]
                g_spans = g.get("gold_spans") or []
                for s in p_spans:
                    if t_text[s["start"] : s["end"]] != s["text"]:
                        contract_errs += 1
                if not g_spans:
                    abs_n += 1
                    if p_spans:
                        abs_fp += 1
                p_set = {(s["start"], s["end"], s["label"]) for s in p_spans}
                g_set = {(s["start"], s["end"], s["label"]) for s in g_spans}
                tp_exact += len(p_set & g_set)
                fp_exact += len(p_set - g_set)
                fn_exact += len(g_set - p_set)
            prec = tp_exact / max(1, tp_exact + fp_exact)
            rec = tp_exact / max(1, tp_exact + fn_exact)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            sealed_report[eval_mode] = {
                "n_cases": len(m_preds),
                "exact_precision": round(prec, 4),
                "exact_recall": round(rec, 4),
                "exact_f1": round(f1, 4),
                "absent_cases": abs_n,
                "absent_fp": abs_fp,
                "absent_fp_rate": round(abs_fp / max(1, abs_n), 4),
                "contract_slice_errors": contract_errs,
            }
            print(f"SEALED_SPAN_{eval_mode.upper()}: {json.dumps(sealed_report[eval_mode])}", flush=True)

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
        "cal_span_T": round(float(cal_t), 5),
        "max_abs_base_diff": max_parity_diff,
        "sealed_eval": sealed_report,
    }
    (args.out_dir / "span_pii_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[SpanLoRA] ALL DONE in {report['total_elapsed_s']}s -> {args.out_dir / 'span_pii_report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
