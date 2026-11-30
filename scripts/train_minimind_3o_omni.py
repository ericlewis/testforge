#!/usr/bin/env python3
"""Joint Multimodal Omni Training for `MiniMindOmniForDecisions`.

Freezes the text champion backbone + decision head (preserving exact 0.0 text diff),
trains `vision_proj`, `audio_proj` (unless `--freeze-projectors`), `vision_out_scale`,
`audio_out_scale`, `vision_lora`, and `audio_lora` jointly across:
  - Audio (`omni_train.parquet`)
  - Vision (`vl_train.parquet`)
  - Joint Image+Audio (`av_train.parquet`)

Uses `typed_proper_scoring_loss`, `permute_choice_options=True`, WSD 1-sqrt schedule,
AdamW with zero-WD audit on norms/scales/biases, BF16 autocast + FP32 head/projectors/LoRA,
EMA shadow over trainable parameters, and live `telemetry.jsonl`.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from testforge.modeling.minimind_o.export_hf import export_hf_bundle
from testforge.modeling.minimind_o.multimodal_decision import (
    TYPE_CHOICE,
    TYPE_NOUL,
    TYPE_SCORE,
    MiniMindOmniForDecisions,
    _build_dense_tree_mask_np,
    _build_prefix_tree,
    _clef_parsed_state,
    _clef_render,
    preprocess_audio_input,
    preprocess_image_tensor,
)
try:
    from testforge.training.losses import (
        DEFAULT_ZERO_WD_PATTERNS,
        audit_zero_wd_names,
        is_zero_wd_param,
        typed_proper_scoring_loss,
        wsd_lr_multiplier,
    )
except ImportError:  # pragma: no cover - avoid optional scipy import from training.__init__
    import importlib.util as _ilu

    _losses_path = Path(__file__).resolve().parents[1] / "src" / "testforge" / "training" / "losses.py"
    _spec = _ilu.spec_from_file_location("_tf_losses_direct", _losses_path)
    assert _spec is not None and _spec.loader is not None
    _losses_mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_losses_mod)
    DEFAULT_ZERO_WD_PATTERNS = _losses_mod.DEFAULT_ZERO_WD_PATTERNS
    audit_zero_wd_names = _losses_mod.audit_zero_wd_names
    is_zero_wd_param = _losses_mod.is_zero_wd_param
    typed_proper_scoring_loss = _losses_mod.typed_proper_scoring_loss
    wsd_lr_multiplier = _losses_mod.wsd_lr_multiplier


def _load_mm_parquet_rows(
    paths: Sequence[str | Path],
    *,
    modality_tag: str,
    max_rows: int | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    rows: list[dict[str, Any]] = []
    for p_raw in paths:
        if not str(p_raw).strip():
            continue
        p = Path(p_raw)
        if not p.is_file():
            raise FileNotFoundError(f"Parquet file not found: {p}")
        table = pq.read_table(p)
        cols = table.to_pydict()
        n = table.num_rows
        for i in range(n):
            qt_raw = str(cols["question_type"][i]).strip().lower()
            qt = "noul" if qt_raw == "verify" else qt_raw
            if qt not in ("choice", "noul", "score"):
                continue
            opts_raw = cols["options_json"][i]
            opts_dict = json.loads(opts_raw) if isinstance(opts_raw, str) else dict(opts_raw)
            if not isinstance(opts_dict, Mapping) or len(opts_dict) < 2:
                continue
            gold_key = str(cols["gold_key"][i])
            if gold_key not in opts_dict:
                continue
            rows.append(
                {
                    "uid": str(cols["uid"][i]),
                    "source": str(cols["source"][i]),
                    "benchmark": str(cols["benchmark"][i]),
                    "split": str(cols["split"][i]),
                    "question_type": qt,
                    "audio_path": str(cols["audio_path"][i] or ""),
                    "image_path": str(cols["image_path"][i] or ""),
                    "duration_s": float(cols["duration_s"][i] or 0.0),
                    "state": cols["state"][i],
                    "question": str(cols["question"][i] or ""),
                    "options_dict": {str(k): v for k, v in opts_dict.items()},
                    "gold_key": gold_key,
                    "modality": modality_tag,
                }
            )
    if max_rows is not None and len(rows) > max_rows:
        rng = random.Random(seed)
        rng.shuffle(rows)
        rows = rows[:max_rows]
    return rows


def _build_adamw_param_groups(
    model: MiniMindOmniForDecisions,
    *,
    lora_lr: float,
    proj_lr: float,
    scale_lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    buckets: dict[tuple[float, float], dict[str, Any]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "out_scale" in name:
            lr = scale_lr
        elif "vision_proj." in name or "audio_proj." in name:
            lr = proj_lr
        else:
            lr = lora_lr

        no_wd = is_zero_wd_param(name, ndim=param.ndim, patterns=DEFAULT_ZERO_WD_PATTERNS) or ("out_scale" in name)
        wd = 0.0 if no_wd else float(weight_decay)
        key = (round(lr, 12), round(wd, 12))
        if key not in buckets:
            buckets[key] = {"params": [], "param_names": [], "lr": lr, "weight_decay": wd}
        buckets[key]["params"].append(param)
        buckets[key]["param_names"].append(name)

    groups = list(buckets.values())
    violations = audit_zero_wd_names(groups, patterns=DEFAULT_ZERO_WD_PATTERNS)
    if violations:
        raise RuntimeError(f"Zero-WD audit failed: {violations}")
    return groups


class _TrainableEMA:
    """FP32 exponential moving average over trainable parameters only."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.steps = 0
        self.shadow: dict[str, torch.Tensor] = {
            name: p.detach().cpu().float().clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }

    def update(self, model: nn.Module) -> None:
        self.steps += 1
        eff_decay = min(self.decay, (1.0 + self.steps) / (10.0 + self.steps))
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in self.shadow:
                    self.shadow[name].mul_(eff_decay).add_(p.detach().cpu().float(), alpha=1.0 - eff_decay)

    @contextlib.contextmanager
    def apply_to(self, model: nn.Module):
        backup: dict[str, torch.Tensor] = {}
        param_map = dict(model.named_parameters())
        with torch.no_grad():
            for name, s_val in self.shadow.items():
                p = param_map[name]
                backup[name] = p.detach().clone()
                p.copy_(s_val.to(device=p.device, dtype=p.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, orig in backup.items():
                    param_map[name].copy_(orig)


def _collate_mm_batch(
    rows: Sequence[Mapping[str, Any]],
    model: MiniMindOmniForDecisions,
    *,
    tokenizer: Any,
    max_seq_len: int,
    permute_choice_options: bool,
    rng: random.Random,
    device: torch.device,
) -> dict[str, Any]:
    pad_id, sep_id, bos_id = model._resolve_special_ids(tokenizer)
    pad_mult = int(model.config.pad_multiple)
    is_causal = bool(
        model.config.sequence == "tree_causal"
        and not model.config.text_config.get("use_bidirectional_attention", False)
    )
    allow_s2q = bool(model.config.allow_state_to_single_q)
    img_size = int(model.config.vision_config.get("image_size", 256))
    n_vis_tokens = (img_size // int(model.config.vision_config.get("patch_size", 32))) ** 2

    # 1. Pre-load & preprocess media per row so we know exact audio frame lengths!
    pixel_tensors: list[torch.Tensor] = []
    img_row_indices: list[int] = []
    audio_items: list[tuple[torch.Tensor, int]] = []
    aud_row_indices: list[int] = []
    aud_token_counts: dict[int, int] = {}

    for b, row in enumerate(rows):
        ip = str(row.get("image_path") or "").strip()
        if ip:
            pixel_tensors.append(preprocess_image_tensor(ip, image_size=img_size))
            img_row_indices.append(b)
        ap = str(row.get("audio_path") or "").strip()
        if ap:
            wav, sr = preprocess_audio_input(ap)
            audio_items.append((wav, sr))
            aud_row_indices.append(b)

    # Compute exact audio embedding token lengths via frontend + adaptive cap logic (without grad)
    if audio_items:
        assert model.audio_frontend is not None and model.audio_encoder is not None
        max_frames = int(model.config.audio_config.get("max_audio_frames", 256))
        for b_idx, (wav, sr) in zip(aud_row_indices, audio_items):
            target_sr = model.audio_frontend.fs
            t_in = wav.numel()
            t_resamp = max(1, int(round(t_in * float(target_sr) / float(sr)))) if sr != target_sr else t_in
            t_pad = max(t_resamp, model.audio_frontend.frame_length)
            n_frames = 1 + (t_pad - model.audio_frontend.frame_length) // model.audio_frontend.frame_shift
            t_lfr = int(math.ceil(n_frames / float(model.audio_frontend.lfr_n)))
            while t_lfr > max_frames:
                t_lfr = (t_lfr + 1) // 2
            aud_token_counts[b_idx] = max(1, t_lfr)

    seqs = []
    q_types_l: list[int] = []
    q_num_l: list[int] = []
    targets_l: list[list[float]] = []

    for b, row in enumerate(rows):
        media_prefix: list[int] = []
        if b in img_row_indices:
            media_prefix.append(int(model.config.vision_start_token_id))
            media_prefix.extend([int(model.config.image_pad_token_id)] * n_vis_tokens)
            media_prefix.append(int(model.config.vision_end_token_id))
        if b in aud_token_counts:
            media_prefix.append(int(model.config.audio_start_token_id))
            media_prefix.extend([int(model.config.audio_pad_token_id)] * aud_token_counts[b])
            media_prefix.append(int(model.config.audio_end_token_id))

        state_str = _clef_render(_clef_parsed_state(row["state"], parse_json_state=True))
        raw_state_ids = list(tokenizer.encode(state_str, add_special_tokens=False))
        q_ids = list(tokenizer.encode(_clef_render(row["question"]), add_special_tokens=False))

        qt = row["question_type"]
        opts_dict = row["options_dict"]
        if qt == "noul":
            pairs = [
                ("true", opts_dict.get("true", "The proposition is true or the answer is yes.")),
                ("false", opts_dict.get("false", "The proposition is false or the answer is no.")),
            ]
            qt_id = TYPE_NOUL
        elif qt == "choice":
            pairs = sorted((str(k), v) for k, v in opts_dict.items())
            if permute_choice_options and len(pairs) > 1:
                pairs = list(pairs)
                rng.shuffle(pairs)
            qt_id = TYPE_CHOICE
        else:
            pairs = [(str(k), v) for k, v in opts_dict.items()]
            qt_id = TYPE_SCORE

        o_ids: list[list[int]] = []
        target_vec: list[float] = []
        gold_key = row["gold_key"]
        for opt_id, desc in pairs:
            sem: dict[str, Any] = {"option_id": str(opt_id)}
            if desc is not None:
                sem["description"] = desc
            o_ids.append(list(tokenizer.encode(_clef_render(sem), add_special_tokens=False)))
            target_vec.append(1.0 if opt_id == gold_key else 0.0)

        seq, _, _ = _build_prefix_tree(
            raw_state_ids,
            [q_ids],
            [o_ids],
            max_seq_len=max_seq_len,
            pad_token_id=pad_id,
            pad_multiple=pad_mult,
            sep_token_id=sep_id,
            media_prefix_ids=media_prefix,
            bos_token_id=bos_id,
        )
        seqs.append(seq)
        q_types_l.append(qt_id)
        q_num_l.append(len(pairs))
        targets_l.append(target_vec)

    bsz = len(seqs)
    max_l = max(s.unpadded_len for s in seqs)
    max_k = max(q_num_l)

    in_ids = np.full((bsz, max_l), pad_id, dtype=np.int64)
    pos_ids = np.zeros((bsz, max_l), dtype=np.int64)
    g_mask = np.zeros((bsz, max_l, max_l), dtype=bool)
    q_tok = np.zeros((bsz, max_l), dtype=bool)
    o_tok = np.zeros((bsz, max_k, max_l), dtype=bool)
    o_val = np.zeros((bsz, max_k), dtype=bool)
    targets = np.zeros((bsz, max_k), dtype=np.float32)

    for b, seq in enumerate(seqs):
        ul = seq.unpadded_len
        in_ids[b, :ul] = seq.input_ids[:ul]
        pos_ids[b, :ul] = seq.logical_pos[:ul]
        g_sub = _build_dense_tree_mask_np(seq, is_causal=is_causal, allow_state_to_single_q=allow_s2q)
        g_mask[b, :ul, :ul] = g_sub[:ul, :ul]
        qs, qe = seq.question_spans[0]
        q_tok[b, qs:qe] = True
        k = q_num_l[b]
        o_val[b, :k] = True
        targets[b, :k] = np.asarray(targets_l[b], dtype=np.float32)
        for oi, (os_, oe_) in enumerate(seq.option_spans[0]):
            o_tok[b, oi, os_:oe_] = True

    batch: dict[str, Any] = {
        "input_ids": torch.from_numpy(in_ids).to(device),
        "pos_ids": torch.from_numpy(pos_ids).to(device),
        "global_mask": torch.from_numpy(g_mask).to(device),
        "q_token_mask": torch.from_numpy(q_tok).to(device),
        "opt_token_masks": torch.from_numpy(o_tok).to(device),
        "opt_valid": torch.from_numpy(o_val).to(device),
        "targets": torch.from_numpy(targets).to(device),
        "q_types": torch.tensor(q_types_l, dtype=torch.long, device=device),
        "q_num_opts": torch.tensor(q_num_l, dtype=torch.long, device=device),
    }
    if pixel_tensors:
        batch["pixel_values"] = torch.stack(pixel_tensors, dim=0).to(device)
        batch["image_row_indices"] = torch.tensor(img_row_indices, dtype=torch.long, device=device)
    if audio_items:
        assert model.audio_frontend is not None
        target_sr = model.audio_frontend.fs
        resampled: list[torch.Tensor] = []
        lens: list[int] = []
        for wav, sr in audio_items:
            w = wav
            if sr != target_sr:
                from testforge.modeling.minimind_o.sensevoice_pure import _resample_1d_pure_torch

                w = _resample_1d_pure_torch(w, sr, target_sr)
            resampled.append(w)
            lens.append(w.numel())
        max_w = max(lens)
        wav_pad = torch.zeros((len(resampled), max_w), dtype=torch.float32)
        for idx, w in enumerate(resampled):
            wav_pad[idx, : w.numel()] = w
        batch["audio_waveforms"] = wav_pad.to(device)
        batch["audio_lengths"] = torch.tensor(lens, dtype=torch.long, device=device)
        batch["audio_sample_rate"] = target_sr
        batch["audio_row_indices"] = torch.tensor(aud_row_indices, dtype=torch.long, device=device)
    return batch


@torch.no_grad()
def _evaluate_val_rows(
    model: MiniMindOmniForDecisions,
    rows: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    batch_size: int,
    max_seq_len: int,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, float]:
    if not rows:
        return {"n": 0.0, "acc": 0.0, "nll": 0.0}
    model.eval()
    rng = random.Random(0)
    total = 0
    correct = 0
    nll_sum = 0.0
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        batch = _collate_mm_batch(
            chunk,
            model,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            permute_choice_options=False,
            rng=rng,
            device=device,
        )
        logits = model.forward_tree_batch(batch, use_bf16_autocast=use_bf16).float()
        opt_valid = batch["opt_valid"]
        targets = batch["targets"]
        masked = logits.masked_fill(~opt_valid, -1e4)
        log_p = torch.log_softmax(masked, dim=-1)
        nll = -(targets * log_p).sum(dim=-1)
        preds = masked.argmax(dim=-1)
        golds = targets.argmax(dim=-1)
        correct += int((preds == golds).sum().item())
        nll_sum += float(nll.sum().item())
        total += len(chunk)
    return {
        "n": float(total),
        "acc": float(correct / max(1, total)),
        "nll": float(nll_sum / max(1, total)),
    }


@torch.no_grad()
def _verify_text_parity_exact(
    model: MiniMindOmniForDecisions,
    text_ckpt_dir: Path,
    *,
    device: torch.device,
    use_bf16: bool,
) -> float:
    from testforge.modeling.decision_model import TypedDecisionModel

    text_model = TypedDecisionModel.from_hf_pretrained(
        text_ckpt_dir, trust_remote_code=False, local_files_only=True
    ).to(device)
    text_model.eval()
    model.eval()

    tok = model.tokenizer
    pad_id, sep_id, bos_id = model._resolve_special_ids(tok)
    state_ids = list(tok.encode("Invoice #418 ($240.00) paid on 2026-11-26 via ACH.", add_special_tokens=False))
    q_ids = list(tok.encode("How was it paid?", add_special_tokens=False))
    o_ids = [
        list(tok.encode('{"description":"ACH transfer","option_id":"ach"}', add_special_tokens=False)),
        list(tok.encode('{"description":"Credit card","option_id":"card"}', add_special_tokens=False)),
    ]
    seq, _, _ = _build_prefix_tree(
        state_ids,
        [q_ids],
        [o_ids],
        max_seq_len=512,
        pad_token_id=pad_id,
        pad_multiple=64,
        sep_token_id=sep_id,
        bos_token_id=bos_id,
    )
    ul = seq.unpadded_len
    is_causal = not bool(model.config.text_config.get("use_bidirectional_attention", False))
    g_sub = _build_dense_tree_mask_np(seq, is_causal=is_causal, allow_state_to_single_q=bool(model.config.allow_state_to_single_q))
    q_tok = np.zeros((1, ul), dtype=bool)
    q_tok[0, seq.question_spans[0][0] : seq.question_spans[0][1]] = True
    o_tok = np.zeros((1, 2, ul), dtype=bool)
    for oi, (os_, oe_) in enumerate(seq.option_spans[0]):
        o_tok[0, oi, os_:oe_] = True
    batch = {
        "input_ids": torch.from_numpy(seq.input_ids[:ul]).unsqueeze(0).to(device),
        "pos_ids": torch.from_numpy(seq.logical_pos[:ul]).unsqueeze(0).to(device),
        "global_mask": torch.from_numpy(g_sub[:ul, :ul]).unsqueeze(0).to(device),
        "q_token_mask": torch.from_numpy(q_tok).to(device),
        "opt_token_masks": torch.from_numpy(o_tok).to(device),
        "opt_valid": torch.ones((1, 2), dtype=torch.bool, device=device),
        "q_types": torch.tensor([TYPE_CHOICE], dtype=torch.long, device=device),
        "q_num_opts": torch.tensor([2], dtype=torch.long, device=device),
    }
    ref_lg = text_model.forward_tree_batch(batch, use_bf16_autocast=use_bf16).float()
    mm_lg = model.forward_tree_batch(batch, use_bf16_autocast=use_bf16).float()
    max_diff = float((ref_lg - mm_lg).abs().max().item())
    del text_model
    return max_diff


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Joint multimodal training for MiniMindOmniForDecisions.")
    parser.add_argument("--text-ckpt-dir", required=True)
    parser.add_argument("--minimind-3o-dir", required=True)
    parser.add_argument("--siglip-dir", required=True)
    parser.add_argument("--sensevoice-dir", required=True)
    parser.add_argument("--audio-train-parquet", nargs="*", default=[])
    parser.add_argument("--vision-train-parquet", nargs="*", default=[])
    parser.add_argument("--av-train-parquet", nargs="*", default=[])
    parser.add_argument("--audio-val-parquet", nargs="*", default=[])
    parser.add_argument("--vision-val-parquet", nargs="*", default=[])
    parser.add_argument("--av-val-parquet", nargs="*", default=[])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--freeze-projectors", action="store_true")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--max-audio-frames", type=int, default=256)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lora-lr", type=float, default=2.0e-4)
    parser.add_argument("--proj-lr", type=float, default=1.0e-4)
    parser.add_argument("--scale-lr", type=float, default=5.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--w-rps", type=float, default=0.50)
    parser.add_argument("--w-brier", type=float, default=0.0)
    parser.add_argument("--no-permute-choice-options", action="store_true")
    parser.add_argument("--audio-weight", type=float, default=1.0)
    parser.add_argument("--vision-weight", type=float, default=1.0)
    parser.add_argument("--av-weight", type=float, default=0.6)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--max-val-rows", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--export-hf-dir", default="")
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    telem_path = out_dir / "telemetry.jsonl"

    def _emit(rec: dict[str, Any]) -> None:
        rec["ts"] = time.time()
        with telem_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(not args.no_bf16 and device.type == "cuda")
    permute_choice = not bool(args.no_permute_choice_options)

    model = MiniMindOmniForDecisions.from_text_champion(
        args.text_ckpt_dir,
        args.minimind_3o_dir,
        args.siglip_dir,
        args.sensevoice_dir,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        max_audio_frames=args.max_audio_frames,
        torch_dtype=torch.float32,
    ).to(device)
    model.freeze_for_multimodal_training(freeze_projectors=args.freeze_projectors)
    if args.gradient_checkpointing:
        model.enable_gradient_checkpointing(True)

    # Verify exact 0.0 text parity before training
    text_diff_start = _verify_text_parity_exact(
        model, Path(args.text_ckpt_dir), device=device, use_bf16=use_bf16
    )
    if text_diff_start != 0.0:
        raise RuntimeError(f"Expected 0.0 text parity at startup, got max_abs_diff={text_diff_start}")

    audio_train = _load_mm_parquet_rows(args.audio_train_parquet, modality_tag="audio", seed=args.seed)
    vision_train = _load_mm_parquet_rows(args.vision_train_parquet, modality_tag="vision", seed=args.seed)
    av_train = _load_mm_parquet_rows(args.av_train_parquet, modality_tag="av", seed=args.seed)

    pools: list[tuple[str, list[dict[str, Any]], float]] = []
    if audio_train:
        pools.append(("audio", audio_train, float(args.audio_weight)))
    if vision_train:
        pools.append(("vision", vision_train, float(args.vision_weight)))
    if av_train:
        pools.append(("av", av_train, float(args.av_weight)))
    if not pools:
        raise ValueError("At least one of --audio-train-parquet, --vision-train-parquet, --av-train-parquet must be non-empty.")

    audio_val = _load_mm_parquet_rows(args.audio_val_parquet, modality_tag="audio", max_rows=args.max_val_rows, seed=args.seed)
    vision_val = _load_mm_parquet_rows(args.vision_val_parquet, modality_tag="vision", max_rows=args.max_val_rows, seed=args.seed)
    av_val = _load_mm_parquet_rows(args.av_val_parquet, modality_tag="av", max_rows=args.max_val_rows, seed=args.seed)

    param_groups = _build_adamw_param_groups(
        model,
        lora_lr=args.lora_lr,
        proj_lr=args.proj_lr,
        scale_lr=args.scale_lr,
        weight_decay=args.weight_decay,
    )
    base_lrs = [float(g["lr"]) for g in param_groups]
    optimizer = torch.optim.AdamW(
        [{k: v for k, v in g.items() if k != "param_names"} for g in param_groups],
        betas=(0.9, 0.98),
        eps=1e-6,
        fused=(device.type == "cuda"),
    )
    ema = _TrainableEMA(model, decay=args.ema_decay)

    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_count = sum(p.numel() for p in model.parameters())
    _emit(
        {
            "event": "start",
            "device": str(device),
            "use_bf16": use_bf16,
            "freeze_projectors": bool(args.freeze_projectors),
            "trainable_params": trainable_count,
            "total_params": total_count,
            "train_counts": {k: len(v) for k, v, _ in pools},
            "val_counts": {"audio": len(audio_val), "vision": len(vision_val), "av": len(av_val)},
            "text_max_abs_diff_start": text_diff_start,
        }
    )

    rng = random.Random(args.seed)
    pool_names = [p[0] for p in pools]
    pool_data = {p[0]: p[1] for p in pools}
    pool_weights = [p[2] for p in pools]
    pool_cursors = {name: 0 for name in pool_names}
    for name in pool_names:
        rng.shuffle(pool_data[name])

    def _next_batch_for(mod_name: str) -> list[dict[str, Any]]:
        data = pool_data[mod_name]
        cur = pool_cursors[mod_name]
        if cur + args.batch_size > len(data):
            rng.shuffle(data)
            cur = 0
        out = data[cur : cur + args.batch_size]
        pool_cursors[mod_name] = cur + len(out)
        return out

    best_val_nll = float("inf")
    best_ema_dir = out_dir / "best_ema"
    final_ema_dir = out_dir / "final_ema"
    running_loss = 0.0
    running_n = 0
    t0 = time.perf_counter()

    def _save_ckpt(dst_dir: Path) -> None:
        tmp = dst_dir.parent / f".{dst_dir.name}.tmp"
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        export_hf_bundle(
            model,
            tmp,
            tokenizer=model.tokenizer,
            tokenizer_src_dir=args.text_ckpt_dir,
            model_name=dst_dir.name,
            backbone_id=str(args.text_ckpt_dir),
        )
        if dst_dir.exists():
            shutil.rmtree(dst_dir, ignore_errors=True)
        tmp.rename(dst_dir)

    for step in range(1, args.max_steps + 1):
        model.train()
        mult = wsd_lr_multiplier(
            step - 1,
            args.max_steps,
            warmup_frac=0.03,
            stable_frac=0.77,
            cooldown_profile="1-sqrt",
        )
        for gi, grp in enumerate(optimizer.param_groups):
            grp["lr"] = base_lrs[gi] * mult

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for acc_i in range(args.grad_accum):
            if len(pools) > 1 and acc_i < len(pools):
                mod_name = pool_names[(step + acc_i) % len(pools)]
            else:
                mod_name = rng.choices(pool_names, weights=pool_weights, k=1)[0]
            rows_mb = _next_batch_for(mod_name)
            batch = _collate_mm_batch(
                rows_mb,
                model,
                tokenizer=model.tokenizer,
                max_seq_len=args.max_seq_len,
                permute_choice_options=permute_choice,
                rng=rng,
                device=device,
            )
            logits = model.forward_tree_batch(batch, use_bf16_autocast=use_bf16)
            loss_sum, _ = typed_proper_scoring_loss(
                logits,
                batch["targets"],
                batch["opt_valid"],
                batch["q_types"],
                batch["q_num_opts"],
                w_rps=args.w_rps,
                w_brier=args.w_brier,
                reduction="sum",
            )
            loss = loss_sum / float(max(1, batch["q_types"].numel() * args.grad_accum))
            loss.backward()
            step_loss += float(loss.detach().item())

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=args.grad_clip,
            ).item()
        )
        optimizer.step()
        ema.update(model)

        running_loss += step_loss
        running_n += 1

        if step % args.log_every == 0 or step == 1:
            avg_loss = running_loss / max(1, running_n)
            elapsed = time.perf_counter() - t0
            _emit(
                {
                    "event": "step",
                    "step": step,
                    "loss": round(avg_loss, 6),
                    "grad_norm": round(grad_norm, 4),
                    "lr_mult": round(mult, 6),
                    "steps_per_s": round(step / max(elapsed, 1e-6), 3),
                }
            )
            print(
                f"[step {step:5d}/{args.max_steps}] loss={avg_loss:.4f} grad_norm={grad_norm:.3f} lr_mult={mult:.4f}",
                flush=True,
            )
            running_loss = 0.0
            running_n = 0

        if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.max_steps):
            with ema.apply_to(model):
                ev_a = _evaluate_val_rows(
                    model, audio_val, tokenizer=model.tokenizer, batch_size=args.batch_size * 2,
                    max_seq_len=args.max_seq_len, device=device, use_bf16=use_bf16,
                )
                ev_v = _evaluate_val_rows(
                    model, vision_val, tokenizer=model.tokenizer, batch_size=args.batch_size * 2,
                    max_seq_len=args.max_seq_len, device=device, use_bf16=use_bf16,
                )
                ev_av = _evaluate_val_rows(
                    model, av_val, tokenizer=model.tokenizer, batch_size=args.batch_size * 2,
                    max_seq_len=args.max_seq_len, device=device, use_bf16=use_bf16,
                )
                active_nlls = [m["nll"] for m in (ev_a, ev_v, ev_av) if m["n"] > 0]
                mean_nll = sum(active_nlls) / max(1, len(active_nlls))
                _emit(
                    {
                        "event": "eval",
                        "step": step,
                        "mean_val_nll": round(mean_nll, 6),
                        "audio_val": ev_a,
                        "vision_val": ev_v,
                        "av_val": ev_av,
                    }
                )
                print(
                    f"[eval step {step}] mean_nll={mean_nll:.4f} audio={ev_a['acc']:.3f} vision={ev_v['acc']:.3f} av={ev_av['acc']:.3f}",
                    flush=True,
                )
                if active_nlls and mean_nll < best_val_nll:
                    best_val_nll = mean_nll
                    _save_ckpt(best_ema_dir)

    with ema.apply_to(model):
        _save_ckpt(final_ema_dir)
        text_diff_end = _verify_text_parity_exact(
            model, Path(args.text_ckpt_dir), device=device, use_bf16=use_bf16
        )
        if text_diff_end != 0.0:
            raise RuntimeError(f"Post-training text parity violated! max_abs_diff={text_diff_end}")
        if args.export_hf_dir:
            export_hf_bundle(
                model,
                args.export_hf_dir,
                tokenizer=model.tokenizer,
                tokenizer_src_dir=args.text_ckpt_dir,
                model_name=Path(args.export_hf_dir).name,
                backbone_id=str(args.text_ckpt_dir),
            )

    summary = {
        "best_val_nll": best_val_nll,
        "text_max_abs_diff_start": text_diff_start,
        "text_max_abs_diff_end": text_diff_end,
        "freeze_projectors": bool(args.freeze_projectors),
        "trainable_params": trainable_count,
        "total_params": total_count,
        "best_ema_dir": str(best_ema_dir if best_ema_dir.exists() else final_ema_dir),
        "final_ema_dir": str(final_ema_dir),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _emit({"event": "done", **summary})
    print(f"Training complete. text_max_abs_diff_end={text_diff_end:.6f}", flush=True)


if __name__ == "__main__":
    main()
