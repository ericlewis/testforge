#!/usr/bin/env python3
"""Comprehensive Multimodal Evaluation & Modality-Specific Calibration for `MiniMindOmniForDecisions`.

Computes:
  1. Exact Text Parity (`max_abs_logit_diff == 0.0` vs text champion).
  2. Audio 7-benchmark breakdown (`omni_eval.parquet`) + zero-shot `audiodecisionbench_v0.parquet`.
  3. Zero-Shortcut Vision (`vl_eval.parquet`: Real Image vs Blank Image).
  4. Joint Image+Audio 3-way ablation (`av_eval.parquet`: RealImg+RealAud vs BlankImg+RealAud vs RealImg+SilAud).
  5. Separate 6-param `LogCardinalityTemperatureCalibrator` fitting on disjoint `*_cal.parquet` splits
     (`vision_cal`, `audio_cal`, `omni_cal`).
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from testforge.calibration.calibrator import LogCardinalityTemperatureCalibrator
from testforge.calibration.metrics import evaluate_predictions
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


def _load_eval_rows(paths: Sequence[str | Path], *, max_rows: int | None = None, seed: int = 42) -> list[dict[str, Any]]:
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
        for i in range(table.num_rows):
            qt_raw = str(cols["question_type"][i]).strip().lower()
            qt = "noul" if qt_raw == "verify" else qt_raw
            if qt not in ("choice", "noul", "score"):
                continue
            opts_raw = cols["options_json"][i]
            opts_dict = json.loads(opts_raw) if isinstance(opts_raw, str) else dict(opts_raw)
            gold_key = str(cols["gold_key"][i])
            if gold_key not in opts_dict or len(opts_dict) < 2:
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
                }
            )
    if max_rows is not None and len(rows) > max_rows:
        rng = random.Random(seed)
        rng.shuffle(rows)
        rows = rows[:max_rows]
    return rows


@torch.no_grad()
def _score_rows_raw(
    model: MiniMindOmniForDecisions,
    rows: Sequence[Mapping[str, Any]],
    *,
    blank_image: bool = False,
    silent_audio: bool = False,
    blank_fill: int = 128,
    batch_size: int = 16,
    max_seq_len: int = 2048,
    device: torch.device,
) -> tuple[list[list[float]], list[list[float]], list[int]]:
    """Returns `(raw_logits_list, target_probs_list, q_types_list)` in row order."""
    if not rows:
        return [], [], []
    model.eval()
    tok = model.tokenizer
    pad_id, sep_id, bos_id = model._resolve_special_ids(tok)
    pad_mult = int(model.config.pad_multiple)
    is_causal = bool(
        model.config.sequence == "tree_causal"
        and not model.config.text_config.get("use_bidirectional_attention", False)
    )
    allow_s2q = bool(model.config.allow_state_to_single_q)
    img_size = int(model.config.vision_config.get("image_size", 256))
    use_bf16 = device.type == "cuda"

    all_logits: list[list[float]] = []
    all_targets: list[list[float]] = []
    all_qtypes: list[int] = []

    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        vis_rows: list[list[torch.Tensor] | None] = [None] * len(chunk)
        aud_rows: list[list[torch.Tensor] | None] = [None] * len(chunk)

        img_tensors: list[torch.Tensor] = []
        img_b_idxs: list[int] = []
        aud_inputs: list[tuple[torch.Tensor, int]] = []
        aud_b_idxs: list[int] = []

        for b, r in enumerate(chunk):
            if str(r.get("image_path") or "").strip():
                if blank_image:
                    blank_arr = np.full((img_size, img_size, 3), int(blank_fill), dtype=np.uint8)
                    img_tensors.append(preprocess_image_tensor(blank_arr, image_size=img_size))
                else:
                    img_tensors.append(preprocess_image_tensor(r["image_path"], image_size=img_size))
                img_b_idxs.append(b)
            if str(r.get("audio_path") or "").strip():
                if silent_audio:
                    dur = max(0.25, float(r.get("duration_s") or 1.0))
                    aud_inputs.append((torch.zeros(int(round(dur * 16000)), dtype=torch.float32), 16000))
                else:
                    aud_inputs.append(preprocess_audio_input(r["audio_path"]))
                aud_b_idxs.append(b)

        if img_tensors:
            vis_emb = model.encode_vision_pixels(torch.stack(img_tensors, dim=0).to(device))
            for idx_i, b in enumerate(img_b_idxs):
                vis_rows[b] = [vis_emb[idx_i]]
        if aud_inputs:
            aud_embs = model.encode_audio_waveforms(aud_inputs)
            for idx_a, b in enumerate(aud_b_idxs):
                aud_rows[b] = [aud_embs[idx_a]]

        seqs = []
        q_types_l: list[int] = []
        q_num_l: list[int] = []
        targets_l: list[list[float]] = []
        for b, r in enumerate(chunk):
            media_prefix: list[int] = []
            if vis_rows[b] is not None:
                media_prefix.append(int(model.config.vision_start_token_id))
                media_prefix.extend([int(model.config.image_pad_token_id)] * vis_rows[b][0].size(0))
                media_prefix.append(int(model.config.vision_end_token_id))
            if aud_rows[b] is not None:
                media_prefix.append(int(model.config.audio_start_token_id))
                media_prefix.extend([int(model.config.audio_pad_token_id)] * aud_rows[b][0].size(0))
                media_prefix.append(int(model.config.audio_end_token_id))

            state_str = _clef_render(_clef_parsed_state(r["state"], parse_json_state=True))
            raw_state_ids = list(tok.encode(state_str, add_special_tokens=False))
            q_ids = list(tok.encode(_clef_render(r["question"]), add_special_tokens=False))
            qt = r["question_type"]
            opts_dict = r["options_dict"]
            if qt == "noul":
                pairs = [
                    ("true", opts_dict.get("true", "The proposition is true or the answer is yes.")),
                    ("false", opts_dict.get("false", "The proposition is false or the answer is no.")),
                ]
                qt_id = TYPE_NOUL
            elif qt == "choice":
                pairs = sorted((str(k), v) for k, v in opts_dict.items())
                qt_id = TYPE_CHOICE
            else:
                pairs = [(str(k), v) for k, v in opts_dict.items()]
                qt_id = TYPE_SCORE

            o_ids = []
            tvec = []
            for ok, ov in pairs:
                sem = {"option_id": str(ok)}
                if ov is not None:
                    sem["description"] = ov
                o_ids.append(list(tok.encode(_clef_render(sem), add_special_tokens=False)))
                tvec.append(1.0 if ok == r["gold_key"] else 0.0)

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
            targets_l.append(tvec)

        bsz = len(seqs)
        max_l = max(s.unpadded_len for s in seqs)
        max_k = max(q_num_l)
        in_ids = np.full((bsz, max_l), pad_id, dtype=np.int64)
        pos_ids = np.zeros((bsz, max_l), dtype=np.int64)
        g_mask = np.zeros((bsz, max_l, max_l), dtype=bool)
        q_tok = np.zeros((bsz, max_l), dtype=bool)
        o_tok = np.zeros((bsz, max_k, max_l), dtype=bool)
        o_val = np.zeros((bsz, max_k), dtype=bool)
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
            for oi, (os_, oe_) in enumerate(seq.option_spans[0]):
                o_tok[b, oi, os_:oe_] = True

        batch = {
            "input_ids": torch.from_numpy(in_ids).to(device),
            "pos_ids": torch.from_numpy(pos_ids).to(device),
            "global_mask": torch.from_numpy(g_mask).to(device),
            "q_token_mask": torch.from_numpy(q_tok).to(device),
            "opt_token_masks": torch.from_numpy(o_tok).to(device),
            "opt_valid": torch.from_numpy(o_val).to(device),
            "q_types": torch.tensor(q_types_l, dtype=torch.long, device=device),
            "q_num_opts": torch.tensor(q_num_l, dtype=torch.long, device=device),
        }
        raw_map, raw_last = model._run_backbone(
            batch["input_ids"],
            batch["pos_ids"],
            batch["global_mask"],
            vis_embeds_per_row=(vis_rows if any(v is not None for v in vis_rows) else None),
            aud_embeds_per_row=(aud_rows if any(a is not None for a in aud_rows) else None),
            use_bf16_autocast=use_bf16,
        )
        h_q, _ = model._mix_hidden(raw_map, raw_last, batch["q_types"], None, bsz)
        lg_batch = model._score_batch_hidden(h_q, batch).float().cpu()

        for b in range(bsz):
            k = q_num_l[b]
            all_logits.append(lg_batch[b, :k].tolist())
            all_targets.append(targets_l[b])
            all_qtypes.append(q_types_l[b])

    return all_logits, all_targets, all_qtypes


def _summarize_metrics(
    rows: Sequence[Mapping[str, Any]],
    logits_list: Sequence[Sequence[float]],
    targets_list: Sequence[Sequence[float]],
    qtypes_list: Sequence[int],
    calibrator: LogCardinalityTemperatureCalibrator | None = None,
) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    probs_list: list[list[float]] = []
    for lg, qt in zip(logits_list, qtypes_list):
        if calibrator is not None:
            p = calibrator.calibrate_probs(lg, qt).tolist()
        else:
            arr = np.asarray(lg, dtype=np.float64)
            arr = arr - np.max(arr)
            ex = np.exp(arr)
            p = (ex / np.sum(ex)).tolist()
        probs_list.append(p)

    overall = evaluate_predictions(probs_list, targets_list, qtypes_list)
    by_bench: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_bench[str(r.get("benchmark") or r.get("source") or "unknown")].append(i)
    bench_metrics: dict[str, Any] = {}
    for bname in sorted(by_bench):
        idxs = by_bench[bname]
        bench_metrics[bname] = evaluate_predictions(
            [probs_list[i] for i in idxs],
            [targets_list[i] for i in idxs],
            [qtypes_list[i] for i in idxs],
        )
    return {"overall": overall, "by_benchmark": bench_metrics}


@torch.no_grad()
def _check_text_parity(
    model: MiniMindOmniForDecisions,
    text_ckpt_dir: Path,
    device: torch.device,
) -> float:
    from testforge.modeling.decision_model import TypedDecisionModel

    text_model = TypedDecisionModel.from_hf_pretrained(
        text_ckpt_dir, trust_remote_code=False, local_files_only=True
    ).to(device)
    text_model.eval()
    model.eval()
    tok = model.tokenizer
    pad_id, sep_id, bos_id = model._resolve_special_ids(tok)
    use_bf16 = device.type == "cuda"
    is_causal = not bool(model.config.text_config.get("use_bidirectional_attention", False))

    probes = [
        ("Invoice #418 ($240.00) paid via ACH.", "How was it paid?", ["ach", "card", "wire"]),
        ("System alert: CPU 98%, disk full.", "Is the system healthy?", ["true", "false"]),
    ]
    max_diff = 0.0
    for st, q_txt, opts in probes:
        s_ids = list(tok.encode(st, add_special_tokens=False))
        q_ids = list(tok.encode(q_txt, add_special_tokens=False))
        o_ids = [list(tok.encode(_clef_render({"option_id": o, "description": o}), add_special_tokens=False)) for o in opts]
        seq, _, _ = _build_prefix_tree(
            s_ids, [q_ids], [o_ids], max_seq_len=512, pad_token_id=pad_id, pad_multiple=64,
            sep_token_id=sep_id, bos_token_id=bos_id,
        )
        ul = seq.unpadded_len
        g_sub = _build_dense_tree_mask_np(seq, is_causal=is_causal, allow_state_to_single_q=bool(model.config.allow_state_to_single_q))
        q_tok = np.zeros((1, ul), dtype=bool)
        q_tok[0, seq.question_spans[0][0] : seq.question_spans[0][1]] = True
        o_tok = np.zeros((1, len(opts), ul), dtype=bool)
        for oi, (os_, oe_) in enumerate(seq.option_spans[0]):
            o_tok[0, oi, os_:oe_] = True
        qt_id = TYPE_NOUL if opts == ["true", "false"] else TYPE_CHOICE
        batch = {
            "input_ids": torch.from_numpy(seq.input_ids[:ul]).unsqueeze(0).to(device),
            "pos_ids": torch.from_numpy(seq.logical_pos[:ul]).unsqueeze(0).to(device),
            "global_mask": torch.from_numpy(g_sub[:ul, :ul]).unsqueeze(0).to(device),
            "q_token_mask": torch.from_numpy(q_tok).to(device),
            "opt_token_masks": torch.from_numpy(o_tok).to(device),
            "opt_valid": torch.ones((1, len(opts)), dtype=torch.bool, device=device),
            "q_types": torch.tensor([qt_id], dtype=torch.long, device=device),
            "q_num_opts": torch.tensor([len(opts)], dtype=torch.long, device=device),
        }
        ref_lg = text_model.forward_tree_batch(batch, use_bf16_autocast=use_bf16).float()
        mm_lg = model.forward_tree_batch(batch, use_bf16_autocast=use_bf16).float()
        max_diff = max(max_diff, float((ref_lg - mm_lg).abs().max().item()))
    del text_model
    return max_diff


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate & calibrate MiniMindOmniForDecisions.")
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--text-ckpt-dir", default="")
    parser.add_argument("--omni-eval-parquet", nargs="*", default=[])
    parser.add_argument("--audiodecisionbench-parquet", nargs="*", default=[])
    parser.add_argument("--vl-eval-parquet", nargs="*", default=[])
    parser.add_argument("--av-eval-parquet", nargs="*", default=[])
    parser.add_argument("--omni-cal-parquet", nargs="*", default=[])
    parser.add_argument("--vl-cal-parquet", nargs="*", default=[])
    parser.add_argument("--av-cal-parquet", nargs="*", default=[])
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--save-calibrated-dir", default="")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--blank-fill", type=int, default=128)
    args = parser.parse_args(argv)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = MiniMindOmniForDecisions.from_pretrained(args.ckpt_dir, trust_remote_code=False).to(device).eval()
    max_r = args.max_rows if args.max_rows > 0 else None

    report: dict[str, Any] = {"ckpt_dir": str(args.ckpt_dir), "device": str(device)}

    if args.text_ckpt_dir:
        report["text_max_abs_logit_diff"] = _check_text_parity(model, Path(args.text_ckpt_dir), device)

    # Fit separate modality calibrators on disjoint *_cal.parquet splits
    def _fit_cal(paths: Sequence[str], name: str) -> LogCardinalityTemperatureCalibrator | None:
        if not paths:
            return None
        cal_rows = _load_eval_rows(paths, max_rows=max_r)
        if not cal_rows:
            return None
        lg, tg, qt = _score_rows_raw(model, cal_rows, batch_size=args.batch_size, max_seq_len=args.max_seq_len, device=device)
        cal = LogCardinalityTemperatureCalibrator()
        fit_summary = cal.fit(lg, tg, qt)
        report[f"{name}_cal_fit"] = fit_summary
        return cal

    aud_cal = _fit_cal(args.omni_cal_parquet, "audio")
    if aud_cal is not None:
        model.config.audio_cal_a = aud_cal.a.tolist()
        model.config.audio_cal_b = aud_cal.b.tolist()
    else:
        aud_cal = LogCardinalityTemperatureCalibrator(model.config.audio_cal_a, model.config.audio_cal_b)

    vis_cal = _fit_cal(args.vl_cal_parquet, "vision")
    if vis_cal is not None:
        model.config.vision_cal_a = vis_cal.a.tolist()
        model.config.vision_cal_b = vis_cal.b.tolist()
    else:
        vis_cal = LogCardinalityTemperatureCalibrator(model.config.vision_cal_a, model.config.vision_cal_b)

    omni_cal = _fit_cal(args.av_cal_parquet, "omni")
    if omni_cal is not None:
        model.config.omni_cal_a = omni_cal.a.tolist()
        model.config.omni_cal_b = omni_cal.b.tolist()
    else:
        omni_cal = LogCardinalityTemperatureCalibrator(model.config.omni_cal_a, model.config.omni_cal_b)

    # 1. Audio 7-benchmark eval
    if args.omni_eval_parquet:
        rows = _load_eval_rows(args.omni_eval_parquet, max_rows=max_r)
        lg, tg, qt = _score_rows_raw(model, rows, batch_size=args.batch_size, max_seq_len=args.max_seq_len, device=device)
        report["audio_eval_raw"] = _summarize_metrics(rows, lg, tg, qt, calibrator=None)
        report["audio_eval_cal"] = _summarize_metrics(rows, lg, tg, qt, calibrator=aud_cal)

    # 2. Zero-shot AudioDecisionBench-v0
    if args.audiodecisionbench_parquet:
        rows = _load_eval_rows(args.audiodecisionbench_parquet, max_rows=max_r)
        lg, tg, qt = _score_rows_raw(model, rows, batch_size=args.batch_size, max_seq_len=args.max_seq_len, device=device)
        report["audiodecisionbench_raw"] = _summarize_metrics(rows, lg, tg, qt, calibrator=None)
        report["audiodecisionbench_cal"] = _summarize_metrics(rows, lg, tg, qt, calibrator=aud_cal)

    # 3. Zero-Shortcut Vision (Real vs Blank Image)
    if args.vl_eval_parquet:
        rows = _load_eval_rows(args.vl_eval_parquet, max_rows=max_r)
        lg_real, tg, qt = _score_rows_raw(model, rows, blank_image=False, batch_size=args.batch_size, max_seq_len=args.max_seq_len, device=device)
        lg_blank, _, _ = _score_rows_raw(model, rows, blank_image=True, blank_fill=args.blank_fill, batch_size=args.batch_size, max_seq_len=args.max_seq_len, device=device)
        m_real = _summarize_metrics(rows, lg_real, tg, qt, calibrator=vis_cal)
        m_blank = _summarize_metrics(rows, lg_blank, tg, qt, calibrator=vis_cal)
        report["vision_eval"] = {
            "real_cal": m_real,
            "blank_cal": m_blank,
            "real_minus_blank_acc": round(float(m_real["overall"]["accuracy"] - m_blank["overall"]["accuracy"]), 6),
        }

    # 4. Joint Image+Audio 3-way ablation
    if args.av_eval_parquet:
        rows = _load_eval_rows(args.av_eval_parquet, max_rows=max_r)
        lg_rr, tg, qt = _score_rows_raw(model, rows, blank_image=False, silent_audio=False, batch_size=args.batch_size, max_seq_len=args.max_seq_len, device=device)
        lg_br, _, _ = _score_rows_raw(model, rows, blank_image=True, silent_audio=False, blank_fill=args.blank_fill, batch_size=args.batch_size, max_seq_len=args.max_seq_len, device=device)
        lg_rs, _, _ = _score_rows_raw(model, rows, blank_image=False, silent_audio=True, batch_size=args.batch_size, max_seq_len=args.max_seq_len, device=device)
        m_rr = _summarize_metrics(rows, lg_rr, tg, qt, calibrator=omni_cal)
        m_br = _summarize_metrics(rows, lg_br, tg, qt, calibrator=omni_cal)
        m_rs = _summarize_metrics(rows, lg_rs, tg, qt, calibrator=omni_cal)
        report["av_eval_ablation"] = {
            "real_img_real_aud": m_rr,
            "blank_img_real_aud": m_br,
            "real_img_sil_aud": m_rs,
            "vision_lift_acc": round(float(m_rr["overall"]["accuracy"] - m_br["overall"]["accuracy"]), 6),
            "audio_lift_acc": round(float(m_rr["overall"]["accuracy"] - m_rs["overall"]["accuracy"]), 6),
        }

    if args.save_calibrated_dir:
        export_hf_bundle(
            model,
            args.save_calibrated_dir,
            tokenizer=model.tokenizer,
            tokenizer_src_dir=args.ckpt_dir,
            model_name=Path(args.save_calibrated_dir).name,
        )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved multimodal eval report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
