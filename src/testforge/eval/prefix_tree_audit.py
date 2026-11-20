"""Prefix-Tree Shared Logical RoPE Empirical Audit vs. Flat Bidirectional Packing.

Empirically measures on a live TypedDecisionModel checkpoint:
  1. Multi-question grouping parity (`single` vs. `grouped`), throughput (questions/s),
     and peak CUDA memory (MB) across Prefix-Tree vs. Flat Bidirectional.
  2. Sibling-question order invariance (`[q0, q1]` vs. `[q1, q0]`).
  3. Option-order rotation invariance (`choice` options cyclically rotated).
  4. Single-question `allow_state_to_single_q=False` vs. `True` vs. Flat Bidirectional
     held-out accuracy & calibration tradeoff (if `--val-parquet` is given).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from testforge.calibration.metrics import evaluate_predictions
from testforge.core.rendering import render_option_compact, render_question_compact, render_state_field_lines
from testforge.core.types import DecisionQuestion, softmax_np
from testforge.modeling.sequence import BLOCK_PAD, PackedTreeSequence, build_prefix_tree_sequence
from testforge.schemalab.workflow_generator import generate_workflows

try:
    import torch

    from testforge.modeling.decision_model import TypedDecisionModel
    from testforge.training.train_from_scratch import load_tern_parquet_examples

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


if _HAS_TORCH:

    def _build_flat_seq_and_masks(
        state_ids: Sequence[int],
        q_ids_list: Sequence[Sequence[int]],
        o_ids_nested: Sequence[Sequence[Sequence[int]]],
        *,
        pad_id: int,
        sep_id: int | None,
        max_seq_len: int,
        device: torch.device,
    ) -> tuple[PackedTreeSequence, torch.Tensor, torch.Tensor]:
        """
        Builds flat bidirectional linear-RoPE sequence using physical sequence positions
        `0..unpadded-1` and full bidirectional non-pad attention masks.
        """
        base = build_prefix_tree_sequence(
            state_ids=state_ids,
            question_ids_list=q_ids_list,
            option_ids_nested=o_ids_nested,
            max_seq_len=max_seq_len,
            pad_token_id=pad_id,
            pad_multiple=64,
            sep_token_id=sep_id,
        )
        # Replace shared logical RoPE with monotonic physical positions 0..unpadded-1
        phys_pos = base.logical_pos.copy()
        phys_pos[: base.unpadded_len] = np.arange(base.unpadded_len, dtype=np.int64)
        flat_seq = PackedTreeSequence(
            input_ids=base.input_ids,
            logical_pos=phys_pos,
            block_kind=base.block_kind,
            qix=base.qix,
            oix=base.oix,
            doc_id=base.doc_id,
            question_spans=base.question_spans,
            option_spans=base.option_spans,
            unpadded_len=base.unpadded_len,
        )
        valid = torch.as_tensor(flat_seq.block_kind != BLOCK_PAD, dtype=torch.bool, device=device)
        full_mask = (valid[:, None] & valid[None, :]).unsqueeze(0)  # [1, L, L]
        return flat_seq, full_mask, full_mask

    def _sync_reset_peak(device: torch.device) -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

    def _sync_peak_mb(device: torch.device) -> float:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            return round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        return 0.0

    @torch.no_grad()
    def _run_timed_mode(
        model: TypedDecisionModel,
        encoded_cases: Sequence[tuple[list[int], list[list[int]], list[list[list[int]]], list[DecisionQuestion]]],
        *,
        mode: str,
        reverse_q: bool,
        pad_id: int,
        sep_id: int | None,
        max_seq_len: int,
        device: torch.device,
    ) -> dict[str, Any]:
        probs_out: list[np.ndarray] = []
        preds_out: list[int] = []
        gold_out: list[int] = []

        _sync_reset_peak(device)
        t0 = time.perf_counter()

        for s_ids, q_ids_list, o_ids_nested, qs in encoded_cases:
            order = [1, 0] if (reverse_q and len(qs) == 2) else list(range(len(qs)))
            q_ids_ord = [q_ids_list[i] for i in order]
            o_ids_ord = [o_ids_nested[i] for i in order]
            qs_ord = [qs[i] for i in order]

            if mode == "single_tree":
                per_q_probs: list[np.ndarray] = []
                per_q_pred: list[int] = []
                for q_i, o_i, q_obj in zip(q_ids_ord, o_ids_ord, qs_ord):
                    seq = build_prefix_tree_sequence(
                        s_ids, [q_i], [o_i], max_seq_len=max_seq_len, pad_token_id=pad_id, pad_multiple=64, sep_token_id=sep_id
                    )
                    logits = model.score_tree_sequence(seq, [q_obj.type_id], device=device)[0]
                    z = logits.cpu().float().numpy()
                    per_q_probs.append(softmax_np(z))
                    per_q_pred.append(int(np.argmax(z)))
            elif mode == "grouped_tree":
                seq = build_prefix_tree_sequence(
                    s_ids, q_ids_ord, o_ids_ord, max_seq_len=max_seq_len, pad_token_id=pad_id, pad_multiple=64, sep_token_id=sep_id
                )
                logits_list = model.score_tree_sequence(seq, [q.type_id for q in qs_ord], device=device)
                per_q_probs = [softmax_np(z.cpu().float().numpy()) for z in logits_list]
                per_q_pred = [int(np.argmax(p)) for p in per_q_probs]
            elif mode == "grouped_flat":
                seq, gm, lm = _build_flat_seq_and_masks(
                    s_ids, q_ids_ord, o_ids_ord, pad_id=pad_id, sep_id=sep_id, max_seq_len=max_seq_len, device=device
                )
                logits_list = model.score_tree_sequence(
                    seq, [q.type_id for q in qs_ord], device=device, global_bool_mask=gm, local_bool_mask=lm
                )
                per_q_probs = [softmax_np(z.cpu().float().numpy()) for z in logits_list]
                per_q_pred = [int(np.argmax(p)) for p in per_q_probs]
            else:
                raise ValueError(f"Unknown mode: {mode}")

            # Unpermute back to canonical [q0, q1] ordering so we compare apples to apples
            for i in range(len(order)):
                orig_i = order.index(i)
                probs_out.append(per_q_probs[orig_i])
                preds_out.append(per_q_pred[orig_i])
            gold_out.extend(
                q.gold_index if q.gold_index is not None else int(np.argmax(q.target_probs))
                for q in qs
            )

        peak_mb = _sync_peak_mb(device)
        elapsed = max(1e-6, time.perf_counter() - t0)
        n_q = len(preds_out)
        acc = float(np.mean([p == g for p, g in zip(preds_out, gold_out)]))
        return {
            "mode": mode,
            "reversed_q": reverse_q,
            "questions": n_q,
            "elapsed_sec": round(elapsed, 3),
            "questions_per_sec": round(n_q / elapsed, 2),
            "peak_vram_mb": peak_mb,
            "accuracy": round(acc, 5),
            "_probs": probs_out,
            "_preds": preds_out,
        }

    def _drift_stats(base: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
        flips = sum(1 for a, b in zip(base["_preds"], other["_preds"]) if a != b)
        max_pdiff = max(float(np.max(np.abs(pa - pb))) for pa, pb in zip(base["_probs"], other["_probs"]))
        n = len(base["_preds"])
        return {
            "total_questions": n,
            "flips": flips,
            "flip_rate": round(flips / max(1, n), 6),
            "max_abs_prob_diff": round(max_pdiff, 6),
        }

    @torch.no_grad()
    def run_prefix_tree_audit(
        checkpoint_dir: str | Path,
        *,
        families_per_cell: int = 6,
        val_parquet: str | Path | None = None,
        max_val_rows: int = 400,
        max_seq_len: int = 1024,
        use_cpu: bool = False,
    ) -> dict[str, Any]:
        from transformers import AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() and not use_cpu else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, trust_remote_code=True, local_files_only=True)
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id

        model = TypedDecisionModel.from_hf_pretrained(
            checkpoint_dir, trust_remote_code=True, local_files_only=True
        ).to(device)
        model.eval()

        records = list(generate_workflows(seed=3407, families_per_cell=families_per_cell))
        encoded = []
        for rec in records:
            s_ids = tokenizer.encode(render_state_field_lines(rec.state), add_special_tokens=False)
            q_ids_list = [tokenizer.encode(render_question_compact(q), add_special_tokens=False) for q in rec.questions]
            o_ids_nested = [
                [tokenizer.encode(render_option_compact(o, q.kind, i), add_special_tokens=False) for i, o in enumerate(q.options)]
                for q in rec.questions
            ]
            encoded.append((s_ids, q_ids_list, o_ids_nested, rec.questions))

        m_single_tree = _run_timed_mode(
            model, encoded, mode="single_tree", reverse_q=False, pad_id=pad_id, sep_id=sep_id, max_seq_len=max_seq_len, device=device
        )
        m_group_tree = _run_timed_mode(
            model, encoded, mode="grouped_tree", reverse_q=False, pad_id=pad_id, sep_id=sep_id, max_seq_len=max_seq_len, device=device
        )
        m_group_tree_rev = _run_timed_mode(
            model, encoded, mode="grouped_tree", reverse_q=True, pad_id=pad_id, sep_id=sep_id, max_seq_len=max_seq_len, device=device
        )
        m_group_flat = _run_timed_mode(
            model, encoded, mode="grouped_flat", reverse_q=False, pad_id=pad_id, sep_id=sep_id, max_seq_len=max_seq_len, device=device
        )
        m_group_flat_rev = _run_timed_mode(
            model, encoded, mode="grouped_flat", reverse_q=True, pad_id=pad_id, sep_id=sep_id, max_seq_len=max_seq_len, device=device
        )

        # Audit 3: Option-order cyclic rotation on multi-way primary `choice` questions (100 cases)
        rot_tree_flips = 0
        rot_flat_flips = 0
        rot_tree_pdiff = 0.0
        rot_flat_pdiff = 0.0
        n_rot = min(100, len(encoded))
        for s_ids, q_ids_list, o_ids_nested, qs in encoded[:n_rot]:
            k = len(qs[0].options)
            perm = list(range(1, k)) + [0]
            inv_perm = [perm.index(i) for i in range(k)]
            o_rot = [o_ids_nested[0][i] for i in perm]

            seq_a = build_prefix_tree_sequence(s_ids, [q_ids_list[0]], [o_ids_nested[0]], max_seq_len=max_seq_len, pad_token_id=pad_id, pad_multiple=64, sep_token_id=sep_id)
            seq_b = build_prefix_tree_sequence(s_ids, [q_ids_list[0]], [o_rot], max_seq_len=max_seq_len, pad_token_id=pad_id, pad_multiple=64, sep_token_id=sep_id)
            pt_a = softmax_np(model.score_tree_sequence(seq_a, [qs[0].type_id], device=device)[0].cpu().float().numpy())
            pt_b = softmax_np(model.score_tree_sequence(seq_b, [qs[0].type_id], device=device)[0].cpu().float().numpy())[inv_perm]
            rot_tree_flips += int(int(np.argmax(pt_a)) != int(np.argmax(pt_b)))
            rot_tree_pdiff = max(rot_tree_pdiff, float(np.max(np.abs(pt_a - pt_b))))

            fs_a, gma, lma = _build_flat_seq_and_masks(s_ids, [q_ids_list[0]], [o_ids_nested[0]], pad_id=pad_id, sep_id=sep_id, max_seq_len=max_seq_len, device=device)
            fs_b, gmb, lmb = _build_flat_seq_and_masks(s_ids, [q_ids_list[0]], [o_rot], pad_id=pad_id, sep_id=sep_id, max_seq_len=max_seq_len, device=device)
            pf_a = softmax_np(model.score_tree_sequence(fs_a, [qs[0].type_id], device=device, global_bool_mask=gma, local_bool_mask=lma)[0].cpu().float().numpy())
            pf_b = softmax_np(model.score_tree_sequence(fs_b, [qs[0].type_id], device=device, global_bool_mask=gmb, local_bool_mask=lmb)[0].cpu().float().numpy())[inv_perm]
            rot_flat_flips += int(int(np.argmax(pf_a)) != int(np.argmax(pf_b)))
            rot_flat_pdiff = max(rot_flat_pdiff, float(np.max(np.abs(pf_a - pf_b))))

        report: dict[str, Any] = {
            "checkpoint": str(checkpoint_dir),
            "device": str(device),
            "records": len(encoded),
            "modes": {
                k: {kk: vv for kk, vv in d.items() if not kk.startswith("_")}
                for k, d in (
                    ("single_tree", m_single_tree),
                    ("grouped_tree", m_group_tree),
                    ("grouped_flat", m_group_flat),
                )
            },
            "grouping_drift_prefix_tree": _drift_stats(m_single_tree, m_group_tree),
            "grouping_drift_flat_vs_single_tree": _drift_stats(m_single_tree, m_group_flat),
            "sibling_question_order_drift_prefix_tree": _drift_stats(m_group_tree, m_group_tree_rev),
            "sibling_question_order_drift_flat": _drift_stats(m_group_flat, m_group_flat_rev),
            "option_rotation_drift": {
                "n_questions": n_rot,
                "prefix_tree": {"flips": rot_tree_flips, "flip_rate": round(rot_tree_flips / max(1, n_rot), 5), "max_abs_prob_diff": round(rot_tree_pdiff, 6)},
                "flat_bidirectional": {"flips": rot_flat_flips, "flip_rate": round(rot_flat_flips / max(1, n_rot), 5), "max_abs_prob_diff": round(rot_flat_pdiff, 6)},
            },
        }

        if val_parquet is not None:
            ex_list, _ = load_tern_parquet_examples([val_parquet], max_rows=max_val_rows, seed=42)
            probs_iso: list[list[float]] = []
            probs_s2q: list[list[float]] = []
            probs_flat: list[list[float]] = []
            targs: list[list[float]] = []
            qts: list[int] = []
            for ex in ex_list:
                q: DecisionQuestion = ex["question"]
                s_ids = tokenizer.encode(ex["state_text"], add_special_tokens=False)
                q_ids = tokenizer.encode(render_question_compact(q), add_special_tokens=False)
                o_ids = [tokenizer.encode(render_option_compact(o, q.kind, i), add_special_tokens=False) for i, o in enumerate(q.options)]
                if len(q_ids) + sum(len(o) for o in o_ids) + len(o_ids) + 4 >= max_seq_len:
                    continue
                seq = build_prefix_tree_sequence(s_ids, [q_ids], [o_ids], max_seq_len=max_seq_len, pad_token_id=pad_id, pad_multiple=64, sep_token_id=sep_id)
                z_iso = model.score_tree_sequence(seq, [q.type_id], device=device, allow_state_to_single_q=False)[0].cpu().float().numpy()
                z_s2q = model.score_tree_sequence(seq, [q.type_id], device=device, allow_state_to_single_q=True)[0].cpu().float().numpy()
                fs, gm, lm = _build_flat_seq_and_masks(s_ids, [q_ids], [o_ids], pad_id=pad_id, sep_id=sep_id, max_seq_len=max_seq_len, device=device)
                z_flt = model.score_tree_sequence(fs, [q.type_id], device=device, global_bool_mask=gm, local_bool_mask=lm)[0].cpu().float().numpy()
                probs_iso.append(softmax_np(z_iso).tolist())
                probs_s2q.append(softmax_np(z_s2q).tolist())
                probs_flat.append(softmax_np(z_flt).tolist())
                targs.append(list(q.target_probs))
                qts.append(q.type_id)

            report["state_to_q_tradeoff"] = {
                "n_rows": len(targs),
                "tree_allow_s2q_false": {k: round(v, 5) for k, v in evaluate_predictions(probs_iso, targs, qts).items()},
                "tree_allow_s2q_true": {k: round(v, 5) for k, v in evaluate_predictions(probs_s2q, targs, qts).items()},
                "flat_bidirectional": {k: round(v, 5) for k, v in evaluate_predictions(probs_flat, targs, qts).items()},
            }
        return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prefix-Tree Shared Logical RoPE Empirical Audit")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--families-per-cell", type=int, default=6)
    parser.add_argument("--val-parquet", default=None)
    parser.add_argument("--max-val-rows", type=int, default=400)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args(argv)
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required for prefix_tree_audit")
    res = run_prefix_tree_audit(
        args.checkpoint,
        families_per_cell=args.families_per_cell,
        val_parquet=args.val_parquet,
        max_val_rows=args.max_val_rows,
        max_seq_len=args.max_seq_len,
        use_cpu=args.cpu,
    )
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
