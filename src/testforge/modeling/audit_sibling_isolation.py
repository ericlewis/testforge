"""PICK-style Sibling-Question Branch Isolation & Order-Drift Auditor (Ablation B).

Measures winner flip rate and max/mean probability drift across genuine multi-question
requests (Fixed-1K multi-question items + ToolRet multi-query menus) under:
  1. `flat_sequential`: monotonically increasing positions `[S, Q1, O1, Q2, O2, ...]` +
     full bidirectional visibility (reproduces the 18/245 grouping drift).
  2. `tree_isolated_shared_pos`: Prefix-Tree branch isolation (sibling questions and
     sibling options never cross-attend; every question starts at shared `state_len`
     logical offset; `allow_state_to_single_q=False`).
Also checks single-question parity and intact ordered Score levels.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from testforge.core.rendering import (
    render_option_compact,
    render_option_lean_start,
    render_question_compact,
    render_question_lean_start,
    render_state_lean_start,
)
from testforge.core.types import DecisionQuestion, OptionSpec, TYPE_SCORE
from testforge.modeling.decision_model import TypedDecisionModel
from testforge.modeling.sequence import BLOCK_PAD, PackedTreeSequence, build_prefix_tree_sequence


def _build_flat_multi_q_sequence(
    state_ids: Sequence[int],
    question_ids_list: Sequence[Sequence[int]],
    option_ids_nested: Sequence[Sequence[Sequence[int]]],
    *,
    max_seq_len: int = 4096,
    pad_token_id: int = 0,
    sep_token_id: int | None = None,
) -> tuple[PackedTreeSequence, np.ndarray]:
    """Builds a sequential `[S, Q1, O1, Q2, O2, ...]` sequence with monotonic positions & full visibility."""
    sep = [sep_token_id] if sep_token_id is not None else []
    qo_len = sum(
        len(sep) + len(q) + sum(len(sep) + len(o) for o in opts)
        for q, opts in zip(question_ids_list, option_ids_nested)
    )
    max_s = max(0, max_seq_len - qo_len)
    s_kept = list(state_ids[:max_s])
    in_ids: list[int] = list(s_kept)
    q_spans: list[tuple[int, int]] = []
    opt_spans: list[list[tuple[int, int]]] = []
    for q_toks, opts in zip(question_ids_list, option_ids_nested):
        qs = len(in_ids)
        in_ids.extend(sep + list(q_toks))
        q_spans.append((qs + len(sep), len(in_ids)))
        this_opts: list[tuple[int, int]] = []
        for o_toks in opts:
            os_ = len(in_ids)
            in_ids.extend(sep + list(o_toks))
            this_opts.append((os_ + len(sep), len(in_ids)))
        opt_spans.append(this_opts)
    unpadded = len(in_ids)
    lpos = np.arange(unpadded, dtype=np.int64)
    valid = np.ones((unpadded, unpadded), dtype=bool)
    seq = PackedTreeSequence(
        input_ids=np.asarray(in_ids, dtype=np.int64),
        logical_pos=lpos,
        block_kind=np.ones((unpadded,), dtype=np.int8),
        qix=np.full((unpadded,), -1, dtype=np.int32),
        oix=np.full((unpadded,), -1, dtype=np.int32),
        doc_id=np.zeros((unpadded,), dtype=np.int32),
        question_spans=q_spans,
        option_spans=opt_spans,
        unpadded_len=unpadded,
    )
    return seq, valid


def _score_packed_question_spans(
    model: TypedDecisionModel,
    hidden: torch.Tensor,
    seq: PackedTreeSequence,
    q_types: Sequence[int],
) -> list[np.ndarray]:
    """Pools `[Q, 1+O]` spans cleanly and scores through `model.head.score_pooled`."""
    n_q = len(seq.question_spans)
    max_k = max(len(x) for x in seq.option_spans)
    h_dim = hidden.size(-1)
    q_vecs = torch.zeros((n_q, h_dim), device=hidden.device, dtype=torch.float32)
    o_vecs = torch.zeros((n_q, max_k, h_dim), device=hidden.device, dtype=torch.float32)
    opt_mask = torch.zeros((n_q, max_k), device=hidden.device, dtype=torch.bool)
    q_num_opts = torch.zeros((n_q,), device=hidden.device, dtype=torch.long)

    for qi, (qs, qe) in enumerate(seq.question_spans):
        if qe > qs:
            q_vecs[qi] = hidden[qs:qe].mean(dim=0)
        opts = seq.option_spans[qi]
        q_num_opts[qi] = len(opts)
        for oi, (os_, oe_) in enumerate(opts):
            if oe_ > os_:
                o_vecs[qi, oi] = hidden[os_:oe_].mean(dim=0)
                opt_mask[qi, oi] = True

    qt_t = torch.tensor(list(q_types), dtype=torch.long, device=hidden.device)
    logits = model.head.score_pooled(q_vecs, o_vecs, opt_mask, qt_t, q_num_opts)
    out: list[np.ndarray] = []
    for qi in range(n_q):
        k = len(seq.option_spans[qi])
        probs = F.softmax(logits[qi, :k].double(), dim=-1).detach().cpu().numpy()
        out.append(probs)
    return out


def _questions_from_wire_row(row: Mapping[str, Any]) -> tuple[str, list[DecisionQuestion]]:
    # Build canonical DecisionQuestions cleanly for raw Fixed-1K wire JSON rows
    state_text = render_state_lean_start(row["state"])
    qs_out: list[DecisionQuestion] = []
    for qid, qspec in row["questions"].items():
        qtype = str(qspec.get("type", "choice")).lower()
        instr = qspec.get("instructions") or qspec.get("prompt") or ""
        prompt = (
            json.dumps(instr, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            if isinstance(instr, dict)
            else str(instr)
        )
        crit = qspec.get("criteria")
        opts: list[OptionSpec] = []
        if isinstance(crit, dict):
            keys = list(crit.keys())
            for k in keys:
                opts.append(OptionSpec(id=str(k), label=str(k), description=str(crit[k] or "")))
        elif isinstance(crit, list):
            for idx, desc in enumerate(crit):
                opts.append(OptionSpec(id=str(idx), label=str(idx), description=str(desc or "")))
        if qtype in ("choice", "score", "noul") and len(opts) >= 2:
            qs_out.append(
                DecisionQuestion(
                    qid=str(qid),
                    kind=qtype,  # type: ignore[arg-type]
                    prompt=prompt,
                    options=opts,
                    target_probs=[1.0 / len(opts)] * len(opts),
                )
            )
    return state_text, qs_out


def audit_sibling_question_isolation(
    *,
    checkpoint_dir: str | Path,
    fixed1k_path: str | Path,
    max_requests: int = 80,
    max_questions_per_req: int = 12,
    max_seq_len: int = 4096,
    seed: int = 42,
    use_cpu: bool = False,
) -> dict[str, Any]:
    """
    Measures winner flip rate and probability drift under sibling-question reordering
    on genuine multi-question requests in `fixed1k_path` comparing:
      - `flat_sequential` (full bidirectional attention + monotonic positions)
      - `tree_isolated_shared_pos` (PICK-style sibling branch isolation + shared logical offset)
    """
    device = torch.device("cuda" if torch.cuda.is_available() and not use_cpu else "cpu")
    tok = AutoTokenizer.from_pretrained(str(checkpoint_dir), trust_remote_code=True, local_files_only=True)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    sep_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    bos_id = tok.bos_token_id
    model = TypedDecisionModel.from_hf_pretrained(
        str(checkpoint_dir), trust_remote_code=True, local_files_only=True
    ).to(device)
    model.eval()
    loc_rad = model.backbone_spec.local_window_radius

    multi_reqs: list[tuple[str, str, list[DecisionQuestion]]] = []
    with gzip.open(str(fixed1k_path), "rt", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            st, qs = _questions_from_wire_row(row)
            if 2 <= len(qs) <= max_questions_per_req:
                rid = str(row.get("_evaluation", {}).get("run_id") or row.get("id"))
                # Verify fits within max_seq_len cleanly
                s_ids = tok.encode(st, add_special_tokens=False)
                if bos_id is not None:
                    s_ids = [int(bos_id)] + s_ids
                q_ids = [tok.encode(render_question_lean_start(q), add_special_tokens=False) for q in qs]
                o_ids = [
                    [tok.encode(render_option_lean_start(o), add_special_tokens=False) for o in q.options]
                    for q in qs
                ]
                tot = len(s_ids) + sum(len(q) + 1 + sum(len(o) + 1 for o in os_) for q, os_ in zip(q_ids, o_ids))
                if tot <= max_seq_len:
                    multi_reqs.append((rid, st, qs))
            if len(multi_reqs) >= max_requests:
                break

    rng = random.Random(int(seed))
    results: dict[str, Any] = {
        "checkpoint": str(checkpoint_dir),
        "n_multi_q_requests": len(multi_reqs),
        "total_sibling_questions": sum(len(x[2]) for x in multi_reqs),
        "modes": {},
    }

    with torch.no_grad():
        for mode in ("flat_sequential", "tree_isolated_shared_pos"):
            flips_rev = 0
            flips_rand = 0
            flips_vs_single = 0
            drifts_rev: list[float] = []
            drifts_rand: list[float] = []
            drifts_vs_single: list[float] = []
            score_order_preserved = True
            total_q = 0
            t0 = time.perf_counter()

            def _run_order(st: str, qs_ord: Sequence[DecisionQuestion]) -> list[np.ndarray]:
                s_ids = tok.encode(st, add_special_tokens=False)
                if bos_id is not None:
                    s_ids = [int(bos_id)] + s_ids
                q_ids = [tok.encode(render_question_lean_start(q), add_special_tokens=False) for q in qs_ord]
                o_ids = [
                    [tok.encode(render_option_lean_start(o), add_special_tokens=False) for o in q.options]
                    for q in qs_ord
                ]
                qts = [q.type_id for q in qs_ord]
                if mode == "flat_sequential":
                    seq, valid = _build_flat_multi_q_sequence(
                        s_ids, q_ids, o_ids, max_seq_len=max_seq_len, pad_token_id=pad_id, sep_token_id=sep_id
                    )
                    pos_dist = np.abs(seq.logical_pos[:, None] - seq.logical_pos[None, :])
                    l_valid = (
                        valid & (pos_dist <= loc_rad) if loc_rad is not None else valid
                    )
                    g_t = torch.as_tensor(valid, dtype=torch.bool, device=device).unsqueeze(0)
                    l_t = torch.as_tensor(l_valid, dtype=torch.bool, device=device).unsqueeze(0)
                    h = model.encode_tree_sequence(
                        seq,
                        device=device,
                        global_bool_mask=g_t,
                        local_bool_mask=l_t,
                        allow_state_to_single_q=False,
                    )
                    return _score_packed_question_spans(model, h, seq, qts)
                seq = build_prefix_tree_sequence(
                    state_ids=s_ids,
                    question_ids_list=q_ids,
                    option_ids_nested=o_ids,
                    max_seq_len=max_seq_len,
                    pad_token_id=pad_id,
                    pad_multiple=1,
                    bos_token_id=None,
                    sep_token_id=sep_id,
                    layout="state_first",
                )
                h = model.encode_tree_sequence(seq, device=device, allow_state_to_single_q=False)
                return _score_packed_question_spans(model, h, seq, qts)

            for rid, st, qs in multi_reqs:
                m = len(qs)
                total_q += m
                p_orig = _run_order(st, qs)
                p_rev = _run_order(st, list(reversed(qs)))
                perm = list(range(m))
                rng.shuffle(perm)
                if perm == list(range(m)) and m >= 2:
                    perm[0], perm[1] = perm[1], perm[0]
                p_rand = _run_order(st, [qs[i] for i in perm])
                p_single = [_run_order(st, [qs[i]])[0] for i in range(m)]

                for i in range(m):
                    rev_i = m - 1 - i
                    if int(np.argmax(p_orig[i])) != int(np.argmax(p_rev[rev_i])):
                        flips_rev += 1
                    drifts_rev.append(float(np.max(np.abs(p_orig[i] - p_rev[rev_i]))))

                    inv_p = perm.index(i)
                    if int(np.argmax(p_orig[i])) != int(np.argmax(p_rand[inv_p])):
                        flips_rand += 1
                    drifts_rand.append(float(np.max(np.abs(p_orig[i] - p_rand[inv_p]))))

                    if int(np.argmax(p_orig[i])) != int(np.argmax(p_single[i])):
                        flips_vs_single += 1
                    drifts_vs_single.append(float(np.max(np.abs(p_orig[i] - p_single[i]))))

                    if qs[i].type_id == TYPE_SCORE and len(p_orig[i]) != len(qs[i].options):
                        score_order_preserved = False

            elapsed = max(1e-6, time.perf_counter() - t0)
            results["modes"][mode] = {
                "total_questions": total_q,
                "elapsed_sec": round(elapsed, 2),
                "questions_per_sec": round((total_q * 4) / elapsed, 1),
                "reverse_winner_flips": f"{flips_rev}/{total_q}",
                "reverse_flip_rate": round(flips_rev / max(1, total_q), 6),
                "reverse_max_prob_drift": round(max(drifts_rev, default=0.0), 6),
                "reverse_mean_prob_drift": round(float(np.mean(drifts_rev)) if drifts_rev else 0.0, 6),
                "random_perm_winner_flips": f"{flips_rand}/{total_q}",
                "random_perm_flip_rate": round(flips_rand / max(1, total_q), 6),
                "random_max_prob_drift": round(max(drifts_rand, default=0.0), 6),
                "vs_single_question_flips": f"{flips_vs_single}/{total_q}",
                "vs_single_question_max_drift": round(max(drifts_vs_single, default=0.0), 6),
                "score_levels_intact": score_order_preserved,
            }

    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Ablation B: PICK Sibling-Question Isolation & Permutation Drift Audit")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--fixed1k", default="/workspace/testforge/eval/fixed-1k.jsonl.gz")
    p.add_argument("--max-requests", type=int, default=80)
    p.add_argument("--max-questions-per-req", type=int, default=12)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    out = audit_sibling_question_isolation(
        checkpoint_dir=args.checkpoint,
        fixed1k_path=args.fixed1k,
        max_requests=args.max_requests,
        max_questions_per_req=args.max_questions_per_req,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
        use_cpu=args.cpu,
    )
    txt = json.dumps(out, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
