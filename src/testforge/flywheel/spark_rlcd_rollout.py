"""DGX Spark Execution-Feedback RLCD Rollout Collector.

Generates disjoint (seed != 3407) workflow & multi-step routing DAG trajectories,
runs batched reference-policy inference with bounded exploration (tau, eps),
executes deterministic verifiers for BANDIT_ACTION and BANDIT_UTILITY rewards,
and writes audited Parquet rollout shards with logged propensities & ref_logits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import socket
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

from testforge.core.rendering import (
    render_option_lean_start,
    render_question_lean_start,
    render_state_lean_start,
)
from testforge.core.types import DecisionConfig, DecisionQuestion, OptionSpec, RowMode, softmax_np
from testforge.eval.workflow_bench import render_workflow_state
from testforge.training.rlcd_flywheel import FlywheelGuardrails, kish_ess_ratio_np
from testforge.flywheel.routing_continuation import (
    CATALOG_REGISTRY,
    TRAIN_FAMILIES_16,
    _generate_fact_guard_scenario,
    _generate_paired_block,
    scenario_to_tern_row,
    verify_routing_contract,
)
from testforge.modeling.decision_model import TypedDecisionModel
from testforge.schemalab.workflow_generator import ACTIONS, evaluate_evidence, generate_workflows
from testforge.training.train_from_scratch import (
    TokenizedTreeItem,
    collate_tree_batch,
    iter_bucketed_batches,
    pretokenize_examples,
)


def _sample_behavior_action(
    logits: Sequence[float],
    *,
    tau: float,
    eps: float,
    rng: random.Random,
) -> tuple[int, float]:
    """Samples an exploratory action from tempered softmax + uniform floor, returning `(action, propensity)`."""
    z = np.asarray(logits, dtype=np.float64) / max(1e-4, float(tau))
    p_soft = softmax_np(z)
    k = len(p_soft)
    mu = (1.0 - float(eps)) * p_soft + (float(eps) / float(k))
    mu = mu / mu.sum()
    u = rng.random()
    cdf = 0.0
    chosen = k - 1
    for i, prob in enumerate(mu):
        cdf += float(prob)
        if u <= cdf:
            chosen = i
            break
    return chosen, float(mu[chosen])


def _load_tern_model(
    model_dir: str | Path,
    *,
    max_seq_len: int,
    device: torch.device,
) -> tuple[TypedDecisionModel, Any]:
    path = str(model_dir)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    cfg = DecisionConfig(
        backbone_id=path,
        model_type="ultrabert",
        sequence="sequential",
        layout="state_first",
        head_type="hybrid_sab",
        head_width=384,
        sab_heads=6,
        sab_ffn=768,
        scalar_mix_stride=2,
        use_scalar_mix=True,
        allow_state_to_single_q=False,
        max_seq_len=max_seq_len,
        pad_multiple=64,
    )
    model = TypedDecisionModel.from_hf_pretrained(
        path,
        decision_config=cfg,
        trust_remote_code=True,
        local_files_only=True,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()
    return model, tok


def _score_examples(
    model: TypedDecisionModel,
    tokenizer: Any,
    examples: list[dict[str, Any]],
    *,
    max_seq_len: int,
    batch_size: int,
    device: torch.device,
) -> list[list[float]]:
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    sep_id = int(tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id)
    bos_id = tokenizer.bos_token_id

    items, vis = pretokenize_examples(
        examples,
        tokenizer,
        max_seq_len=max_seq_len,
        pad_token_id=pad_id,
        sep_token_id=sep_id,
        bos_token_id=bos_id,
        render_format="lean_start",
        layout="state_first",
    )
    if len(items) != len(examples):
        raise RuntimeError(f"Expected 1:1 pretokenized items ({len(items)} vs {len(examples)}); vis={vis}")

    # Preserve original order while bucketing by sequence length for fast padded inference
    indexed = list(enumerate(items))
    indexed.sort(key=lambda pair: pair[1].seq.unpadded_len)
    out_logits: list[list[float] | None] = [None] * len(examples)

    loc_rad = model.backbone_spec.local_window_radius
    with torch.no_grad():
        for start in range(0, len(indexed), batch_size):
            chunk_pairs = indexed[start : start + batch_size]
            chunk_items = [pair[1] for pair in chunk_pairs]
            batch = collate_tree_batch(
                chunk_items,
                local_window_radius=loc_rad,
                pad_token_id=pad_id,
                allow_state_to_single_q=False,
                attention_mode="flat",
                skip_dense_masks=False,
                device=device,
            )
            logits = model.forward_tree_batch(batch).cpu().float().numpy()
            q_row = 0
            for orig_idx, it in chunk_pairs:
                for tgt in it.resolved_targets:
                    k = len(tgt)
                    out_logits[orig_idx] = [float(x) for x in logits[q_row, :k]]
                    q_row += 1
    assert all(x is not None for x in out_logits)
    return [x for x in out_logits if x is not None]


def _build_workflow_tasks(seed: int, families_per_cell: int) -> list[dict[str, Any]]:
    if seed == 3407:
        raise ValueError("Forbidden eval seed 3407 in rollout collector!")
    rows: list[dict[str, Any]] = []
    recs = list(generate_workflows(seed=seed, families_per_cell=families_per_cell))
    for rec in recs:
        state_obj = json.loads(rec.state) if isinstance(rec.state, str) else dict(rec.state)
        verified_status = evaluate_evidence(rec.task, state_obj["evidence"])
        expected_action = ACTIONS[verified_status]
        has_att = any(
            str(opt.id) == "yes" and float(p) > 0.5
            for q in rec.questions
            if q.qid == "attachment_present"
            for opt, p in zip(q.options, q.target_probs)
        )
        for fmt in ("json", "field_lines", "memo"):
            raw_state = render_workflow_state(rec, fmt)
            state_text = render_state_lean_start(raw_state)
            for q in rec.questions:
                gold_idx = (
                    q.gold_index
                    if q.gold_index is not None
                    else int(max(range(len(q.target_probs)), key=lambda i: q.target_probs[i]))
                )
                rows.append(
                    {
                        "row_id": f"wf:{seed}:{rec.record_id}:{fmt}:{q.qid}",
                        "source_family": f"workflow_{fmt}_{rec.task}",
                        "source": "spark_rlcd_workflow",
                        "triplet_id": rec.family_id,
                        "raw_state": raw_state,
                        "state_text": state_text,
                        "question": q,
                        "teacher_probs": None,
                        "teacher_logits": None,
                        "_meta": {
                            "row_mode": int(RowMode.BANDIT_ACTION),
                            "gold_idx": gold_idx,
                            "mechanism": rec.task,
                            "fmt": fmt,
                            "expected_action": expected_action,
                            "has_att": has_att,
                        },
                    }
                )
    return rows


def _build_routing_dag_tasks(seed: int, n_paired_blocks: int) -> tuple[list[dict[str, Any]], dict[str, list[int]]]:
    if seed == 3407:
        raise ValueError("Forbidden eval seed 3407 in rollout collector!")
    rows: list[dict[str, Any]] = []
    dag_groups: dict[str, list[int]] = {}
    for blk in range(n_paired_blocks):
        fam = TRAIN_FAMILIES_16[blk % len(TRAIN_FAMILIES_16)]
        cat = CATALOG_REGISTRY[fam]
        scenarios = list(_generate_paired_block(block_idx=blk, catalog=cat, split_tag=f"rlcd_s{seed}", seed=seed))
        scenarios.append(_generate_fact_guard_scenario(idx=blk, catalog=cat, split_tag=f"rlcd_s{seed}", seed=seed))
        for sc in scenarios:
            verdict = verify_routing_contract(sc)
            tern_row = scenario_to_tern_row(sc)
            raw_state = tern_row["state"]
            state_text = render_state_lean_start(raw_state)
            q_dict = json.loads(tern_row["questions"]) if isinstance(tern_row["questions"], str) else tern_row["questions"]
            g_dict = json.loads(tern_row["gold"]) if isinstance(tern_row["gold"], str) else tern_row["gold"]
            dag_key = f"dag:{seed}:{sc.scenario_id}"
            dag_indices: list[int] = []
            for qid, raw_q in q_dict.items():
                criteria = raw_q["criteria"]
                options = [OptionSpec(id=str(k), label=str(k), description=str(v)) for k, v in criteria.items()]
                g_probs_map = g_dict[qid]["probabilities"]
                probs = [float(g_probs_map[opt.id]) for opt in options]
                gold_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
                dq = DecisionQuestion(
                    qid=str(qid),
                    kind=str(raw_q["type"]),  # type: ignore[arg-type]
                    prompt=str(raw_q["instructions"]),
                    options=options,
                    target_probs=probs,
                    gold_index=gold_idx,
                ).normalize_(allow_uniform_fallback=False)
                dag_indices.append(len(rows))
                rows.append(
                    {
                        "row_id": f"{dag_key}:{qid}",
                        "source_family": f"routing/{sc.family}",
                        "source": "spark_rlcd_routing_dag",
                        "triplet_id": sc.pair_block_id,
                        "raw_state": raw_state,
                        "state_text": state_text,
                        "question": dq,
                        "teacher_probs": None,
                        "teacher_logits": None,
                        "_meta": {
                            "row_mode": int(RowMode.BANDIT_UTILITY),
                            "gold_idx": gold_idx,
                            "dag_key": dag_key,
                            "verdict_action": verdict.action,
                            "verdict_tool": verdict.selected_tool,
                        },
                    }
                )
            dag_groups[dag_key] = dag_indices
    return rows, dag_groups


def main() -> None:
    p = argparse.ArgumentParser(description="Spark execution-feedback RLCD rollout collector")
    p.add_argument("--model-dir", required=True, type=Path)
    p.add_argument("--out-parquet", required=True, type=Path)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--wf-families-per-cell", type=int, default=7)
    p.add_argument("--routing-paired-blocks", type=int, default=292)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--tau", type=float, default=1.15)
    p.add_argument("--eps", type=float, default=0.05)
    p.add_argument("--clip-max", type=float, default=5.0)
    args = p.parse_args()

    if args.seed == 3407:
        raise ValueError("Seed 3407 is strictly reserved for held-out workflow evaluation!")

    free_gb = shutil.disk_usage(Path.home()).free / (1024**3)
    if free_gb < 15.0:
        raise RuntimeError(f"Insufficient Spark disk free ({free_gb:.1f} GB < 15 GB)")

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = _load_tern_model(args.model_dir, max_seq_len=args.max_seq_len, device=device)

    wf_rows = _build_workflow_tasks(args.seed, args.wf_families_per_cell)
    rt_rows, dag_groups = _build_routing_dag_tasks(args.seed + 100000, args.routing_paired_blocks)
    all_rows = wf_rows + rt_rows

    all_ref_logits = _score_examples(
        model,
        tokenizer,
        all_rows,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        device=device,
    )

    rng = random.Random(args.seed * 7919)
    sampled_actions: list[int] = []
    sampled_props: list[float] = []
    for row, z_ref in zip(all_rows, all_ref_logits):
        # Slightly smaller eps for 4-6 option menus keeps ips_clip_frac well under guardrail 0.15
        k = len(z_ref)
        eps_eff = float(args.eps) if k <= 3 else max(0.025, float(args.eps) * 0.7)
        a, mu = _sample_behavior_action(z_ref, tau=args.tau, eps=eps_eff, rng=rng)
        sampled_actions.append(a)
        sampled_props.append(mu)

    # Execute deterministic contract verifiers: single-step action reward & multi-step DAG utility
    outcomes = [0.0] * len(all_rows)
    wf_correct = 0
    for i in range(len(wf_rows)):
        ok = sampled_actions[i] == wf_rows[i]["_meta"]["gold_idx"]
        outcomes[i] = 1.0 if ok else 0.0
        wf_correct += int(ok)

    offset = len(wf_rows)
    dag_passes = 0
    rt_step_correct = 0
    for dag_key, rel_indices in dag_groups.items():
        all_ok = all(sampled_actions[offset + j] == rt_rows[j]["_meta"]["gold_idx"] for j in rel_indices)
        if all_ok:
            dag_passes += 1
        for j in rel_indices:
            step_ok = sampled_actions[offset + j] == rt_rows[j]["_meta"]["gold_idx"]
            rt_step_correct += int(step_ok)
            outcomes[offset + j] = (0.70 if all_ok else 0.0) + (0.30 if step_ok else 0.0)

    # Audit IPS clip fraction & ESS ratio strictly against FlywheelGuardrails
    act_weights = [min(1.0 / max(1e-6, sampled_props[i]), args.clip_max) for i in range(len(wf_rows))]
    act_clipped = [(1.0 / max(1e-6, sampled_props[i])) > args.clip_max for i in range(len(wf_rows))]
    act_clip_frac = float(np.mean(act_clipped)) if act_clipped else 0.0
    act_ess = kish_ess_ratio_np(np.asarray(act_weights, dtype=np.float64))

    # For BANDIT_UTILITY rho = p_a / mu_a (starts ~1.0 when policy == ref_policy)
    util_rhos = []
    util_clipped = []
    for idx in range(len(wf_rows), len(all_rows)):
        p_ref = softmax_np(np.asarray(all_ref_logits[idx], dtype=np.float64))
        raw_rho = float(p_ref[sampled_actions[idx]]) / max(1e-6, sampled_props[idx])
        util_rhos.append(min(raw_rho, args.clip_max))
        util_clipped.append(raw_rho > args.clip_max)
    util_clip_frac = float(np.mean(util_clipped)) if util_clipped else 0.0
    util_ess = kish_ess_ratio_np(np.asarray(util_rhos, dtype=np.float64))

    combined_w = np.asarray(act_weights + util_rhos, dtype=np.float64)
    combined_clip = float(np.mean(act_clipped + util_clipped))
    combined_ess = kish_ess_ratio_np(combined_w)
    halt, reason = FlywheelGuardrails(ips_clip_max=args.clip_max).should_halt(combined_clip, combined_ess)
    if halt:
        raise RuntimeError(f"Spark rollout failed FlywheelGuardrails: {reason}")

    # Materialize Tern-compatible Parquet rows + explicit rlcd_* columns
    out_records: list[dict[str, Any]] = []
    for i, row in enumerate(all_rows):
        q: DecisionQuestion = row["question"]
        meta = row["_meta"]
        q_json = {
            q.qid: {
                "type": q.kind,
                "instructions": q.prompt,
                "criteria": {opt.id: (opt.description or opt.label) for opt in q.options},
            }
        }
        g_json = {
            q.qid: {
                "probabilities": {opt.id: float(p) for opt, p in zip(q.options, q.target_probs)},
            }
        }
        raw_s = row["raw_state"]
        state_str = raw_s if isinstance(raw_s, str) else json.dumps(raw_s, ensure_ascii=False, sort_keys=True)
        out_records.append(
            {
                "id": row["row_id"],
                "source_family": row["source_family"],
                "source": row["source"],
                "workflow": "rlcd_rollout",
                "state": state_str,
                "questions": json.dumps(q_json, ensure_ascii=False),
                "gold": json.dumps(g_json, ensure_ascii=False),
                "row_mode": int(meta["row_mode"]),
                "rlcd_action": int(sampled_actions[i]),
                "rlcd_outcome": float(outcomes[i]),
                "rlcd_propensity": float(sampled_props[i]),
                "rlcd_ref_logits": json.dumps([round(x, 6) for x in all_ref_logits[i]]),
                "rlcd_seed": int(args.seed),
            }
        )

    args.out_parquet.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(out_records)
    pq.write_table(table, args.out_parquet, compression="zstd")

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "host": socket.gethostname(),
        "seed": args.seed,
        "device": str(device),
        "elapsed_s": elapsed,
        "total_steps": len(out_records),
        "bandit_action_steps": len(wf_rows),
        "bandit_utility_steps": len(rt_rows),
        "routing_dags": len(dag_groups),
        "workflow_acc_sampled": round(wf_correct / max(1, len(wf_rows)), 4),
        "routing_step_acc_sampled": round(rt_step_correct / max(1, len(rt_rows)), 4),
        "routing_dag_pass_rate": round(dag_passes / max(1, len(dag_groups)), 4),
        "act_ips_clip_frac": round(act_clip_frac, 4),
        "act_ips_ess_ratio": round(act_ess, 4),
        "util_ips_clip_frac": round(util_clip_frac, 4),
        "util_ips_ess_ratio": round(util_ess, 4),
        "combined_ips_clip_frac": round(combined_clip, 4),
        "combined_ips_ess_ratio": round(combined_ess, 4),
        "out_parquet": str(args.out_parquet),
        "sha256": hashlib.file_digest(args.out_parquet.open("rb"), "sha256").hexdigest(),
    }
    args.out_parquet.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
