"""Active low-probability example miner & targeted hard-label teacher rescorer.

Accelerates training turns 3x-4x by:
  1. Running a fast forward pass of the incumbent checkpoint over training Parquets.
  2. Computing `priority = (1.0 - p_gold) + 1.5 * conf_wrong` to surface uncertain /
     confidently-wrong items while filtering easy mastered rows (`p_gold >= threshold`),
     always keeping a source-stratified replay anchor (`replay_frac`) so preserved skills hold.
  3. Sending ONLY mined items with hard one-hot targets (`max(y) >= 0.9999`) to
     `OpenAIDecisionsTeacher` (`gpt-6-luna`) + `TypeSafeJevTeacher` (`jev-latest`) for
     calibrated soft dark-knowledge rescoring, while passing already-soft targets straight through.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from testforge.core.rendering import render_state_lean_start
from testforge.core.types import DecisionQuestion
from testforge.distill.decision_teachers import (
    MultiDecisionTeacherPool,
    _BaseDecisionTeacher,
)
from testforge.flywheel.when2call_turn import _blend_with_gold_anchor


@dataclass
class MinedItem:
    row_id: str
    source_family: str
    source: str
    p_gold: float
    conf_wrong: float
    argmax_wrong: bool
    is_hard_label: bool
    priority_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_mining_priority(
    target_probs: Sequence[float],
    student_probs: Sequence[float],
) -> tuple[float, float, bool, bool, float]:
    """
    Computes `(p_gold, conf_wrong, argmax_wrong, is_hard_label, priority_score)`.

    Uses soft-target top class as reference index:
      - `p_gold`: student probability assigned to the reference top class.
      - `conf_wrong`: student max probability when `argmax(student) != argmax(target)`, else `0.0`.
      - `is_hard_label`: True when `max(target_probs) >= 0.9999` (one-hot target eligible for teacher rescoring).
      - `priority`: `(1.0 - p_gold) + 1.5 * conf_wrong` (ranks confident mistakes above mild uncertainty).
    """
    t = np.asarray(target_probs, dtype=np.float64)
    s = np.asarray(student_probs, dtype=np.float64)
    if t.ndim != 1 or s.ndim != 1 or t.size == 0 or t.size != s.size:
        raise ValueError(f"Mismatched distribution shapes: target={t.shape} student={s.shape}")
    t_sum = float(np.sum(np.maximum(t, 0.0)))
    s_sum = float(np.sum(np.maximum(s, 0.0)))
    t_n = np.maximum(t, 0.0) / max(t_sum, 1e-12)
    s_n = np.maximum(s, 0.0) / max(s_sum, 1e-12)

    gold_idx = int(np.argmax(t_n))
    stu_idx = int(np.argmax(s_n))
    p_gold = float(s_n[gold_idx])
    argmax_wrong = stu_idx != gold_idx
    conf_wrong = float(s_n[stu_idx]) if argmax_wrong else 0.0
    is_hard_label = bool(float(np.max(t_n)) >= 0.9999)
    priority = (1.0 - p_gold) + 1.5 * conf_wrong
    return p_gold, conf_wrong, argmax_wrong, is_hard_label, priority


def _get_attr_or_key(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, Mapping):
        return row.get(key, default)
    return getattr(row, key, default)


def select_mined_with_replay(
    scored_rows: Sequence[Any],
    *,
    max_hard_rows: int,
    low_prob_threshold: float = 0.55,
    replay_frac: float = 0.25,
    seed: int = 42,
) -> tuple[list[Any], dict[str, Any]]:
    """
    Selects up to `max_hard_rows` mined low-probability / wrong items ordered by priority,
    plus a source-stratified easy replay anchor (`int(round(len(hard) * replay_frac / (1 - replay_frac)))`
    capped appropriately or `replay_frac` of total budget) so general capabilities don't drift.
    """
    hard_pool: list[tuple[float, int, Any]] = []
    easy_pool: list[tuple[int, Any]] = []

    for idx, row in enumerate(scored_rows):
        p_gold = float(_get_attr_or_key(row, "p_gold", 1.0))
        wrong = bool(_get_attr_or_key(row, "argmax_wrong", False))
        forced = bool(_get_attr_or_key(row, "disagreement_flagged", False))
        prio = float(_get_attr_or_key(row, "priority_score", 0.0))
        if wrong or forced or p_gold < float(low_prob_threshold):
            hard_pool.append((prio, idx, row))
        else:
            easy_pool.append((idx, row))

    hard_pool.sort(key=lambda x: (-x[0], x[1]))
    selected_hard = [r for _p, _i, r in hard_pool[: max(0, int(max_hard_rows))]]

    # Fill up replay anchor stratified by source prefix (`source.split('/')[0]`)
    rf = max(0.0, min(0.9, float(replay_frac)))
    if rf > 0.0 and selected_hard and easy_pool:
        target_replay = max(1, int(round(len(selected_hard) * rf / max(1e-6, 1.0 - rf))))
        by_src: dict[str, list[Any]] = {}
        rng = random.Random(seed)
        for _i, r in easy_pool:
            src_top = str(_get_attr_or_key(r, "source", "unknown")).split("/")[0]
            by_src.setdefault(src_top, []).append(r)
        for lst in by_src.values():
            rng.shuffle(lst)
        replay: list[Any] = []
        src_keys = sorted(by_src.keys())
        pos = {k: 0 for k in src_keys}
        while len(replay) < target_replay:
            added = False
            for k in src_keys:
                if pos[k] < len(by_src[k]):
                    replay.append(by_src[k][pos[k]])
                    pos[k] += 1
                    added = True
                    if len(replay) >= target_replay:
                        break
            if not added:
                break
    else:
        replay = []

    combined = list(selected_hard) + list(replay)
    stats = {
        "total_scored": len(scored_rows),
        "hard_pool_size": len(hard_pool),
        "easy_pool_size": len(easy_pool),
        "selected_hard": len(selected_hard),
        "selected_replay": len(replay),
        "selected_total": len(combined),
    }
    return combined, stats


def score_parquet_with_checkpoint(
    *,
    checkpoint_dir: str | Path,
    parquet_patterns: Sequence[str | Path],
    max_rows: int = 50_000,
    max_seq_len: int = 2048,
    batch_size: int = 16,
    render_format: str = "lean_start",
    attention_mode: str = "tree",
    layout: str | None = None,
    allow_state_to_single_q: bool | None = None,
    use_cpu: bool = False,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Runs forward pass over Parquet examples using a `TypedDecisionModel` checkpoint and
    returns annotated dicts ready for `select_mined_with_replay` & `rescore_hard_rows_async`.
    """
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    from testforge.modeling.decision_model import TypedDecisionModel
    from testforge.training.train_from_scratch import (
        collate_tree_batch,
        load_tern_parquet_examples,
        pretokenize_examples,
    )

    device = torch.device("cuda" if torch.cuda.is_available() and not use_cpu else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir), trust_remote_code=True, local_files_only=True)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    bos_id = tokenizer.bos_token_id

    model = TypedDecisionModel.from_hf_pretrained(
        str(checkpoint_dir), trust_remote_code=True, local_files_only=True
    ).to(device)
    model.eval()

    seq_layout = str(layout if layout is not None else model.decision_config.layout)
    examples, _ = load_tern_parquet_examples(
        parquet_patterns,
        max_rows=max_rows,
        seed=seed,
        render_format=render_format,
    )
    items, _ = pretokenize_examples(
        examples,
        tokenizer,
        max_seq_len=max_seq_len,
        pad_token_id=pad_id,
        sep_token_id=sep_id,
        bos_token_id=bos_id,
        render_format=render_format,
        layout=seq_layout,
    )
    if len(items) != len(examples):
        # Keep index alignment strictly via rows that survived pretokenization (<= max_seq_len)
        kept_ex: list[dict[str, Any]] = []
        idx_it = 0
        # Re-match cleanly if any skipped
        if len(items) < len(examples):
            for ex in examples:
                q = ex["question"]
                if idx_it < len(items) and items[idx_it].target_probs == list(q.target_probs) and items[idx_it].q_type == q.type_id:
                    kept_ex.append(ex)
                    idx_it += 1
            examples = kept_ex

    allow_s2q = (
        bool(model.decision_config.allow_state_to_single_q)
        if allow_state_to_single_q is None
        else bool(allow_state_to_single_q)
    )
    win = model.backbone_spec.local_window_radius

    annotated: list[dict[str, Any]] = []
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            batch_items = items[start : start + batch_size]
            batch_ex = examples[start : start + batch_size]
            batch = collate_tree_batch(
                batch_items,
                local_window_radius=win,
                pad_token_id=pad_id,
                allow_state_to_single_q=allow_s2q,
                attention_mode=attention_mode,
                device=device,
            )
            logits = model.forward_tree_batch(batch)
            for j, (ex, it) in enumerate(zip(batch_ex, batch_items)):
                k = len(it.target_probs)
                stu_probs = F.softmax(logits[j, :k].float(), dim=-1).cpu().tolist()
                p_gold, conf_wrong, wrong, is_hard, prio = compute_mining_priority(it.target_probs, stu_probs)
                annotated.append(
                    {
                        "row_id": ex["row_id"],
                        "source_family": ex["source_family"],
                        "source": ex.get("source", "mined"),
                        "state": ex.get("raw_state", ex["state_text"]),
                        "state_text": ex["state_text"],
                        "question": ex["question"],
                        "target_probs": list(it.target_probs),
                        "student_probs": stu_probs,
                        "p_gold": p_gold,
                        "conf_wrong": conf_wrong,
                        "argmax_wrong": wrong,
                        "is_hard_label": is_hard,
                        "priority_score": prio,
                    }
                )
    return annotated


async def rescore_hard_rows_async(
    selected_rows: Sequence[Mapping[str, Any]],
    *,
    primary: _BaseDecisionTeacher,
    secondary: _BaseDecisionTeacher | None = None,
    secondary_fraction: float = 0.15,
    secondary_weight: float = 0.40,
    blend_mode: str = "linear",
    primary_concurrency: int = 20,
    secondary_concurrency: int = 8,
    gold_anchor_weight_on_disagree: float = 0.50,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Rescores ONLY hard-labeled (`is_hard_label=True`) rows with native teacher APIs while
    passing already-soft targets cleanly unchanged.
    """
    hard_indices = [i for i, r in enumerate(selected_rows) if bool(r.get("is_hard_label", True))]
    pool = MultiDecisionTeacherPool(
        primary=primary,
        secondary=secondary,
        secondary_weight=secondary_weight,
        blend_mode=blend_mode,
    )
    prim_sem = asyncio.Semaphore(max(1, int(primary_concurrency)))
    sec_sem = asyncio.Semaphore(max(1, int(secondary_concurrency)))

    total_to_score = len(hard_indices)
    done_cnt = 0

    async def _score_one(pos_idx: int, row_idx: int):
        nonlocal done_cnt
        row = selected_rows[row_idx]
        q: DecisionQuestion = row["question"]
        st = row.get("state") if row.get("state") is not None else row.get("state_text", "")
        use_sec = False
        if secondary is not None and secondary_fraction > 0.0:
            if secondary_fraction >= 1.0 or ((pos_idx % 100) < int(round(secondary_fraction * 100))):
                use_sec = True
        try:
            pooled, raw_resps = await pool.score_item_async(
                st,
                [q],
                primary_sem=prim_sem,
                secondary_sem=sec_sem,
                use_secondary=use_sec,
            )
            err = None
        except Exception as exc:  # pragma: no cover
            pooled, raw_resps = {}, []
            err = f"{type(exc).__name__}: {exc}"
        done_cnt += 1
        if progress_callback and (done_cnt % 100 == 0 or done_cnt == total_to_score):
            progress_callback(done_cnt, total_to_score)
        return row_idx, pooled, raw_resps, err

    try:
        rescored_map: dict[int, tuple[dict[str, Any], list[Any], str | None]] = {}
        if hard_indices:
            res_list = await asyncio.gather(*(_score_one(pi, ri) for pi, ri in enumerate(hard_indices)))
            for ri, pooled, raw_resps, err in res_list:
                rescored_map[ri] = (pooled, raw_resps, err)
    finally:
        primary.close()
        if secondary is not None:
            secondary.close()

    parquet_rows: list[dict[str, Any]] = []
    skipped_already_soft = len(selected_rows) - len(hard_indices)
    rescored_ok = 0
    quarantined = 0
    teacher_gold_ok = 0
    usage_by_teacher: dict[str, dict[str, float]] = {}

    for idx, row in enumerate(selected_rows):
        q: DecisionQuestion = row["question"]
        orig_probs = list(row.get("target_probs") or q.target_probs)
        gold_idx = int(np.argmax(orig_probs)) if orig_probs else 0
        final_probs = orig_probs

        if idx in rescored_map:
            pooled, raw_resps, err = rescored_map[idx]
            for resp in raw_resps:
                u = usage_by_teacher.setdefault(
                    resp.teacher_name,
                    {"requests": 0, "input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
                )
                u["requests"] += 1
                u["input_tokens"] += int(resp.usage.get("input_tokens") or 0)
                u["cached_tokens"] += int(resp.usage.get("cached_tokens") or 0)
                u["output_tokens"] += int(resp.usage.get("output_tokens") or 0)
                u["cost_usd"] += float(resp.estimated_cost_usd)

            res = pooled.get(q.qid)
            if err is not None or res is None or not res.eligible:
                quarantined += 1
                continue
            probs = list(res.probs)
            if int(np.argmax(probs)) == gold_idx:
                teacher_gold_ok += 1
            elif gold_anchor_weight_on_disagree > 0.0:
                probs = _blend_with_gold_anchor(probs, gold_idx, gold_anchor_weight_on_disagree)
            final_probs = probs
            rescored_ok += 1

        q_dict = {
            q.qid: {
                "type": q.kind,
                "instructions": q.prompt,
                "criteria": {opt.id: (opt.description or opt.label) for opt in q.options},
            }
        }
        if q.kind == "noul":
            g_dict = {q.qid: {"noul": round(float(final_probs[1]), 6)}}
        else:
            g_dict = {
                q.qid: {
                    "probabilities": {opt.id: round(float(p), 6) for opt, p in zip(q.options, final_probs)}
                }
            }
        raw_st = row.get("state") if row.get("state") is not None else row.get("state_text", "")
        parquet_rows.append(
            {
                "id": str(row.get("row_id") or f"mined:{idx}"),
                "source_family": str(row.get("source_family") or "mined"),
                "source": str(row.get("source") or "flywheel/mined"),
                "workflow": "flywheel_mined_rescored",
                "state": render_state_lean_start(raw_st),
                "questions": json.dumps(q_dict, ensure_ascii=False),
                "gold": json.dumps(g_dict, ensure_ascii=False),
            }
        )

    summary = {
        "input_rows": len(selected_rows),
        "already_soft_passed_through": skipped_already_soft,
        "hard_rows_sent_to_teacher": len(hard_indices),
        "rescored_admitted": rescored_ok,
        "quarantined": quarantined,
        "admitted_total": len(parquet_rows),
        "teacher_gold_agreement": round(teacher_gold_ok / max(1, rescored_ok), 4) if rescored_ok else None,
        "total_cost_usd": round(sum(u["cost_usd"] for u in usage_by_teacher.values()), 5),
        "usage_by_teacher": usage_by_teacher,
    }
    return parquet_rows, summary


def write_mined_parquet_pack(
    parquet_rows: Sequence[Mapping[str, Any]],
    *,
    out_dir: str | Path,
    mining_stats: Mapping[str, Any],
    rescore_stats: Mapping[str, Any],
) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fpath = out / "mined_rescored_train.parquet"
    cols = ("id", "source_family", "source", "workflow", "state", "questions", "gold")
    table = pa.table({c: [r[c] for r in parquet_rows] for c in cols})
    pq.write_table(table, str(fpath), compression="zstd")
    digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
    manifest = {
        "turn_id": "flywheel_active_mined",
        "render_format": "lean_start",
        "seal_sha256": digest,
        "rows": len(parquet_rows),
        "bytes": fpath.stat().st_size,
        "mining_stats": dict(mining_stats),
        "rescore_stats": dict(rescore_stats),
    }
    (out / "mining_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
