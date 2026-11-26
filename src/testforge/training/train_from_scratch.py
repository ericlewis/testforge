"""From-Scratch Prefix-Tree UltraBERT/HF Typed Decision Trainer & Tern Parquet Adapter.

Combines all verified TestForge invariants in one standalone runnable pipeline:
  1. Pure-Python Tern Parquet parser (`ericlewis/tern-amber-like-gold-v1` &
     `ericlewis/tern-public-core-v1`) with strict zero-mass quarantine (never uniform fallback)
     and compact semantic rendering.
  2. Prefix-Tree Shared Logical RoPE sequence construction + exact global & logical-window
     (`128`) 4D SDPA masks + Sev token visibility accounting.
  3. Pre-flight startup audits BEFORE Step 1:
       - `audit_zero_wd_names == []` (zero weight decay on scales, slopes, norms, biases, queries)
       - Exact choice permutation-invariance test under CUDA BF16 autocast
  4. Plain unclamped soft CE (`w_rps=0.0`, `w_brier=0.0` default), optional frozen head warmup,
     WSD `1-sqrt` schedule, geometric LLRD, Dual EDM2 Power-Function EMA, streaming JSONL
     telemetry (`telemetry.jsonl`), and FP64 6-param calibration thermometer readout.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import glob
import hashlib
import json
import math
import os
import queue
import random
import threading
import time
from collections import Counter
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from testforge.calibration.calibrator import LogCardinalityTemperatureCalibrator
from testforge.calibration.metrics import evaluate_predictions
from testforge.core.rendering import (
    render_option_compact,
    render_option_lean_start,
    render_question_compact,
    render_question_lean_start,
    render_state_field_lines,
    render_state_lean_start,
)
from testforge.core.types import (
    KIND_TO_TYPE_ID,
    TYPE_CHOICE,
    TYPE_NOUL,
    TYPE_SCORE,
    DecisionConfig,
    DecisionQuestion,
    OptionSpec,
    softmax_np,
)
from testforge.modeling.registry import inspect_hf_model_config
from testforge.modeling.sequence import (
    BLOCK_OPTION,
    BLOCK_QUESTION,
    PackedTreeSequence,
    build_dense_tree_mask_np,
    build_prefix_tree_sequence,
)
from testforge.training.losses import (
    DEFAULT_ZERO_WD_PATTERNS,
    audit_zero_wd_names,
    wsd_lr_multiplier,
)

try:
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    from torch.nn.parallel import DistributedDataParallel as DDP

    from testforge.modeling.decision_model import TypedDecisionModel
    from testforge.training.ema_merge import DualEDM2PowerEMA
    from testforge.training.losses import (
        build_optimizer_param_groups,
        logit_distillation_loss,
        typed_proper_scoring_loss,
        within_triplet_margin_loss,
    )

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False

_TYPE_NAMES = {TYPE_NOUL: "noul", TYPE_CHOICE: "choice", TYPE_SCORE: "score"}


def _maybe_json(val: Any) -> Any:
    if isinstance(val, str):
        s = val.strip()
        if s.startswith(("{", "[")):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                return val
    return val


def build_bucketed_batches(
    items: Sequence[Any],
    batch_size: int,
    *,
    shuffle: bool = True,
    seed: int = 42,
    sync_seed: int | None = None,
    max_tokens_per_batch: int = 0,
    max_rows_per_batch: int = 0,
    target_batches: int = 0,
    pad_align: int = 64,
) -> list[list[Any]]:
    """
    Groups length-sorted items into microbatches (optionally token-budgeted) and,
    when `sync_seed` is provided, aligns batch token costs across DDP ranks by
    sorting batches descending by padded token cost before applying a shared
    permutation across ranks.
    """
    if not items:
        return []
    bs = max(1, int(batch_size))
    idxs = list(range(len(items)))

    def _pack_sorted(sorted_idxs: list[int]) -> list[list[Any]]:
        if max_tokens_per_batch <= 0:
            return [[items[i] for i in sorted_idxs[s : s + bs]] for s in range(0, len(sorted_idxs), bs)]
        row_cap = max_rows_per_batch if max_rows_per_batch > 0 else max(bs * 4, bs)
        packed: list[list[Any]] = []
        cur: list[Any] = []
        cur_max_a = 0
        for idx in sorted_idxs:
            it = items[idx]
            u_len = int(it.seq.unpadded_len)
            a_len = ((u_len + pad_align - 1) // pad_align) * pad_align
            cand_max = max(cur_max_a, a_len)
            if cur and (cand_max * (len(cur) + 1) > max_tokens_per_batch or len(cur) >= row_cap):
                packed.append(cur)
                cur = [it]
                cur_max_a = a_len
            else:
                cur.append(it)
                cur_max_a = cand_max
        if cur:
            packed.append(cur)
        return packed

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(idxs)
        mega = max(bs * 128, 4096)
        batches: list[list[Any]] = []
        for s in range(0, len(idxs), mega):
            chunk = idxs[s : s + mega]
            chunk.sort(key=lambda i: int(items[i].seq.unpadded_len), reverse=True)
            batches.extend(_pack_sorted(chunk))

        if sync_seed is not None:
            # Sort batches globally by padded token cost so rank quantiles match before shared shuffle.
            batches.sort(
                key=lambda b: (
                    max(int(it.seq.unpadded_len) for it in b) * len(b),
                    max(int(it.seq.unpadded_len) for it in b),
                ),
                reverse=True,
            )
            if 0 < target_batches < len(batches):
                batches = [batches[(i * len(batches)) // target_batches] for i in range(target_batches)]
            random.Random(sync_seed).shuffle(batches)
        else:
            rng.shuffle(batches)
        return batches

    idxs.sort(key=lambda i: int(items[i].seq.unpadded_len), reverse=True)
    return _pack_sorted(idxs)


def render_tern_state(raw_state: Any) -> str:
    """Renders structured Tern `state` JSON as recursive plain-text labeled field lines."""
    return render_state_field_lines(raw_state)


def _extract_gold_probs(
    g_spec: Mapping[str, Any],
    kind: str,
    options: Sequence[OptionSpec],
) -> list[float]:
    probs_raw = g_spec.get("probabilities")
    if isinstance(probs_raw, Mapping):
        out: list[float] = []
        for idx, opt in enumerate(options):
            if opt.id in probs_raw:
                out.append(float(probs_raw[opt.id]))
            elif str(idx) in probs_raw:
                out.append(float(probs_raw[str(idx)]))
            elif opt.label in probs_raw:
                out.append(float(probs_raw[opt.label]))
            else:
                out.append(0.0)
        return out
    if isinstance(probs_raw, Sequence) and not isinstance(probs_raw, (str, bytes)):
        if len(probs_raw) == len(options):
            return [float(x) for x in probs_raw]
    if kind == "noul" and g_spec.get("noul") is not None:
        try:
            v = float(g_spec["noul"])
            if math.isfinite(v) and 0.0 <= v <= 1.0:
                return [1.0 - v, v]
        except (TypeError, ValueError):
            return []
    lbl = g_spec.get("label")
    if lbl is not None:
        s_lbl = str(lbl)
        vec = [0.0] * len(options)
        for idx, opt in enumerate(options):
            if opt.id == s_lbl or str(idx) == s_lbl or opt.label == s_lbl:
                vec[idx] = 1.0
                return vec
    return []


def _extract_option_vector(
    raw_spec: Any,
    options: Sequence[OptionSpec],
    *,
    is_logits: bool = False,
) -> list[float] | None:
    """Extracts an ordered float vector (`teacher_probs` or `teacher_logits`) aligned to `options`."""
    spec = raw_spec
    if isinstance(spec, Mapping):
        if not is_logits and isinstance(spec.get("probabilities"), Mapping):
            spec = spec["probabilities"]
        elif is_logits and isinstance(spec.get("logits"), Mapping):
            spec = spec["logits"]

    vals: list[float] = []
    if isinstance(spec, Mapping):
        for idx, opt in enumerate(options):
            if opt.id in spec:
                vals.append(float(spec[opt.id]))
            elif str(idx) in spec:
                vals.append(float(spec[str(idx)]))
            elif opt.label in spec:
                vals.append(float(spec[opt.label]))
            else:
                return None
    elif isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        if len(spec) != len(options):
            return None
        vals = [float(x) for x in spec]
    else:
        return None

    if len(vals) != len(options) or any(not math.isfinite(x) for x in vals):
        return None
    if not is_logits:
        if any(x < 0.0 for x in vals):
            return None
        tot = sum(vals)
        if tot <= 1e-12:
            return None
        vals = [x / tot for x in vals]
    return vals


def parse_tern_parquet_row(
    row: Mapping[str, Any],
    *,
    render_format: str = "compact",
    teacher_probs_col: str = "teacher_probs",
    teacher_logits_col: str = "teacher_logits",
) -> tuple[list[dict[str, Any]], int]:
    """
    Parses one row from `tern-amber-like-gold-v1` or `tern-public-core-v1`.
    Returns `(admitted_examples, quarantined_count)` where every admitted example has
    a validated, normalized `DecisionQuestion` (`eligible_soft_target == True`), plus
    optional `triplet_id`, `teacher_probs`, and `teacher_logits`.
    """
    state_text = (
        render_state_lean_start(row.get("state"))
        if render_format == "lean_start"
        else render_tern_state(row.get("state"))
    )
    q_dict = _maybe_json(row.get("questions"))
    g_dict = _maybe_json(row.get("gold"))
    if not isinstance(q_dict, Mapping) or not isinstance(g_dict, Mapping):
        return [], 1

    tp_dict = _maybe_json(row.get(teacher_probs_col)) if teacher_probs_col in row else None
    tl_dict = _maybe_json(row.get(teacher_logits_col)) if teacher_logits_col in row else None
    triplet_id = str(row.get("triplet_id") or "").strip()

    fam = str(row.get("source_family") or row.get("source") or row.get("workflow") or "unknown")
    row_id = str(row.get("id") or row.get("example_id") or "")

    admitted: list[dict[str, Any]] = []
    quarantined = 0

    for qid, raw_q in q_dict.items():
        if not isinstance(raw_q, Mapping):
            quarantined += 1
            continue
        kind = str(raw_q.get("type") or raw_q.get("kind") or "").lower()
        if kind not in KIND_TO_TYPE_ID:
            quarantined += 1
            continue
        raw_instr = raw_q.get("instructions") if raw_q.get("instructions") is not None else raw_q.get("prompt")
        if isinstance(raw_instr, Mapping):
            prompt = json.dumps(raw_instr, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        else:
            prompt = str(raw_instr or "").strip()
        criteria = raw_q.get("criteria")

        options: list[OptionSpec] = []
        if isinstance(criteria, Mapping):
            keys = list(criteria.keys())
            if kind == "noul":
                low_map = {str(k).lower(): k for k in keys}
                if "false" in low_map and "true" in low_map:
                    keys = [low_map["false"], low_map["true"]]
                elif "no" in low_map and "yes" in low_map:
                    keys = [low_map["no"], low_map["yes"]]
            for k in keys:
                options.append(OptionSpec(id=str(k), label=str(k), description=str(criteria[k] or "")))
        elif isinstance(criteria, Sequence) and not isinstance(criteria, (str, bytes)):
            for idx, desc in enumerate(criteria):
                options.append(OptionSpec(id=str(idx), label=str(idx), description=str(desc or "")))
        else:
            quarantined += 1
            continue

        raw_g = g_dict.get(qid)
        if not isinstance(raw_g, Mapping):
            quarantined += 1
            continue
        probs = _extract_gold_probs(raw_g, kind, options)
        dq = DecisionQuestion(
            qid=str(qid),
            kind=kind,  # type: ignore[arg-type]
            prompt=prompt,
            options=options,
            target_probs=probs,
        ).normalize_(allow_uniform_fallback=False)

        if not dq.eligible_soft_target:
            quarantined += 1
            continue

        t_probs: list[float] | None = None
        if isinstance(tp_dict, Mapping):
            if qid in tp_dict:
                t_probs = _extract_option_vector(tp_dict[qid], options, is_logits=False)
            elif len(q_dict) == 1:
                t_probs = _extract_option_vector(tp_dict, options, is_logits=False)

        t_logits: list[float] | None = None
        if isinstance(tl_dict, Mapping):
            if qid in tl_dict:
                t_logits = _extract_option_vector(tl_dict[qid], options, is_logits=True)
            elif len(q_dict) == 1:
                t_logits = _extract_option_vector(tl_dict, options, is_logits=True)

        admitted.append(
            {
                "row_id": f"{row_id}:{qid}" if row_id else str(qid),
                "source_family": fam,
                "source": str(row.get("source") or row.get("workflow") or fam),
                "triplet_id": triplet_id,
                "raw_state": row.get("state"),
                "state_text": state_text,
                "question": dq,
                "teacher_probs": t_probs,
                "teacher_logits": t_logits,
            }
        )

    return admitted, quarantined


def _ddp_shard_key(row: Mapping[str, Any], *, row_idx: int) -> str:
    """Returns a deterministic shard key that keeps triplet groups & shared non-empty states co-located."""
    tid = row.get("triplet_id")
    if tid:
        return f"tid:{tid}"
    raw_state = row.get("state")
    state_key = (
        raw_state
        if isinstance(raw_state, str)
        else json.dumps(raw_state, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
    if state_key.strip() in ("", "{}", "[]", "null"):
        rid = row.get("id") or row.get("example_id") or ""
        q_raw = row.get("questions")
        q_key = (
            q_raw
            if isinstance(q_raw, str)
            else json.dumps(q_raw, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )
        return f"empty:{row_idx}:{rid}:{q_key[:64]}"
    return state_key


def load_tern_parquet_examples(
    parquet_patterns: Sequence[str | Path],
    *,
    max_rows: int | None = None,
    seed: int = 42,
    render_format: str = "compact",
    teacher_probs_col: str = "teacher_probs",
    teacher_logits_col: str = "teacher_logits",
    ddp_rank: int = 0,
    ddp_world_size: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Loads & parses Tern Parquet files with strict zero-mass quarantine accounting."""
    import pyarrow.parquet as pq

    if ddp_world_size < 1 or not (0 <= ddp_rank < ddp_world_size):
        raise ValueError(f"Invalid DDP shard spec: rank={ddp_rank}, world_size={ddp_world_size}")

    files: list[str] = []
    for pat in parquet_patterns:
        s = str(pat)
        matched = sorted(glob.glob(s))
        files.extend(matched if matched else [s])

    examples: list[dict[str, Any]] = []
    quarantined_total = 0
    rows_read = 0
    rows_scanned = 0
    counts_by_type = {"noul": 0, "choice": 0, "score": 0}

    cand_cols = (
        "id",
        "example_id",
        "source_family",
        "source",
        "workflow",
        "triplet_id",
        "mechanism",
        "state",
        "questions",
        "gold",
        teacher_probs_col,
        teacher_logits_col,
    )
    for fpath in files:
        pf = pq.ParquetFile(fpath)
        cols = set(pf.schema_arrow.names)
        keep = [c for c in dict.fromkeys(cand_cols) if c in cols]
        for batch in pf.iter_batches(batch_size=8192, columns=keep):
            for row in batch.to_pylist():
                idx = rows_scanned
                rows_scanned += 1
                if ddp_world_size > 1:
                    skey = _ddp_shard_key(row, row_idx=idx)
                    digest = hashlib.md5(skey.encode("utf-8")).digest()
                    if int.from_bytes(digest[:4], "little") % ddp_world_size != ddp_rank:
                        continue
                rows_read += 1
                adm, q_cnt = parse_tern_parquet_row(
                    row,
                    render_format=render_format,
                    teacher_probs_col=teacher_probs_col,
                    teacher_logits_col=teacher_logits_col,
                )
                quarantined_total += q_cnt
                for ex in adm:
                    counts_by_type[ex["question"].kind] += 1
                    examples.append(ex)

    local_max = (
        math.ceil(max_rows / ddp_world_size) if (max_rows is not None and ddp_world_size > 1) else max_rows
    )
    if local_max is not None and len(examples) > local_max:
        rng = random.Random(seed + ddp_rank)
        rng.shuffle(examples)
        examples = examples[:local_max]
        counts_by_type = {"noul": 0, "choice": 0, "score": 0}
        for ex in examples:
            counts_by_type[ex["question"].kind] += 1

    return examples, {
        "files": len(files),
        "rows_read": rows_read,
        "rows_scanned": rows_scanned,
        "admitted_examples": len(examples),
        "quarantined_questions": quarantined_total,
        "counts_by_type": counts_by_type,
    }


@dataclass
class TokenizedTreeItem:
    seq: PackedTreeSequence
    q_type: int
    target_probs: list[float]
    state_truncated: bool
    q_types_list: list[int] | None = None
    target_probs_list: list[list[float]] | None = None
    teacher_probs: list[float] | None = None
    teacher_logits: list[float] | None = None
    group_id: str | None = None
    teacher_probs_list: list[list[float] | None] | None = None
    teacher_logits_list: list[list[float] | None] | None = None
    group_ids_list: list[str | None] | None = None
    source_index: int | None = None
    source_indices_list: list[int] | None = None

    @property
    def resolved_q_types(self) -> list[int]:
        return list(self.q_types_list) if self.q_types_list is not None else [self.q_type]

    @property
    def resolved_targets(self) -> list[list[float]]:
        return list(self.target_probs_list) if self.target_probs_list is not None else [self.target_probs]

    @property
    def resolved_teacher_probs(self) -> list[list[float] | None]:
        if self.teacher_probs_list is not None:
            return list(self.teacher_probs_list)
        return [self.teacher_probs]

    @property
    def resolved_teacher_logits(self) -> list[list[float] | None]:
        if self.teacher_logits_list is not None:
            return list(self.teacher_logits_list)
        return [self.teacher_logits]

    @property
    def resolved_group_ids(self) -> list[str | None]:
        if self.group_ids_list is not None:
            return list(self.group_ids_list)
        return [self.group_id]

    @property
    def resolved_source_indices(self) -> list[int | None]:
        if self.source_indices_list is not None:
            return list(self.source_indices_list)
        return [self.source_index]


def pretokenize_examples(
    examples: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_seq_len: int = 1024,
    pad_token_id: int = 0,
    sep_token_id: int | None = None,
    bos_token_id: int | None = None,
    render_format: str = "compact",
    layout: str = "state_first",
    permute_choice_options: bool = False,
    seed: int = 42,
    pack_shared_state: bool = False,
    max_questions_per_seq: int = 8,
    state_to_instructions_prob: float = 0.0,
    prepend_bos: bool = False,
) -> tuple[list[TokenizedTreeItem], dict[str, Any]]:
    """
    Tokenizes examples ONCE upfront with exact Q+O budgeting first (options NEVER truncated)
    and logs Sev State Visibility Accounting (`state_truncated_rows`, `min_state_coverage`).
    When `pack_shared_state=True`, bundles multiple questions sharing identical `state_text`
    into a single Prefix-Tree sequence so shared State encoding is computed once.
    """
    prepared: list[dict[str, Any]] = []
    skipped_too_long = 0
    sep_unit = 1 if sep_token_id is not None else 0
    seq_bos_id = (
        int(bos_token_id)
        if (layout != "state_first" and (render_format == "lean_start" or prepend_bos) and bos_token_id is not None)
        else None
    )
    bos_unit = 1 if seq_bos_id is not None else 0
    state_counts = Counter(ex["state_text"] for ex in examples) if state_to_instructions_prob > 0.0 else None

    for ex_idx, ex in enumerate(examples):
        q: DecisionQuestion = ex["question"]
        ex_state_text = ex["state_text"]
        if render_format == "lean_start":
            q_str = render_question_lean_start(q)
            opt_strs = [render_option_lean_start(o) for o in q.options]
        else:
            q_str = render_question_compact(q)
            opt_strs = [render_option_compact(o, q.kind, i) for i, o in enumerate(q.options)]

        if (
            state_to_instructions_prob > 0.0
            and state_counts is not None
            and ex_state_text not in ("", "{}")
            and len(ex_state_text) <= 2400
            and (not pack_shared_state or state_counts[ex_state_text] == 1)
            and not str(ex.get("triplet_id") or "").strip()
            and random.Random(int(seed) + ex_idx * 173).random() < state_to_instructions_prob
        ):
            moved = render_state_field_lines(ex_state_text).strip() or ex_state_text
            q_str = f"{q_str}\n\n{moved}" if q_str else moved
            ex_state_text = "{}" if render_format == "lean_start" else ""

        s_ids = tokenizer.encode(ex_state_text, add_special_tokens=False)
        if layout == "state_first" and (render_format == "lean_start" or prepend_bos) and bos_token_id is not None:
            s_ids = [int(bos_token_id)] + list(s_ids)
        q_ids = tokenizer.encode(q_str, add_special_tokens=False)
        o_ids = [tokenizer.encode(s, add_special_tokens=False) for s in opt_strs]
        tgt_probs = list(q.target_probs)
        tp = list(ex["teacher_probs"]) if ex.get("teacher_probs") is not None else None
        tl = list(ex["teacher_logits"]) if ex.get("teacher_logits") is not None else None

        if permute_choice_options and q.kind == "choice" and len(o_ids) >= 2:
            perm = list(range(len(o_ids)))
            random.Random(int(seed) + ex_idx * 131).shuffle(perm)
            o_ids = [o_ids[j] for j in perm]
            tgt_probs = [tgt_probs[j] for j in perm]
            if tp is not None and len(tp) == len(perm):
                tp = [tp[j] for j in perm]
            if tl is not None and len(tl) == len(perm):
                tl = [tl[j] for j in perm]

        qo_len = len(q_ids) + sum(len(o) for o in o_ids) + sep_unit * (1 + len(o_ids))
        if qo_len + bos_unit >= max_seq_len:
            skipped_too_long += 1
            continue

        gid = str(ex.get("triplet_id") or "").strip() or None
        prepared.append(
            {
                "source_index": ex_idx,
                "state_text": ex_state_text,
                "s_ids": s_ids,
                "q_ids": q_ids,
                "o_ids": o_ids,
                "qo_len": qo_len,
                "q_type": q.type_id,
                "target_probs": tgt_probs,
                "teacher_probs": tp,
                "teacher_logits": tl,
                "group_id": gid,
            }
        )

    items: list[TokenizedTreeItem] = []
    state_trunc_rows = 0
    token_lens: list[int] = []
    unpacked_token_sum = 0

    def _emit_packed(group: Sequence[Mapping[str, Any]]) -> None:
        nonlocal state_trunc_rows, unpacked_token_sum
        s_ids = group[0]["s_ids"]
        total_qo = sum(int(g["qo_len"]) for g in group)
        was_trunc = len(s_ids) > (max_seq_len - bos_unit - total_qo)
        if was_trunc:
            state_trunc_rows += len(group)
        seq = build_prefix_tree_sequence(
            state_ids=s_ids,
            question_ids_list=[g["q_ids"] for g in group],
            option_ids_nested=[g["o_ids"] for g in group],
            max_seq_len=max_seq_len,
            pad_token_id=pad_token_id,
            pad_multiple=1,
            bos_token_id=seq_bos_id,
            sep_token_id=sep_token_id,
            layout=layout,  # type: ignore[arg-type]
        )
        qtypes = [int(g["q_type"]) for g in group]
        tgts = [list(g["target_probs"]) for g in group]
        tprobs = [list(g["teacher_probs"]) if g["teacher_probs"] is not None else None for g in group]
        tlogits = [list(g["teacher_logits"]) if g["teacher_logits"] is not None else None for g in group]
        gids = [g["group_id"] for g in group]
        sidxs = [int(g["source_index"]) for g in group]
        multi = len(group) > 1
        items.append(
            TokenizedTreeItem(
                seq=seq,
                q_type=qtypes[0],
                target_probs=tgts[0],
                state_truncated=was_trunc,
                q_types_list=qtypes if multi else None,
                target_probs_list=tgts if multi else None,
                teacher_probs=tprobs[0],
                teacher_logits=tlogits[0],
                group_id=gids[0],
                teacher_probs_list=tprobs if multi else None,
                teacher_logits_list=tlogits if multi else None,
                group_ids_list=gids if multi else None,
                source_index=sidxs[0],
                source_indices_list=sidxs if multi else None,
            )
        )
        token_lens.append(seq.unpadded_len)
        for g in group:
            unpacked_token_sum += min(max_seq_len, len(s_ids) + int(g["qo_len"]))

    if not pack_shared_state:
        for entry in prepared:
            _emit_packed([entry])
    else:
        by_state: dict[str, list[dict[str, Any]]] = {}
        state_order: list[str] = []
        solo_entries: list[dict[str, Any]] = []
        for entry in prepared:
            st_key = entry["state_text"]
            if st_key.strip() in ("", "{}", "[]", "null"):
                solo_entries.append(entry)
                continue
            if st_key not in by_state:
                by_state[st_key] = []
                state_order.append(st_key)
            by_state[st_key].append(entry)

        for entry in solo_entries:
            _emit_packed([entry])

        max_q = max(1, int(max_questions_per_seq))
        for st_key in state_order:
            grp = by_state[st_key]
            s_len = len(grp[0]["s_ids"])
            cur_batch: list[dict[str, Any]] = []
            cur_qo = 0
            for entry in grp:
                cand_qo = cur_qo + int(entry["qo_len"])
                fits_no_extra_trunc = (bos_unit + s_len + cand_qo <= max_seq_len)
                can_join = (
                    cur_batch
                    and len(cur_batch) < max_q
                    and fits_no_extra_trunc
                )
                if can_join:
                    cur_batch.append(entry)
                    cur_qo = cand_qo
                else:
                    if cur_batch:
                        _emit_packed(cur_batch)
                    cur_batch = [entry]
                    cur_qo = int(entry["qo_len"])
            if cur_batch:
                _emit_packed(cur_batch)

    packed_tok_sum = sum(token_lens)
    savings = (1.0 - packed_tok_sum / max(1, unpacked_token_sum)) if unpacked_token_sum > 0 else 0.0
    vis = {
        "tokenized_items": len(items),
        "unpacked_questions": len(prepared),
        "skipped_qo_exceeds_max_seq_len": skipped_too_long,
        "state_truncated_rows": state_trunc_rows,
        "state_truncated_frac": round(state_trunc_rows / max(1, len(prepared)), 5),
        "mean_unpadded_tokens": round(float(np.mean(token_lens)) if token_lens else 0.0, 2),
        "p95_unpadded_tokens": round(float(np.percentile(token_lens, 95)) if token_lens else 0.0, 2),
        "max_unpadded_tokens": int(max(token_lens)) if token_lens else 0,
        "token_savings_frac": round(float(max(0.0, savings)), 4),
    }
    return items, vis


def iter_triplet_collocated_batches(
    items: Sequence[TokenizedTreeItem],
    batch_size: int,
    *,
    shuffle: bool = True,
    seed: int = 42,
) -> Iterator[list[TokenizedTreeItem]]:
    """
    Yields length-bucketed batches while keeping all items sharing the same `group_id`
    (e.g. a 3-doc NLI triplet) intact inside a single microbatch.
    """
    grouped: dict[str, list[int]] = {}
    units: list[list[int]] = []
    unit_refs: dict[str, int] = {}

    for idx, it in enumerate(items):
        gids = [g for g in it.resolved_group_ids if g]
        if gids and len(set(gids)) == 1 and len(gids) == len(it.resolved_q_types):
            gid = gids[0]
            if gid not in grouped:
                grouped[gid] = [idx]
                unit_refs[gid] = len(units)
                units.append(grouped[gid])
            else:
                grouped[gid].append(idx)
        else:
            units.append([idx])

    b_cap = max(1, int(batch_size))
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(units)
        mega = b_cap * 32
        ordered_units: list[list[int]] = []
        for s in range(0, len(units), mega):
            chunk = units[s : s + mega]
            chunk.sort(key=lambda u: max(items[i].seq.unpadded_len for i in u), reverse=True)
            ordered_units.extend(chunk)
    else:
        ordered_units = sorted(
            units,
            key=lambda u: max(items[i].seq.unpadded_len for i in u),
            reverse=True,
        )

    batches: list[list[TokenizedTreeItem]] = []
    cur: list[TokenizedTreeItem] = []
    for u in ordered_units:
        u_items = [items[i] for i in u]
        if cur and len(cur) + len(u_items) > b_cap:
            batches.append(cur)
            cur = []
        if len(u_items) >= b_cap:
            batches.append(u_items)
        else:
            cur.extend(u_items)
    if cur:
        batches.append(cur)

    if shuffle:
        rng = random.Random(seed + 101)
        rng.shuffle(batches)
    for b in batches:
        yield b


if _HAS_TORCH:

    def _to_device(arr: np.ndarray, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Creates tensor cleanly from NumPy and uses CUDA pinned memory when `device` is GPU."""
        t = torch.from_numpy(arr)
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype=dtype)
        if device.type == "cuda":
            return t.pin_memory().to(device=device, non_blocking=True)
        return t.to(device=device)

    def collate_tree_batch(
        items: Sequence[TokenizedTreeItem],
        *,
        local_window_radius: int | None,
        pad_token_id: int = 0,
        pad_multiple: int = 64,
        option_pad_multiple: int = 1,
        allow_state_to_single_q: bool = False,
        attention_mode: str = "tree",
        skip_dense_masks: bool = False,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        B = len(items)
        raw_max_l = max(it.seq.unpadded_len for it in items)
        L = ((raw_max_l + pad_multiple - 1) // pad_multiple) * pad_multiple
        all_q_lists = [it.resolved_q_types for it in items]
        all_t_lists = [it.resolved_targets for it in items]
        all_tp_lists = [it.resolved_teacher_probs for it in items]
        all_tl_lists = [it.resolved_teacher_logits for it in items]
        all_gid_lists = [it.resolved_group_ids for it in items]

        Q_total = sum(len(t) for t in all_t_lists)
        raw_max_k = max(len(t) for ts in all_t_lists for t in ts)
        opt_m = max(1, int(option_pad_multiple))
        max_k = ((raw_max_k + opt_m - 1) // opt_m) * opt_m if opt_m > 1 else raw_max_k

        drop_dense = attention_mode == "flat" and bool(skip_dense_masks)
        in_ids = np.full((B, L), pad_token_id, dtype=np.int64)
        pos_ids = np.zeros((B, L), dtype=np.int64)
        attn_mask_2d = np.zeros((B, L), dtype=np.int64) if attention_mode == "flat" else None
        g_mask = None if drop_dense else np.zeros((B, L, L), dtype=bool)
        l_mask = None if (drop_dense or local_window_radius is None) else np.zeros((B, L, L), dtype=bool)
        q_seq_idx = np.zeros((Q_total,), dtype=np.int64)
        q_tok = np.zeros((Q_total, L), dtype=bool)
        o_tok = np.zeros((Q_total, max_k, L), dtype=bool)
        q_spans = np.zeros((Q_total, 2), dtype=np.int64)
        opt_spans = np.zeros((Q_total, max_k, 2), dtype=np.int64)
        o_val = np.zeros((Q_total, max_k), dtype=bool)
        targets = np.zeros((Q_total, max_k), dtype=np.float32)
        q_types = np.zeros((Q_total,), dtype=np.int64)
        q_num = np.zeros((Q_total,), dtype=np.int64)
        group_ids = np.full((Q_total,), -1, dtype=np.int64)
        t_probs = np.zeros((Q_total, max_k), dtype=np.float32)
        has_tp = np.zeros((Q_total,), dtype=bool)
        t_logits = np.zeros((Q_total, max_k), dtype=np.float32)
        has_tl = np.zeros((Q_total,), dtype=bool)
        gid_map: dict[str, int] = {}

        q_row = 0
        all_contiguous_spans = True
        for b, it in enumerate(items):
            seq = it.seq
            ul = seq.unpadded_len
            in_ids[b, :ul] = seq.input_ids[:ul]
            if attention_mode == "flat":
                idx = np.arange(ul, dtype=np.int64)
                pos_ids[b, :ul] = idx
                if attn_mask_2d is not None:
                    attn_mask_2d[b, :ul] = 1
                if g_mask is not None:
                    g_mask[b, :ul, :ul] = True
                if l_mask is not None and local_window_radius is not None:
                    l_mask[b, :ul, :ul] = np.abs(idx[:, None] - idx[None, :]) <= int(local_window_radius)
            else:
                assert g_mask is not None
                pos_ids[b, :ul] = seq.logical_pos[:ul]

                # Masks computed on exact unpadded length `ul`, then placed into `[ul, ul]` slice!
                g_sub = build_dense_tree_mask_np(
                    seq,
                    is_causal=False,
                    local_window_radius=None,
                    allow_state_to_single_q=allow_state_to_single_q,
                )
                g_mask[b, :ul, :ul] = g_sub[:ul, :ul]
                if l_mask is not None and local_window_radius is not None:
                    l_sub = build_dense_tree_mask_np(
                        seq,
                        is_causal=False,
                        local_window_radius=local_window_radius,
                        allow_state_to_single_q=allow_state_to_single_q,
                    )
                    l_mask[b, :ul, :ul] = l_sub[:ul, :ul]

            for qi, (qt, tgt, tp, tl, gid) in enumerate(
                zip(all_q_lists[b], all_t_lists[b], all_tp_lists[b], all_tl_lists[b], all_gid_lists[b])
            ):
                q_seq_idx[q_row] = b
                qs, qe = seq.question_spans[qi]
                if qe > qs:
                    q_tok[q_row, qs:qe] = True
                    q_spans[q_row, 0] = qs
                    q_spans[q_row, 1] = qe
                else:
                    q_tok[q_row, (seq.block_kind[:ul] == BLOCK_QUESTION) & (seq.qix[:ul] == qi)] = True
                    all_contiguous_spans = False

                k = len(tgt)
                q_types[q_row] = qt
                q_num[q_row] = k
                o_val[q_row, :k] = True
                targets[q_row, :k] = np.asarray(tgt, dtype=np.float32)
                if gid:
                    if gid not in gid_map:
                        gid_map[gid] = len(gid_map)
                    group_ids[q_row] = gid_map[gid]
                if tp is not None and len(tp) == k:
                    t_probs[q_row, :k] = np.asarray(tp, dtype=np.float32)
                    has_tp[q_row] = True
                if tl is not None and len(tl) == k:
                    t_logits[q_row, :k] = np.asarray(tl, dtype=np.float32)
                    has_tl[q_row] = True
                for oi, (os_, oe_) in enumerate(seq.option_spans[qi]):
                    if oe_ > os_:
                        o_tok[q_row, oi, os_:oe_] = True
                        opt_spans[q_row, oi, 0] = os_
                        opt_spans[q_row, oi, 1] = oe_
                    else:
                        o_tok[
                            q_row,
                            oi,
                            (seq.block_kind[:ul] == BLOCK_OPTION) & (seq.qix[:ul] == qi) & (seq.oix[:ul] == oi),
                        ] = True
                        all_contiguous_spans = False
                q_row += 1

        batch: dict[str, torch.Tensor] = {
            "input_ids": _to_device(in_ids, device),
            "pos_ids": _to_device(pos_ids, device),
            "q_seq_index": _to_device(q_seq_idx, device, torch.long),
            "q_token_mask": _to_device(q_tok, device),
            "opt_token_masks": _to_device(o_tok, device),
            "opt_valid": _to_device(o_val, device),
            "targets": _to_device(targets, device),
            "q_types": _to_device(q_types, device, torch.long),
            "q_num_opts": _to_device(q_num, device, torch.long),
            "group_ids": _to_device(group_ids, device, torch.long),
            "teacher_probs": _to_device(t_probs, device),
            "has_teacher_probs": _to_device(has_tp, device, torch.bool),
            "teacher_logits": _to_device(t_logits, device),
            "has_teacher_logits": _to_device(has_tl, device, torch.bool),
        }
        if g_mask is not None:
            batch["global_mask"] = _to_device(g_mask, device)
        if attn_mask_2d is not None:
            batch["attention_mask_2d"] = _to_device(attn_mask_2d, device, torch.long)
        if all_contiguous_spans:
            batch["q_spans"] = _to_device(q_spans, device, torch.long)
            batch["opt_spans"] = _to_device(opt_spans, device, torch.long)
        if l_mask is not None:
            batch["local_mask"] = _to_device(l_mask, device)
        return batch

    def _prefetch_collated_batches(
        chunks: Sequence[list[TokenizedTreeItem]],
        collate_fn: Any,
        *,
        max_prefetch: int = 3,
        cuda_device: torch.device | None = None,
    ) -> Iterator[dict[str, torch.Tensor]]:
        """Prefetches CPU-collated + pinned-transferred microbatches on a background daemon thread."""
        if max_prefetch <= 0 or len(chunks) <= 1:
            for chunk in chunks:
                yield collate_fn(chunk)
            return

        q: queue.Queue[Any] = queue.Queue(maxsize=max_prefetch)
        sentinel = object()
        stop_ev = threading.Event()

        def _worker() -> None:
            try:
                if cuda_device is not None and cuda_device.type == "cuda":
                    torch.cuda.set_device(0 if cuda_device.index is None else cuda_device.index)
                for chunk in chunks:
                    if stop_ev.is_set():
                        return
                    batch = collate_fn(chunk)
                    while not stop_ev.is_set():
                        try:
                            q.put((True, batch), timeout=0.1)
                            break
                        except queue.Full:
                            continue
                if not stop_ev.is_set():
                    while not stop_ev.is_set():
                        try:
                            q.put((True, sentinel), timeout=0.1)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:  # pragma: no cover
                while not stop_ev.is_set():
                    try:
                        q.put((False, exc), timeout=0.1)
                        break
                    except queue.Full:
                        continue

        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()
        try:
            while True:
                ok, payload = q.get()
                if not ok:
                    raise payload
                if payload is sentinel:
                    break
                yield payload
        finally:
            stop_ev.set()
            worker.join(timeout=2.0)

    def iter_bucketed_batches(
        items: Sequence[TokenizedTreeItem],
        batch_size: int,
        *,
        shuffle: bool = True,
        seed: int = 42,
        sync_seed: int | None = None,
        max_tokens_per_batch: int = 0,
        max_rows_per_batch: int = 0,
    ) -> Iterator[list[TokenizedTreeItem]]:
        for b in build_bucketed_batches(
            items,
            batch_size,
            shuffle=shuffle,
            seed=seed,
            sync_seed=sync_seed,
            max_tokens_per_batch=max_tokens_per_batch,
            max_rows_per_batch=max_rows_per_batch,
        ):
            yield b

    @contextlib.contextmanager
    def _temporary_shadow(model: nn.Module, shadow: Mapping[str, torch.Tensor] | None):
        if shadow is None:
            yield
            return
        orig: dict[str, torch.Tensor] = {}
        try:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in shadow:
                        orig[name] = p.detach().clone()
                        p.copy_(shadow[name].to(device=p.device, dtype=p.dtype))
            yield
        finally:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in orig:
                        p.copy_(orig[name])

    @torch.no_grad()
    def evaluate_items(
        model: TypedDecisionModel,
        items: Sequence[TokenizedTreeItem],
        *,
        batch_size: int,
        pad_token_id: int,
        device: torch.device,
        shadow: Mapping[str, torch.Tensor] | None = None,
        calibrator: LogCardinalityTemperatureCalibrator | None = None,
        allow_state_to_single_q: bool | None = None,
        attention_mode: str = "tree",
    ) -> dict[str, Any]:
        model.eval()
        logits_list: list[list[float]] = []
        raw_probs: list[list[float]] = []
        targets_list: list[list[float]] = []
        q_types_list: list[int] = []

        loc_rad = model.backbone_spec.local_window_radius
        attn_impl = str(getattr(getattr(model.backbone, "config", None), "_attn_implementation", ""))
        use_flat_2d = attention_mode == "flat" and (
            attn_impl in ("flash_attention_2", "flex_attention") or model.backbone_spec.model_type == "klm"
        )
        s2q = (
            model.decision_config.allow_state_to_single_q
            if allow_state_to_single_q is None
            else bool(allow_state_to_single_q)
        )
        with _temporary_shadow(model, shadow):
            eval_mb = max(int(batch_size), 32)
            for chunk in iter_bucketed_batches(
                items,
                eval_mb,
                shuffle=False,
                max_tokens_per_batch=32768,
                max_rows_per_batch=max(eval_mb, 64),
            ):
                batch = collate_tree_batch(
                    chunk,
                    local_window_radius=loc_rad,
                    pad_token_id=pad_token_id,
                    allow_state_to_single_q=s2q,
                    attention_mode=attention_mode,
                    skip_dense_masks=use_flat_2d,
                    device=device,
                )
                logits = model.forward_tree_batch(batch).cpu().float().numpy()
                q_row = 0
                for it in chunk:
                    for qt, tgt in zip(it.resolved_q_types, it.resolved_targets):
                        k = len(tgt)
                        z = logits[q_row, :k].astype(np.float64)
                        logits_list.append(z.tolist())
                        raw_probs.append(softmax_np(z).tolist())
                        targets_list.append(tgt)
                        q_types_list.append(qt)
                        q_row += 1

        overall_raw = {k: round(v, 5) for k, v in evaluate_predictions(raw_probs, targets_list, q_types_list).items()}
        by_prim: dict[str, Any] = {}
        for qt_id, qname in _TYPE_NAMES.items():
            sub = [i for i, qt in enumerate(q_types_list) if qt == qt_id]
            if sub:
                by_prim[qname] = {
                    k: round(v, 5)
                    for k, v in evaluate_predictions(
                        [raw_probs[i] for i in sub],
                        [targets_list[i] for i in sub],
                        [qt_id] * len(sub),
                    ).items()
                }

        out: dict[str, Any] = {"overall": overall_raw, "by_primitive": by_prim}
        if calibrator is not None:
            cal_probs = [calibrator.calibrate_probs(z, qt).tolist() for z, qt in zip(logits_list, q_types_list)]
            out["overall_calibrated"] = {
                k: round(v, 5) for k, v in evaluate_predictions(cal_probs, targets_list, q_types_list).items()
            }
        out["_cache"] = {"logits": logits_list, "targets": targets_list, "q_types": q_types_list}
        return out

    @torch.no_grad()
    def verify_prefix_tree_permutation_invariance(
        model: TypedDecisionModel,
        tokenizer: Any,
        *,
        pad_token_id: int,
        sep_token_id: int | None,
        device: torch.device,
        attention_mode: str = "tree",
        layout: str = "state_first",
        bos_token_id: int | None = None,
    ) -> dict[str, Any]:
        """Startup self-test on a 4-way Choice example verifying 0 flips under menu rotation."""
        model.eval()
        state_toks = tokenizer.encode(
            "Technician Alex noted: The loaner unit passed verification test. Customer unit pending.",
            add_special_tokens=False,
        )
        q_toks = tokenizer.encode("[choice] Which device does the passing test refer to?", add_special_tokens=False)
        opts_orig = [
            "Customer Unit: The customer's own original device.",
            "Loaner: The temporary loaner device.",
            "Other: A third spare fixture.",
            "Unresolved: Ambiguous or missing evidence.",
        ]
        perm = [2, 3, 0, 1]
        inv_perm = [perm.index(i) for i in range(4)]

        item_a = TokenizedTreeItem(
            seq=build_prefix_tree_sequence(
                state_toks,
                [q_toks],
                [[tokenizer.encode(s, add_special_tokens=False) for s in opts_orig]],
                max_seq_len=512,
                pad_token_id=pad_token_id,
                pad_multiple=1,
                bos_token_id=bos_token_id,
                sep_token_id=sep_token_id,
                layout=layout,  # type: ignore[arg-type]
            ),
            q_type=TYPE_CHOICE,
            target_probs=[0.0, 1.0, 0.0, 0.0],
            state_truncated=False,
        )
        item_b = TokenizedTreeItem(
            seq=build_prefix_tree_sequence(
                state_toks,
                [q_toks],
                [[tokenizer.encode(opts_orig[i], add_special_tokens=False) for i in perm]],
                max_seq_len=512,
                pad_token_id=pad_token_id,
                pad_multiple=1,
                bos_token_id=bos_token_id,
                sep_token_id=sep_token_id,
                layout=layout,  # type: ignore[arg-type]
            ),
            q_type=TYPE_CHOICE,
            target_probs=[0.0, 0.0, 0.0, 1.0],
            state_truncated=False,
        )
        loc_rad = model.backbone_spec.local_window_radius
        attn_impl = str(getattr(getattr(model.backbone, "config", None), "_attn_implementation", ""))
        use_flat_2d = attention_mode == "flat" and (
            attn_impl in ("flash_attention_2", "flex_attention") or model.backbone_spec.model_type == "klm"
        )
        s2q = model.decision_config.allow_state_to_single_q
        ba = collate_tree_batch(
            [item_a],
            local_window_radius=loc_rad,
            pad_token_id=pad_token_id,
            allow_state_to_single_q=s2q,
            attention_mode=attention_mode,
            skip_dense_masks=use_flat_2d,
            device=device,
        )
        bb = collate_tree_batch(
            [item_b],
            local_window_radius=loc_rad,
            pad_token_id=pad_token_id,
            allow_state_to_single_q=s2q,
            attention_mode=attention_mode,
            skip_dense_masks=use_flat_2d,
            device=device,
        )
        za = model.forward_tree_batch(ba)[0].cpu().float()
        zb = model.forward_tree_batch(bb)[0].cpu().float()[inv_perm]
        max_diff = float((za - zb).abs().max().item())
        winner_flipped = int(za.argmax()) != int(zb.argmax())
        if attention_mode == "flat":
            return {
                "skipped_for_flat_mode": True,
                "winner_flipped": winner_flipped,
                "max_abs_logit_diff": round(max_diff, 6),
            }
        if winner_flipped or max_diff > 5e-2:
            raise RuntimeError(
                f"Prefix-Tree permutation invariance check FAILED: flipped={winner_flipped}, max_diff={max_diff:.5f}"
            )
        return {"winner_flipped": winner_flipped, "max_abs_logit_diff": round(max_diff, 6)}

    def run_training(args: argparse.Namespace) -> dict[str, Any]:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        is_ddp = world_size > 1 and torch.cuda.is_available() and not bool(getattr(args, "cpu", False))
        if is_ddp:
            dist.init_process_group(backend="nccl", timeout=timedelta(minutes=30))
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

        use_tf32 = bool(getattr(args, "tf32", True)) and device.type == "cuda"
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = use_tf32
            torch.backends.cudnn.allow_tf32 = use_tf32
            torch.set_float32_matmul_precision("high" if use_tf32 else "highest")

        try:
            return _run_training_inner(
                args,
                device=device,
                rank=rank,
                local_rank=local_rank,
                world_size=world_size,
                is_ddp=is_ddp,
            )
        finally:
            if is_ddp and dist.is_initialized():
                dist.destroy_process_group()

    def _run_training_inner(
        args: argparse.Namespace,
        *,
        device: torch.device,
        rank: int,
        local_rank: int,
        world_size: int,
        is_ddp: bool,
    ) -> dict[str, Any]:
        from transformers import AutoTokenizer

        is_main = rank == 0
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

        out_dir = Path(args.out_dir)
        telem_path = out_dir / "telemetry.jsonl"
        if is_main:
            out_dir.mkdir(parents=True, exist_ok=True)
            if telem_path.exists():
                telem_path.unlink()

        def _emit(event: dict[str, Any]) -> None:
            if not is_main:
                return
            with telem_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")

        from transformers import AutoConfig
        import testforge.modeling.klm  # noqa: F401 - register native KLM backbone

        tokenizer = AutoTokenizer.from_pretrained(args.backbone, trust_remote_code=True, local_files_only=True)
        hf_cfg = AutoConfig.from_pretrained(args.backbone, trust_remote_code=True, local_files_only=True)
        spec = inspect_hf_model_config(hf_cfg)
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        if spec.model_type == "klm" and tokenizer.sep_token_id is None:
            nl_ids = tokenizer("\n", add_special_tokens=False).input_ids
            sep_id = int(nl_ids[0]) if nl_ids else int(tokenizer.eos_token_id)
        else:
            sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
        bos_id = tokenizer.bos_token_id

        # Inspect backbone defaults & configure fresh head from scratch
        head_width = int(args.head_width)
        jh_cfg_file = Path(args.backbone) / "joint_head_config.json"
        if args.head == "native_cosine" and head_width == 384 and jh_cfg_file.exists():
            head_width = int(json.loads(jh_cfg_file.read_text(encoding="utf-8")).get("width", 512))
        seq_layout = str(getattr(args, "layout", "state_first"))
        permute_choice_options = bool(getattr(args, "permute_choice_options", False))
        freeze_backbone = bool(getattr(args, "freeze_backbone", False))
        max_steps = int(getattr(args, "max_steps", 0) or 0)
        aux_gold_weight = float(getattr(args, "aux_gold_weight", 0.0) or 0.0)
        if aux_gold_weight < 0.0:
            raise ValueError(f"--aux-gold-weight must be >= 0, got {aux_gold_weight}")
        if aux_gold_weight > 0.0 and args.head != "hybrid_sab":
            raise ValueError(f"--aux-gold-weight > 0 is only supported with --head hybrid_sab, got {args.head!r}")
        raw_mix_layers = str(getattr(args, "scalar_mix_layers", "") or "").strip()
        mix_layers = [int(x.strip()) for x in raw_mix_layers.split(",") if x.strip()] if raw_mix_layers else None

        dec_cfg = DecisionConfig(
            backbone_id=str(args.backbone),
            model_type=spec.model_type,
            sequence="sequential" if args.attention_mode == "flat" else "tree",
            layout=seq_layout,  # type: ignore[arg-type]
            head_type=args.head,
            head_width=head_width,
            scalar_mix_stride=args.scalar_mix_stride,
            scalar_mix_layer_indices=mix_layers,
            use_scalar_mix=not bool(getattr(args, "no_scalar_mix", False)),
            per_type_scalar_mix=bool(getattr(args, "per_type_scalar_mix", False)),
            aux_gold_head=aux_gold_weight > 0.0,
            use_input_norm=args.pre_head_norm,
            use_listwise_centering=bool(getattr(args, "listwise_centering", False)),
            allow_state_to_single_q=bool(args.allow_state_to_single_q),
            max_seq_len=args.max_seq_len,
            pad_multiple=64,
        )
        load_kw: dict[str, Any] = {}
        attn_override = str(getattr(args, "attn_implementation", "auto") or "auto")
        if attn_override != "auto":
            load_kw["attn_implementation"] = attn_override
        model = TypedDecisionModel.from_hf_pretrained(
            args.backbone,
            decision_config=dec_cfg,
            trust_remote_code=True,
            local_files_only=True,
            **load_kw,
        ).to(device)
        if bool(getattr(args, "compile", False)):
            layers = getattr(model.backbone, "layers", None)
            if layers is not None:
                for layer in layers:
                    layer.forward = torch.compile(layer.forward, dynamic=True)
        if bool(getattr(args, "grad_checkpoint", False)):
            model.enable_gradient_checkpointing(True)
        if freeze_backbone:
            for p in model.backbone.parameters():
                p.requires_grad_(False)

        t_probs_col = str(getattr(args, "teacher_probs_col", "teacher_probs"))
        t_logits_col = str(getattr(args, "teacher_logits_col", "teacher_logits"))
        train_ex, train_data_stats = load_tern_parquet_examples(
            args.train_parquet,
            max_rows=args.max_train_rows,
            seed=args.seed,
            render_format=args.render_format,
            teacher_probs_col=t_probs_col,
            teacher_logits_col=t_logits_col,
            ddp_rank=(rank if is_ddp else 0),
            ddp_world_size=(world_size if is_ddp else 1),
        )
        if is_main:
            val_ex, val_data_stats = load_tern_parquet_examples(
                args.val_parquet,
                max_rows=args.max_val_rows,
                seed=args.seed,
                render_format=args.render_format,
                teacher_probs_col=t_probs_col,
                teacher_logits_col=t_logits_col,
            )
            cal_ex: list[dict[str, Any]] = []
            cal_data_stats: dict[str, Any] = {}
            if args.cal_parquet:
                cal_ex, cal_data_stats = load_tern_parquet_examples(
                    args.cal_parquet,
                    max_rows=args.max_cal_rows,
                    seed=args.seed,
                    render_format=args.render_format,
                    teacher_probs_col=t_probs_col,
                    teacher_logits_col=t_logits_col,
                )
        else:
            val_ex, val_data_stats = [], {}
            cal_ex, cal_data_stats = [], {}

        distill_mode = str(getattr(args, "distill_mode", "none"))
        distill_alpha = float(getattr(args, "distill_alpha", 0.5))
        distill_temp = float(getattr(args, "distill_temp", 2.0))
        distill_tau_gt2_only = bool(getattr(args, "distill_tau_gt2_only", False))
        distill_wclip = bool(getattr(args, "distill_wclip", False))
        wclip_eta = float(getattr(args, "wclip_eta", 0.50))
        wclip_margin = float(getattr(args, "wclip_margin", 0.70))
        w_triplet_margin = float(getattr(args, "w_triplet_margin", 0.0))
        triplet_margin = float(getattr(args, "triplet_margin", 2.0))
        w_teacher_margin = float(getattr(args, "w_teacher_margin", 0.0))
        group_triplets = bool(getattr(args, "group_triplets", False) or w_triplet_margin > 0.0 or w_teacher_margin > 0.0)

        pack_shared_state = bool(getattr(args, "pack_shared_state", False))
        max_q_per_seq = int(getattr(args, "max_questions_per_seq", 8))
        is_klm_backbone = spec.model_type == "klm"
        train_items, train_vis = pretokenize_examples(
            train_ex,
            tokenizer,
            max_seq_len=args.max_seq_len,
            pad_token_id=pad_id,
            sep_token_id=sep_id,
            bos_token_id=bos_id,
            render_format=args.render_format,
            layout=seq_layout,
            permute_choice_options=permute_choice_options,
            seed=args.seed + rank,
            pack_shared_state=pack_shared_state,
            max_questions_per_seq=max_q_per_seq,
            state_to_instructions_prob=float(getattr(args, "state_to_instructions_prob", 0.0)),
            prepend_bos=is_klm_backbone,
        )
        if is_main:
            val_items, val_vis = pretokenize_examples(
                val_ex,
                tokenizer,
                max_seq_len=args.max_seq_len,
                pad_token_id=pad_id,
                sep_token_id=sep_id,
                bos_token_id=bos_id,
                render_format=args.render_format,
                layout=seq_layout,
                prepend_bos=is_klm_backbone,
            )
            cal_items: list[TokenizedTreeItem] = []
            if cal_ex:
                cal_items, _ = pretokenize_examples(
                    cal_ex,
                    tokenizer,
                    max_seq_len=args.max_seq_len,
                    pad_token_id=pad_id,
                    sep_token_id=sep_id,
                    bos_token_id=bos_id,
                    render_format=args.render_format,
                    layout=seq_layout,
                    prepend_bos=is_klm_backbone,
                )
        else:
            val_items, val_vis = [], {}
            cal_items = []
        del train_ex, val_ex, cal_ex
        gc.collect()
        total_train_items = len(train_items)
        if is_ddp:
            ti_t = torch.tensor([total_train_items], dtype=torch.long, device=device)
            dist.all_reduce(ti_t, op=dist.ReduceOp.SUM)
            total_train_items = int(ti_t.item())
        if is_main:
            print(
                f"Pretokenized train_total={total_train_items} (rank0={len(train_items)}) val={len(val_items)} cal={len(cal_items)} items",
                flush=True,
            )

        # Startup Invariants: Permutation Invariance + Zero-WD Audit
        if is_main:
            perm_check = verify_prefix_tree_permutation_invariance(
                model,
                tokenizer,
                pad_token_id=pad_id,
                sep_token_id=sep_id,
                device=device,
                attention_mode=args.attention_mode,
                layout=seq_layout,
                bos_token_id=bos_id if (seq_layout != "state_first" and args.render_format == "lean_start") else None,
            )
            print(f"PERMUTATION_INVARIANCE_OK: {perm_check}", flush=True)
        else:
            perm_check = {"skipped_non_main_rank": True}

        param_groups = build_optimizer_param_groups(
            model,
            encoder_lr=args.encoder_lr,
            head_lr=args.head_lr,
            llrd=args.llrd,
            embedding_lr_mult=args.embedding_lr_mult,
            encoder_weight_decay=args.encoder_wd,
            head_weight_decay=args.head_wd,
            zero_wd_patterns=DEFAULT_ZERO_WD_PATTERNS,
        )
        wd_violations = audit_zero_wd_names(param_groups, patterns=DEFAULT_ZERO_WD_PATTERNS)
        if wd_violations:
            raise RuntimeError(f"Zero-WD audit failed: {wd_violations}")
        base_lrs = [float(g["lr"]) for g in param_groups]
        is_head_group = [
            any(
                n.startswith("head.") or ".head." in n or n.startswith("aux_head.") or ".aux_head." in n
                for n in g["param_names"]
            )
            for g in param_groups
        ]
        optimizer = torch.optim.AdamW(
            [{k: v for k, v in g.items() if k != "param_names"} for g in param_groups],
            betas=(0.9, 0.98),
            eps=1e-6,
            fused=(device.type == "cuda"),
        )

        max_tok_mb = int(getattr(args, "max_tokens_per_batch", 0) or 0)
        batch_iter_fn = iter_triplet_collocated_batches if group_triplets else iter_bucketed_batches
        if group_triplets:
            local_mb_per_epoch = sum(1 for _ in batch_iter_fn(train_items, args.batch_size, shuffle=True, seed=args.seed + rank))
        elif max_tok_mb > 0:
            local_mb_per_epoch = len(
                build_bucketed_batches(
                    train_items,
                    args.batch_size,
                    shuffle=True,
                    seed=args.seed + rank,
                    sync_seed=args.seed,
                    max_tokens_per_batch=max_tok_mb,
                )
            )
        else:
            local_mb_per_epoch = math.ceil(len(train_items) / args.batch_size)
        if is_ddp:
            mb_t = torch.tensor([local_mb_per_epoch], dtype=torch.long, device=device)
            dist.all_reduce(mb_t, op=dist.ReduceOp.MIN)
            micro_batches_per_epoch = int(mb_t.item())
            if micro_batches_per_epoch == 0:
                raise RuntimeError(f"Not enough microbatches (min={micro_batches_per_epoch}) for DDP world_size={world_size}")
        else:
            micro_batches_per_epoch = local_mb_per_epoch
        steps_per_epoch = max(1, math.ceil(micro_batches_per_epoch / args.grad_accum))
        raw_total_steps = args.epochs * steps_per_epoch
        total_steps = min(raw_total_steps, max_steps) if max_steps > 0 else raw_total_steps
        frozen_steps = 0 if freeze_backbone else min(args.frozen_warmup_steps, max(0, total_steps // 3))

        # Freeze backbone initially if requested, pause EDM2 EMA during warmup
        backbone_frozen_now = frozen_steps > 0
        if backbone_frozen_now:
            for p in model.backbone.parameters():
                p.requires_grad_(False)
        ema = DualEDM2PowerEMA(model, gammas=(16.97, 6.94)) if is_main else None
        if ema is not None and backbone_frozen_now:
            ema.pause()
        train_model: nn.Module = (
            DDP(
                model,
                device_ids=[local_rank],
                find_unused_parameters=bool(getattr(args, "ddp_find_unused_parameters", False)),
            )
            if is_ddp
            else model
        )

        def _set_step_lrs(opt_step: int) -> tuple[float, float]:
            if opt_step < frozen_steps:
                for gi, grp in enumerate(optimizer.param_groups):
                    grp["lr"] = args.frozen_head_lr if is_head_group[gi] else 0.0
                return 0.0, args.frozen_head_lr
            mult = wsd_lr_multiplier(
                opt_step - frozen_steps,
                max(1, total_steps - frozen_steps),
                warmup_frac=0.03,
                stable_frac=0.77,
                cooldown_profile="1-sqrt",
            )
            max_enc, max_head = 0.0, 0.0
            for gi, grp in enumerate(optimizer.param_groups):
                lr_val = base_lrs[gi] * mult
                grp["lr"] = lr_val
                if is_head_group[gi]:
                    max_head = max(max_head, lr_val)
                else:
                    max_enc = max(max_enc, lr_val)
            return max_enc, max_head

        loc_rad = model.backbone_spec.local_window_radius
        actual_attn_impl = str(getattr(getattr(model.backbone, "config", None), "_attn_implementation", "sdpa"))
        use_flat_2d = args.attention_mode == "flat" and (
            actual_attn_impl in ("flash_attention_2", "flex_attention") or model.backbone_spec.model_type == "klm"
        )
        use_tf32 = bool(getattr(args, "tf32", True)) and device.type == "cuda"
        best_val_nll = float("inf")
        best_ema_idx = 0
        best_shadow: dict[str, torch.Tensor] | None = None
        global_step = 0
        t0 = time.perf_counter()
        tokens_seen = 0
        running_loss = 0.0
        running_micro = 0
        running_grad_norm = 0.0
        running_opt_steps = 0
        running_triplet_pairs = 0
        running_wclip_frac = 0.0

        _emit({"event": "start", "device": str(device), "world_size": world_size, "tf32": use_tf32, "attn_implementation": actual_attn_impl, "total_steps": total_steps, "frozen_steps": frozen_steps, "train_items": total_train_items, "rank0_train_items": len(train_items), "val_items": len(val_items)})

        def _atomic_save_shadow(dst_dir: Path, shadow: dict[str, torch.Tensor]) -> None:
            tmp_dir = dst_dir.parent / f".{dst_dir.name}.tmp_{os.getpid()}"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            with _temporary_shadow(model, shadow):
                model.save_pretrained(tmp_dir)
                tokenizer.save_pretrained(tmp_dir)
            if dst_dir.exists():
                shutil.rmtree(dst_dir, ignore_errors=True)
            tmp_dir.rename(dst_dir)

        def _run_validation(ep_label: float) -> None:
            nonlocal best_val_nll, best_ema_idx, best_shadow
            assert ema is not None
            val_raw = evaluate_items(
                model,
                val_items,
                batch_size=args.batch_size * 2,
                pad_token_id=pad_id,
                device=device,
                attention_mode=args.attention_mode,
            )
            val_raw.pop("_cache", None)
            ep_emas = []
            improved = False
            step_best_idx = 0
            step_best_nll = float("inf")
            for idx_g, g in enumerate(ema.gammas):
                vr = evaluate_items(
                    model,
                    val_items,
                    batch_size=args.batch_size * 2,
                    pad_token_id=pad_id,
                    device=device,
                    shadow=ema.shadows[idx_g],
                    attention_mode=args.attention_mode,
                )
                vr.pop("_cache", None)
                ep_emas.append((g, vr))
                nll = vr["overall"]["soft_nll"]
                if nll < step_best_nll:
                    step_best_nll = nll
                    step_best_idx = idx_g
                if not ema.paused and nll < best_val_nll:
                    improved = True
                    best_val_nll = nll
                    best_ema_idx = idx_g
                    best_shadow = {k: v.detach().clone() for k, v in ema.shadows[idx_g].items()}

            ep_ev = {
                "event": "eval",
                "epoch": round(ep_label, 4),
                "step": global_step,
                "val_raw": val_raw["overall"],
                "val_ema_0": ep_emas[0][1]["overall"],
                "val_ema_1": ep_emas[1][1]["overall"],
            }
            if improved and best_shadow is not None and bool(getattr(args, "save_best_live", True)):
                _atomic_save_shadow(out_dir / "best_ema", best_shadow)
                ep_ev["saved_best_ema"] = True
            if not ema.paused and bool(getattr(args, "save_eval_checkpoints", False)) and global_step > 0:
                step_tag = f"step_{global_step:06d}"
                _atomic_save_shadow(out_dir / step_tag, ema.shadows[step_best_idx])
                ep_ev["saved_step_dir"] = step_tag
            _emit(ep_ev)
            print(
                f"[epoch {ep_label:.2f} step {global_step} VAL] raw_acc={val_raw['overall']['accuracy']:.4f} kl={val_raw['overall']['kl']:.4f} | "
                f"ema({ep_emas[0][0]}) acc={ep_emas[0][1]['overall']['accuracy']:.4f} kl={ep_emas[0][1]['overall']['kl']:.4f} ece={ep_emas[0][1]['overall']['debiased_ece']:.4f}",
                flush=True,
            )
            model.train()

        opt_pad_mult = int(getattr(args, "option_pad_multiple", 4))
        prefetch_depth = int(getattr(args, "prefetch", 3))
        collate_train = lambda chunk: collate_tree_batch(
            chunk,
            local_window_radius=loc_rad,
            pad_token_id=pad_id,
            option_pad_multiple=opt_pad_mult,
            allow_state_to_single_q=args.allow_state_to_single_q,
            attention_mode=args.attention_mode,
            skip_dense_masks=use_flat_2d,
            device=device,
        )

        for epoch in range(args.epochs):
            train_model.train()
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0

            raw_batches = (
                list(
                    iter_triplet_collocated_batches(
                        train_items,
                        args.batch_size,
                        shuffle=True,
                        seed=args.seed + epoch * 997 + (rank if is_ddp else 0),
                    )
                )
                if group_triplets
                else build_bucketed_batches(
                    train_items,
                    args.batch_size,
                    shuffle=True,
                    seed=args.seed + epoch * 997 + (rank if is_ddp else 0),
                    sync_seed=(None if is_ddp else args.seed + epoch * 997),
                    max_tokens_per_batch=max_tok_mb,
                )
            )
            if is_ddp:
                ep_mb_t = torch.tensor([len(raw_batches)], dtype=torch.long, device=device)
                dist.all_reduce(ep_mb_t, op=dist.ReduceOp.MIN)
                usable_batches = int(ep_mb_t.item())
                if usable_batches == 0:
                    raise RuntimeError(
                        f"Not enough microbatches ({len(raw_batches)}) on rank {rank} for DDP world_size={world_size}"
                    )
                if group_triplets:
                    rank_batches = raw_batches[:usable_batches]
                else:
                    # Sort globally by padded token cost, downsample uniformly to min rank count, then apply shared permutation so all ranks execute matched lengths per step.
                    raw_batches.sort(
                        key=lambda b: (
                            max(int(it.seq.unpadded_len) for it in b) * len(b),
                            max(int(it.seq.unpadded_len) for it in b),
                        ),
                        reverse=True,
                    )
                    if len(raw_batches) > usable_batches:
                        rank_batches = [
                            raw_batches[(i * len(raw_batches)) // usable_batches]
                            for i in range(usable_batches)
                        ]
                    else:
                        rank_batches = raw_batches
                    random.Random(args.seed + epoch * 997).shuffle(rank_batches)
            else:
                rank_batches = raw_batches

            for b_idx, batch in enumerate(
                _prefetch_collated_batches(
                    rank_batches,
                    collate_train,
                    max_prefetch=prefetch_depth,
                    cuda_device=device,
                )
            ):
                if backbone_frozen_now and global_step >= frozen_steps:
                    for p in model.backbone.parameters():
                        p.requires_grad_(True)
                    backbone_frozen_now = False
                    if is_ddp:
                        dist.barrier()
                        train_model = DDP(
                            model,
                            device_ids=[local_rank],
                            find_unused_parameters=bool(getattr(args, "ddp_find_unused_parameters", False)),
                        )
                    if is_main and ema is not None:
                        ema.reset_from(model)
                        print(f"[step {global_step}] Unfroze backbone & reset DualEDM2PowerEMA (t=1 starts clean)", flush=True)

                tokens_seen += int(batch["input_ids"].numel())
                sync_ctx = (
                    train_model.no_sync()
                    if (is_ddp and (accum_count + 1) < args.grad_accum and (b_idx + 1) < len(rank_batches))
                    else contextlib.nullcontext()
                )
                with sync_ctx:
                    model_out = train_model(batch)
                    if isinstance(model_out, tuple):
                        logits, aux_logits = model_out
                    else:
                        logits, aux_logits = model_out, None
                    if distill_mode != "none":
                        loss_sum, d_stats = logit_distillation_loss(
                            logits,
                            batch["targets"],
                            batch["opt_valid"],
                            batch["q_types"],
                            batch["q_num_opts"],
                            teacher_probs=batch.get("teacher_probs"),
                            has_teacher_probs=batch.get("has_teacher_probs"),
                            teacher_logits=batch.get("teacher_logits"),
                            has_teacher_logits=batch.get("has_teacher_logits"),
                            mode=distill_mode,
                            alpha_kd=distill_alpha,
                            tau=distill_temp,
                            tau_gt2_only=distill_tau_gt2_only,
                            use_wclip=distill_wclip,
                            wclip_eta=wclip_eta,
                            wclip_margin=wclip_margin,
                            w_rps=args.w_rps,
                            w_brier=args.w_brier,
                            reduction="sum",
                        )
                        running_wclip_frac += float(d_stats.get("wclip_triggered_frac", 0.0))
                    else:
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
                    loss_mean = loss_sum / max(1, int(batch["targets"].size(0)))
                    if aux_logits is not None and aux_gold_weight > 0.0:
                        aux_loss_sum, _ = typed_proper_scoring_loss(
                            aux_logits,
                            batch["targets"],
                            batch["opt_valid"],
                            batch["q_types"],
                            batch["q_num_opts"],
                            w_rps=args.w_rps,
                            w_brier=args.w_brier,
                            reduction="sum",
                        )
                        loss_mean = loss_mean + aux_gold_weight * (
                            aux_loss_sum / max(1, int(batch["targets"].size(0)))
                        )
                    if w_triplet_margin > 0.0 or w_teacher_margin > 0.0:
                        t_loss_sum, t_stats = within_triplet_margin_loss(
                            logits,
                            batch["targets"],
                            batch["opt_valid"],
                            batch["group_ids"],
                            teacher_logits=batch.get("teacher_logits"),
                            has_teacher_logits=batch.get("has_teacher_logits"),
                            teacher_probs=batch.get("teacher_probs"),
                            has_teacher_probs=batch.get("has_teacher_probs"),
                            margin=triplet_margin,
                            w_gold_margin=w_triplet_margin,
                            w_teacher_margin=w_teacher_margin,
                            tau=distill_temp,
                            use_wclip=distill_wclip,
                            wclip_eta=wclip_eta,
                            wclip_margin=wclip_margin,
                            reduction="sum",
                        )
                        n_pairs = int(t_stats.get("triplet_pairs_active", 0.0))
                        if n_pairs > 0:
                            loss_mean = loss_mean + (t_loss_sum / float(n_pairs))
                            running_triplet_pairs += n_pairs
                    (loss_mean / args.grad_accum).backward()
                running_loss += float(loss_mean.detach().item())
                running_micro += 1
                accum_count += 1

                if accum_count >= args.grad_accum:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm).item())
                    running_grad_norm += grad_norm
                    running_opt_steps += 1
                    enc_lr, head_lr = _set_step_lrs(global_step)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if is_main and ema is not None:
                        ema.update(model)
                    global_step += 1
                    accum_count = 0

                    if global_step % args.log_every == 0 or global_step == 1 or global_step == total_steps:
                        elapsed = max(1e-6, time.perf_counter() - t0)
                        eta = elapsed * max(0, total_steps - global_step) / max(1, global_step)
                        avg_loss = running_loss / max(1, running_micro)
                        avg_grad_norm = running_grad_norm / max(1, running_opt_steps)
                        avg_wclip_frac = running_wclip_frac / max(1, running_micro)
                        logged_triplet_pairs = running_triplet_pairs
                        running_loss = 0.0
                        running_micro = 0
                        running_grad_norm = 0.0
                        running_opt_steps = 0
                        running_triplet_pairs = 0
                        running_wclip_frac = 0.0
                        if hasattr(model.head, "log_scale"):
                            scales = [round(float(x), 3) for x in torch.exp(model.head.log_scale.detach()).cpu().tolist()]
                        elif hasattr(model.head, "logit_scale"):
                            scales = [round(float(torch.exp(model.head.logit_scale.detach()).item()), 3)]
                        else:
                            scales = []
                        ev = {
                            "event": "train",
                            "step": global_step,
                            "total_steps": total_steps,
                            "epoch": round(epoch + 1, 2),
                            "loss": round(avg_loss, 5),
                            "grad_norm": round(avg_grad_norm, 3),
                            "enc_lr": round(enc_lr, 8),
                            "head_lr": round(head_lr, 7),
                            "scales": scales,
                            "tok_per_sec": round((tokens_seen * world_size) / elapsed, 1),
                            "elapsed_s": round(elapsed, 2),
                            "eta_s": round(eta, 2),
                            "ema_active": (not ema.paused) if ema is not None else False,
                            "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if device.type == "cuda" else 0.0,
                        }
                        if distill_mode != "none":
                            ev["wclip_frac"] = round(avg_wclip_frac, 4)
                        if group_triplets or w_triplet_margin > 0.0 or w_teacher_margin > 0.0:
                            ev["triplet_pairs"] = logged_triplet_pairs
                        _emit(ev)
                        if is_main:
                            print(
                                f"[step {global_step}/{total_steps}] loss={ev['loss']:.4f} gnorm={ev['grad_norm']:.2f} scales={scales} "
                                f"tok/s={ev['tok_per_sec']} eta={ev['eta_s']:.1f}s mem={ev['gpu_mem_gb']}GB",
                                flush=True,
                            )

                    if args.eval_every > 0 and global_step % args.eval_every == 0 and global_step < total_steps:
                        if is_ddp:
                            dist.barrier()
                        if is_main:
                            _run_validation(float(global_step) / float(max(1, steps_per_epoch)))
                        if is_ddp:
                            dist.barrier()

                    if max_steps > 0 and global_step >= total_steps:
                        break

            # Flush trailing partial accumulation at end of epoch
            if accum_count > 0 and not (max_steps > 0 and global_step >= total_steps):
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm).item())
                running_grad_norm += grad_norm
                running_opt_steps += 1
                _set_step_lrs(global_step)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if is_main and ema is not None:
                    ema.update(model)
                global_step += 1

            # End-of-epoch validation on Raw & both EDM2 EMA widths
            if is_ddp:
                dist.barrier()
            if is_main:
                _run_validation(float(epoch + 1))
            if is_ddp:
                dist.barrier()
            if max_steps > 0 and global_step >= total_steps:
                break

        if is_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
        if not is_main:
            return {}

        # Finalize: fit 6-param FP64 calibrator on best EMA checkpoint using cal_items (or val fallback)
        calibrator = LogCardinalityTemperatureCalibrator()
        fit_source_name = "calibration_split" if cal_items else "validation_half_split"
        if cal_items:
            cal_res = evaluate_items(
                model,
                cal_items,
                batch_size=args.batch_size * 2,
                pad_token_id=pad_id,
                device=device,
                shadow=best_shadow,
                attention_mode=args.attention_mode,
            )
            c = cal_res["_cache"]
            calibrator.fit(c["logits"], c["targets"], c["q_types"], max_iter=150)

        final_val_ema = evaluate_items(
            model,
            val_items,
            batch_size=args.batch_size * 2,
            pad_token_id=pad_id,
            device=device,
            shadow=best_shadow,
            calibrator=calibrator if cal_items else None,
            attention_mode=args.attention_mode,
        )
        final_val_ema.pop("_cache", None)

        extra_val_ema: dict[str, Any] = {}
        for spec_str in args.extra_val_parquet:
            if "=" not in spec_str:
                raise ValueError(f"--extra-val-parquet entries must be formatted as name=path_or_glob, got: {spec_str!r}")
            ex_name, ex_pat = spec_str.split("=", 1)
            ex_examples, ex_stats = load_tern_parquet_examples(
                [ex_pat], max_rows=args.extra_val_max_rows, seed=args.seed, render_format=args.render_format
            )
            ex_items, ex_vis = pretokenize_examples(
                ex_examples,
                tokenizer,
                max_seq_len=args.max_seq_len,
                pad_token_id=pad_id,
                sep_token_id=sep_id,
                bos_token_id=bos_id,
                render_format=args.render_format,
                layout=seq_layout,
            )
            if not ex_items:
                continue
            ex_res = evaluate_items(
                model,
                ex_items,
                batch_size=args.batch_size * 2,
                pad_token_id=pad_id,
                device=device,
                shadow=best_shadow,
                calibrator=calibrator if cal_items else None,
                attention_mode=args.attention_mode,
            )
            ex_res.pop("_cache", None)
            extra_val_ema[ex_name] = {"data": ex_stats, "visibility": ex_vis, **ex_res}
            _emit({"event": "extra_eval", "name": ex_name, "overall": ex_res["overall"]})

        # Save best EMA weights via TypedDecisionModel.save_pretrained
        save_dir = out_dir / "best_ema"
        with _temporary_shadow(model, best_shadow):
            dec_cfg.cal_a = calibrator.a.tolist()
            dec_cfg.cal_b = calibrator.b.tolist()
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
        final_ema_dir: Path | None = None
        if bool(getattr(args, "save_eval_checkpoints", False)) and ema is not None and not ema.paused:
            final_ema_dir = out_dir / "final_ema"
            with _temporary_shadow(model, ema.shadows[best_ema_idx]):
                dec_cfg.cal_a = calibrator.a.tolist()
                dec_cfg.cal_b = calibrator.b.tolist()
                model.save_pretrained(final_ema_dir)
                tokenizer.save_pretrained(final_ema_dir)

        peak_gpu_mem_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3) if device.type == "cuda" else 0.0
        summary = {
            "backbone": str(args.backbone),
            "head": args.head,
            "head_width": head_width,
            "use_input_norm": args.pre_head_norm,
            "use_scalar_mix": dec_cfg.use_scalar_mix,
            "per_type_scalar_mix": dec_cfg.per_type_scalar_mix,
            "aux_gold_weight": aux_gold_weight,
            "scalar_mix_stride": args.scalar_mix_stride,
            "allow_state_to_single_q": args.allow_state_to_single_q,
            "render_format": args.render_format,
            "layout": seq_layout,
            "permute_choice_options": permute_choice_options,
            "freeze_backbone": freeze_backbone,
            "max_steps": max_steps,
            "attention_mode": args.attention_mode,
            "max_grad_norm": args.max_grad_norm,
            "encoder_lr": args.encoder_lr,
            "head_lr": args.head_lr,
            "distill": {
                "mode": distill_mode,
                "alpha": distill_alpha,
                "temp": distill_temp,
                "wclip": distill_wclip,
                "wclip_eta": wclip_eta,
                "wclip_margin": wclip_margin,
                "group_triplets": group_triplets,
                "w_triplet_margin": w_triplet_margin,
                "triplet_margin": triplet_margin,
                "w_teacher_margin": w_teacher_margin,
                "teacher_probs_col": t_probs_col,
                "teacher_logits_col": t_logits_col,
            },
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "world_size": world_size,
            "tf32": use_tf32,
            "attn_implementation": actual_attn_impl,
            "compile": bool(getattr(args, "compile", False)),
            "prefetch": prefetch_depth,
            "sequence": "sequential" if args.attention_mode == "flat" else "tree",
            "grad_checkpoint": bool(getattr(args, "grad_checkpoint", False)),
            "local_window_radius": loc_rad,
            "device": str(device),
            "peak_gpu_mem_gb": peak_gpu_mem_gb,
            "total_steps": global_step,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "perm_invariance": perm_check,
            "zero_wd_audit_violations": wd_violations,
            "train_data": train_data_stats,
            "val_data": val_data_stats,
            "cal_data": cal_data_stats,
            "train_visibility": train_vis,
            "val_visibility": val_vis,
            "best_ema_gamma": ema.gammas[best_ema_idx],
            "calibration_fit_source": fit_source_name,
            "calibration_thermometer": calibrator.to_dict(),
            "final_val_ema": final_val_ema,
            "extra_val_ema": extra_val_ema,
            "checkpoint_dir": str(save_dir),
        }
        if final_ema_dir is not None:
            summary["final_ema_dir"] = str(final_ema_dir)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _emit({"event": "complete", "summary_path": str(out_dir / "summary.json"), "best_val_nll": round(best_val_nll, 5)})
        return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TestForge From-Scratch Prefix-Tree UltraBERT Trainer")
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--train-parquet", nargs="+", required=True)
    parser.add_argument("--val-parquet", nargs="+", required=True)
    parser.add_argument("--cal-parquet", nargs="*", default=[])
    parser.add_argument("--extra-val-parquet", nargs="*", default=[])
    parser.add_argument("--extra-val-max-rows", type=int, default=2000)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--head", default="cosine", choices=["cosine", "hybrid_sab", "native_cosine", "amber_mlp"])
    parser.add_argument("--head-width", type=int, default=384)
    parser.add_argument("--pre-head-norm", action="store_true")
    parser.add_argument("--listwise-centering", action="store_true")
    parser.add_argument("--scalar-mix-layers", default="", help="Optional comma-separated layer indices for CosineSpanHead")
    parser.add_argument("--no-scalar-mix", action="store_true", help="Disable LayerScalarMix and read final hidden state only")
    parser.add_argument(
        "--per-type-scalar-mix",
        action="store_true",
        help="Learn separate LayerScalarMix weights and gamma per question type (choice, score, noul).",
    )
    parser.add_argument(
        "--aux-gold-weight",
        type=float,
        default=0.0,
        help="Weight on training-only auxiliary HybridSetAttentionHead pure-gold loss (dropped at inference).",
    )
    parser.add_argument("--allow-state-to-single-q", action="store_true")
    parser.add_argument("--render-format", default="compact", choices=["compact", "lean_start"])
    parser.add_argument("--layout", default="state_first", choices=["state_first", "qo_first", "q_state_o"])
    parser.add_argument("--permute-choice-options", action="store_true")
    parser.add_argument("--state-to-instructions-prob", type=float, default=0.0)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--attention-mode", default="tree", choices=["tree", "flat"])
    parser.add_argument("--attn-implementation", default="auto", choices=["auto", "sdpa", "flash_attention_2", "flex_attention"])
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--prefetch", type=int, default=3)
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--scalar-mix-stride", type=int, default=2)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-tokens-per-batch", type=int, default=0, help="Optional token budget per microbatch for dynamic length-packed batching")
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--frozen-warmup-steps", type=int, default=30)
    parser.add_argument("--frozen-head-lr", type=float, default=3e-4)
    parser.add_argument("--encoder-lr", type=float, default=1.2e-5)
    parser.add_argument("--head-lr", type=float, default=1.2e-4)
    parser.add_argument("--max-grad-norm", type=float, default=5.0)
    parser.add_argument("--llrd", type=float, default=0.94)
    parser.add_argument("--embedding-lr-mult", type=float, default=0.20)
    parser.add_argument("--encoder-wd", type=float, default=0.10)
    parser.add_argument("--head-wd", type=float, default=0.01)
    parser.add_argument("--w-rps", type=float, default=0.0)
    parser.add_argument("--w-brier", type=float, default=0.0)
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-val-rows", type=int, default=None)
    parser.add_argument("--max-cal-rows", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument(
        "--save-eval-checkpoints",
        action="store_true",
        help="Save portable EMA snapshot at every --eval-every step as out_dir/step_{step:06d}, flush best_ema live, and save final_ema.",
    )
    parser.add_argument(
        "--save-best-live",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Atomically flush out_dir/best_ema to disk on every --eval-every improvement.",
    )
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pack-shared-state", action="store_true")
    parser.add_argument("--max-questions-per-seq", type=int, default=8)
    parser.add_argument("--option-pad-multiple", type=int, default=4)
    parser.add_argument(
        "--distill-mode",
        default="none",
        choices=["none", "temp_kl", "zscore_logit_mse", "centered_logit_mse", "wclip_kd", "blend_50_50", "switch_dual_t"],
    )
    parser.add_argument("--distill-alpha", type=float, default=0.5)
    parser.add_argument("--distill-temp", type=float, default=2.0)
    parser.add_argument("--distill-tau-gt2-only", action="store_true")
    parser.add_argument("--distill-wclip", action="store_true")
    parser.add_argument("--wclip-eta", type=float, default=0.50)
    parser.add_argument("--wclip-margin", type=float, default=0.70)
    parser.add_argument("--group-triplets", action="store_true")
    parser.add_argument("--w-triplet-margin", type=float, default=0.0)
    parser.add_argument("--triplet-margin", type=float, default=2.0)
    parser.add_argument("--w-teacher-margin", type=float, default=0.0)
    parser.add_argument("--teacher-probs-col", default="teacher_probs")
    parser.add_argument("--teacher-logits-col", default="teacher_logits")
    parser.add_argument(
        "--ddp-find-unused-parameters",
        action="store_true",
        help="Enable DDP find_unused_parameters (only needed for backbones with unused submodules like a pooler).",
    )
    parser.add_argument("--cpu", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = run_training(args)
    if summary:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
