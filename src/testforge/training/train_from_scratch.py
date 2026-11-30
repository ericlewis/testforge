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
import shutil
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
    render_option_plain,
    render_question_compact,
    render_question_lean_start,
    render_question_plain,
    render_state_field_lines,
    render_state_lean_start,
    render_state_plain,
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
    BLOCK_STATE,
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
        perm_consistency_kl_loss,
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
        def _item_group(it: Any) -> list[Any]:
            tw = getattr(it, "perm_twin", None)
            return [it, tw] if tw is not None else [it]

        if max_tokens_per_batch <= 0:
            packed_fixed: list[list[Any]] = []
            cur_fixed: list[Any] = []
            for idx in sorted_idxs:
                grp = _item_group(items[idx])
                if cur_fixed and len(cur_fixed) + len(grp) > bs:
                    packed_fixed.append(cur_fixed)
                    cur_fixed = list(grp)
                else:
                    cur_fixed.extend(grp)
            if cur_fixed:
                packed_fixed.append(cur_fixed)
            return packed_fixed
        row_cap = max_rows_per_batch if max_rows_per_batch > 0 else max(bs * 4, bs)
        packed: list[list[Any]] = []
        cur: list[Any] = []
        cur_max_a = 0
        for idx in sorted_idxs:
            grp = _item_group(items[idx])
            u_len = max(int(g.seq.unpadded_len) for g in grp)
            a_len = ((u_len + pad_align - 1) // pad_align) * pad_align
            cand_max = max(cur_max_a, a_len)
            if cur and (cand_max * (len(cur) + len(grp)) > max_tokens_per_batch or len(cur) + len(grp) > row_cap):
                packed.append(cur)
                cur = list(grp)
                cur_max_a = a_len
            else:
                cur.extend(grp)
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


def resolve_sep_token_id(tokenizer: Any, model_type: str = "") -> int | None:
    """Resolves separator token ID identically across training and evaluation (None if unavailable)."""
    sep = getattr(tokenizer, "sep_token_id", None)
    eos = getattr(tokenizer, "eos_token_id", None)
    if str(model_type).lower() == "klm" and sep is None:
        nl_ids = tokenizer.encode("\n", add_special_tokens=False)
        if nl_ids:
            return int(nl_ids[0])
        return int(eos) if eos is not None else None
    raw = sep if sep is not None else eos
    return int(raw) if raw is not None else None


def resolve_prepend_bos(model_type: str, render_format: str) -> bool:
    """Whether BOS should be prepended for `(model_type, render_format)` across train/val/cal/eval."""
    return str(render_format) == "lean_start" or str(model_type).lower() in ("ultrabert", "klm")


def _resolve_mapping_for_options(
    spec: Mapping[Any, Any],
    options: Sequence[OptionSpec],
    *,
    allow_negative: bool = False,
    allow_sparse_unit_sum: bool = False,
) -> list[float] | None:
    """
    Resolves a mapping onto `options` using whole-menu priority:
      1. Exact `opt.id` across the entire option menu
      2. Exact `opt.label` (only if not claimed by any option's `id`)
      3. Positional `str(idx)` (only if not claimed by any option's `id` or `label`)
    Returns `None` if any value is non-numeric/non-finite/invalid, or if any option is missing
    — unless `allow_sparse_unit_sum=True`, every key in `spec` matched a valid option, and the
    matched non-negative values already sum to 1.0 (constraining omitted options to exact 0.0).
    """
    str_map: dict[str, Any] = {str(k): v for k, v in spec.items()}
    if not str_map:
        return None
    all_ids = {opt.id for opt in options}
    all_labels = {opt.label for opt in options}
    vals: list[float | None] = []
    used_keys: set[str] = set()
    missing = 0
    for idx, opt in enumerate(options):
        key: str | None = None
        if opt.id in str_map:
            key = opt.id
        elif opt.label in str_map and opt.label not in all_ids:
            key = opt.label
        elif str(idx) in str_map and str(idx) not in all_ids and str(idx) not in all_labels:
            key = str(idx)
        if key is None:
            vals.append(None)
            missing += 1
            continue
        raw_v = str_map[key]
        if raw_v is None or isinstance(raw_v, bool):
            return None
        try:
            fv = float(raw_v)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fv) or (not allow_negative and fv < 0.0):
            return None
        used_keys.add(key)
        vals.append(fv)

    if missing == 0:
        return [float(v) for v in vals if v is not None]
    if allow_sparse_unit_sum and not allow_negative and used_keys == set(str_map.keys()):
        observed_sum = math.fsum(float(v) for v in vals if v is not None)
        if abs(observed_sum - 1.0) <= 1e-4:
            return [0.0 if v is None else float(v) for v in vals]
    return None


def _resolve_label_index(s_lbl: str, options: Sequence[OptionSpec]) -> int | None:
    """Resolves a scalar gold label across the whole menu: exact id -> exact label -> positional index."""
    for idx, opt in enumerate(options):
        if opt.id == s_lbl:
            return idx
    for idx, opt in enumerate(options):
        if opt.label == s_lbl:
            return idx
    for idx, _ in enumerate(options):
        if str(idx) == s_lbl:
            return idx
    return None


def _extract_gold_probs(
    g_spec: Mapping[str, Any],
    kind: str,
    options: Sequence[OptionSpec],
) -> list[float]:
    if g_spec.get("score_complete") is False or g_spec.get("quarantined") is True:
        return []
    probs_raw = g_spec.get("probabilities")
    if isinstance(probs_raw, Mapping):
        resolved = _resolve_mapping_for_options(
            probs_raw, options, allow_negative=False, allow_sparse_unit_sum=True
        )
        return resolved if resolved is not None else []
    if isinstance(probs_raw, Sequence) and not isinstance(probs_raw, (str, bytes)):
        if len(probs_raw) == len(options):
            out: list[float] = []
            for x in probs_raw:
                if x is None or isinstance(x, bool):
                    return []
                try:
                    fv = float(x)
                except (TypeError, ValueError):
                    return []
                if not math.isfinite(fv) or fv < 0.0:
                    return []
                out.append(fv)
            return out
        return []
    if kind == "noul" and g_spec.get("noul") is not None:
        raw_noul = g_spec["noul"]
        if isinstance(raw_noul, bool):
            v = 1.0 if raw_noul else 0.0
            return [1.0 - v, v]
        try:
            v = float(raw_noul)
            if math.isfinite(v) and 0.0 <= v <= 1.0:
                return [1.0 - v, v]
        except (TypeError, ValueError):
            return []
        return []
    lbl = g_spec.get("label")
    if lbl is not None:
        hit = _resolve_label_index(str(lbl), options)
        if hit is not None:
            vec = [0.0] * len(options)
            vec[hit] = 1.0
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
        if spec.get("score_complete") is False or spec.get("quarantined") is True:
            return None
        if not is_logits and isinstance(spec.get("probabilities"), Mapping):
            spec = spec["probabilities"]
        elif is_logits and isinstance(spec.get("logits"), Mapping):
            spec = spec["logits"]

    vals: list[float] = []
    if isinstance(spec, Mapping):
        resolved = _resolve_mapping_for_options(spec, options, allow_negative=is_logits)
        if resolved is None:
            return None
        vals = resolved
    elif isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        if len(spec) != len(options):
            return None
        for x in spec:
            if x is None or isinstance(x, bool):
                return None
            try:
                vals.append(float(x))
            except (TypeError, ValueError):
                return None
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
        else (render_state_plain(row.get("state")) if render_format == "plain" else render_tern_state(row.get("state")))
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
        if not prompt:
            prompt = str(qid)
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
    perm_orig_idx: list[int] | None = None
    perm_pair_key: int | None = None
    perm_twin: TokenizedTreeItem | None = None
    noul_mask_pos: int = -1
    noul_mask_pos_list: list[int] | None = None
    noul_true_idx: int = 1
    noul_true_idx_list: list[int] | None = None

    @property
    def resolved_noul_mask_pos(self) -> list[int]:
        if self.noul_mask_pos_list is not None:
            return list(self.noul_mask_pos_list)
        return [int(self.noul_mask_pos)]

    @property
    def resolved_noul_true_idx(self) -> list[int]:
        if self.noul_true_idx_list is not None:
            return list(self.noul_true_idx_list)
        return [int(self.noul_true_idx)]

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
    perm_consistency_frac: float = 0.0,
    noul_mask_verbalizer: bool = False,
    noul_mask_probe: str = " Answer: <|mask|>",
    mask_token_id: int | None = None,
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
        elif render_format == "plain":
            q_str = render_question_plain(q)
            opt_strs = [render_option_plain(o, q.kind, i) for i, o in enumerate(q.options)]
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

        noul_rel_mask_pos = -1
        noul_true_idx = 1
        if q.kind == "noul":
            for oi, opt in enumerate(q.options[:2]):
                if str(opt.id).strip().lower() in ("true", "yes", "1") or str(opt.label).strip().lower() in ("true", "yes", "1"):
                    noul_true_idx = oi
                    break
            if noul_mask_verbalizer and mask_token_id is not None:
                q_str = f"{q_str}{noul_mask_probe}"

        s_ids = tokenizer.encode(ex_state_text, add_special_tokens=False)
        if layout == "state_first" and (render_format == "lean_start" or prepend_bos) and bos_token_id is not None:
            s_ids = [int(bos_token_id)] + list(s_ids)
        q_ids = tokenizer.encode(q_str, add_special_tokens=False)
        if noul_mask_verbalizer and q.kind == "noul" and mask_token_id is not None:
            m_tid = int(mask_token_id)
            if m_tid not in q_ids:
                q_ids = list(q_ids) + [m_tid]
            for pos_i in range(len(q_ids) - 1, -1, -1):
                if int(q_ids[pos_i]) == m_tid:
                    noul_rel_mask_pos = pos_i
                    break
        o_ids = [tokenizer.encode(s, add_special_tokens=False) for s in opt_strs]
        tgt_probs = list(q.target_probs)
        tp = list(ex["teacher_probs"]) if ex.get("teacher_probs") is not None else None
        tl = list(ex["teacher_logits"]) if ex.get("teacher_logits") is not None else None

        orig_o_ids = list(o_ids)
        orig_tgt = list(tgt_probs)
        orig_tp = list(tp) if tp is not None else None
        orig_tl = list(tl) if tl is not None else None
        perm1 = list(range(len(o_ids)))
        if permute_choice_options and q.kind == "choice" and len(o_ids) >= 2:
            perm1 = list(range(len(o_ids)))
            random.Random(int(seed) + ex_idx * 131).shuffle(perm1)
            o_ids = [o_ids[j] for j in perm1]
            tgt_probs = [tgt_probs[j] for j in perm1]
            if tp is not None and len(tp) == len(perm1):
                tp = [tp[j] for j in perm1]
            if tl is not None and len(tl) == len(perm1):
                tl = [tl[j] for j in perm1]

        twin_spec: dict[str, Any] | None = None
        if (
            perm_consistency_frac > 0.0
            and not pack_shared_state
            and q.kind == "choice"
            and len(orig_o_ids) >= 2
            and random.Random(int(seed) + ex_idx * 257).random() < perm_consistency_frac
        ):
            perm2 = list(perm1)
            rng_twin = random.Random(int(seed) + ex_idx * 263)
            for _ in range(8):
                rng_twin.shuffle(perm2)
                if perm2 != perm1:
                    break
            if perm2 == perm1:
                perm2 = list(reversed(perm1))
            twin_spec = {
                "o_ids": [orig_o_ids[j] for j in perm2],
                "target_probs": [orig_tgt[j] for j in perm2],
                "teacher_probs": (
                    [orig_tp[j] for j in perm2] if orig_tp is not None and len(orig_tp) == len(perm2) else orig_tp
                ),
                "teacher_logits": (
                    [orig_tl[j] for j in perm2] if orig_tl is not None and len(orig_tl) == len(perm2) else orig_tl
                ),
                "perm_orig_idx": perm2,
            }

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
                "perm_orig_idx": (perm1 if twin_spec is not None else None),
                "twin_spec": twin_spec,
                "noul_rel_mask_pos": noul_rel_mask_pos,
                "noul_true_idx": noul_true_idx,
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
        m_positions = [
            (seq.question_spans[gi][0] + int(g["noul_rel_mask_pos"]))
            if int(g["noul_rel_mask_pos"]) >= 0
            else -1
            for gi, g in enumerate(group)
        ]
        n_true_idxs = [int(g["noul_true_idx"]) for g in group]
        multi = len(group) > 1
        perm_twin: TokenizedTreeItem | None = None
        perm_orig: list[int] | None = None
        perm_key: int | None = None
        if not multi and group[0].get("twin_spec") is not None:
            ts = group[0]["twin_spec"]
            seq2 = build_prefix_tree_sequence(
                state_ids=s_ids,
                question_ids_list=[group[0]["q_ids"]],
                option_ids_nested=[ts["o_ids"]],
                max_seq_len=max_seq_len,
                pad_token_id=pad_token_id,
                pad_multiple=1,
                bos_token_id=seq_bos_id,
                sep_token_id=sep_token_id,
                layout=layout,  # type: ignore[arg-type]
            )
            perm_key = sidxs[0]
            perm_orig = list(group[0]["perm_orig_idx"])
            perm_twin = TokenizedTreeItem(
                seq=seq2,
                q_type=qtypes[0],
                target_probs=list(ts["target_probs"]),
                state_truncated=was_trunc,
                teacher_probs=ts["teacher_probs"],
                teacher_logits=ts["teacher_logits"],
                group_id=None,  # Keep twin out of triplet-sibling comparisons (option slots are permuted)
                source_index=sidxs[0],
                perm_orig_idx=list(ts["perm_orig_idx"]),
                perm_pair_key=perm_key,
                noul_mask_pos=m_positions[0],
                noul_true_idx=n_true_idxs[0],
            )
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
                perm_orig_idx=perm_orig,
                perm_pair_key=perm_key,
                perm_twin=perm_twin,
                noul_mask_pos=m_positions[0],
                noul_mask_pos_list=m_positions if multi else None,
                noul_true_idx=n_true_idxs[0],
                noul_true_idx_list=n_true_idxs if multi else None,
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
    max_tokens_per_batch: int = 0,
    pad_align: int = 64,
) -> Iterator[list[TokenizedTreeItem]]:
    """
    Yields length-bucketed batches while keeping all items sharing the same `group_id`
    (e.g. a 3-doc NLI triplet) AND each item's `perm_twin` (if present) intact inside a
    single microbatch so triplet-margin and permutation-consistency objectives both receive pairs.
    """
    grouped: dict[str, list[int]] = {}
    units: list[list[int]] = []

    for idx, it in enumerate(items):
        gids = [g for g in it.resolved_group_ids if g]
        if gids and len(set(gids)) == 1 and len(gids) == len(it.resolved_q_types):
            gid = gids[0]
            if gid not in grouped:
                grouped[gid] = [idx]
                units.append(grouped[gid])
            else:
                grouped[gid].append(idx)
        else:
            units.append([idx])

    def _expand_unit(u: Sequence[int]) -> list[TokenizedTreeItem]:
        out: list[TokenizedTreeItem] = []
        for i in u:
            it = items[i]
            out.append(it)
            tw = getattr(it, "perm_twin", None)
            if tw is not None:
                out.append(tw)
        return out

    def _unit_max_len(u: Sequence[int]) -> int:
        best = 0
        for i in u:
            it = items[i]
            best = max(best, int(it.seq.unpadded_len))
            tw = getattr(it, "perm_twin", None)
            if tw is not None:
                best = max(best, int(tw.seq.unpadded_len))
        return best

    b_cap = max(1, int(batch_size))
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(units)
        mega = b_cap * 32
        ordered_units: list[list[int]] = []
        for s in range(0, len(units), mega):
            chunk = units[s : s + mega]
            chunk.sort(key=_unit_max_len, reverse=True)
            ordered_units.extend(chunk)
    else:
        ordered_units = sorted(units, key=_unit_max_len, reverse=True)

    batches: list[list[TokenizedTreeItem]] = []
    cur: list[TokenizedTreeItem] = []
    cur_max_a = 0
    for u in ordered_units:
        u_items = _expand_unit(u)
        u_len = max(int(x.seq.unpadded_len) for x in u_items)
        a_len = ((u_len + pad_align - 1) // pad_align) * pad_align
        if max_tokens_per_batch > 0:
            row_cap = max(b_cap * 4, b_cap)
            cand_max = max(cur_max_a, a_len)
            if cur and (cand_max * (len(cur) + len(u_items)) > max_tokens_per_batch or len(cur) + len(u_items) > row_cap):
                batches.append(cur)
                cur = []
                cur_max_a = 0
            if len(u_items) >= row_cap or a_len * len(u_items) >= max_tokens_per_batch:
                batches.append(u_items)
            else:
                cur.extend(u_items)
                cur_max_a = max(cur_max_a, a_len)
        else:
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


def plan_epoch_batches(
    items: Sequence[TokenizedTreeItem],
    batch_size: int,
    *,
    group_triplets: bool = False,
    max_tokens_per_batch: int = 0,
    shuffle: bool = True,
    seed: int = 42,
    epoch: int = 0,
    rank: int = 0,
    is_ddp: bool = False,
    device: Any = None,
    world_size: int = 1,
) -> list[list[TokenizedTreeItem]]:
    """
    Constructs the exact ordered list of microbatches for one epoch after permutation twins,
    triplet collocation, dynamic token budgets, and DDP rank-count alignment.
    Shared by both optimizer step planning and the training loop so schedules match execution.
    """
    ep_seed = int(seed) + int(epoch) * 997
    rank_seed = ep_seed + (int(rank) if is_ddp else 0)
    if group_triplets:
        raw_batches = list(
            iter_triplet_collocated_batches(
                items,
                batch_size,
                shuffle=shuffle,
                seed=rank_seed,
                max_tokens_per_batch=max_tokens_per_batch,
            )
        )
    else:
        raw_batches = build_bucketed_batches(
            items,
            batch_size,
            shuffle=shuffle,
            seed=rank_seed,
            sync_seed=(None if is_ddp else ep_seed),
            max_tokens_per_batch=max_tokens_per_batch,
        )
    if not is_ddp:
        return raw_batches

    ep_mb_t = torch.tensor([len(raw_batches)], dtype=torch.long, device=device)
    dist.all_reduce(ep_mb_t, op=dist.ReduceOp.MIN)
    usable_batches = int(ep_mb_t.item())
    if usable_batches == 0:
        raise RuntimeError(
            f"Not enough microbatches ({len(raw_batches)}) on rank {rank} for DDP world_size={world_size}"
        )
    if group_triplets:
        return raw_batches[:usable_batches]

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
    random.Random(ep_seed).shuffle(rank_batches)
    return rank_batches


def compute_training_step_plan(
    items: Sequence[TokenizedTreeItem],
    *,
    batch_size: int,
    grad_accum: int,
    epochs: int,
    max_steps: int = 0,
    group_triplets: bool = False,
    max_tokens_per_batch: int = 0,
    seed: int = 42,
    rank: int = 0,
    is_ddp: bool = False,
    device: Any = None,
    world_size: int = 1,
) -> tuple[list[list[list[TokenizedTreeItem]]], int, int]:
    """
    Plans actual microbatches per epoch and derives exact `(epoch_plans, steps_per_epoch_ep0, total_steps)`
    after twins, token budgets, rank alignment, and gradient accumulation.
    """
    ga = max(1, int(grad_accum))
    epoch_plans: list[list[list[TokenizedTreeItem]]] = []
    raw_total_steps = 0
    for ep in range(max(0, int(epochs))):
        ep_batches = plan_epoch_batches(
            items,
            batch_size,
            group_triplets=group_triplets,
            max_tokens_per_batch=max_tokens_per_batch,
            shuffle=True,
            seed=seed,
            epoch=ep,
            rank=rank,
            is_ddp=is_ddp,
            device=device,
            world_size=world_size,
        )
        epoch_plans.append(ep_batches)
        ep_steps = math.ceil(len(ep_batches) / ga) if ep_batches else 0
        raw_total_steps += ep_steps
        if max_steps > 0 and raw_total_steps >= max_steps:
            break
    steps_per_epoch = max(1, math.ceil(len(epoch_plans[0]) / ga)) if (epoch_plans and epoch_plans[0]) else 1
    total_steps = min(raw_total_steps, int(max_steps)) if max_steps > 0 else max(1, raw_total_steps)
    return epoch_plans, steps_per_epoch, total_steps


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
        is_causal: bool = False,
        skip_dense_masks: bool = False,
        device: torch.device,
        include_noul_mask: bool = False,
        aux_mlm_prob: float = 0.0,
        aux_mlm_max_state_tokens: int = 512,
        mask_token_id: int | None = None,
        mlm_bos_token_id: int | None = None,
        vocab_size: int = 49152,
        special_token_ids: Sequence[int] = (),
        mlm_rng: np.random.RandomState | None = None,
    ) -> dict[str, torch.Tensor]:
        B = len(items)
        raw_max_l = max(it.seq.unpadded_len for it in items)
        L = ((raw_max_l + pad_multiple - 1) // pad_multiple) * pad_multiple
        all_q_lists = [it.resolved_q_types for it in items]
        all_t_lists = [it.resolved_targets for it in items]
        all_tp_lists = [it.resolved_teacher_probs for it in items]
        all_tl_lists = [it.resolved_teacher_logits for it in items]
        all_gid_lists = [it.resolved_group_ids for it in items]
        all_mpos_lists = [it.resolved_noul_mask_pos for it in items]
        all_ntrue_lists = [it.resolved_noul_true_idx for it in items]

        Q_total = sum(len(t) for t in all_t_lists)
        raw_max_k = max(len(t) for ts in all_t_lists for t in ts)
        opt_m = max(1, int(option_pad_multiple))
        max_k = ((raw_max_k + opt_m - 1) // opt_m) * opt_m if opt_m > 1 else raw_max_k

        drop_dense = attention_mode in ("flat", "shared_flat") and bool(skip_dense_masks)
        in_ids = np.full((B, L), pad_token_id, dtype=np.int64)
        pos_ids = np.zeros((B, L), dtype=np.int64)
        attn_mask_2d = np.zeros((B, L), dtype=np.int64) if attention_mode in ("flat", "shared_flat") else None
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
        emit_noul_mask = bool(include_noul_mask) or any(mp >= 0 for mps in all_mpos_lists for mp in mps)
        noul_mask_pos_arr = np.full((Q_total,), -1, dtype=np.int64) if emit_noul_mask else None
        noul_true_idx_arr = np.ones((Q_total,), dtype=np.int64) if emit_noul_mask else None
        has_perm_pairs = any(getattr(it, "perm_pair_key", None) is not None for it in items)
        perm_pair_ids = np.full((Q_total,), -1, dtype=np.int64) if has_perm_pairs else None
        perm_orig_idx = np.zeros((Q_total, max_k), dtype=np.int64) if has_perm_pairs else None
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
            elif attention_mode == "shared_flat":
                lpos = seq.logical_pos[:ul]
                pos_ids[b, :ul] = lpos
                if attn_mask_2d is not None:
                    attn_mask_2d[b, :ul] = 1
                if g_mask is not None:
                    g_mask[b, :ul, :ul] = True
                if l_mask is not None and local_window_radius is not None:
                    l_mask[b, :ul, :ul] = np.abs(lpos[:, None] - lpos[None, :]) <= int(local_window_radius)
            else:
                assert g_mask is not None
                pos_ids[b, :ul] = seq.logical_pos[:ul]
                effective_causal = bool(is_causal) or (attention_mode == "tree_causal")

                # Masks computed on exact unpadded length `ul`, then placed into `[ul, ul]` slice!
                g_sub = build_dense_tree_mask_np(
                    seq,
                    is_causal=effective_causal,
                    local_window_radius=None,
                    allow_state_to_single_q=allow_state_to_single_q,
                )
                g_mask[b, :ul, :ul] = g_sub[:ul, :ul]
                if l_mask is not None and local_window_radius is not None:
                    l_sub = build_dense_tree_mask_np(
                        seq,
                        is_causal=effective_causal,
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
                    q_tok[q_row, :ul][(seq.block_kind[:ul] == BLOCK_QUESTION) & (seq.qix[:ul] == qi)] = True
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
                if perm_pair_ids is not None and perm_orig_idx is not None and len(all_q_lists[b]) == 1:
                    pkey = getattr(it, "perm_pair_key", None)
                    poidx = getattr(it, "perm_orig_idx", None)
                    if pkey is not None and poidx is not None and len(poidx) == k:
                        perm_pair_ids[q_row] = int(pkey)
                        perm_orig_idx[q_row, :k] = np.asarray(poidx, dtype=np.int64)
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
                        o_tok[q_row, oi, :ul][
                            (seq.block_kind[:ul] == BLOCK_OPTION) & (seq.qix[:ul] == qi) & (seq.oix[:ul] == oi)
                        ] = True
                        all_contiguous_spans = False
                if noul_mask_pos_arr is not None and noul_true_idx_arr is not None:
                    noul_mask_pos_arr[q_row] = int(all_mpos_lists[b][qi])
                    noul_true_idx_arr[q_row] = int(all_ntrue_lists[b][qi])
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
        if noul_mask_pos_arr is not None and noul_true_idx_arr is not None:
            batch["noul_mask_pos"] = _to_device(noul_mask_pos_arr, device, torch.long)
            batch["noul_true_idx"] = _to_device(noul_true_idx_arr, device, torch.long)
        if aux_mlm_prob > 0.0 and mask_token_id is not None:
            s_cap = max(32, int(aux_mlm_max_state_tokens))
            state_seqs: list[np.ndarray] = []
            for it in items:
                seq = it.seq
                ul = seq.unpadded_len
                st_toks = seq.input_ids[:ul][seq.block_kind[:ul] == BLOCK_STATE]
                if mlm_bos_token_id is not None and len(st_toks) > 0 and int(st_toks[0]) != int(mlm_bos_token_id):
                    st_toks = np.concatenate([np.array([int(mlm_bos_token_id)], dtype=np.int64), st_toks])
                if len(st_toks) > s_cap:
                    st_toks = st_toks[:s_cap]
                state_seqs.append(st_toks)
            max_sl = max((len(s) for s in state_seqs), default=1)
            mlm_l = max(64, ((max_sl + pad_multiple - 1) // pad_multiple) * pad_multiple)
            mlm_in = np.full((B, mlm_l), pad_token_id, dtype=np.int64)
            mlm_attn = np.zeros((B, mlm_l), dtype=np.int64)
            mlm_lbl = np.full((B, mlm_l), -100, dtype=np.int64)
            rng_m = mlm_rng if mlm_rng is not None else np.random.RandomState(42)
            spec_set = {int(pad_token_id), int(mask_token_id), *(int(x) for x in special_token_ids)}
            for b, st_toks in enumerate(state_seqs):
                sl = len(st_toks)
                if sl == 0:
                    mlm_attn[b, 0] = 1
                    continue
                mlm_in[b, :sl] = st_toks
                mlm_attn[b, :sl] = 1
                eligible = np.array([int(t) not in spec_set for t in st_toks], dtype=bool)
                if not eligible.any():
                    continue
                draw = rng_m.rand(sl) < float(aux_mlm_prob)
                chosen = eligible & draw
                if not chosen.any():
                    continue
                mlm_lbl[b, :sl][chosen] = st_toks[chosen]
                sub_draw = rng_m.rand(int(chosen.sum()))
                c_idxs = np.where(chosen)[0]
                m_mask = sub_draw < 0.80
                m_rand = (sub_draw >= 0.80) & (sub_draw < 0.90)
                if m_mask.any():
                    mlm_in[b, c_idxs[m_mask]] = int(mask_token_id)
                if m_rand.any():
                    mlm_in[b, c_idxs[m_rand]] = rng_m.randint(0, max(1, int(vocab_size)), size=int(m_rand.sum()))
            batch["mlm_input_ids"] = _to_device(mlm_in, device, torch.long)
            batch["mlm_attention_mask"] = _to_device(mlm_attn, device, torch.long)
            batch["mlm_labels"] = _to_device(mlm_lbl, device, torch.long)
        if perm_pair_ids is not None and perm_orig_idx is not None:
            batch["perm_pair_ids"] = _to_device(perm_pair_ids, device, torch.long)
            batch["perm_orig_idx"] = _to_device(perm_orig_idx, device, torch.long)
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
        use_flat_2d = (
            attention_mode == "flat"
            and (attn_impl in ("flash_attention_2", "flex_attention") or model.backbone_spec.model_type != "ultrabert")
        ) or (attention_mode == "shared_flat" and attn_impl == "flex_attention")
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
                    is_causal=(attention_mode == "tree_causal"),
                    skip_dense_masks=use_flat_2d,
                    device=device,
                    include_noul_mask=bool(model.decision_config.noul_mask_verbalizer),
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
        use_flat_2d = (
            attention_mode == "flat"
            and (attn_impl in ("flash_attention_2", "flex_attention") or model.backbone_spec.model_type != "ultrabert")
        ) or (attention_mode == "shared_flat" and attn_impl == "flex_attention")
        s2q = model.decision_config.allow_state_to_single_q
        ba = collate_tree_batch(
            [item_a],
            local_window_radius=loc_rad,
            pad_token_id=pad_token_id,
            allow_state_to_single_q=s2q,
            attention_mode=attention_mode,
            is_causal=(attention_mode == "tree_causal"),
            skip_dense_masks=use_flat_2d,
            device=device,
        )
        bb = collate_tree_batch(
            [item_b],
            local_window_radius=loc_rad,
            pad_token_id=pad_token_id,
            allow_state_to_single_q=s2q,
            attention_mode=attention_mode,
            is_causal=(attention_mode == "tree_causal"),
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
        import testforge.modeling.minimind_o  # noqa: F401 - register native MiniMind-3o Thinker

        # Serialize dynamic transformers_modules creation on rank 0 before sibling DDP ranks import it.
        if is_ddp and not is_main:
            dist.barrier()
        bb_cfg_file = Path(args.backbone) / "config.json"
        bb_raw_type = ""
        if bb_cfg_file.is_file():
            try:
                bb_raw_type = str(json.loads(bb_cfg_file.read_text(encoding="utf-8")).get("model_type") or "").strip().lower()
            except json.JSONDecodeError:
                bb_raw_type = ""
        use_remote_code = False if bb_raw_type == "minimind-o" else True
        tokenizer = AutoTokenizer.from_pretrained(args.backbone, trust_remote_code=use_remote_code, local_files_only=True)
        hf_cfg = AutoConfig.from_pretrained(
            args.backbone,
            trust_remote_code=use_remote_code,
            local_files_only=True,
        )
        if bb_raw_type == "minimind-o":
            hf_cfg.auto_map = {}
        if bool(getattr(args, "bidirectional_backbone", False)):
            hf_cfg.use_bidirectional_attention = True
        if is_ddp and is_main:
            dist.barrier()
        spec = inspect_hf_model_config(hf_cfg)
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        sep_id = resolve_sep_token_id(tokenizer, spec.model_type)
        bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.cls_token_id

        # Inspect backbone defaults & configure fresh head from scratch
        head_width = int(args.head_width)
        jh_cfg_file = Path(args.backbone) / "joint_head_config.json"
        if args.head == "native_cosine" and head_width == 384 and jh_cfg_file.exists():
            head_width = int(json.loads(jh_cfg_file.read_text(encoding="utf-8")).get("width", 512))
        src_dc_file = Path(args.backbone) / "decision_config.json"
        src_dc_meta: dict[str, Any] = {}
        if src_dc_file.is_file():
            try:
                src_dc_meta = json.loads(src_dc_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                src_dc_meta = {}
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
        aux_mlm_weight = float(getattr(args, "aux_mlm_weight", 0.0) or 0.0)
        aux_mlm_prob = float(getattr(args, "aux_mlm_prob", 0.10) or 0.10)
        aux_mlm_max_state_tokens = int(getattr(args, "aux_mlm_max_state_tokens", 512) or 512)
        noul_mask_verbalizer = bool(getattr(args, "noul_mask_verbalizer", False))
        noul_mask_probe = str(getattr(args, "noul_mask_probe", " Answer: <|mask|>"))
        noul_mask_init_gate = float(getattr(args, "noul_mask_init_gate", 0.20) or 0.20)
        mask_token_id = getattr(tokenizer, "mask_token_id", None)
        if (aux_mlm_weight > 0.0 or noul_mask_verbalizer) and mask_token_id is None:
            raise ValueError("Tokenizer does not define mask_token_id, required for aux MLM / noul mask verbalizer.")
        noul_true_ids: list[int] = []
        noul_false_ids: list[int] = []
        if noul_mask_verbalizer:
            from testforge.modeling.heads import resolve_noul_verbalizer_token_ids

            noul_true_ids, noul_false_ids = resolve_noul_verbalizer_token_ids(tokenizer)

        seq_mode_name = (
            "shared_flat"
            if args.attention_mode == "shared_flat"
            else (
                "sequential"
                if args.attention_mode == "flat"
                else ("tree_causal" if args.attention_mode == "tree_causal" else "tree")
            )
        )
        dec_cfg = DecisionConfig(
            backbone_id=str(args.backbone),
            model_type=spec.model_type,
            sequence=seq_mode_name,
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
            compact_option_render=(args.render_format != "lean_start"),
            render_format=args.render_format,  # type: ignore[arg-type]
            noul_mask_verbalizer=noul_mask_verbalizer,
            noul_mask_probe=noul_mask_probe,
            noul_true_token_ids=noul_true_ids,
            noul_false_token_ids=noul_false_ids,
            mlm_prediction_head_size=(
                int(getattr(hf_cfg, "prediction_head_size", 0) or getattr(hf_cfg, "hidden_size", 768))
                if (aux_mlm_weight > 0.0 or noul_mask_verbalizer)
                else None
            ),
            mlm_cls_source=(str(src_dc_meta["mlm_cls_source"]) if src_dc_meta.get("mlm_cls_source") else None),
            mlm_uses_untied_cls=bool(src_dc_meta.get("mlm_uses_untied_cls", False)),
            max_seq_len=args.max_seq_len,
            pad_multiple=64,
        )
        load_kw: dict[str, Any] = {}
        if bool(getattr(args, "bidirectional_backbone", False)):
            load_kw["use_bidirectional_attention"] = True
        attn_override = str(getattr(args, "attn_implementation", "auto") or "auto")
        if attn_override != "auto":
            load_kw["attn_implementation"] = attn_override
        if is_ddp and not is_main:
            dist.barrier()
        model = TypedDecisionModel.from_hf_pretrained(
            args.backbone,
            decision_config=dec_cfg,
            trust_remote_code=use_remote_code,
            local_files_only=True,
            **load_kw,
        ).to(device)
        if aux_mlm_weight > 0.0 or noul_mask_verbalizer:
            loaded_pretrained_mlm = model.attach_mlm_head(
                args.backbone,
                keep_full_cls_weight=(aux_mlm_weight > 0.0),
                require_cls_weight=(aux_mlm_weight > 0.0),
            )
            if model.noul_mask_readout is not None and not (Path(args.backbone) / "noul_mlm_head.safetensors").is_file():
                with torch.no_grad():
                    model.noul_mask_readout.mask_gate.fill_(noul_mask_init_gate)
            if is_main:
                print(
                    f"MLM_HEAD_ATTACHED pretrained_loaded={loaded_pretrained_mlm} "
                    f"aux_mlm_weight={aux_mlm_weight} aux_mlm_prob={aux_mlm_prob} "
                    f"noul_mask_verbalizer={noul_mask_verbalizer} true_ids={noul_true_ids} false_ids={noul_false_ids}",
                    flush=True,
                )
        if is_ddp and is_main:
            dist.barrier()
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
        if bool(getattr(args, "fp8_qat", False)):
            import torch.nn.functional as _F_qat
            import types as _types_qat

            class _FakeFP8STE(torch.autograd.Function):
                @staticmethod
                def forward(ctx, w: torch.Tensor) -> torch.Tensor:
                    scale = w.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-12) * (1.0 / 448.0)
                    q = (w.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    return (q.float() * scale).to(dtype=w.dtype)

                @staticmethod
                def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
                    return grad_out

            def _fp8_qat_lin_fwd(lin_self, x):
                return _F_qat.linear(x, _FakeFP8STE.apply(lin_self.weight), lin_self.bias)

            qat_count = 0
            for layer in getattr(model.backbone, "layers", []):
                for _, mod in layer.named_modules():
                    if isinstance(mod, nn.Linear):
                        mod.forward = _types_qat.MethodType(_fp8_qat_lin_fwd, mod)
                        qat_count += 1
            if is_main:
                print(f"FP8_QAT enabled across {qat_count} encoder linear layers", flush=True)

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
        perm_consistency_weight = float(getattr(args, "perm_consistency_weight", 0.0))
        perm_consistency_frac = float(getattr(args, "perm_consistency_frac", 0.25))
        perm_consistency_temp = float(getattr(args, "perm_consistency_temp", 1.0))

        pack_shared_state = bool(getattr(args, "pack_shared_state", False))
        max_q_per_seq = int(getattr(args, "max_questions_per_seq", 8))
        need_bos_prefix = resolve_prepend_bos(spec.model_type, args.render_format)
        shared_pretok_kwargs: dict[str, Any] = {
            "max_seq_len": args.max_seq_len,
            "pad_token_id": pad_id,
            "sep_token_id": sep_id,
            "bos_token_id": bos_id,
            "render_format": args.render_format,
            "layout": seq_layout,
            "prepend_bos": need_bos_prefix,
            "noul_mask_verbalizer": noul_mask_verbalizer,
            "noul_mask_probe": noul_mask_probe,
            "mask_token_id": mask_token_id,
        }
        train_items, train_vis = pretokenize_examples(
            train_ex,
            tokenizer,
            permute_choice_options=permute_choice_options,
            seed=args.seed + rank,
            pack_shared_state=pack_shared_state,
            max_questions_per_seq=max_q_per_seq,
            state_to_instructions_prob=float(getattr(args, "state_to_instructions_prob", 0.0)),
            perm_consistency_frac=(perm_consistency_frac if perm_consistency_weight > 0.0 else 0.0),
            **shared_pretok_kwargs,
        )
        if is_main:
            val_items, val_vis = pretokenize_examples(val_ex, tokenizer, **shared_pretok_kwargs)
            cal_items: list[TokenizedTreeItem] = []
            if cal_ex:
                cal_items, _ = pretokenize_examples(cal_ex, tokenizer, **shared_pretok_kwargs)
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
                bos_token_id=bos_id if (seq_layout != "state_first" and (args.render_format == "lean_start" or need_bos_prefix)) else None,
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
                n.startswith("head.")
                or ".head." in n
                or n.startswith("aux_head.")
                or ".aux_head." in n
                or n.endswith(("mask_gate", "mask_bias"))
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
        epoch_plans, steps_per_epoch, total_steps = compute_training_step_plan(
            train_items,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            epochs=args.epochs,
            max_steps=max_steps,
            group_triplets=group_triplets,
            max_tokens_per_batch=max_tok_mb,
            seed=args.seed,
            rank=rank,
            is_ddp=is_ddp,
            device=device,
            world_size=world_size,
        )
        frozen_steps = 0 if freeze_backbone else min(args.frozen_warmup_steps, max(0, total_steps // 3))

        # Freeze backbone (and pretrained MLM head) initially if requested, pause EDM2 EMA during warmup
        backbone_frozen_now = frozen_steps > 0
        if backbone_frozen_now:
            for p in model.backbone.parameters():
                p.requires_grad_(False)
            if model.mlm_head is not None:
                for p in model.mlm_head.parameters():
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
        use_flat_2d = (
            args.attention_mode == "flat"
            and (actual_attn_impl in ("flash_attention_2", "flex_attention") or model.backbone_spec.model_type != "ultrabert")
        ) or (args.attention_mode == "shared_flat" and actual_attn_impl == "flex_attention")
        use_tf32 = bool(getattr(args, "tf32", True)) and device.type == "cuda"
        best_val_nll = float("inf")
        best_ema_idx = 0
        best_shadow: dict[str, torch.Tensor] | None = None
        snapshot_steps_set = {
            int(x.strip()) for x in str(getattr(args, "snapshot_steps", "") or "").split(",") if x.strip()
        }
        deferred_snapshots: dict[int, dict[str, torch.Tensor]] = {}
        need_final_val = False
        global_step = 0
        t0 = time.perf_counter()
        tokens_seen = 0
        running_loss = 0.0
        running_micro = 0
        running_grad_norm = 0.0
        running_opt_steps = 0
        running_triplet_pairs = 0
        running_perm_kl_pairs = 0
        running_wclip_frac = 0.0
        running_mlm_loss = 0.0
        running_mlm_count = 0

        _emit({"event": "start", "device": str(device), "world_size": world_size, "tf32": use_tf32, "attn_implementation": actual_attn_impl, "total_steps": total_steps, "frozen_steps": frozen_steps, "train_items": total_train_items, "rank0_train_items": len(train_items), "val_items": len(val_items)})

        from testforge.tracking import TrackerSession

        tracker = TrackerSession(
            enabled=bool(is_main and not getattr(args, "no_wandb", False)),
            project=(getattr(args, "wandb_project", "") or None),
            name=(getattr(args, "wandb_name", "") or out_dir.name),
            group=(getattr(args, "wandb_group", "") or "train"),
            job_type="train",
            tags=[args.head, actual_attn_impl, f"steps_{total_steps}"],
            config={
                "backbone": str(args.backbone),
                "head": args.head,
                "head_width": head_width,
                "attn_implementation": actual_attn_impl,
                "total_steps": total_steps,
                "max_steps": max_steps,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "max_tokens_per_batch": int(getattr(args, "max_tokens_per_batch", 0) or 0),
                "grad_accum": args.grad_accum,
                "world_size": world_size,
                "encoder_lr": args.encoder_lr,
                "head_lr": args.head_lr,
                "distill_mode": distill_mode,
                "distill_alpha": distill_alpha,
                "distill_temp": distill_temp,
                "aux_gold_weight": aux_gold_weight,
                "train_items": total_train_items,
            },
        )

        def _copy_backbone_custom_code(backbone_arg: str, dst_dir: Path) -> None:
            if not getattr(hf_cfg, "auto_map", {}):
                return
            src_dir = Path(backbone_arg)
            if not src_dir.is_dir():
                return
            for py_file in src_dir.glob("*.py"):
                if not py_file.is_file():
                    continue
                dst_file = dst_dir / py_file.name
                if dst_file.exists():
                    try:
                        if dst_file.read_bytes() == py_file.read_bytes():
                            continue
                    except OSError:
                        pass
                shutil.copy2(py_file, dst_file)

        tok_cache_dir = out_dir / "_tokenizer_cache"
        if is_main:
            tok_cache_dir.mkdir(parents=True, exist_ok=True)
            tokenizer.save_pretrained(tok_cache_dir)

        def _atomic_save_shadow(dst_dir: Path, shadow: dict[str, torch.Tensor]) -> None:
            tmp_dir = dst_dir.parent / f".{dst_dir.name}.tmp_{os.getpid()}"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            with _temporary_shadow(model, shadow):
                model.save_pretrained(tmp_dir)
                if tok_cache_dir.is_dir():
                    for item in tok_cache_dir.iterdir():
                        if item.is_file():
                            shutil.copy2(item, tmp_dir / item.name)
                else:
                    tokenizer.save_pretrained(tmp_dir)
                _copy_backbone_custom_code(str(args.backbone), tmp_dir)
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
            tracker.log(
                {
                    "val/epoch": round(ep_label, 4),
                    "val/raw_acc": val_raw["overall"]["accuracy"],
                    "val/raw_kl": val_raw["overall"]["kl"],
                    "val/ema0_acc": ep_emas[0][1]["overall"]["accuracy"],
                    "val/ema0_kl": ep_emas[0][1]["overall"]["kl"],
                    "val/ema0_ece": ep_emas[0][1]["overall"]["debiased_ece"],
                    "val/ema0_soft_nll": ep_emas[0][1]["overall"]["soft_nll"],
                    "val/ema1_acc": ep_emas[1][1]["overall"]["accuracy"],
                    "val/ema1_kl": ep_emas[1][1]["overall"]["kl"],
                    "val/best_nll": best_val_nll,
                },
                step=global_step,
            )
            print(
                f"[epoch {ep_label:.2f} step {global_step} VAL] raw_acc={val_raw['overall']['accuracy']:.4f} kl={val_raw['overall']['kl']:.4f} | "
                f"ema({ep_emas[0][0]}) acc={ep_emas[0][1]['overall']['accuracy']:.4f} kl={ep_emas[0][1]['overall']['kl']:.4f} ece={ep_emas[0][1]['overall']['debiased_ece']:.4f}",
                flush=True,
            )
            model.train()

        opt_pad_mult = int(getattr(args, "option_pad_multiple", 4))
        prefetch_depth = int(getattr(args, "prefetch", 3))
        mlm_rng = np.random.RandomState(args.seed + 7777 + rank)
        special_ids_for_mlm = tuple(
            int(x) for x in (pad_id, sep_id, bos_id, getattr(tokenizer, "eos_token_id", None)) if x is not None
        )
        vocab_sz = int(getattr(hf_cfg, "vocab_size", 49152))
        collate_train = lambda chunk: collate_tree_batch(
            chunk,
            local_window_radius=loc_rad,
            pad_token_id=pad_id,
            option_pad_multiple=opt_pad_mult,
            allow_state_to_single_q=args.allow_state_to_single_q,
            attention_mode=args.attention_mode,
            is_causal=(args.attention_mode == "tree_causal"),
            skip_dense_masks=use_flat_2d,
            device=device,
            include_noul_mask=noul_mask_verbalizer,
            aux_mlm_prob=(aux_mlm_prob if aux_mlm_weight > 0.0 else 0.0),
            aux_mlm_max_state_tokens=aux_mlm_max_state_tokens,
            mask_token_id=mask_token_id,
            mlm_bos_token_id=(bos_id if need_bos_prefix else None),
            vocab_size=vocab_sz,
            special_token_ids=special_ids_for_mlm,
            mlm_rng=mlm_rng,
        )

        for epoch, rank_batches in enumerate(epoch_plans):
            train_model.train()
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0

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
                    if model.mlm_head is not None:
                        for p in model.mlm_head.parameters():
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
                    want_step_mlm = (
                        aux_mlm_weight > 0.0
                        and (not backbone_frozen_now)
                        and ("mlm_input_ids" in batch)
                    )
                    if want_step_mlm:
                        model_out, mlm_loss = train_model(batch, return_mlm_loss=True)
                    else:
                        model_out, mlm_loss = train_model(batch), None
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
                    if perm_consistency_weight > 0.0 and "perm_pair_ids" in batch:
                        p_loss_sum, n_perm_pairs = perm_consistency_kl_loss(
                            logits,
                            batch["q_num_opts"],
                            batch["perm_pair_ids"],
                            batch["perm_orig_idx"],
                            tau=perm_consistency_temp,
                        )
                        if n_perm_pairs > 0:
                            loss_mean = loss_mean + perm_consistency_weight * (p_loss_sum / float(n_perm_pairs))
                            running_perm_kl_pairs += n_perm_pairs
                    if mlm_loss is not None and aux_mlm_weight > 0.0:
                        loss_mean = loss_mean + aux_mlm_weight * mlm_loss
                        running_mlm_loss += float(mlm_loss.detach().item())
                        running_mlm_count += 1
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
                    if is_main and ema is not None and (not ema.paused) and global_step in snapshot_steps_set:
                        deferred_snapshots[global_step] = {
                            k: v.detach().cpu().clone() for k, v in ema.shadows[0].items()
                        }
                        print(
                            f"[step {global_step}/{total_steps}] SNAPSHOT_RAM_CAPTURED tensors={len(deferred_snapshots[global_step])}",
                            flush=True,
                        )

                    if global_step % args.log_every == 0 or global_step == 1 or global_step == total_steps:
                        elapsed = max(1e-6, time.perf_counter() - t0)
                        eta = elapsed * max(0, total_steps - global_step) / max(1, global_step)
                        avg_loss = running_loss / max(1, running_micro)
                        avg_grad_norm = running_grad_norm / max(1, running_opt_steps)
                        avg_wclip_frac = running_wclip_frac / max(1, running_micro)
                        avg_mlm_loss = running_mlm_loss / max(1, running_mlm_count)
                        logged_triplet_pairs = running_triplet_pairs
                        logged_perm_kl_pairs = running_perm_kl_pairs
                        running_loss = 0.0
                        running_micro = 0
                        running_grad_norm = 0.0
                        running_opt_steps = 0
                        running_triplet_pairs = 0
                        running_perm_kl_pairs = 0
                        running_wclip_frac = 0.0
                        running_mlm_loss = 0.0
                        running_mlm_count = 0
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
                        if aux_mlm_weight > 0.0:
                            ev["mlm_loss"] = round(avg_mlm_loss, 5)
                        if model.noul_mask_readout is not None:
                            ev["noul_mask_gate"] = round(float(model.noul_mask_readout.mask_gate.detach().item()), 4)
                            ev["noul_mask_bias"] = round(float(model.noul_mask_readout.mask_bias.detach().item()), 4)
                        if distill_mode != "none":
                            ev["wclip_frac"] = round(avg_wclip_frac, 4)
                        if group_triplets or w_triplet_margin > 0.0 or w_teacher_margin > 0.0:
                            ev["triplet_pairs"] = logged_triplet_pairs
                        if perm_consistency_weight > 0.0:
                            ev["perm_kl_pairs"] = logged_perm_kl_pairs
                        _emit(ev)
                        if is_main:
                            tracker.log(
                                {
                                    "train/loss": ev["loss"],
                                    "train/grad_norm": ev["grad_norm"],
                                    "train/enc_lr": ev["enc_lr"],
                                    "train/head_lr": ev["head_lr"],
                                    "train/tok_per_sec": ev["tok_per_sec"],
                                    "train/gpu_mem_gb": ev["gpu_mem_gb"],
                                    **({"train/wclip_frac": ev["wclip_frac"]} if "wclip_frac" in ev else {}),
                                    **({"train/mlm_loss": ev["mlm_loss"]} if "mlm_loss" in ev else {}),
                                },
                                step=global_step,
                            )
                            mlm_msg = f" mlm={ev['mlm_loss']:.4f}" if "mlm_loss" in ev else ""
                            gate_msg = f" ngate={ev['noul_mask_gate']:.3f}" if "noul_mask_gate" in ev else ""
                            print(
                                f"[step {global_step}/{total_steps}] loss={ev['loss']:.4f}{mlm_msg}{gate_msg} gnorm={ev['grad_norm']:.2f} scales={scales} "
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

            # End-of-epoch validation on Raw & both EDM2 EMA widths (deferred past DDP teardown at end of run)
            reached_end = (epoch + 1 >= args.epochs) or (max_steps > 0 and global_step >= total_steps)
            if reached_end:
                need_final_val = True
                break
            if args.eval_every > 0:
                if is_ddp:
                    dist.barrier()
                if is_main:
                    _run_validation(float(epoch + 1))
                if is_ddp:
                    dist.barrier()

        if is_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
        if not is_main:
            return {}
        if need_final_val:
            _run_validation(float(args.epochs))
        for snap_step, snap_shadow in sorted(deferred_snapshots.items()):
            _atomic_save_shadow(out_dir / f"step_{snap_step:06d}", snap_shadow)

        # Finalize: fit 6-param FP64 calibrator on best EMA checkpoint using cal_items (or leave unfitted identity)
        calibrator = LogCardinalityTemperatureCalibrator()
        calibrator_fitted = False
        fit_source_name = "unfitted_identity"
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
            if c.get("logits"):
                calibrator.fit(c["logits"], c["targets"], c["q_types"], max_iter=150)
                calibrator_fitted = True
                fit_source_name = "calibration_split"

        final_val_ema = evaluate_items(
            model,
            val_items,
            batch_size=args.batch_size * 2,
            pad_token_id=pad_id,
            device=device,
            shadow=best_shadow,
            calibrator=calibrator if calibrator_fitted else None,
            attention_mode=args.attention_mode,
        )
        final_val_ema.pop("_cache", None)

        extra_val_ema: dict[str, Any] = {}
        for spec_str in args.extra_val_parquet:
            if "=" in spec_str:
                ex_name, ex_pat = spec_str.split("=", 1)
            else:
                ex_name, ex_pat = Path(spec_str).stem, spec_str
            ex_examples, ex_stats = load_tern_parquet_examples(
                [ex_pat], max_rows=args.extra_val_max_rows, seed=args.seed, render_format=args.render_format
            )
            ex_items, ex_vis = pretokenize_examples(ex_examples, tokenizer, **shared_pretok_kwargs)
            if not ex_items:
                continue
            ex_res = evaluate_items(
                model,
                ex_items,
                batch_size=args.batch_size * 2,
                pad_token_id=pad_id,
                device=device,
                shadow=best_shadow,
                calibrator=calibrator if calibrator_fitted else None,
                attention_mode=args.attention_mode,
            )
            ex_res.pop("_cache", None)
            extra_val_ema[ex_name] = {"data": ex_stats, "visibility": ex_vis, **ex_res}
            _emit({"event": "extra_eval", "name": ex_name, "overall": ex_res["overall"]})
            tracker.log(
                {
                    f"extra_val/{ex_name}/acc": ex_res["overall"].get("accuracy"),
                    f"extra_val/{ex_name}/kl": ex_res["overall"].get("kl"),
                    f"extra_val/{ex_name}/ece": ex_res["overall"].get("debiased_ece"),
                    f"extra_val/{ex_name}/soft_nll": ex_res["overall"].get("soft_nll"),
                },
                step=global_step,
            )

        # Save best EMA weights via TypedDecisionModel.save_pretrained
        save_dir = out_dir / "best_ema"
        with _temporary_shadow(model, best_shadow):
            dec_cfg.cal_a = calibrator.a.tolist()
            dec_cfg.cal_b = calibrator.b.tolist()
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            _copy_backbone_custom_code(str(args.backbone), save_dir)
        final_ema_dir: Path | None = None
        if bool(getattr(args, "save_eval_checkpoints", False)) and ema is not None and not ema.paused:
            final_ema_dir = out_dir / "final_ema"
            with _temporary_shadow(model, ema.shadows[best_ema_idx]):
                dec_cfg.cal_a = calibrator.a.tolist()
                dec_cfg.cal_b = calibrator.b.tolist()
                model.save_pretrained(final_ema_dir)
                tokenizer.save_pretrained(final_ema_dir)
                _copy_backbone_custom_code(str(args.backbone), final_ema_dir)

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
            "sequence": seq_mode_name,
            "bidirectional_backbone": bool(getattr(args, "bidirectional_backbone", False)),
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
            "calibration_fitted": calibrator_fitted,
            "calibration_thermometer": calibrator.to_dict(),
            "final_val_ema": final_val_ema,
            "extra_val_ema": extra_val_ema,
            "checkpoint_dir": str(save_dir),
        }
        if final_ema_dir is not None:
            summary["final_ema_dir"] = str(final_ema_dir)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _emit({"event": "complete", "summary_path": str(out_dir / "summary.json"), "best_val_nll": round(best_val_nll, 5)})
        fv = final_val_ema.get("overall") or {}
        tracker.log(
            {
                "final_val/acc": fv.get("accuracy"),
                "final_val/kl": fv.get("kl"),
                "final_val/ece": fv.get("debiased_ece"),
                "final_val/soft_nll": fv.get("soft_nll"),
                "final_val/best_val_nll": best_val_nll,
                "final_val/elapsed_sec": summary["elapsed_sec"],
            },
            step=global_step,
        )
        tracker.finish()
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
    parser.add_argument("--render-format", default="compact", choices=["compact", "lean_start", "plain"])
    parser.add_argument("--aux-mlm-weight", type=float, default=0.0, help="Weight on training-only state MLM auxiliary loss using UltraBERT pretrained MLM head (zero inference cost)")
    parser.add_argument("--aux-mlm-prob", type=float, default=0.10, help="Masking probability on BLOCK_STATE tokens for auxiliary state MLM")
    parser.add_argument("--aux-mlm-max-state-tokens", type=int, default=512, help="Max state tokens per example for auxiliary state MLM")
    parser.add_argument("--noul-mask-verbalizer", action="store_true", help="Enable residual <|mask|> verbalizer readout on noul questions using UltraBERT pretrained MLM head")
    parser.add_argument("--noul-mask-probe", default=" Answer: <|mask|>", help="Cloze suffix appended to noul questions when --noul-mask-verbalizer is enabled")
    parser.add_argument("--noul-mask-init-gate", type=float, default=0.20, help="Initial gate for residual noul <|mask|> verbalizer")
    parser.add_argument("--layout", default="state_first", choices=["state_first", "qo_first", "q_state_o"])
    parser.add_argument("--permute-choice-options", action="store_true")
    parser.add_argument("--state-to-instructions-prob", type=float, default=0.0)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--fp8-qat", action="store_true", help="Enable per-output-channel Float8 STE QAT on encoder linear layers")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--attention-mode", default="tree", choices=["tree", "tree_causal", "flat", "shared_flat"])
    parser.add_argument(
        "--bidirectional-backbone",
        action="store_true",
        help="Set use_bidirectional_attention=True on decoder backbones that support bidirectional mode (e.g. minimind-o).",
    )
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
    parser.add_argument(
        "--snapshot-steps",
        default="",
        help="Optional comma-separated steps to snapshot EMA-0 weights in CPU RAM and flush post-DDP as out_dir/step_{step:06d}.",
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
    parser.add_argument("--perm-consistency-weight", type=float, default=0.0)
    parser.add_argument("--perm-consistency-frac", type=float, default=0.25)
    parser.add_argument("--perm-consistency-temp", type=float, default=1.0)
    parser.add_argument("--teacher-probs-col", default="teacher_probs")
    parser.add_argument("--teacher-logits-col", default="teacher_logits")
    parser.add_argument(
        "--ddp-find-unused-parameters",
        action="store_true",
        help="Enable DDP find_unused_parameters (only needed for backbones with unused submodules like a pooler).",
    )
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--wandb-project", default="", help="Optional W&B / Trackio project override (default: herb-150m)")
    parser.add_argument("--wandb-name", default="", help="Optional W&B / Trackio run name (default: out_dir basename)")
    parser.add_argument("--wandb-group", default="train", help="W&B / Trackio run group")
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B / Trackio logging")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = run_training(args)
    if summary:
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
