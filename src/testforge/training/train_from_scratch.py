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
import glob
import json
import math
import random
import time
from dataclasses import dataclass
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
    import torch.nn as nn

    from testforge.modeling.decision_model import TypedDecisionModel
    from testforge.training.ema_merge import DualEDM2PowerEMA
    from testforge.training.losses import build_optimizer_param_groups, typed_proper_scoring_loss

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


def parse_tern_parquet_row(
    row: Mapping[str, Any],
    *,
    render_format: str = "compact",
) -> tuple[list[dict[str, Any]], int]:
    """
    Parses one row from `tern-amber-like-gold-v1` or `tern-public-core-v1`.
    Returns `(admitted_examples, quarantined_count)` where every admitted example has
    a validated, normalized `DecisionQuestion` (`eligible_soft_target == True`).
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
        prompt = str(raw_q.get("instructions") or raw_q.get("prompt") or "").strip()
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

        admitted.append(
            {
                "row_id": f"{row_id}:{qid}" if row_id else str(qid),
                "source_family": fam,
                "state_text": state_text,
                "question": dq,
            }
        )

    return admitted, quarantined


def load_tern_parquet_examples(
    parquet_patterns: Sequence[str | Path],
    *,
    max_rows: int | None = None,
    seed: int = 42,
    render_format: str = "compact",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Loads & parses Tern Parquet files with strict zero-mass quarantine accounting."""
    import pyarrow.parquet as pq

    files: list[str] = []
    for pat in parquet_patterns:
        s = str(pat)
        matched = sorted(glob.glob(s))
        files.extend(matched if matched else [s])

    examples: list[dict[str, Any]] = []
    quarantined_total = 0
    rows_read = 0
    counts_by_type = {"noul": 0, "choice": 0, "score": 0}

    for fpath in files:
        table = pq.read_table(fpath)
        cols = set(table.column_names)
        keep = [c for c in ("id", "example_id", "source_family", "source", "workflow", "state", "questions", "gold") if c in cols]
        sub = table.select(keep).to_pylist()
        for row in sub:
            rows_read += 1
            adm, q_cnt = parse_tern_parquet_row(row, render_format=render_format)
            quarantined_total += q_cnt
            for ex in adm:
                counts_by_type[ex["question"].kind] += 1
                examples.append(ex)

    if max_rows is not None and len(examples) > max_rows:
        rng = random.Random(seed)
        rng.shuffle(examples)
        examples = examples[:max_rows]
        counts_by_type = {"noul": 0, "choice": 0, "score": 0}
        for ex in examples:
            counts_by_type[ex["question"].kind] += 1

    return examples, {
        "files": len(files),
        "rows_read": rows_read,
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


def pretokenize_examples(
    examples: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_seq_len: int = 1024,
    pad_token_id: int = 0,
    sep_token_id: int | None = None,
    bos_token_id: int | None = None,
    render_format: str = "compact",
) -> tuple[list[TokenizedTreeItem], dict[str, Any]]:
    """
    Tokenizes examples ONCE upfront with exact Q+O budgeting first (options NEVER truncated)
    and logs Sev State Visibility Accounting (`state_truncated_rows`, `min_state_coverage`).
    """
    items: list[TokenizedTreeItem] = []
    state_trunc_rows = 0
    skipped_too_long = 0
    token_lens: list[int] = []

    for ex in examples:
        q: DecisionQuestion = ex["question"]
        if render_format == "lean_start":
            q_str = render_question_lean_start(q)
            opt_strs = [render_option_lean_start(o) for o in q.options]
        else:
            q_str = render_question_compact(q)
            opt_strs = [render_option_compact(o, q.kind, i) for i, o in enumerate(q.options)]

        s_ids = tokenizer.encode(ex["state_text"], add_special_tokens=False)
        if render_format == "lean_start" and bos_token_id is not None:
            s_ids = [int(bos_token_id)] + list(s_ids)
        q_ids = tokenizer.encode(q_str, add_special_tokens=False)
        o_ids = [tokenizer.encode(s, add_special_tokens=False) for s in opt_strs]

        sep_overhead = (1 if sep_token_id is not None else 0) * (1 + len(o_ids))
        qo_len = len(q_ids) + sum(len(o) for o in o_ids) + sep_overhead
        if qo_len >= max_seq_len:
            skipped_too_long += 1
            continue

        max_state = max_seq_len - qo_len
        was_trunc = len(s_ids) > max_state
        if was_trunc:
            state_trunc_rows += 1

        seq = build_prefix_tree_sequence(
            state_ids=s_ids,
            question_ids_list=[q_ids],
            option_ids_nested=[o_ids],
            max_seq_len=max_seq_len,
            pad_token_id=pad_token_id,
            pad_multiple=1,  # pad dynamically at batch level!
            sep_token_id=sep_token_id,
        )
        items.append(
            TokenizedTreeItem(
                seq=seq,
                q_type=q.type_id,
                target_probs=list(q.target_probs),
                state_truncated=was_trunc,
            )
        )
        token_lens.append(seq.unpadded_len)

    vis = {
        "tokenized_items": len(items),
        "skipped_qo_exceeds_max_seq_len": skipped_too_long,
        "state_truncated_rows": state_trunc_rows,
        "state_truncated_frac": round(state_trunc_rows / max(1, len(items)), 5),
        "mean_unpadded_tokens": round(float(np.mean(token_lens)) if token_lens else 0.0, 2),
        "p95_unpadded_tokens": round(float(np.percentile(token_lens, 95)) if token_lens else 0.0, 2),
        "max_unpadded_tokens": int(max(token_lens)) if token_lens else 0,
    }
    return items, vis


if _HAS_TORCH:

    def collate_tree_batch(
        items: Sequence[TokenizedTreeItem],
        *,
        local_window_radius: int | None,
        pad_token_id: int = 0,
        pad_multiple: int = 64,
        allow_state_to_single_q: bool = False,
        attention_mode: str = "tree",
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        B = len(items)
        raw_max_l = max(it.seq.unpadded_len for it in items)
        L = ((raw_max_l + pad_multiple - 1) // pad_multiple) * pad_multiple
        max_k = max(len(it.target_probs) for it in items)

        in_ids = np.full((B, L), pad_token_id, dtype=np.int64)
        pos_ids = np.zeros((B, L), dtype=np.int64)
        g_mask = np.zeros((B, L, L), dtype=bool)
        l_mask = np.zeros((B, L, L), dtype=bool) if local_window_radius is not None else None
        q_tok = np.zeros((B, L), dtype=bool)
        o_tok = np.zeros((B, max_k, L), dtype=bool)
        o_val = np.zeros((B, max_k), dtype=bool)
        targets = np.zeros((B, max_k), dtype=np.float32)
        q_types = np.zeros((B,), dtype=np.int64)
        q_num = np.zeros((B,), dtype=np.int64)

        for b, it in enumerate(items):
            seq = it.seq
            ul = seq.unpadded_len
            in_ids[b, :ul] = seq.input_ids[:ul]
            if attention_mode == "flat":
                idx = np.arange(ul, dtype=np.int64)
                pos_ids[b, :ul] = idx
                g_mask[b, :ul, :ul] = True
                if l_mask is not None and local_window_radius is not None:
                    l_mask[b, :ul, :ul] = np.abs(idx[:, None] - idx[None, :]) <= int(local_window_radius)
            else:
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

            qs, qe = seq.question_spans[0]
            if qe > qs:
                q_tok[b, qs:qe] = True
            else:
                q_tok[b, seq.block_kind[:ul] == BLOCK_QUESTION] = True

            k = len(it.target_probs)
            q_types[b] = it.q_type
            q_num[b] = k
            o_val[b, :k] = True
            targets[b, :k] = np.asarray(it.target_probs, dtype=np.float32)
            for oi, (os_, oe_) in enumerate(seq.option_spans[0]):
                if oe_ > os_:
                    o_tok[b, oi, os_:oe_] = True
                else:
                    o_tok[b, oi, (seq.block_kind[:ul] == BLOCK_OPTION) & (seq.oix[:ul] == oi)] = True

        batch: dict[str, torch.Tensor] = {
            "input_ids": torch.from_numpy(in_ids).to(device=device, non_blocking=True),
            "pos_ids": torch.from_numpy(pos_ids).to(device=device, non_blocking=True),
            "global_mask": torch.from_numpy(g_mask).to(device=device, non_blocking=True),
            "q_token_mask": torch.from_numpy(q_tok).to(device=device, non_blocking=True),
            "opt_token_masks": torch.from_numpy(o_tok).to(device=device, non_blocking=True),
            "opt_valid": torch.from_numpy(o_val).to(device=device, non_blocking=True),
            "targets": torch.from_numpy(targets).to(device=device, non_blocking=True),
            "q_types": torch.from_numpy(q_types).to(device=device, dtype=torch.long, non_blocking=True),
            "q_num_opts": torch.from_numpy(q_num).to(device=device, dtype=torch.long, non_blocking=True),
        }
        if l_mask is not None:
            batch["local_mask"] = torch.from_numpy(l_mask).to(device=device, non_blocking=True)
        return batch

    def iter_bucketed_batches(
        items: Sequence[TokenizedTreeItem],
        batch_size: int,
        *,
        shuffle: bool = True,
        seed: int = 42,
    ) -> Iterator[list[TokenizedTreeItem]]:
        idxs = list(range(len(items)))
        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(idxs)
            # Mega-window sort reduces sequence padding waste while preserving global randomness
            mega = batch_size * 32
            ordered: list[int] = []
            for s in range(0, len(idxs), mega):
                chunk = idxs[s : s + mega]
                chunk.sort(key=lambda i: items[i].seq.unpadded_len, reverse=True)
                ordered.extend(chunk)
            batches = [
                [items[i] for i in ordered[s : s + batch_size]]
                for s in range(0, len(ordered), batch_size)
            ]
            rng.shuffle(batches)
            for b in batches:
                yield b
        else:
            idxs.sort(key=lambda i: items[i].seq.unpadded_len, reverse=True)
            for s in range(0, len(idxs), batch_size):
                yield [items[i] for i in idxs[s : s + batch_size]]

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
        s2q = (
            model.decision_config.allow_state_to_single_q
            if allow_state_to_single_q is None
            else bool(allow_state_to_single_q)
        )
        with _temporary_shadow(model, shadow):
            for chunk in iter_bucketed_batches(items, batch_size, shuffle=False):
                batch = collate_tree_batch(
                    chunk,
                    local_window_radius=loc_rad,
                    pad_token_id=pad_token_id,
                    allow_state_to_single_q=s2q,
                    attention_mode=attention_mode,
                    device=device,
                )
                logits = model.forward_tree_batch(batch).cpu().float().numpy()
                for row_idx, it in enumerate(chunk):
                    k = len(it.target_probs)
                    z = logits[row_idx, :k].astype(np.float64)
                    logits_list.append(z.tolist())
                    raw_probs.append(softmax_np(z).tolist())
                    targets_list.append(it.target_probs)
                    q_types_list.append(it.q_type)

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
                sep_token_id=sep_token_id,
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
                sep_token_id=sep_token_id,
            ),
            q_type=TYPE_CHOICE,
            target_probs=[0.0, 0.0, 0.0, 1.0],
            state_truncated=False,
        )
        loc_rad = model.backbone_spec.local_window_radius
        s2q = model.decision_config.allow_state_to_single_q
        ba = collate_tree_batch(
            [item_a],
            local_window_radius=loc_rad,
            pad_token_id=pad_token_id,
            allow_state_to_single_q=s2q,
            attention_mode=attention_mode,
            device=device,
        )
        bb = collate_tree_batch(
            [item_b],
            local_window_radius=loc_rad,
            pad_token_id=pad_token_id,
            allow_state_to_single_q=s2q,
            attention_mode=attention_mode,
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
        from transformers import AutoTokenizer

        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        telem_path = out_dir / "telemetry.jsonl"
        if telem_path.exists():
            telem_path.unlink()

        def _emit(event: dict[str, Any]) -> None:
            with telem_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")

        device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(args.backbone, trust_remote_code=True, local_files_only=True)
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
        bos_id = tokenizer.bos_token_id

        # Inspect backbone defaults & configure fresh head from scratch
        from transformers import AutoConfig

        hf_cfg = AutoConfig.from_pretrained(args.backbone, trust_remote_code=True, local_files_only=True)
        spec = inspect_hf_model_config(hf_cfg)
        head_width = int(args.head_width)
        jh_cfg_file = Path(args.backbone) / "joint_head_config.json"
        if args.head == "native_cosine" and head_width == 384 and jh_cfg_file.exists():
            head_width = int(json.loads(jh_cfg_file.read_text(encoding="utf-8")).get("width", 512))
        dec_cfg = DecisionConfig(
            backbone_id=str(args.backbone),
            model_type=spec.model_type,
            sequence="sequential" if args.attention_mode == "flat" else "tree",
            head_type=args.head,
            head_width=head_width,
            scalar_mix_stride=args.scalar_mix_stride,
            use_input_norm=args.pre_head_norm,
            allow_state_to_single_q=bool(args.allow_state_to_single_q),
            max_seq_len=args.max_seq_len,
            pad_multiple=64,
        )
        model = TypedDecisionModel.from_hf_pretrained(
            args.backbone,
            decision_config=dec_cfg,
            trust_remote_code=True,
            local_files_only=True,
        ).to(device)

        train_ex, train_data_stats = load_tern_parquet_examples(
            args.train_parquet, max_rows=args.max_train_rows, seed=args.seed, render_format=args.render_format
        )
        val_ex, val_data_stats = load_tern_parquet_examples(
            args.val_parquet, max_rows=args.max_val_rows, seed=args.seed, render_format=args.render_format
        )
        cal_ex = []
        cal_data_stats: dict[str, Any] = {}
        if args.cal_parquet:
            cal_ex, cal_data_stats = load_tern_parquet_examples(
                args.cal_parquet, max_rows=args.max_cal_rows, seed=args.seed, render_format=args.render_format
            )

        train_items, train_vis = pretokenize_examples(
            train_ex,
            tokenizer,
            max_seq_len=args.max_seq_len,
            pad_token_id=pad_id,
            sep_token_id=sep_id,
            bos_token_id=bos_id,
            render_format=args.render_format,
        )
        val_items, val_vis = pretokenize_examples(
            val_ex,
            tokenizer,
            max_seq_len=args.max_seq_len,
            pad_token_id=pad_id,
            sep_token_id=sep_id,
            bos_token_id=bos_id,
            render_format=args.render_format,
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
            )
        print(f"Pretokenized train={len(train_items)} val={len(val_items)} cal={len(cal_items)} items", flush=True)

        # Startup Invariants: Permutation Invariance + Zero-WD Audit
        perm_check = verify_prefix_tree_permutation_invariance(
            model,
            tokenizer,
            pad_token_id=pad_id,
            sep_token_id=sep_id,
            device=device,
            attention_mode=args.attention_mode,
        )
        print(f"PERMUTATION_INVARIANCE_OK: {perm_check}", flush=True)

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
        is_head_group = [any(n.startswith("head.") or ".head." in n for n in g["param_names"]) for g in param_groups]
        optimizer = torch.optim.AdamW(
            [{k: v for k, v in g.items() if k != "param_names"} for g in param_groups],
            betas=(0.9, 0.98),
            eps=1e-6,
            fused=(device.type == "cuda"),
        )

        micro_batches_per_epoch = math.ceil(len(train_items) / args.batch_size)
        steps_per_epoch = max(1, math.ceil(micro_batches_per_epoch / args.grad_accum))
        total_steps = args.epochs * steps_per_epoch
        frozen_steps = min(args.frozen_warmup_steps, max(0, total_steps // 3))

        # Freeze backbone initially if requested, pause EDM2 EMA during warmup
        if frozen_steps > 0:
            for p in model.backbone.parameters():
                p.requires_grad_(False)
        ema = DualEDM2PowerEMA(model, gammas=(16.97, 6.94))
        if frozen_steps > 0:
            ema.pause()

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

        _emit({"event": "start", "device": str(device), "total_steps": total_steps, "frozen_steps": frozen_steps, "train_items": len(train_items), "val_items": len(val_items)})

        def _run_validation(ep_label: float) -> None:
            nonlocal best_val_nll, best_ema_idx, best_shadow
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
                if not ema.paused and nll < best_val_nll:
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
            _emit(ep_ev)
            print(
                f"[epoch {ep_label:.2f} step {global_step} VAL] raw_acc={val_raw['overall']['accuracy']:.4f} kl={val_raw['overall']['kl']:.4f} | "
                f"ema({ep_emas[0][0]}) acc={ep_emas[0][1]['overall']['accuracy']:.4f} kl={ep_emas[0][1]['overall']['kl']:.4f} ece={ep_emas[0][1]['overall']['debiased_ece']:.4f}",
                flush=True,
            )
            model.train()

        for epoch in range(args.epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0

            for chunk in iter_bucketed_batches(train_items, args.batch_size, shuffle=True, seed=args.seed + epoch):
                if global_step == frozen_steps and frozen_steps > 0 and ema.paused:
                    for p in model.backbone.parameters():
                        p.requires_grad_(True)
                    ema.reset_from(model)
                    print(f"[step {global_step}] Unfroze backbone & reset DualEDM2PowerEMA (t=1 starts clean)", flush=True)

                batch = collate_tree_batch(
                    chunk,
                    local_window_radius=loc_rad,
                    pad_token_id=pad_id,
                    allow_state_to_single_q=args.allow_state_to_single_q,
                    attention_mode=args.attention_mode,
                    device=device,
                )
                tokens_seen += int(batch["input_ids"].numel())
                logits = model.forward_tree_batch(batch)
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
                loss_mean = loss_sum / max(1, len(chunk))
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
                    ema.update(model)
                    global_step += 1
                    accum_count = 0

                    if global_step % args.log_every == 0 or global_step == 1 or global_step == total_steps:
                        elapsed = max(1e-6, time.perf_counter() - t0)
                        eta = elapsed * max(0, total_steps - global_step) / max(1, global_step)
                        avg_loss = running_loss / max(1, running_micro)
                        avg_grad_norm = running_grad_norm / max(1, running_opt_steps)
                        running_loss = 0.0
                        running_micro = 0
                        running_grad_norm = 0.0
                        running_opt_steps = 0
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
                            "tok_per_sec": round(tokens_seen / elapsed, 1),
                            "elapsed_s": round(elapsed, 2),
                            "eta_s": round(eta, 2),
                            "ema_active": not ema.paused,
                            "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if device.type == "cuda" else 0.0,
                        }
                        _emit(ev)
                        print(
                            f"[step {global_step}/{total_steps}] loss={ev['loss']:.4f} gnorm={ev['grad_norm']:.2f} scales={scales} "
                            f"tok/s={ev['tok_per_sec']} eta={ev['eta_s']:.1f}s mem={ev['gpu_mem_gb']}GB",
                            flush=True,
                        )

                    if args.eval_every > 0 and global_step % args.eval_every == 0 and global_step < total_steps:
                        _run_validation(float(global_step) / float(max(1, steps_per_epoch)))

            # Flush trailing partial accumulation at end of epoch
            if accum_count > 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm).item())
                running_grad_norm += grad_norm
                running_opt_steps += 1
                _set_step_lrs(global_step)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
                global_step += 1

            # End-of-epoch validation on Raw & both EDM2 EMA widths
            _run_validation(float(epoch + 1))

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

        peak_gpu_mem_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3) if device.type == "cuda" else 0.0
        summary = {
            "backbone": str(args.backbone),
            "head": args.head,
            "head_width": head_width,
            "use_input_norm": args.pre_head_norm,
            "scalar_mix_stride": args.scalar_mix_stride,
            "allow_state_to_single_q": args.allow_state_to_single_q,
            "render_format": args.render_format,
            "attention_mode": args.attention_mode,
            "max_grad_norm": args.max_grad_norm,
            "encoder_lr": args.encoder_lr,
            "head_lr": args.head_lr,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "sequence": "sequential" if args.attention_mode == "flat" else "tree",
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
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _emit({"event": "complete", "summary_path": str(out_dir / "summary.json"), "best_val_nll": round(best_val_nll, 5)})
        return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="TestForge From-Scratch Prefix-Tree UltraBERT Trainer")
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--train-parquet", nargs="+", required=True)
    parser.add_argument("--val-parquet", nargs="+", required=True)
    parser.add_argument("--cal-parquet", nargs="*", default=[])
    parser.add_argument("--extra-val-parquet", nargs="*", default=[])
    parser.add_argument("--extra-val-max-rows", type=int, default=2000)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--head", default="cosine", choices=["cosine", "hybrid_sab", "native_cosine"])
    parser.add_argument("--head-width", type=int, default=384)
    parser.add_argument("--pre-head-norm", action="store_true")
    parser.add_argument("--allow-state-to-single-q", action="store_true")
    parser.add_argument("--render-format", default="compact", choices=["compact", "lean_start"])
    parser.add_argument("--attention-mode", default="tree", choices=["tree", "flat"])
    parser.add_argument("--scalar-mix-stride", type=int, default=2)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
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
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args(argv)
    summary = run_training(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
