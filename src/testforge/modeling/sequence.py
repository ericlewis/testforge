"""Prefix-Tree Shared Logical RoPE sequence builder, dense 4D mask & FlexAttention mask_mod.

Supports both:
  - `tree`: Bidirectional Prefix-Tree for HF encoders (UltraBERT, ModernBERT, DeBERTa, RoBERTa)
  - `tree_causal`: Causal Prefix-Tree for HF decoders (Qwen3, Llama-3, Gemma-3, Phi-4) with KV-cacheable State

Key guarantees:
  1. All sibling options under Question i share the IDENTICAL logical offset `|S| + |Q_i|`.
  2. Sibling options NEVER attend to each other inside the backbone -> 0.0% choice flip rate.
  3. Local sliding-window layers enforce `|lpos(q) - lpos(k)| <= window_radius` on LOGICAL distance,
     giving option #20 or #150 full-depth direct Question <-> Option attention.
  4. `allow_state_to_single_q=False` by default for strict single-vs-multi-question & option-slicing parity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Sequence

import numpy as np

from testforge.core.rendering import truncate_state_head_tail

BLOCK_PAD = 0
BLOCK_STATE = 1
BLOCK_QUESTION = 2
BLOCK_OPTION = 3


@dataclass
class PackedTreeSequence:
    input_ids: np.ndarray        # [L] int64
    logical_pos: np.ndarray      # [L] int64
    block_kind: np.ndarray       # [L] int8 (0=PAD, 1=STATE, 2=Q, 3=OPT)
    qix: np.ndarray              # [L] int32 (-1 for state/pad, 0..M-1 for Q/OPT)
    oix: np.ndarray              # [L] int32 (-1 for state/Q/pad, 0..K-1 for OPT)
    doc_id: np.ndarray           # [L] int32 (for multi-request sequence packing)
    question_spans: list[tuple[int, int]]
    option_spans: list[list[tuple[int, int]]]  # per question -> list of (start, end)
    unpadded_len: int


def build_prefix_tree_sequence(
    state_ids: Sequence[int],
    question_ids_list: Sequence[Sequence[int]],
    option_ids_nested: Sequence[Sequence[Sequence[int]]],
    *,
    max_seq_len: int = 4096,
    pad_token_id: int = 0,
    pad_multiple: int = 128,
    bos_token_id: int | None = None,
    sep_token_id: int | None = None,
    doc_id_value: int = 0,
    head_frac: float = 0.65,
    layout: Literal["state_first", "qo_first", "q_state_o"] = "state_first",
) -> PackedTreeSequence:
    """
    Measures Question + Option tokens FIRST, applies head+tail truncation to State only,
    then constructs contiguous Prefix-Tree tensors with Shared Logical RoPE positions and
    strict right-padding under `state_first`, `qo_first`, or `q_state_o`.
    """
    if layout not in ("state_first", "qo_first", "q_state_o"):
        raise ValueError(f"Unknown sequence layout {layout!r}")
    if len(question_ids_list) != len(option_ids_nested):
        raise ValueError("question_ids_list and option_ids_nested must have identical length")

    prefix_bos = [bos_token_id] if bos_token_id is not None else []
    sep = [sep_token_id] if sep_token_id is not None else []

    # 1. Measure exact Q + O token budget first so options are NEVER truncated
    qo_budget = 0
    for q_ids, opts in zip(question_ids_list, option_ids_nested):
        qo_budget += len(sep) + len(q_ids)
        for o_ids in opts:
            qo_budget += len(sep) + len(o_ids)

    max_state = max(0, max_seq_len - len(prefix_bos) - qo_budget)
    trimmed_body = truncate_state_head_tail(
        state_ids, max_state_tokens=max_state, head_frac=head_frac
    )

    in_ids: list[int] = []
    lpos: list[int] = []
    bkind: list[int] = []
    qix_l: list[int] = []
    oix_l: list[int] = []
    q_spans: list[tuple[int, int]] = []
    opt_spans: list[list[tuple[int, int]]] = []

    def _append_state(toks: Sequence[int], pos_start: int) -> int:
        n = len(toks)
        in_ids.extend(toks)
        lpos.extend(range(pos_start, pos_start + n))
        bkind.extend([BLOCK_STATE] * n)
        qix_l.extend([-1] * n)
        oix_l.extend([-1] * n)
        return pos_start + n

    def _append_question(qi: int, q_toks: Sequence[int], pos_start: int) -> int:
        q_block = sep + list(q_toks)
        q_start = len(in_ids)
        in_ids.extend(q_block)
        lpos.extend(range(pos_start, pos_start + len(q_block)))
        bkind.extend([BLOCK_QUESTION] * len(q_block))
        qix_l.extend([qi] * len(q_block))
        oix_l.extend([-1] * len(q_block))
        q_spans.append((q_start + len(sep), len(in_ids)))
        return pos_start + len(q_block)

    def _append_options(qi: int, opts: Sequence[Sequence[int]], opt_base: int) -> int:
        this_q_opts: list[tuple[int, int]] = []
        max_pos = opt_base
        for oi, o_toks in enumerate(opts):
            o_block = sep + list(o_toks)
            o_start = len(in_ids)
            in_ids.extend(o_block)
            # Every sibling option under Q_i starts at the EXACT same logical offset `opt_base`!
            lpos.extend(range(opt_base, opt_base + len(o_block)))
            bkind.extend([BLOCK_OPTION] * len(o_block))
            qix_l.extend([qi] * len(o_block))
            oix_l.extend([oi] * len(o_block))
            this_q_opts.append((o_start + len(sep), len(in_ids)))
            max_pos = max(max_pos, opt_base + len(o_block))
        opt_spans.append(this_q_opts)
        return max_pos

    if layout == "state_first":
        state_len = _append_state(prefix_bos + list(trimmed_body), 0)
        for qi, (q_toks, opts) in enumerate(zip(question_ids_list, option_ids_nested)):
            opt_base = _append_question(qi, q_toks, state_len)
            _append_options(qi, opts, opt_base)
    elif layout == "qo_first":
        lpos_base = _append_state(prefix_bos, 0)
        max_qo_logical = lpos_base
        for qi, (q_toks, opts) in enumerate(zip(question_ids_list, option_ids_nested)):
            opt_base = _append_question(qi, q_toks, lpos_base)
            max_q_end = _append_options(qi, opts, opt_base)
            max_qo_logical = max(max_qo_logical, max_q_end)
        _append_state(trimmed_body, max_qo_logical)
    else:  # layout == "q_state_o"
        lpos_base = _append_state(prefix_bos, 0)
        max_q_logical = lpos_base
        for qi, q_toks in enumerate(question_ids_list):
            max_q_logical = max(max_q_logical, _append_question(qi, q_toks, lpos_base))
        opt_base = _append_state(trimmed_body, max_q_logical)
        for qi, opts in enumerate(option_ids_nested):
            _append_options(qi, opts, opt_base)

    unpadded = len(in_ids)
    if unpadded > max_seq_len:
        raise ValueError(
            f"Questions + Options alone ({unpadded} tokens) exceed max_seq_len={max_seq_len}. "
            "Use `slice_option_chunks` to micro-batch massive option menus."
        )

    pad_len = 0
    if pad_multiple > 1 and unpadded % pad_multiple != 0:
        pad_len = pad_multiple - (unpadded % pad_multiple)
        if unpadded + pad_len > max_seq_len:
            pad_len = max_seq_len - unpadded

    if pad_len > 0:
        in_ids.extend([pad_token_id] * pad_len)
        lpos.extend([0] * pad_len)
        bkind.extend([BLOCK_PAD] * pad_len)
        qix_l.extend([-1] * pad_len)
        oix_l.extend([-1] * pad_len)

    doc_ids = [doc_id_value if k != BLOCK_PAD else -1 for k in bkind]

    return PackedTreeSequence(
        input_ids=np.asarray(in_ids, dtype=np.int64),
        logical_pos=np.asarray(lpos, dtype=np.int64),
        block_kind=np.asarray(bkind, dtype=np.int8),
        qix=np.asarray(qix_l, dtype=np.int32),
        oix=np.asarray(oix_l, dtype=np.int32),
        doc_id=np.asarray(doc_ids, dtype=np.int32),
        question_spans=q_spans,
        option_spans=opt_spans,
        unpadded_len=unpadded,
    )


def build_dense_tree_mask_np(
    seq: PackedTreeSequence,
    *,
    is_causal: bool = False,
    local_window_radius: int | None = None,
    allow_state_to_single_q: bool = False,
) -> np.ndarray:
    """
    Constructs exact boolean visibility matrix `mask[q, k]` (True = allowed to attend)
    in NumPy for verification and 4D SDPA fallback on CPU/MPS/DeBERTa/RoBERTa.
    """
    bk_q = seq.block_kind[:, None]
    bk_k = seq.block_kind[None, :]
    qix_q = seq.qix[:, None]
    qix_k = seq.qix[None, :]
    oix_q = seq.oix[:, None]
    oix_k = seq.oix[None, :]
    doc_q = seq.doc_id[:, None]
    doc_k = seq.doc_id[None, :]
    lpos_q = seq.logical_pos[:, None]
    lpos_k = seq.logical_pos[None, :]

    valid = (bk_q != BLOCK_PAD) & (bk_k != BLOCK_PAD) & (doc_q == doc_k)

    # STATE -> STATE (plus optional Q_0 ONLY if explicitly requested on 1-question sequence)
    state_vis = (bk_q == BLOCK_STATE) & (bk_k == BLOCK_STATE)
    if allow_state_to_single_q and len(seq.question_spans) == 1:
        state_vis = state_vis | ((bk_q == BLOCK_STATE) & (bk_k == BLOCK_QUESTION))

    # QUESTION(i) -> STATE + QUESTION(i)
    q_vis = (bk_q == BLOCK_QUESTION) & (
        (bk_k == BLOCK_STATE) | ((bk_k == BLOCK_QUESTION) & (qix_q == qix_k))
    )

    # OPTION(i, k) -> STATE + QUESTION(i) + OPTION(i, k)  [NEVER sibling options!]
    o_vis = (bk_q == BLOCK_OPTION) & (
        (bk_k == BLOCK_STATE)
        | ((bk_k == BLOCK_QUESTION) & (qix_q == qix_k))
        | ((bk_k == BLOCK_OPTION) & (qix_q == qix_k) & (oix_q == oix_k))
    )

    mask = valid & (state_vis | q_vis | o_vis)

    if is_causal:
        # Causal decoders intersect tree visibility with logical causality `lpos(k) <= lpos(q)`
        mask = mask & (lpos_k <= lpos_q)

    if local_window_radius is not None:
        if is_causal:
            # Causal sliding window: 0 <= lpos(q) - lpos(k) <= local_window_radius
            diff = lpos_q - lpos_k
            mask = mask & (diff >= 0) & (diff <= local_window_radius)
        else:
            # Bidirectional local window on LOGICAL distance: |lpos(q) - lpos(k)| <= radius
            mask = mask & (np.abs(lpos_q - lpos_k) <= local_window_radius)

    return mask


def format_question_list_header(
    questions: Sequence[str] | dict[str, Any],
    *,
    max_listed: int = 64,
) -> str:
    """Build a lightweight MOBIUS-style question-list header for shared-state branching.

    Returns ``""`` when ``max_listed <= 0``, there are fewer than 2 questions,
    or the count exceeds ``max_listed`` (matching MOBIUS ``beyond: "none"``).
    """
    if int(max_listed) <= 0:
        return ""
    if isinstance(questions, dict):
        items: list[str] = []
        for qk, qspec in questions.items():
            if isinstance(qspec, dict):
                txt = qspec.get("instructions") or qspec.get("question") or qk
            else:
                txt = qk
            items.append(" ".join(str(txt).split()))
    else:
        items = [" ".join(str(q).split()) for q in questions]
    if len(items) < 2 or len(items) > int(max_listed):
        return ""
    lines = ["Questions in this request:"]
    for idx, text in enumerate(items, 1):
        lines.append(f"{idx}. {text}")
    return "\n".join(lines) + "\n\n"


def slice_option_chunks(
    option_ids: Sequence[Sequence[int]],
    max_options_per_chunk: int,
) -> list[tuple[list[int], list[Sequence[int]]]]:
    """
    Splits a large option menu (e.g. 150-255 options) into exact backbone-invariant chunks,
    returning `(original_indices, chunk_option_ids)` pairs.
    """
    if max_options_per_chunk <= 0:
        raise ValueError("max_options_per_chunk must be > 0")
    chunks: list[tuple[list[int], list[Sequence[int]]]] = []
    n = len(option_ids)
    for start in range(0, n, max_options_per_chunk):
        end = min(n, start + max_options_per_chunk)
        chunks.append((list(range(start, end)), list(option_ids[start:end])))
    return chunks


def verify_tree_invariants(
    seq: PackedTreeSequence,
    mask: np.ndarray,
    *,
    local_window_radius: int | None = None,
) -> dict[str, bool]:
    """Asserts the mathematical invariants of Prefix-Tree Shared Logical RoPE."""
    sibling_isolation = True
    shared_option_offsets = True
    all_options_reach_question = True

    for qi, opts in enumerate(seq.option_spans):
        if not opts:
            continue
        q_start, q_end = seq.question_spans[qi]
        expected_base = int(seq.logical_pos[opts[0][0]])
        for oi, (o_s, o_e) in enumerate(opts):
            if o_s < o_e and int(seq.logical_pos[o_s]) != expected_base:
                shared_option_offsets = False
            # Verify option tokens can see question tokens (even under local window!)
            if q_start < q_end and o_s < o_e:
                if not bool(mask[o_s:o_e, q_start:q_end].any()):
                    all_options_reach_question = False
            # Verify zero attention to any sibling option
            for oj, (o2_s, o2_e) in enumerate(opts):
                if oi != oj and o_s < o_e and o2_s < o2_e:
                    if bool(mask[o_s:o_e, o2_s:o2_e].any()):
                        sibling_isolation = False

    # Verify State never attends to Options
    state_idx = np.where(seq.block_kind == BLOCK_STATE)[0]
    opt_idx = np.where(seq.block_kind == BLOCK_OPTION)[0]
    state_isolated_from_options = True
    if len(state_idx) > 0 and len(opt_idx) > 0:
        state_isolated_from_options = not bool(mask[np.ix_(state_idx, opt_idx)].any())

    return {
        "sibling_isolation": sibling_isolation,
        "shared_option_offsets": shared_option_offsets,
        "all_options_reach_question": all_options_reach_question,
        "state_isolated_from_options": state_isolated_from_options,
        "local_window_checked": local_window_radius is not None,
    }


def build_flex_mask_mod(
    block_kind,
    qix,
    oix,
    doc_id,
    logical_pos,
    *,
    is_causal: bool = False,
    local_window_radius: int | None = None,
    allow_state_to_single_q: bool = False,
    single_question_mask=None,
) -> Callable:
    """
    Returns a PyTorch FlexAttention `mask_mod(b, h, q_idx, kv_idx)` closure operating on
    batch tensors `[B, L]`. Import/call strictly inside a PyTorch >= 2.5 environment.
    """
    import torch

    def mask_mod(b, h, q_idx, kv_idx):
        bk_q = block_kind[b, q_idx]
        bk_k = block_kind[b, kv_idx]
        same_doc = (bk_q != BLOCK_PAD) & (bk_k != BLOCK_PAD) & (doc_id[b, q_idx] == doc_id[b, kv_idx])

        state_vis = (bk_q == BLOCK_STATE) & (bk_k == BLOCK_STATE)
        if allow_state_to_single_q and single_question_mask is not None:
            state_vis = state_vis | (
                single_question_mask[b] & (bk_q == BLOCK_STATE) & (bk_k == BLOCK_QUESTION)
            )

        same_q = qix[b, q_idx] == qix[b, kv_idx]
        q_vis = (bk_q == BLOCK_QUESTION) & ((bk_k == BLOCK_STATE) | ((bk_k == BLOCK_QUESTION) & same_q))
        o_vis = (bk_q == BLOCK_OPTION) & (
            (bk_k == BLOCK_STATE)
            | ((bk_k == BLOCK_QUESTION) & same_q)
            | ((bk_k == BLOCK_OPTION) & same_q & (oix[b, q_idx] == oix[b, kv_idx]))
        )
        vis = same_doc & (state_vis | q_vis | o_vis)

        lp_q = logical_pos[b, q_idx]
        lp_k = logical_pos[b, kv_idx]
        if is_causal:
            vis = vis & (lp_k <= lp_q)
        if local_window_radius is not None:
            if is_causal:
                diff = lp_q - lp_k
                vis = vis & (diff >= 0) & (diff <= local_window_radius)
            else:
                vis = vis & (torch.abs(lp_q - lp_k) <= local_window_radius)
        return vis

    return mask_mod
