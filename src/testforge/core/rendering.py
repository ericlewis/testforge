"""Compact non-JSON semantic rendering & head+tail state truncation budgeting."""

from __future__ import annotations

from typing import Sequence

from testforge.core.types import DecisionQuestion, OptionSpec, PrimitiveKind


def render_option_compact(
    opt: OptionSpec,
    kind: PrimitiveKind,
    index: int,
    *,
    drop_label_name: bool = False,
    bare_code: str | None = None,
) -> str:
    """
    Renders a single option cleanly without Clef JSON punctuation overhead.
    Supports online anti-shortcut overrides (`drop_label_name` and `bare_code`).
    """
    label = opt.label.strip()
    desc = opt.description.strip()

    if bare_code is not None:
        return bare_code.strip()

    if drop_label_name and desc:
        return desc

    if kind == "score":
        if desc and desc.lower() != label.lower():
            return f"Level {index} ({label}): {desc}"
        return f"Level {index}: {label}" if label else f"Level {index}"

    if kind == "noul":
        default_lbl = "No" if index == 0 else "Yes"
        lbl = label or default_lbl
        return f"{lbl} — {desc}" if desc else lbl

    # choice
    if desc and desc.lower() != label.lower():
        return f"{label}: {desc}"
    return label or desc or f"Option {index}"


def render_question_compact(q: DecisionQuestion) -> str:
    return f"[{q.kind}] {q.prompt.strip()}"


def truncate_state_head_tail(
    state_tokens: Sequence[int],
    max_state_tokens: int,
    ellipsis_token_ids: Sequence[int] = (),
    head_frac: float = 0.65,
) -> list[int]:
    """
    Preserves the beginning and end of long States after measuring exact Question + Option
    token budgets so options are NEVER truncated.
    """
    n = len(state_tokens)
    if max_state_tokens <= 0:
        return []
    if n <= max_state_tokens:
        return list(state_tokens)

    ell = list(ellipsis_token_ids)
    avail = max(0, max_state_tokens - len(ell))
    head_len = max(1, int(round(avail * head_frac))) if avail > 0 else 0
    tail_len = max(0, avail - head_len)
    head = list(state_tokens[:head_len])
    tail = list(state_tokens[n - tail_len :]) if tail_len > 0 else []
    return head + ell[: max(0, max_state_tokens - len(head) - len(tail))] + tail
