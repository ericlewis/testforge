"""Compact non-JSON semantic rendering & head+tail state truncation budgeting."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from testforge.core.types import DecisionQuestion, OptionSpec, PrimitiveKind


def _format_scalar(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    return str(val).strip()


def _format_inline_value(val: Any) -> str:
    if isinstance(val, Mapping):
        parts = [f"{k}={_format_inline_value(v)}" for k, v in val.items() if v is not None and v != ""]
        return "(" + ", ".join(parts) + ")"
    if isinstance(val, (list, tuple)):
        parts = [_format_inline_value(x) for x in val if x is not None and x != ""]
        return "[" + ", ".join(parts) + "]"
    return _format_scalar(val)


def _format_list_item(item: Any) -> str:
    if isinstance(item, Mapping):
        parts = [f"{k}={_format_inline_value(v)}" for k, v in item.items() if v is not None and v != ""]
        return ", ".join(parts)
    if isinstance(item, (list, tuple)):
        parts = [_format_inline_value(x) for x in item if x is not None and x != ""]
        return "[" + ", ".join(parts) + "]"
    return _format_scalar(item)


def _flatten_field_lines(prefix: str, val: Any, out: list[str]) -> None:
    if val is None or val == "":
        return
    if isinstance(val, Mapping):
        for k, sub_v in val.items():
            sub_key = f"{prefix}.{k}" if prefix else str(k)
            _flatten_field_lines(sub_key, sub_v, out)
        return
    if isinstance(val, (list, tuple)):
        if not val:
            out.append(f"{prefix}: none" if prefix else "none")
            return
        has_structured = any(isinstance(x, (Mapping, list, tuple)) for x in val)
        joined = ("; " if has_structured else ", ").join(
            s for s in (_format_list_item(x) for x in val if x is not None and x != "") if s
        )
        out.append(f"{prefix}: {joined}" if prefix else joined)
        return
    s = _format_scalar(val)
    if s:
        out.append(f"{prefix}: {s}" if prefix else s)


def render_state_field_lines(raw_state: Any) -> str:
    """
    Flattens structured state (dict, list, or JSON string) into recursive plain-text
    `key: value` lines without raw JSON braces or quotes.
    """
    obj = raw_state
    if isinstance(obj, str):
        stripped = obj.strip()
        if stripped.startswith(("{", "[", '"')):
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                return obj
        else:
            return obj

    if isinstance(obj, str):
        return obj
    if obj is None:
        return ""

    if isinstance(obj, Mapping):
        if list(obj.keys()) == ["input"] and isinstance(obj["input"], str):
            return obj["input"]
        lines: list[str] = []
        _flatten_field_lines("", obj, lines)
        return "\n".join(lines)

    if isinstance(obj, (list, tuple)):
        lines = []
        _flatten_field_lines("items", obj, lines)
        return "\n".join(lines)

    return _format_scalar(obj)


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
    body = q.prompt.strip() or str(q.qid).strip()
    return f"[{q.kind}] {body}"


def render_state_plain(raw_state: Any) -> str:
    """Renders structured state as clean plain-text `key: value` lines (zero JSON syntax)."""
    return render_state_field_lines(raw_state)


def render_question_plain(q: DecisionQuestion) -> str:
    """Renders natural question prompt without artificial bracket-type prefixes."""
    return q.prompt.strip() or str(q.qid).strip()


def render_option_plain(
    opt: OptionSpec,
    kind: PrimitiveKind,
    index: int,
    *,
    drop_label_name: bool = False,
    bare_code: str | None = None,
) -> str:
    """Renders a single option as concise plain text (`label: description`), zero JSON wrapper."""
    label = opt.label.strip()
    desc = opt.description.strip()

    if bare_code is not None:
        return bare_code.strip()
    if drop_label_name and desc:
        return desc

    if kind == "noul":
        low = label.lower()
        if not desc:
            if low in ("true", "yes", "1"):
                desc = "The proposition is true or the answer is yes."
            elif low in ("false", "no", "0"):
                desc = "The proposition is false or the answer is no."
        lbl = label or ("false" if index == 0 else "true")
        return f"{lbl}: {desc}" if (desc and desc.lower() != lbl.lower()) else lbl

    if desc and desc.lower() != label.lower():
        return f"{label}: {desc}" if label else desc
    return label or desc or f"Option {index}"


def render_state_lean_start(raw_state: Any) -> str:
    """Renders Tern `state` matching Clef's exact `lean-start` compact JSON / string format."""
    if isinstance(raw_state, str):
        stripped = raw_state.strip()
        if stripped.startswith(("{", "[", '"')):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return raw_state
            if isinstance(parsed, str):
                return parsed
            if isinstance(parsed, (Mapping, list, tuple)):
                return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
            return str(parsed)
        return raw_state
    if isinstance(raw_state, (Mapping, list, tuple)):
        return json.dumps(raw_state, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return "" if raw_state is None else str(raw_state)


def render_question_lean_start(q: DecisionQuestion) -> str:
    return q.prompt.strip() or str(q.qid).strip()


def render_option_lean_start(opt: OptionSpec) -> str:
    desc = (opt.description or opt.label).strip()
    return json.dumps(
        {"description": desc, "option_id": str(opt.id)},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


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
