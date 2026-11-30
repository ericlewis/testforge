"""Probability-quality evaluation broken down by question type and option-count bucket."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence


BUCKET_ORDER: tuple[str, ...] = ("2", "3-5", "6-10", "11+")
KIND_ORDER: tuple[str, ...] = ("noul", "choice", "score")


def option_count_bucket(num_options: int) -> str:
    """Maps option menu size to D1-inspired option-count buckets."""
    n = int(num_options)
    if n <= 2:
        return "2"
    if n <= 5:
        return "3-5"
    if n <= 10:
        return "6-10"
    return "11+"


def _normalize_dist(vals: Sequence[float]) -> list[float]:
    if not vals:
        raise ValueError("Probability vector must be non-empty.")
    arr: list[float] = []
    for v in vals:
        if v is None or isinstance(v, bool):
            raise ValueError(f"Probability vector contains invalid entry: {v!r}")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Probability vector contains non-finite value: {v!r}")
        if fv < 0.0:
            raise ValueError(f"Probability vector contains negative value: {fv}")
        arr.append(fv)
    tot = math.fsum(arr)
    if not math.isfinite(tot) or tot <= 0.0:
        raise ValueError("Probability vector must have positive finite sum.")
    return [v / tot for v in arr]


def _resolve_gold_probs(rec: Mapping[str, Any], num_options: int) -> list[float]:
    if "gold_probs" in rec and rec["gold_probs"] is not None:
        gp = _normalize_dist(rec["gold_probs"])
        if len(gp) != num_options:
            raise ValueError(f"gold_probs length ({len(gp)}) != probs length ({num_options}).")
        return gp
    if "gold_index" in rec and rec["gold_index"] is not None:
        idx = int(rec["gold_index"])
        if not (0 <= idx < num_options):
            raise ValueError(f"gold_index {idx} out of range for {num_options} options.")
        out = [0.0] * num_options
        out[idx] = 1.0
        return out
    raise ValueError("Record must include either `gold_probs` or `gold_index`.")


def _argmax(vals: Sequence[float]) -> int:
    best_i = 0
    best_v = float(vals[0])
    for i in range(1, len(vals)):
        v = float(vals[i])
        if v > best_v:
            best_v = v
            best_i = i
    return best_i


def _summarize_group(items: Sequence[tuple[list[float], list[float]]], ece_bins: int) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {"n": 0}

    correct = 0
    sum_p_gold = 0.0
    sum_conf = 0.0
    sum_nll = 0.0
    sum_brier = 0.0
    bin_counts = [0] * ece_bins
    bin_confs = [0.0] * ece_bins
    bin_accs = [0.0] * ece_bins

    for pred, gold in items:
        pred_top = _argmax(pred)
        gold_top = _argmax(gold)
        is_ok = int(pred_top == gold_top)
        correct += is_ok
        conf = float(pred[pred_top])
        sum_conf += conf
        sum_p_gold += float(pred[gold_top])
        sum_nll += -sum(g * math.log(max(1e-12, p)) for p, g in zip(pred, gold))
        sum_brier += sum((p - g) ** 2 for p, g in zip(pred, gold))

        b = min(ece_bins - 1, max(0, int(conf * ece_bins)))
        bin_counts[b] += 1
        bin_confs[b] += conf
        # Soft-target ECE: accumulate gold probability of the predicted class (reduces to 0/1 on one-hot gold).
        bin_accs[b] += float(gold[pred_top])

    ece = 0.0
    for c, sc, sa in zip(bin_counts, bin_confs, bin_accs):
        if c > 0:
            ece += abs((sa / c) - (sc / c)) * (c / n)

    modal_acc = round(correct / n, 6)
    return {
        "n": n,
        "accuracy": modal_acc,
        "modal_accuracy": modal_acc,
        "mean_p_gold": round(sum_p_gold / n, 6),
        "mean_conf": round(sum_conf / n, 6),
        "soft_nll": round(sum_nll / n, 6),
        "brier": round(sum_brier / n, 6),
        "ece": round(ece, 6),
    }


def summarize_probability_quality(
    records: Iterable[Mapping[str, Any]],
    *,
    ece_bins: int = 10,
    on_invalid: str = "raise",
) -> dict[str, Any]:
    """
    Summarizes decision accuracy and probability quality overall, by question kind,
    and by (kind, option_count_bucket) (`2`, `3-5`, `6-10`, `11+`).

    `on_invalid`:
      - `"raise"` (default): fail immediately on NaN, inf, negative, empty, or zero-sum distributions.
      - `"count"`: exclude invalid records from metrics and report `invalid_records` count.
    """
    if ece_bins <= 0:
        raise ValueError("ece_bins must be > 0")
    if on_invalid not in ("raise", "count"):
        raise ValueError(f"on_invalid must be 'raise' or 'count', got {on_invalid!r}")

    all_pairs: list[tuple[list[float], list[float]]] = []
    by_kind: dict[str, list[tuple[list[float], list[float]]]] = {}
    by_slice: dict[tuple[str, str], list[tuple[list[float], list[float]]]] = {}
    invalid_records = 0

    for rec in records:
        try:
            kind = str(rec["kind"]).strip().lower()
            pred = _normalize_dist(rec["probs"])
            gold = _resolve_gold_probs(rec, len(pred))
        except (KeyError, TypeError, ValueError):
            if on_invalid == "raise":
                raise
            invalid_records += 1
            continue
        bucket = option_count_bucket(len(pred))
        pair = (pred, gold)
        all_pairs.append(pair)
        by_kind.setdefault(kind, []).append(pair)
        by_slice.setdefault((kind, bucket), []).append(pair)

    kind_keys = sorted(
        by_kind.keys(),
        key=lambda k: (KIND_ORDER.index(k) if k in KIND_ORDER else 99, k),
    )
    slice_keys = sorted(
        by_slice.keys(),
        key=lambda kb: (
            KIND_ORDER.index(kb[0]) if kb[0] in KIND_ORDER else 99,
            kb[0],
            BUCKET_ORDER.index(kb[1]) if kb[1] in BUCKET_ORDER else 99,
            kb[1],
        ),
    )

    return {
        "overall": _summarize_group(all_pairs, ece_bins),
        "by_kind": {k: _summarize_group(by_kind[k], ece_bins) for k in kind_keys},
        "by_kind_and_options": {
            f"{k}:{b}": _summarize_group(by_slice[(k, b)], ece_bins)
            for k, b in slice_keys
        },
        "invalid_records": invalid_records,
    }


def format_prob_quality_markdown(report: Mapping[str, Any]) -> str:
    """Formats a probability-quality summary report as a compact Markdown table."""
    lines = [
        "| Slice | n | Modal Acc | Mean P(gold) | Soft NLL | Brier | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def _row(label: str, m: Mapping[str, Any]) -> str:
        return (
            f"| {label} | {m['n']} | {m['accuracy']:.4f} | {m['mean_p_gold']:.4f} | "
            f"{m['soft_nll']:.4f} | {m['brier']:.4f} | {m['ece']:.4f} |"
        )

    ov = report.get("overall") or {}
    if ov.get("n", 0) > 0:
        lines.append(_row("overall", ov))
    for k, m in (report.get("by_kind") or {}).items():
        if m.get("n", 0) > 0:
            lines.append(_row(f"kind:{k}", m))
    for sb, m in (report.get("by_kind_and_options") or {}).items():
        if m.get("n", 0) > 0:
            lines.append(_row(sb, m))
    return "\n".join(lines)
