"""Water-filling per-task capped temperature sampling & token length precomputation."""

from __future__ import annotations

import random
from typing import Any, Mapping, Sequence

DEFAULT_TASK_CAPS: dict[str, int] = {
    "jev": 600,
    "tern": 8_000,
    "public": 10_000,
    "procedural": 12_000,
    "tools": 15_000,
    "routing": 15_000,
    "ordinal": 15_000,
    "high_k": 20_000,
    "schemalab": 15_000,
    "policy_replay": 10_000,
}


def estimate_row_tokens(row: Mapping[str, Any]) -> int:
    """Fast tokenizer-free token estimate (~1.3 tokens/word) for O(1) LPT DDP packing startup."""
    chars = len(str(row.get("state") or ""))
    for q in row.get("questions", []):
        chars += len(str(q.get("prompt") or q.get("instructions") or ""))
        for o in q.get("options", []):
            if isinstance(o, dict):
                chars += len(str(o.get("label", ""))) + len(str(o.get("description", "")))
            else:
                chars += len(str(o))
    return max(16, int(round(chars / 3.6)))


def waterfill_capped_temperature_sample(
    rows: Sequence[dict[str, Any]],
    target_total: int,
    *,
    alpha: float = 0.40,
    caps_by_family: Mapping[str, int] = DEFAULT_TASK_CAPS,
    default_cap: int = 10_000,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    Groups rows by `(source_family, task)`, caps each task at `min(N_t, cap_t)`, computes
    temperature-scaled shares `p_t ~ min(N_t, cap_t)^alpha`, and allocates `target_total`
    using water-filling redistribution so no task exceeds its available capped pool.
    """
    rng = random.Random(seed)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        fam = str(row.get("source_family") or "public")
        task = str(row.get("task") or row.get("workflow_id") or "default")
        groups.setdefault((fam, task), []).append(row)

    # Shuffle and cap each group first
    capped_pools: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for key, grp in groups.items():
        fam, _ = key
        cap = int(caps_by_family.get(fam, default_cap))
        pool = list(grp)
        rng.shuffle(pool)
        capped_pools[key] = pool[:cap]

    total_available = sum(len(p) for p in capped_pools.values())
    budget = min(int(target_total), total_available)
    if budget <= 0:
        return [], {}

    # Iterative water-filling under p_t ~ len(pool_t)^alpha
    alloc: dict[tuple[str, str], int] = {k: 0 for k in capped_pools}
    remaining = budget
    active = set(capped_pools.keys())

    while remaining > 0 and active:
        weights = {k: float(len(capped_pools[k])) ** alpha for k in active}
        w_sum = sum(weights.values())
        if w_sum <= 0.0:
            break

        progressed = False
        saturated: list[tuple[str, str]] = []
        # Provisional continuous shares -> integer floor + remainder
        provisional: list[tuple[float, tuple[str, str]]] = []
        for k in active:
            room = len(capped_pools[k]) - alloc[k]
            want = remaining * (weights[k] / w_sum)
            if want >= room:
                alloc[k] += room
                remaining -= room
                saturated.append(k)
                progressed = True
            else:
                provisional.append((want, k))

        if saturated:
            for k in saturated:
                active.discard(k)
            continue

        # None saturated: assign floors then largest remainders
        remainders: list[tuple[float, tuple[str, str]]] = []
        for want, k in provisional:
            take = int(want)
            alloc[k] += take
            remaining -= take
            if take > 0:
                progressed = True
            remainders.append((want - take, k))

        remainders.sort(key=lambda item: item[0], reverse=True)
        for _, k in remainders:
            if remaining <= 0:
                break
            if alloc[k] < len(capped_pools[k]):
                alloc[k] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break

    sampled: list[dict[str, Any]] = []
    counts_by_task: dict[str, int] = {}
    for (fam, task), n_take in sorted(alloc.items()):
        if n_take <= 0:
            continue
        chosen = capped_pools[(fam, task)][:n_take]
        for r in chosen:
            r_copy = dict(r)
            if not r_copy.get("est_tokens"):
                r_copy["est_tokens"] = estimate_row_tokens(r_copy)
            sampled.append(r_copy)
        counts_by_task[f"{fam}:{task}"] = n_take

    rng.shuffle(sampled)
    return sampled, counts_by_task
