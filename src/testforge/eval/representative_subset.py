"""Representative Decision Index 0.3 subset construction and statistical validation."""

from __future__ import annotations

import collections
import gzip
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

# Exact Decision Index 0.3 (`release-v3`) area definitions and weights from
# decision_index.scoring.index02.spec("0.3").
DI03_AREA_WEIGHTS: dict[str, float] = {
    "knowledge": 0.258494,
    "language": 0.258494,
    "retrieval": 0.200229,
    "tools": 0.182783,
    "arts": 0.100000,
}

DI03_AREAS: dict[str, tuple[int, ...]] = {
    "knowledge": (25, 30, 31, 32, 33, 43, 44, 45, 57, 58, 28),
    "language": (11, 12, 29, 38, 39, 40, 41, 42, 59),
    "retrieval": (4, 5, 36, 37, 56, 61),
    "tools": (1, 2, 3, 9, 62),
    "arts": (20, 21, 22, 23, 50, 64),
}

DI03_GOLD_IDS: frozenset[int] = frozenset({57, 58, 25, 45, 12, 28, 29, 4, 5, 36, 1, 3})
DI03_NOT_IN_INDEX_IDS: frozenset[int] = frozenset({6, 10, 24, 26, 27, 34})


def default_catalog_area_map() -> dict[int, str]:
    """Returns canonical mapping `{catalog_id: area_id}` for DI 0.3."""
    out: dict[int, str] = {}
    for area_id, cids in DI03_AREAS.items():
        for cid in cids:
            out[int(cid)] = area_id
    for cid in DI03_NOT_IN_INDEX_IDS:
        out[int(cid)] = "not_in_index"
    return out


def compute_benchmark_weights(
    catalog_area_map: Mapping[int, str] | None = None,
) -> dict[int, float]:
    """Computes exact DI 0.3 normalized `balanced_skill` weight per `catalog_id`."""
    cmap = dict(default_catalog_area_map() if catalog_area_map is None else catalog_area_map)
    area_to_cids: dict[str, list[int]] = collections.defaultdict(list)
    for cid, area_id in cmap.items():
        if area_id in DI03_AREA_WEIGHTS:
            area_to_cids[area_id].append(int(cid))

    total_aw = sum(DI03_AREA_WEIGHTS[a] for a in area_to_cids)
    weights: dict[int, float] = {}
    for area_id, cids in area_to_cids.items():
        aw = DI03_AREA_WEIGHTS[area_id] / max(1e-12, total_aw)
        raw_bm_w = {cid: (1.2 if cid in DI03_GOLD_IDS else 1.0) for cid in cids}
        sum_bm = sum(raw_bm_w.values())
        for cid, rw in raw_bm_w.items():
            weights[cid] = aw * (rw / max(1e-12, sum_bm))

    for cid, area_id in cmap.items():
        if area_id not in DI03_AREA_WEIGHTS:
            weights[int(cid)] = 0.0
    return weights


def _row_catalog_and_track(row: Mapping[str, Any]) -> tuple[int, str, str, float]:
    ev = row.get("_evaluation") or {}
    cid = int(ev.get("catalog_id", -1))
    track = str(ev.get("track") or ev.get("dataset") or row.get("family") or f"cid_{cid}")
    dataset = str(ev.get("dataset") or track)
    ptok = float(ev.get("proxy_tokens") or 0.0)
    if ptok <= 0.0:
        st = row.get("state")
        st_len = len(st) if isinstance(st, str) else len(json.dumps(st, ensure_ascii=False))
        ptok = max(16.0, st_len / 4.0)
    return cid, track, dataset, ptok


def _row_uid(row: Mapping[str, Any]) -> str:
    ev = row.get("_evaluation") or {}
    return str(ev.get("run_id") or row.get("id") or "")


def analyze_suite_strata(
    rows: Sequence[Mapping[str, Any]],
    catalog_area_map: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Summarizes DI 0.3 `(catalog_id, track)` strata, area weights, and token costs."""
    cmap = dict(default_catalog_area_map() if catalog_area_map is None else catalog_area_map)
    weights = compute_benchmark_weights(cmap)

    by_stratum: dict[tuple[int, str], list[Mapping[str, Any]]] = collections.defaultdict(list)
    by_cid: dict[int, list[Mapping[str, Any]]] = collections.defaultdict(list)
    tok_sum: dict[tuple[int, str], float] = collections.defaultdict(float)
    cid_tok_sum: dict[int, float] = collections.defaultdict(float)
    cid_names: dict[int, str] = {}

    for r in rows:
        cid, track, dataset, ptok = _row_catalog_and_track(r)
        key = (cid, track)
        by_stratum[key].append(r)
        by_cid[cid].append(r)
        tok_sum[key] += ptok
        cid_tok_sum[cid] += ptok
        cid_names.setdefault(cid, dataset)

    stratum_info: dict[tuple[int, str], dict[str, Any]] = {}
    catalog_info: dict[int, dict[str, Any]] = {}
    for cid, c_rows in sorted(by_cid.items()):
        tracks = sorted(k for k in by_stratum if k[0] == cid)
        n_c = len(c_rows)
        area_id = cmap.get(cid, "unknown")
        w_c = float(weights.get(cid, 0.0))
        mean_tok_c = cid_tok_sum[cid] / max(1, n_c)
        catalog_info[cid] = {
            "catalog_id": cid,
            "dataset": cid_names.get(cid, f"cid_{cid}"),
            "area": area_id,
            "weight": w_c,
            "count": n_c,
            "n_tracks": len(tracks),
            "mean_proxy_tokens": mean_tok_c,
        }
        for key in tracks:
            n_s = len(by_stratum[key])
            stratum_info[key] = {
                "catalog_id": cid,
                "track": key[1],
                "dataset": cid_names.get(cid, key[1]),
                "area": area_id,
                "count": n_s,
                "track_frac_in_catalog": n_s / max(1, n_c),
                "weight": w_c * (n_s / max(1, n_c)),
                "mean_proxy_tokens": tok_sum[key] / max(1, n_s),
            }

    return {
        "total_rows": len(rows),
        "n_catalogs": len(catalog_info),
        "n_strata": len(stratum_info),
        "strata": stratum_info,
        "catalogs": catalog_info,
        "rows_by_stratum": dict(by_stratum),
    }


def _hamilton_apportion(
    weights: Sequence[float],
    capacities: Sequence[int],
    budget: int,
) -> list[int]:
    """Capacity-constrained largest-remainder (Hamilton) integer apportionment."""
    n = len(weights)
    alloc = [0] * n
    rem = max(0, min(int(budget), sum(max(0, int(c)) for c in capacities)))
    if n == 0 or rem == 0:
        return alloc

    while rem > 0:
        active = [i for i in range(n) if alloc[i] < int(capacities[i])]
        if not active:
            break
        w_sum = sum(max(0.0, float(weights[i])) for i in active)
        eff_w = [
            (max(0.0, float(weights[i])) if w_sum > 0.0 else float(int(capacities[i]) - alloc[i]))
            for i in active
        ]
        eff_sum = sum(eff_w)
        if eff_sum <= 0.0:
            break
        exact = [rem * (ew / eff_sum) for ew in eff_w]
        added = 0
        remainders: list[tuple[float, int, int]] = []
        for idx_pos, raw_add in enumerate(exact):
            i = active[idx_pos]
            cap_left = int(capacities[i]) - alloc[i]
            whole = min(cap_left, int(math.floor(raw_add)))
            if whole > 0:
                alloc[i] += whole
                added += whole
            if alloc[i] < int(capacities[i]):
                remainders.append((raw_add - math.floor(raw_add), i, cap_left - whole))
        rem -= added
        if rem > 0:
            if not remainders:
                break
            remainders.sort(key=lambda x: (-x[0], x[1]))
            progressed = False
            for _frac, i, _ in remainders:
                if rem <= 0:
                    break
                if alloc[i] < int(capacities[i]):
                    alloc[i] += 1
                    rem -= 1
                    progressed = True
            if not progressed:
                break
    return alloc


def allocate_strata_counts(
    strata_summary: Mapping[str, Any],
    *,
    target_n: int,
    method: str = "stratified",
    benchmark_sigma: Mapping[int, float] | None = None,
    token_cost_exp: float = 0.35,
    min_per_track: int = 1,
) -> dict[tuple[int, str], int]:
    """Allocates `target_n` rows across `(catalog_id, track)` strata cleanly."""
    if method not in ("stratified", "neyman"):
        raise ValueError(f"Unsupported allocation method: {method!r}")

    strata: Mapping[tuple[int, str], Mapping[str, Any]] = strata_summary["strata"]
    catalogs: Mapping[int, Mapping[str, Any]] = strata_summary["catalogs"]
    keys = sorted(strata.keys())
    if not keys:
        return {}

    total_cap = sum(int(strata[k]["count"]) for k in keys)
    eff_target = max(0, min(int(target_n), total_cap))
    if eff_target == 0:
        return {k: 0 for k in keys}

    # 1. Floor guarantee per `(catalog_id, track)` stratum
    floor_req = sum(min(int(min_per_track), int(strata[k]["count"])) for k in keys)
    alloc: dict[tuple[int, str], int] = {}
    if eff_target < floor_req:
        # Gracefully degrade when budget is smaller than number of strata
        floor_weights = [
            max(1e-9, float(strata[k]["weight"])) if float(strata[k]["weight"]) > 0 else 1e-12
            for k in keys
        ]
        caps = [int(strata[k]["count"]) for k in keys]
        picks = _hamilton_apportion(floor_weights, caps, eff_target)
        return {k: p for k, p in zip(keys, picks)}

    for k in keys:
        alloc[k] = min(int(min_per_track), int(strata[k]["count"]))
    rem_budget = eff_target - sum(alloc.values())
    if rem_budget <= 0:
        return alloc

    # 2. Allocate remaining budget across index-counted `catalog_id`s
    cids = sorted(catalogs.keys())
    cid_caps: list[int] = []
    cid_weights: list[float] = []
    for cid in cids:
        cid_tracks = [k for k in keys if k[0] == cid]
        cap_left = sum(int(strata[k]["count"]) - alloc[k] for k in cid_tracks)
        cid_caps.append(cap_left)
        w = float(catalogs[cid]["weight"])
        if w <= 0.0:
            cid_weights.append(0.0)
            continue
        if method == "neyman":
            sig = 1.0
            if benchmark_sigma is not None and cid in benchmark_sigma:
                sig = max(0.05, float(benchmark_sigma[cid]))
            mean_tok = max(16.0, float(catalogs[cid]["mean_proxy_tokens"]))
            cost_factor = mean_tok ** float(token_cost_exp)
            cid_weights.append(w * sig / max(1e-6, cost_factor))
        else:
            cid_weights.append(w)

    # If all weights happened to be 0 (e.g. tiny toy test with unknown cid), fall back uniform over capacity
    if sum(cid_weights) <= 0.0:
        cid_weights = [float(c) for c in cid_caps]

    cid_extra = _hamilton_apportion(cid_weights, cid_caps, rem_budget)

    # 3. Apportion each `catalog_id`'s extra quota across its `track`s proportionally
    for cid, extra in zip(cids, cid_extra):
        if extra <= 0:
            continue
        tkeys = [k for k in keys if k[0] == cid]
        tw = [float(strata[k]["count"]) for k in tkeys]
        tcaps = [int(strata[k]["count"]) - alloc[k] for k in tkeys]
        tadd = _hamilton_apportion(tw, tcaps, extra)
        for k, a in zip(tkeys, tadd):
            alloc[k] += a

    return alloc


def _stable_tie_hash(uid: str, seed: int) -> int:
    digest = hashlib.blake2b(f"{seed}:{uid}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def sample_rows_for_strata(
    rows_by_stratum: Mapping[tuple[int, str], Sequence[Mapping[str, Any]]],
    quotas: Mapping[tuple[int, str], int],
    *,
    baseline_row_scores: Mapping[str, float] | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Samples exact per-stratum quotas deterministically (uniform or baseline-quantile matched)."""
    rng = random.Random(int(seed))
    selected: list[dict[str, Any]] = []
    seen_uids: set[str] = set()

    for key in sorted(quotas.keys()):
        q = int(quotas[key])
        if q <= 0:
            continue
        pool = list(rows_by_stratum.get(key) or ())
        if not pool:
            continue

        if baseline_row_scores is None:
            pool_copy = list(pool)
            rng.shuffle(pool_copy)
            chosen_rows = pool_copy[:q]
        else:
            scored_pool = sorted(
                pool,
                key=lambda r: (
                    float(baseline_row_scores.get(_row_uid(r), 0.5)),
                    _stable_tie_hash(_row_uid(r), seed),
                ),
            )
            n_p = len(scored_pool)
            if q >= n_p:
                chosen_rows = scored_pool
            else:
                picked_indices: list[int] = []
                used: set[int] = set()
                for i in range(q):
                    idx = int(((i + 0.5) / q) * n_p)
                    idx = max(0, min(n_p - 1, idx))
                    if idx in used:
                        # Scan outward to nearest unused index to avoid duplicates
                        offset = 1
                        while idx in used and (idx - offset >= 0 or idx + offset < n_p):
                            if idx + offset < n_p and (idx + offset) not in used:
                                idx = idx + offset
                                break
                            if idx - offset >= 0 and (idx - offset) not in used:
                                idx = idx - offset
                                break
                            offset += 1
                    used.add(idx)
                    picked_indices.append(idx)
                chosen_rows = [scored_pool[i] for i in sorted(picked_indices)]

        for r in chosen_rows:
            uid = _row_uid(r)
            if uid and uid in seen_uids:
                continue
            if uid:
                seen_uids.add(uid)
            selected.append(dict(r))

    return selected


def build_representative_subset(
    full_rows: Sequence[Mapping[str, Any]],
    *,
    catalog_area_map: Mapping[int, str] | None = None,
    target_n: int = 4000,
    method: str = "stratified",
    baseline_row_scores: Mapping[str, float] | None = None,
    benchmark_sigma: Mapping[int, float] | None = None,
    token_cost_exp: float = 0.35,
    min_per_track: int = 1,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Builds a stratified/Neyman DI 0.3 proxy subset and returns `(rows, metadata)`."""
    summary = analyze_suite_strata(full_rows, catalog_area_map=catalog_area_map)
    quotas = allocate_strata_counts(
        summary,
        target_n=target_n,
        method=method,
        benchmark_sigma=benchmark_sigma,
        token_cost_exp=token_cost_exp,
        min_per_track=min_per_track,
    )
    rows = sample_rows_for_strata(
        summary["rows_by_stratum"],
        quotas,
        baseline_row_scores=baseline_row_scores,
        seed=seed,
    )

    cmap = dict(default_catalog_area_map() if catalog_area_map is None else catalog_area_map)
    area_counts: collections.Counter[str] = collections.Counter()
    cid_counts: collections.Counter[int] = collections.Counter()
    covered_strata: set[tuple[int, str]] = set()
    total_tok = 0.0
    for r in rows:
        cid, track, _ds, ptok = _row_catalog_and_track(r)
        covered_strata.add((cid, track))
        cid_counts[cid] += 1
        area_counts[cmap.get(cid, "unknown")] += 1
        total_tok += ptok

    meta = {
        "method": method,
        "qmatched": baseline_row_scores is not None,
        "target_n": int(target_n),
        "actual_n": len(rows),
        "strata_covered": len(covered_strata),
        "total_strata": int(summary["n_strata"]),
        "area_counts": dict(sorted(area_counts.items())),
        "total_proxy_tokens": int(round(total_tok)),
        "per_catalog_counts": {str(k): int(v) for k, v in sorted(cid_counts.items())},
        "seed": int(seed),
    }
    return rows, meta


def _rankdata(values: Sequence[float]) -> np.ndarray:
    """Average-tie rank array `[1..N]` using pure NumPy."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n == 0:
        return arr
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_vals = arr[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return ranks


def _pearson(x: Sequence[float], y: Sequence[float]) -> float:
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size < 2:
        return 0.0
    dx = ax - np.mean(ax)
    dy = ay - np.mean(ay)
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(dx * dy) / denom)


def _spearman(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) < 2:
        return 0.0
    return _pearson(_rankdata(x), _rankdata(y))


def _kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    if n < 2:
        return 0.0
    conc = 0
    disc = 0
    ties_x = 0
    ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0.0 and dy == 0.0:
                ties_x += 1
                ties_y += 1
            elif dx == 0.0:
                ties_x += 1
            elif dy == 0.0:
                ties_y += 1
            elif dx * dy > 0.0:
                conc += 1
            else:
                disc += 1
    denom = math.sqrt((conc + disc + ties_x) * (conc + disc + ties_y))
    return float((conc - disc) / denom) if denom > 1e-12 else 0.0


def evaluate_proxy_vs_full(
    proxy_scores_by_model: Mapping[str, Mapping[str, Any]],
    full_scores_by_model: Mapping[str, Mapping[str, Any]],
    *,
    baseline_name: str | None = None,
    promo_threshold: float = 0.05,
) -> dict[str, Any]:
    """Computes full statistical validity metrics of a proxy subset against full `suite-0.3`."""
    models = sorted(set(proxy_scores_by_model.keys()) & set(full_scores_by_model.keys()))
    if not models:
        raise ValueError("No overlapping model names between proxy_scores_by_model and full_scores_by_model")

    px = [float(proxy_scores_by_model[m]["balanced_skill"]) for m in models]
    fl = [float(full_scores_by_model[m]["balanced_skill"]) for m in models]
    diffs = np.asarray(px, dtype=np.float64) - np.asarray(fl, dtype=np.float64)

    # Pairwise concordance across all pairs and tight near-boundary pairs (|Δ_full| <= 0.25)
    n = len(models)
    all_conc = 0
    all_total = 0
    tight_conc = 0
    tight_total = 0
    for i in range(n):
        for j in range(i + 1, n):
            df = fl[i] - fl[j]
            dp = px[i] - px[j]
            if df == 0.0:
                continue
            agree = (df * dp > 0.0) or (df == 0.0 and dp == 0.0)
            all_total += 1
            if agree:
                all_conc += 1
            if abs(df) <= 0.25:
                tight_total += 1
                if agree:
                    tight_conc += 1

    base_m = baseline_name if (baseline_name and baseline_name in models) else models[0]
    base_px = float(proxy_scores_by_model[base_m]["balanced_skill"])
    base_fl = float(full_scores_by_model[base_m]["balanced_skill"])
    other_models = [m for m in models if m != base_m]

    d_px = [float(proxy_scores_by_model[m]["balanced_skill"]) - base_px for m in other_models]
    d_fl = [float(full_scores_by_model[m]["balanced_skill"]) - base_fl for m in other_models]

    promo_cand = [i for i, dp in enumerate(d_px) if dp >= float(promo_threshold)]
    false_promo = [i for i in promo_cand if d_fl[i] < 0.0]
    true_gains = [i for i, df in enumerate(d_fl) if df >= float(promo_threshold)]
    missed_gains = [i for i in true_gains if d_px[i] < float(promo_threshold)]

    area_metrics: dict[str, dict[str, float]] = {}
    for area_id in DI03_AREA_WEIGHTS:
        apx = [float((proxy_scores_by_model[m].get("areas") or {}).get(area_id, 0.0)) for m in models]
        afl = [float((full_scores_by_model[m].get("areas") or {}).get(area_id, 0.0)) for m in models]
        adiff = np.asarray(apx, dtype=np.float64) - np.asarray(afl, dtype=np.float64)
        area_metrics[area_id] = {
            "pearson_r": round(_pearson(apx, afl), 4),
            "spearman_rho": round(_spearman(apx, afl), 4),
            "mae": round(float(np.mean(np.abs(adiff))), 4),
            "mean_bias": round(float(np.mean(adiff)), 4),
        }

    return {
        "n_models": n,
        "baseline_name": base_m,
        "pearson_r": round(_pearson(px, fl), 4),
        "spearman_rho": round(_spearman(px, fl), 4),
        "kendall_tau": round(_kendall_tau_b(px, fl), 4),
        "mae": round(float(np.mean(np.abs(diffs))), 4),
        "rmse": round(float(np.sqrt(np.mean(diffs * diffs))), 4),
        "mean_bias": round(float(np.mean(diffs)), 4),
        "delta_pearson_r": round(_pearson(d_px, d_fl), 4),
        "delta_spearman_rho": round(_spearman(d_px, d_fl), 4),
        "pairwise_acc_all": round(all_conc / max(1, all_total), 4),
        "pairwise_acc_tight": round(tight_conc / max(1, tight_total), 4) if tight_total else 1.0,
        "n_tight_pairs": tight_total,
        "false_promotion_rate": round(len(false_promo) / len(promo_cand), 4) if promo_cand else 0.0,
        "false_promotions": len(false_promo),
        "n_promoted_by_proxy": len(promo_cand),
        "missed_gain_rate": round(len(missed_gains) / len(true_gains), 4) if true_gains else 0.0,
        "areas": area_metrics,
    }


def write_jsonl_gz(rows: Iterable[Mapping[str, Any]], out_path: Path) -> Path:
    """Writes rows atomically to a `.jsonl.gz` file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=4) as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, out_path)
    return out_path


def stage_proxy_eval_dir(
    base_eval_dir: str | Path,
    proxy_jsonl_gz: str | Path,
    out_eval_dir: str | Path,
) -> Path:
    """Stages a lightweight `eval_dir` compatible with `native_di03_8gpu --mode fixed1k`."""
    src_eval = Path(base_eval_dir).resolve()
    proxy_src = Path(proxy_jsonl_gz).resolve()
    if not proxy_src.is_file():
        raise FileNotFoundError(f"Proxy JSONL.gz not found: {proxy_src}")
    if not src_eval.is_dir():
        raise FileNotFoundError(f"Base eval_dir not found: {src_eval}")

    out_dir = Path(out_eval_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in src_eval.iterdir():
        if item.name == "fixed-1k.jsonl.gz":
            continue
        dst = out_dir / item.name
        if dst.is_symlink() or dst.exists():
            continue
        os.symlink(item.resolve(), dst)

    target_fx = out_dir / "fixed-1k.jsonl.gz"
    tmp_link = out_dir / f".fixed-1k.jsonl.gz.tmp.{os.getpid()}"
    if tmp_link.is_symlink() or tmp_link.exists():
        tmp_link.unlink()
    os.symlink(proxy_src, tmp_link)
    os.replace(tmp_link, target_fx)
    return out_dir
