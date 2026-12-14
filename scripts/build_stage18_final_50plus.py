#!/usr/bin/env python3
"""Build Stage-18 final push packs (`extract-glide-targets` and `build-mix`).

Key guarantees:
  - Zero toxic data (`v41_causal_cladder`, `stage13_cladder_prob` globally excluded).
  - Pure-gold surgical booster (`wave8_1_email_hygiene` 2x, `cfcolor` 2x, `synthetic_color_v37`,
    `ESCI`, `ToolRet`, `ACOS`) has `teacher_probs` stripped whenever gold is non-empty so
    weak 380M logits never dilute ground-truth CE.
  - Retention spine (`180k`) explicitly excludes `wave8_1_email_hygiene`, `cfcolor`, and
    `synthetic_color_v37` to avoid teacher overwrite.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any, Callable

TOXIC_SOURCES = frozenset({"v41_causal_cladder", "stage13_cladder_prob"})
TOXIC_ID_PREFIXES = ("stage13_cladder", "v41_causal_cladder")

Rule = tuple[str, Callable[[dict[str, Any], str], bool], int | None]


def _is_toxic(row: dict[str, Any]) -> bool:
    src = str(row.get("source") or "")
    sf = str(row.get("source_family") or "")
    rid = str(row.get("id") or "")
    return src in TOXIC_SOURCES or sf in TOXIC_SOURCES or rid.startswith(TOXIC_ID_PREFIXES)


def _hay(row: dict[str, Any]) -> str:
    return (
        str(row.get("source") or "")
        + " "
        + str(row.get("source_family") or "")
        + " "
        + str(row.get("id") or "")
    ).lower()


def _is_pure_gold_excluded_from_spine(row: dict[str, Any], h: str) -> bool:
    src = str(row.get("source") or "")
    if src in ("wave8_1_email_hygiene", "synthetic_color_v37"):
        return True
    return ("wave8_1_email_hygiene" in h) or ("cfcolor" in h) or ("synthetic_color_v37" in h)


def _has_nonempty_gold(row: dict[str, Any]) -> bool:
    for key in ("gold", "expected"):
        val = row.get(key)
        if val is None or val == "" or val == {} or val == []:
            continue
        if isinstance(val, dict):
            if any(v is not None and v != "" for v in val.values()):
                return True
        else:
            return True
    return False


def _has_nonempty_tp(row: dict[str, Any]) -> bool:
    tp = row.get("teacher_probs")
    return isinstance(tp, dict) and len(tp) > 0


def _extract_buckets(
    paths: list[Path],
    rules: list[Rule],
    seed: int,
    *,
    strip_prior: bool = False,
    strip_prior_when_gold: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, int], int]:
    buckets: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in rules}
    seen: dict[str, int] = {name: 0 for name, _, _ in rules}
    rngs = {name: random.Random(seed + idx * 37) for idx, (name, _, _) in enumerate(rules)}
    caps = {name: cap for name, _, cap in rules}
    toxic = 0

    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing input file: {p}")
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if _is_toxic(row):
                    toxic += 1
                    continue
                h = _hay(row)
                for name, pred, _ in rules:
                    if pred(row, h):
                        seen[name] += 1
                        if strip_prior or (strip_prior_when_gold and _has_nonempty_gold(row)):
                            row.pop("teacher_probs", None)
                        cap = caps[name]
                        b = buckets[name]
                        if cap is None or len(b) < cap:
                            b.append(row)
                        else:
                            j = rngs[name].randrange(seen[name])
                            if j < cap:
                                b[j] = row
                        break

    flat: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for name, _, _ in rules:
        flat.extend(buckets[name])
        counts[name] = len(buckets[name])
    return flat, buckets, counts, toxic


def _run_extract_glide_targets(args: argparse.Namespace) -> int:
    pack = args.pack_dir
    rows_all: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    toxic_total = 0

    specs: list[tuple[list[Path], list[Rule], int]] = [
        (
            [pack / "stage6_resurrected_scored.jsonl", pack / "stage7_arts_tools_scored.jsonl"],
            [
                ("glide_tgt_humicroedit", lambda r, h: "humicroedit" in h, 8_000),
                ("glide_tgt_newyorker", lambda r, h: "newyorker_caption_contest" in h, 8_000),
                ("glide_tgt_sarcasm", lambda r, h: "sarcasm" in h, 6_000),
            ],
            11,
        ),
        (
            [pack / "s5_commercial_scored.jsonl"],
            [
                ("glide_tgt_irony_contrast", lambda r, h: "irony_contrast" in h, 4_000),
                ("glide_tgt_python_trace", lambda r, h: "python_trace" in h, 3_000),
            ],
            23,
        ),
        (
            [pack / "s5_core_karpo_kd_scored.jsonl"],
            [("glide_tgt_vast", lambda r, h: r.get("source") == "emilyallaway/VAST/vast_train", 6_000)],
            37,
        ),
        (
            [Path("/root/data/stage10_glide/stage10_mastery_slice_glide.jsonl")],
            [("glide_tgt_habermas", lambda r, h: "habermas" in h, 5_000)],
            47,
        ),
        (
            [Path("/root/data/stage13_scored/stage13_dual_teacher_kd.jsonl")],
            [("glide_tgt_nli4ct", lambda r, h: r.get("source_family") == "stage13_nli4ct_4sec", 5_000)],
            59,
        ),
        (
            [Path("/root/data/stage10_glide/stage10_public_train_glide.jsonl")],
            [("glide_tgt_gsm8k", lambda r, h: "gsm8k" in h, 2_500)],
            71,
        ),
    ]

    for paths, rules, offset in specs:
        r_part, _, c_part, t_part = _extract_buckets(paths, rules, args.seed + offset, strip_prior=True)
        rows_all.extend(r_part)
        counts.update(c_part)
        toxic_total += t_part

    toxic_after = sum(1 for r in rows_all if _is_toxic(r))
    if toxic_after != 0:
        raise RuntimeError(f"Toxic check failed: {toxic_after}")

    random.Random(args.seed).shuffle(rows_all)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out_f:
        for row in rows_all:
            out_f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    print(
        json.dumps(
            {
                "mode": "extract-glide-targets",
                "out": str(args.out),
                "total_rows": len(rows_all),
                "toxic_excluded": toxic_total,
                "toxic_after": toxic_after,
                "buckets": counts,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def _run_build_mix(args: argparse.Namespace) -> int:
    if args.spine is None or not args.spine.exists():
        raise FileNotFoundError(f"Missing --spine file: {args.spine}")

    pack = args.pack_dir
    all_rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    toxic_total = 0

    # 1A. Pure-Gold Surgical Booster from research_kd_focused_clean.jsonl
    _, b_rkd, c_rkd, t_rkd = _extract_buckets(
        [pack / "research_kd_focused_clean.jsonl"],
        [
            ("rkd_phishing_email_1x", lambda r, h: r.get("source") == "wave8_1_email_hygiene", None),
            ("rkd_esci", lambda r, h: r.get("source") in ("tasksource_esci_train", "bekko/esci"), None),
            ("rkd_toolret", lambda r, h: r.get("source") == "mangopy/ToolRet-Training-20w", 9_419),
            ("rkd_acos", lambda r, h: r.get("source") in ("NEUDM/acos", "wave8_ultra_sparse_acos_v8"), None),
        ],
        args.seed + 101,
        strip_prior_when_gold=True,
    )
    phish_rows = b_rkd["rkd_phishing_email_1x"]
    all_rows.extend(phish_rows)
    all_rows.extend(copy.deepcopy(r) for r in phish_rows)
    counts["rkd_phishing_email_2x"] = len(phish_rows) * 2
    for k in ("rkd_esci", "rkd_toolret", "rkd_acos"):
        all_rows.extend(b_rkd[k])
        counts[k] = c_rkd[k]
    toxic_total += t_rkd

    # 1B. Pure-Gold Color 2x (cfcolor) + 1x (synthetic_color_v37)
    _, b_cfc, _, t_cfc = _extract_buckets(
        [pack / "stage6_resurrected_scored.jsonl", pack / "stage7_arts_tools_scored.jsonl"],
        [("s67_cfcolor_1x", lambda r, h: "cfcolor" in h, 16_000)],
        args.seed + 201,
        strip_prior_when_gold=True,
    )
    cfc_rows = b_cfc["s67_cfcolor_1x"]
    all_rows.extend(cfc_rows)
    all_rows.extend(copy.deepcopy(r) for r in cfc_rows)
    counts["s67_cfcolor_2x"] = len(cfc_rows) * 2
    toxic_total += t_cfc

    r_col37, _, c_col37, t_col37 = _extract_buckets(
        [pack / "s5_core_karpo_kd_scored.jsonl"],
        [("s5core_color_v37", lambda r, h: r.get("source") == "synthetic_color_v37", None)],
        args.seed + 301,
        strip_prior_when_gold=True,
    )
    all_rows.extend(r_col37)
    counts.update(c_col37)
    toxic_total += t_col37

    # 2. GLiDE-9B Language/Arts Booster (preserve teacher_probs!)
    if args.glide_booster is not None:
        r_gb, _, c_gb, t_gb = _extract_buckets(
            [args.glide_booster],
            [("glide_9b_booster", lambda r, h: True, None)],
            args.seed + 401,
            strip_prior=False,
        )
        all_rows.extend(r_gb)
        counts.update(c_gb)
        toxic_total += t_gb
    else:
        r_m, _, c_m, t_m = _extract_buckets(
            [Path("/root/data/stage10_glide/stage10_mastery_slice_glide.jsonl")],
            [
                ("glide_mas_habermas", lambda r, h: "habermas" in h, 5_000),
                ("glide_mas_sarcasm", lambda r, h: "sarcasm" in h, 5_000),
                ("glide_mas_contract", lambda r, h: "contract" in h, 4_000),
                ("glide_mas_when2call", lambda r, h: "when2call" in h, 4_000),
            ],
            args.seed + 411,
            strip_prior=False,
        )
        all_rows.extend(r_m)
        counts.update(c_m)
        toxic_total += t_m

        r_p, _, c_p, t_p = _extract_buckets(
            [Path("/root/data/stage10_glide/stage10_public_train_glide.jsonl")],
            [
                ("glide_pub_anli", lambda r, h: "anli" in h, 4_000),
                ("glide_pub_gsm8k", lambda r, h: "gsm8k" in h, 3_500),
                ("glide_pub_hellaswag", lambda r, h: "hellaswag" in h, 4_000),
                ("glide_pub_mmlu", lambda r, h: "mmlu" in h, 3_500),
            ],
            args.seed + 421,
            strip_prior=False,
        )
        all_rows.extend(r_p)
        counts.update(c_p)
        toxic_total += t_p

        r_s13, _, c_s13, t_s13 = _extract_buckets(
            [Path("/root/data/stage13_scored/stage13_dual_teacher_kd.jsonl")],
            [
                ("s13_nli4ct", lambda r, h: r.get("source_family") == "stage13_nli4ct_4sec", 7_000),
                ("s13_musr", lambda r, h: r.get("source_family") == "stage13_musr_long", 5_000),
            ],
            args.seed + 431,
            strip_prior=False,
        )
        all_rows.extend(r_s13)
        counts.update(c_s13)
        toxic_total += t_s13

    # 3. Clean 180k Retention Spine (explicitly exclude pure-gold phishing/color!)
    r_sp, _, c_sp, t_sp = _extract_buckets(
        [args.spine],
        [("spine_clean_180k", lambda r, h: not _is_pure_gold_excluded_from_spine(r, h), args.spine_cap)],
        args.seed + 501,
        strip_prior=False,
    )
    all_rows.extend(r_sp)
    counts.update(c_sp)
    toxic_total += t_sp

    toxic_after = sum(1 for r in all_rows if _is_toxic(r))
    if toxic_after != 0:
        raise RuntimeError(f"Toxic check failed: {toxic_after}")

    random.Random(args.seed).shuffle(all_rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out_f:
        for row in all_rows:
            out_f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    with_gold = sum(1 for r in all_rows if _has_nonempty_gold(r))
    with_tp = sum(1 for r in all_rows if _has_nonempty_tp(r))
    gold_only = sum(1 for r in all_rows if _has_nonempty_gold(r) and not _has_nonempty_tp(r))

    print(
        json.dumps(
            {
                "mode": "build-mix",
                "out": str(args.out),
                "total_rows": len(all_rows),
                "with_gold": with_gold,
                "with_tp": with_tp,
                "gold_only_rows": gold_only,
                "toxic_excluded": toxic_total,
                "toxic_after": toxic_after,
                "buckets": counts,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Stage-18 final 50+ training packs.")
    ap.add_argument("--mode", choices=["extract-glide-targets", "build-mix"], required=True)
    ap.add_argument("--pack-dir", type=Path, default=Path("/root/data/bucket/data_packs/herb150m_v2_vela_pack"))
    ap.add_argument("--spine", type=Path, default=None)
    ap.add_argument("--spine-cap", type=int, default=180_000)
    ap.add_argument("--glide-booster", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=1801)
    args = ap.parse_args()

    if args.mode == "extract-glide-targets":
        return _run_extract_glide_targets(args)
    return _run_build_mix(args)


if __name__ == "__main__":
    raise SystemExit(main())
