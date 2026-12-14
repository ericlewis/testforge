#!/usr/bin/env python3
"""Build Stage-16 Surgical 50.0+ Pack on C2 (`arm16_50plus`).

Combines:
  Part 1 (Pure-Gold Surgical Gap, strip_prior_when_gold=True):
    - `research_kd_focused_clean.jsonl`: email phishing, ACOS, ESCI, RAGTruth, API-Bank, ToolRet, BFCL
    - `stage6`/`stage7`: cfcolor, Humicroedit, NewYorker, iSarcasmEval
    - `s5_core`: synthetic_color_v37, VAST
    - `s5_commercial`: irony_contrast, python_trace
  Part 2 (Super-Teacher Spine, keep GLiDE-9B / pico-380m / vela3.1-fast teacher_probs):
    - `stage14_b2_superteacher.jsonl` (120k replay)
    - `stage10_public_train_glide.jsonl` (ANLI, WinoGrande, GSM8K, HellaSwag, MMLU)
    - `stage10_mastery_slice_glide.jsonl` (Habermas, iSarcasmEval, ContractNLI, When2Call, BFCL)
    - `stage13_dual_teacher_kd.jsonl` (NLI4CT, MuSR; excluding stage13_cladder_prob)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Callable

TOXIC_SOURCES = frozenset({"v41_causal_cladder", "stage13_cladder_prob"})
TOXIC_ID_PREFIXES = ("stage13_cladder", "v41_causal_cladder")


def _is_toxic(row: dict[str, Any]) -> bool:
    src = str(row.get("source") or "")
    sf = str(row.get("source_family") or "")
    rid = str(row.get("id") or "")
    return src in TOXIC_SOURCES or sf in TOXIC_SOURCES or rid.startswith(TOXIC_ID_PREFIXES)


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


def _hay(row: dict[str, Any]) -> str:
    return (
        str(row.get("source") or "")
        + " "
        + str(row.get("source_family") or "")
        + " "
        + str(row.get("id") or "")
    ).lower()


def _extract_buckets(
    paths: list[Path],
    rules: list[tuple[str, Callable[[dict[str, Any], str], bool], int | None]],
    seed: int,
    *,
    strip_prior_when_gold: bool,
) -> tuple[list[dict[str, Any]], dict[str, int], int]:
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
                        if strip_prior_when_gold and _has_nonempty_gold(row):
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

    out_rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for name, _, _ in rules:
        out_rows.extend(buckets[name])
        counts[name] = len(buckets[name])
    return out_rows, counts, toxic


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Stage-16 50.0+ surgical mix.")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("/root/data/stage16_scored/stage16_50plus_mix.jsonl"),
    )
    ap.add_argument("--seed", type=int, default=1601)
    args = ap.parse_args()

    pack = Path("/root/data/bucket/data_packs/herb150m_v2_vela_pack")
    all_rows: list[dict[str, Any]] = []
    summary_buckets: dict[str, int] = {}
    total_toxic = 0

    # Part 1A: research_kd_focused_clean.jsonl (pure-gold gap)
    r_rkd, c_rkd, t_rkd = _extract_buckets(
        [pack / "research_kd_focused_clean.jsonl"],
        [
            ("rkd_phishing_email", lambda r, h: (r.get("source") == "wave8_1_email_hygiene"), None),
            ("rkd_acos", lambda r, h: (r.get("source") in ("NEUDM/acos", "wave8_ultra_sparse_acos_v8")), None),
            ("rkd_esci", lambda r, h: (r.get("source") in ("tasksource_esci_train", "bekko/esci")), None),
            ("rkd_ragtruth", lambda r, h: (r.get("source") in ("wandb/RAGTruth-processed", "wave8_ragtruth_noul", "v41_ragtruth_hallucination")), None),
            ("rkd_apibank", lambda r, h: (r.get("source") == "liminghao1630/API-Bank"), 10_000),
            ("rkd_toolret", lambda r, h: (r.get("source") == "mangopy/ToolRet-Training-20w"), 9_419),
            ("rkd_bfcl", lambda r, h: (r.get("source") == "wave8_bfcl_per_tool_yesno"), None),
        ],
        args.seed + 100,
        strip_prior_when_gold=True,
    )
    all_rows.extend(r_rkd)
    summary_buckets.update(c_rkd)
    total_toxic += t_rkd

    # Part 1B: stage6 + stage7 pure-gold gap
    r_s67, c_s67, t_s67 = _extract_buckets(
        [pack / "stage6_resurrected_scored.jsonl", pack / "stage7_arts_tools_scored.jsonl"],
        [
            ("s67_cfcolor", lambda r, h: "cfcolor" in h, None),
            ("s67_humicroedit", lambda r, h: "humicroedit" in h, None),
            ("s67_newyorker", lambda r, h: "newyorker_caption_contest" in h, None),
            ("s67_sarcasm", lambda r, h: "sarcasm" in h, None),
        ],
        args.seed + 200,
        strip_prior_when_gold=True,
    )
    all_rows.extend(r_s67)
    summary_buckets.update(c_s67)
    total_toxic += t_s67

    # Part 1C: s5_core pure-gold gap (synthetic_color_v37 + VAST)
    r_s5c, c_s5c, t_s5c = _extract_buckets(
        [pack / "s5_core_karpo_kd_scored.jsonl"],
        [
            ("s5core_color_v37", lambda r, h: r.get("source") == "synthetic_color_v37", None),
            ("s5core_vast", lambda r, h: r.get("source") == "emilyallaway/VAST/vast_train", None),
        ],
        args.seed + 300,
        strip_prior_when_gold=True,
    )
    all_rows.extend(r_s5c)
    summary_buckets.update(c_s5c)
    total_toxic += t_s5c

    # Part 1D: s5_commercial pure-gold gap (irony_contrast + python_trace)
    r_com, c_com, t_com = _extract_buckets(
        [pack / "s5_commercial_scored.jsonl"],
        [
            ("com_irony_contrast", lambda r, h: "irony_contrast" in h, 8_000),
            ("com_python_trace", lambda r, h: "python_trace" in h, 8_000),
        ],
        args.seed + 400,
        strip_prior_when_gold=True,
    )
    all_rows.extend(r_com)
    summary_buckets.update(c_com)
    total_toxic += t_com

    # Part 2A: stage14_b2_superteacher retention spine (120k, keep teacher_probs!)
    r_b2, c_b2, t_b2 = _extract_buckets(
        [Path("/root/data/stage14_scored/stage14_b2_superteacher.jsonl")],
        [("spine_stage14_b2_120k", lambda r, h: True, 120_000)],
        args.seed + 500,
        strip_prior_when_gold=False,
    )
    all_rows.extend(r_b2)
    summary_buckets.update(c_b2)
    total_toxic += t_b2

    # Part 2B: stage10_public_train_glide (pure GLiDE-9B 51.10, keep teacher_probs!)
    r_pub, c_pub, t_pub = _extract_buckets(
        [Path("/root/data/stage10_glide/stage10_public_train_glide.jsonl")],
        [
            ("glide_pub_anli", lambda r, h: "anli" in h, None),
            ("glide_pub_winogrande", lambda r, h: "winogrande" in h, 20_000),
            ("glide_pub_gsm8k", lambda r, h: "gsm8k" in h, None),
            ("glide_pub_hellaswag", lambda r, h: "hellaswag" in h, 12_000),
            ("glide_pub_mmlu", lambda r, h: "mmlu" in h, 10_000),
        ],
        args.seed + 600,
        strip_prior_when_gold=False,
    )
    all_rows.extend(r_pub)
    summary_buckets.update(c_pub)
    total_toxic += t_pub

    # Part 2C: stage10_mastery_slice_glide (pure GLiDE-9B 51.10, keep teacher_probs!)
    r_mas, c_mas, t_mas = _extract_buckets(
        [Path("/root/data/stage10_glide/stage10_mastery_slice_glide.jsonl")],
        [
            ("glide_mas_habermas", lambda r, h: "habermas" in h, None),
            ("glide_mas_sarcasm", lambda r, h: "sarcasm" in h, None),
            ("glide_mas_contract", lambda r, h: "contract" in h, None),
            ("glide_mas_when2call", lambda r, h: "when2call" in h, None),
            ("glide_mas_bfcl", lambda r, h: "bfcl" in h, None),
        ],
        args.seed + 700,
        strip_prior_when_gold=False,
    )
    all_rows.extend(r_mas)
    summary_buckets.update(c_mas)
    total_toxic += t_mas

    # Part 2D: stage13_dual_teacher_kd (NLI4CT + MuSR, excluding stage13_cladder_prob!)
    r_s13, c_s13, t_s13 = _extract_buckets(
        [Path("/root/data/stage13_scored/stage13_dual_teacher_kd.jsonl")],
        [
            ("s13_nli4ct", lambda r, h: r.get("source_family") == "stage13_nli4ct_4sec", 15_000),
            ("s13_musr", lambda r, h: r.get("source_family") == "stage13_musr_long", 10_000),
        ],
        args.seed + 800,
        strip_prior_when_gold=False,
    )
    all_rows.extend(r_s13)
    summary_buckets.update(c_s13)
    total_toxic += t_s13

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
                "out": str(args.out),
                "total_rows": len(all_rows),
                "with_gold": with_gold,
                "with_tp": with_tp,
                "gold_only_rows": gold_only,
                "toxic_excluded": total_toxic,
                "toxic_after": toxic_after,
                "buckets": summary_buckets,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
