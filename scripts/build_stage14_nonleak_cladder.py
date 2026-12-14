#!/usr/bin/env python3
"""Build Stage-14 Non-Leaking Probabilistic Pearl SCM CLadder Pack (35,000 rows).

Strictly omits any leaked answer shortcuts (no `P(Y|do(X))` or `P(Y|X)` summary lines!).
Provides ONLY causal DAG structure + raw CPT percentages matching real CLadder grammar so
models must genuinely execute backdoor/frontdoor/mediation/counterfactual marginalization.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


_DOMAINS = [
    ("demand", "increased demand", "low demand", "supply", "increased supply", "reduced supply", "price", "increased price", "lower price", "yield per acre", "high yield", "low yield"),
    ("taking the stairs", "taking the stairs", "taking the elevator", "penguin mood", "good penguin mood", "poor penguin mood", "penguin survival", "penguin survival", "penguin death", "weather", "sunny weather", "stormy weather"),
    ("coffee drinking", "drinking coffee", "not drinking coffee", "alertness", "high alertness", "low alertness", "salary", "high salary", "low salary", "proximity to a college", "living near a college", "living far from a college"),
    ("tanning salon treatment", "tanning salon treatment", "no tanning salon treatment", "tan depth", "darker tan", "lighter skin", "foot size", "large feet", "normal feet", "going to the beach", "frequent beach trips", "no beach trips"),
    ("CEO decision", "CEO signing layoff orders", "CEO holding layoffs", "director action", "director signing termination letters", "director not signing termination letters", "employee outcome", "employee being fired", "employee remaining employed", "travel", "having visited England", "not having visited England"),
    ("drug treatment", "receiving the active drug", "receiving placebo", "enzyme biomarker", "elevated enzyme level", "baseline enzyme level", "recovery", "patient recovery", "non-recovery", "age bracket", "older age", "younger age"),
    ("smoking", "smoking regularly", "not smoking", "tar buildup", "lung tar buildup", "clear lungs", "bronchitis", "chronic bronchitis", "healthy lungs", "genotype", "high-risk genotype", "low-risk genotype"),
    ("mentorship", "having mentorship", "lacking mentorship", "readiness", "high readiness", "low readiness", "promotion", "receiving promotion", "no promotion", "seniority", "senior rank", "junior rank"),
    ("vaccination", "getting vaccinated", "skipping vaccination", "antibodies", "strong antibodies", "weak antibodies", "infection", "severe infection", "staying healthy", "exposure", "high exposure", "low exposure"),
    ("training", "completing intensive practice", "skipping practice", "fluency", "high fluency", "low fluency", "exam pass", "passing the exam", "failing the exam", "tutoring", "weekly tutoring", "no tutoring"),
]

_QTYPES = [
    "marginal",
    "correlation",
    "ate",
    "ett",
    "nde",
    "nie",
    "det_cf",
    "backdoor_method",
    "collider_bias",
    "sign_of_effect",
]


def _pct(p: float) -> str:
    return f"{int(round(100 * p))}%"


def _gen_row(idx: int, rng: random.Random) -> dict[str, Any]:
    dom = _DOMAINS[idx % len(_DOMAINS)]
    x_n, x_hi, x_lo, m_n, m_hi, m_lo, y_n, y_hi, y_lo, z_n, z_hi, z_lo = dom
    dag_id = idx % 10
    qtype = _QTYPES[(idx // 10) % len(_QTYPES)]

    def _clip(v: float) -> float:
        return round(min(0.95, max(0.05, v)), 2)

    for _ in range(10):
        p_z = round(rng.uniform(0.15, 0.85), 2)
        p_x_z = (round(rng.uniform(0.15, 0.45), 2), round(rng.uniform(0.55, 0.88), 2))
        if rng.random() < 0.5:
            p_x_z = (p_x_z[1], p_x_z[0])
        p_m_x = (round(rng.uniform(0.15, 0.45), 2), round(rng.uniform(0.55, 0.88), 2))
        if rng.random() < 0.5:
            p_m_x = (p_m_x[1], p_m_x[0])

        base_y = rng.uniform(0.08, 0.25)
        eff_x = rng.uniform(-0.22, 0.32)
        eff_m = rng.uniform(-0.22, 0.35)
        eff_z = rng.uniform(-0.22, 0.32)

        if dag_id in (0, 8):
            if dag_id == 0 and idx % 4 == 0:
                eff_x = 0.0
            eff_m = 0.0
            mech = (
                f"{z_n.capitalize()} has a direct effect on {x_n} and {y_n}. "
                + (f"{x_n.capitalize()} has a direct effect on {y_n}." if eff_x != 0 else f"{x_n.capitalize()} has no direct effect on {y_n}.")
            )
        elif dag_id in (1, 7):
            eff_z = 0.0
            if dag_id == 1:
                eff_x = 0.0
                mech = f"{x_n.capitalize()} has a direct effect on {m_n}. {m_n.capitalize()} has a direct effect on {y_n}."
            else:
                mech = f"{x_n.capitalize()} has a direct effect on {m_n} and {y_n}. {m_n.capitalize()} has a direct effect on {y_n}."
        elif dag_id in (2, 9):
            eff_m = rng.uniform(0.22, 0.42)
            p_x_z = (round(rng.uniform(0.25, 0.75), 2),) * 2
            if dag_id == 2:
                eff_x, eff_z = 0.0, 0.0
                mech = f"{x_n.capitalize()} and {z_n} both have direct effects on {m_n}. {m_n.capitalize()} has a direct effect on {y_n}."
            else:
                mech = f"{x_n.capitalize()} and {z_n} have direct effects on both {m_n} and {y_n}. {m_n.capitalize()} has a direct effect on {y_n}."
        elif dag_id in (3, 4):
            eff_x = 0.0
            mech = f"{z_n.capitalize()} is unobserved and has a direct effect on {x_n} and {y_n}. {x_n.capitalize()} has a direct effect on {m_n}, and {m_n.capitalize()} has a direct effect on {y_n}."
        else:
            mech = f"{z_n.capitalize()} has a direct effect on {x_n}. {x_n.capitalize()} has a direct effect on {m_n} and {y_n}. {m_n.capitalize()} has a direct effect on {y_n}."

        def p_m_cond(x: int, z: int) -> float:
            if dag_id in (2, 9):
                return _clip(0.15 + 0.35 * x + 0.35 * z)
            return p_m_x[x]

        def p_y_cond(x: int, m: int, z: int) -> float:
            return _clip(base_y + eff_x * x + eff_m * m + eff_z * z)

        joint: dict[tuple[int, int, int, int], float] = {}
        for z in (0, 1):
            pz = p_z if z == 1 else 1.0 - p_z
            for x in (0, 1):
                px = p_x_z[z] if x == 1 else 1.0 - p_x_z[z]
                for m in (0, 1):
                    pm_v = p_m_cond(x, z)
                    pm = pm_v if m == 1 else 1.0 - pm_v
                    for y in (0, 1):
                        py_v = p_y_cond(x, m, z)
                        py = py_v if y == 1 else 1.0 - py_v
                        joint[(z, x, m, y)] = pz * px * pm * py

        def p_y_do_x(x_set: int) -> float:
            s = 0.0
            for z in (0, 1):
                pz = p_z if z == 1 else 1.0 - p_z
                for m in (0, 1):
                    pm_v = p_m_cond(x_set, z)
                    pm = pm_v if m == 1 else 1.0 - pm_v
                    s += pz * pm * p_y_cond(x_set, m, z)
            return s

        def p_y_do_x_given_x1(x_set: int) -> float:
            px1 = sum(v for (_, x, _, _), v in joint.items() if x == 1)
            s = 0.0
            for z in (0, 1):
                pz_gx1 = sum(v for (zz, x, _, _), v in joint.items() if zz == z and x == 1) / max(1e-9, px1)
                for m in (0, 1):
                    pm_v = p_m_cond(x_set, z)
                    pm = pm_v if m == 1 else 1.0 - pm_v
                    s += pz_gx1 * pm * p_y_cond(x_set, m, z)
            return s

        nde = sum(
            (p_z if z == 1 else 1.0 - p_z)
            * (p_m_cond(0, z) if m == 1 else 1.0 - p_m_cond(0, z))
            * (p_y_cond(1, m, z) - p_y_cond(0, m, z))
            for z in (0, 1) for m in (0, 1)
        )
        nie = sum(
            (p_z if z == 1 else 1.0 - p_z)
            * ((p_m_cond(1, z) if m == 1 else 1.0 - p_m_cond(1, z)) - (p_m_cond(0, z) if m == 1 else 1.0 - p_m_cond(0, z)))
            * p_y_cond(0, m, z)
            for z in (0, 1) for m in (0, 1)
        )

        p_y1 = sum(v for (_, _, _, y), v in joint.items() if y == 1)
        px1 = sum(v for (_, x, _, _), v in joint.items() if x == 1)
        py_gx1 = sum(v for (_, x, _, y), v in joint.items() if x == 1 and y == 1) / max(1e-9, px1)
        py_gx0 = sum(v for (_, x, _, y), v in joint.items() if x == 0 and y == 1) / max(1e-9, 1.0 - px1)
        ate = p_y_do_x(1) - p_y_do_x(0)
        ett = p_y_do_x_given_x1(1) - p_y_do_x_given_x1(0)

        # Raw CPT clauses ONLY (no leaked P(Y|do(X)) or P(Y|X) summary!)
        clauses: list[str] = [f"The overall probability of {z_hi} is {_pct(p_z)}."]
        if dag_id in (2, 9):
            clauses.append(f"The overall probability of {x_hi} is {_pct(p_x_z[0])}.")
            clauses.append(
                f"For {x_lo} and {z_lo}, P({m_hi})={_pct(p_m_cond(0,0))}; "
                f"for {x_lo} and {z_hi}, P({m_hi})={_pct(p_m_cond(0,1))}; "
                f"for {x_hi} and {z_lo}, P({m_hi})={_pct(p_m_cond(1,0))}; "
                f"for {x_hi} and {z_hi}, P({m_hi})={_pct(p_m_cond(1,1))}."
            )
        else:
            clauses.append(f"For {z_lo}, the probability of {x_hi} is {_pct(p_x_z[0])}. For {z_hi}, the probability of {x_hi} is {_pct(p_x_z[1])}.")
            clauses.append(f"For {x_lo}, the probability of {m_hi} is {_pct(p_m_x[0])}. For {x_hi}, the probability of {m_hi} is {_pct(p_m_x[1])}.")

        if eff_m == 0.0:
            clauses.append(
                f"For {z_lo} and {x_lo}, the probability of {y_hi} is {_pct(p_y_cond(0,0,0))}. "
                f"For {z_lo} and {x_hi}, the probability of {y_hi} is {_pct(p_y_cond(1,0,0))}. "
                f"For {z_hi} and {x_lo}, the probability of {y_hi} is {_pct(p_y_cond(0,0,1))}. "
                f"For {z_hi} and {x_hi}, the probability of {y_hi} is {_pct(p_y_cond(1,0,1))}."
            )
        elif eff_z == 0.0:
            clauses.append(
                f"For {x_lo} and {m_lo}, the probability of {y_hi} is {_pct(p_y_cond(0,0,0))}. "
                f"For {x_lo} and {m_hi}, the probability of {y_hi} is {_pct(p_y_cond(0,1,0))}. "
                f"For {x_hi} and {m_lo}, the probability of {y_hi} is {_pct(p_y_cond(1,0,0))}. "
                f"For {x_hi} and {m_hi}, the probability of {y_hi} is {_pct(p_y_cond(1,1,0))}."
            )
        else:
            pts = []
            for z in (0, 1):
                zt = z_hi if z == 1 else z_lo
                for x in (0, 1):
                    xt = x_hi if x == 1 else x_lo
                    for m in (0, 1):
                        mt = m_hi if m == 1 else m_lo
                        pts.append(f"For {zt}, {xt}, and {mt}, the probability of {y_hi} is {_pct(p_y_cond(x, m, z))}.")
            clauses.append(" ".join(pts))

        margin = 0.0
        ans_yes = False
        q_txt = ""
        if qtype == "marginal":
            thr = rng.choice([0.35, 0.50, 0.65])
            margin = abs(p_y1 - thr)
            ans_yes = p_y1 > thr
            q_txt = f"Is the overall probability of {y_hi} greater than {_pct(thr)}?"
        elif qtype == "correlation":
            margin = abs(py_gx1 - py_gx0)
            ans_yes = py_gx1 > py_gx0
            q_txt = f"Is {x_hi} more likely than {x_lo} to coincide with {y_hi}?"
        elif qtype in ("ate", "sign_of_effect"):
            margin = abs(ate)
            ans_yes = ate > 0
            q_txt = f"Does {x_hi} have a positive causal effect on {y_hi}?"
        elif qtype == "ett":
            margin = abs(ett)
            ans_yes = ett > 0
            q_txt = f"For cases with {x_hi}, would it be less likely to see {y_hi} had it been {x_lo} instead?"
        elif qtype == "nde":
            margin = abs(nde)
            ans_yes = nde > 0
            q_txt = f"Holding {m_n} fixed at its value under {x_lo}, would setting {x_hi} instead of {x_lo} make {y_hi} more likely?"
        elif qtype == "nie":
            margin = abs(nie)
            ans_yes = nie > 0
            q_txt = f"Holding {x_n} fixed at {x_lo}, would shifting {m_n} to what it would be under {x_hi} increase {y_hi}?"
        elif qtype == "det_cf":
            z_obs = rng.choice([0, 1])
            p1 = p_m_cond(1, z_obs) * p_y_cond(1, 1, z_obs) + (1 - p_m_cond(1, z_obs)) * p_y_cond(1, 0, z_obs)
            p0 = p_m_cond(0, z_obs) * p_y_cond(0, 1, z_obs) + (1 - p_m_cond(0, z_obs)) * p_y_cond(0, 0, z_obs)
            margin = abs(p1 - p0)
            ans_yes = p1 > p0
            zt = z_hi if z_obs == 1 else z_lo
            q_txt = f"For cases with {zt} and {x_lo}, would {y_hi} be more likely if it had been {x_hi} instead?"
        elif qtype == "backdoor_method":
            unconf = dag_id in (1, 2, 7)
            margin = 0.25
            if idx % 2 == 0:
                ans_yes = unconf
                q_txt = (
                    f"Method 1: Look directly at how {x_hi} correlates with {y_hi} in general. "
                    f"Method 2: Stratify separately by {z_n} before combining. Is Method 1 unbiased?"
                )
            else:
                ans_yes = dag_id in (0, 1, 5, 6, 7, 8)
                q_txt = (
                    f"Method 1: Measure unadjusted correlation between {x_n} and {y_n}. "
                    f"Method 2: Stratify by {z_n} to estimate the effect of {x_n} on {y_n}. Does Method 2 block confounding through {z_n}?"
                )
        else:
            n_x1 = p_z * p_x_z[1] * p_m_cond(1, 1)
            d_x1 = n_x1 + (1 - p_z) * p_x_z[0] * p_m_cond(1, 0)
            pz_m1_x1 = n_x1 / max(1e-9, d_x1)
            n_m1 = p_z * (p_x_z[1] * p_m_cond(1, 1) + (1 - p_x_z[1]) * p_m_cond(0, 1))
            d_m1 = n_m1 + (1 - p_z) * (p_x_z[0] * p_m_cond(1, 0) + (1 - p_x_z[0]) * p_m_cond(0, 0))
            pz_m1 = n_m1 / max(1e-9, d_m1)
            margin = abs(pz_m1_x1 - pz_m1)
            ans_yes = pz_m1_x1 > pz_m1
            q_txt = f"Given {m_hi} and {x_hi}, is {z_hi} more probable than given {m_hi} alone?"

        if margin >= 0.04:
            break

    instr = (
        "Imagine a self-contained, hypothetical world with only the following conditions, "
        "and without any unmentioned factors or causal relationships: "
        f"{mech}\n\n" + " ".join(clauses) + f"\n\n{q_txt}"
    )
    if idx % 2 == 0:
        crit, gold = {"A": "yes", "B": "no"}, ("A" if ans_yes else "B")
    else:
        crit, gold = {"A": "no", "B": "yes"}, ("B" if ans_yes else "A")

    return {
        "id": f"stage14_nlcladder:{idx}",
        "source_family": "stage14_nonleak_cladder",
        "state": {},
        "questions": {"q1": {"type": "choice", "instructions": instr, "criteria": crit}},
        "gold": {"q1": gold},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-rows", type=int, default=35000)
    ap.add_argument("--seed", type=int, default=1400)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    counts = Counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wt", encoding="utf-8") as fh:
        for i in range(args.n_rows):
            r = _gen_row(i, rng)
            counts[r["gold"]["q1"]] += 1
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[STAGE14_CLADDER] Wrote {args.n_rows} non-leaking rows to {args.out}, gold_dist={dict(counts)}", flush=True)


if __name__ == "__main__":
    main()
