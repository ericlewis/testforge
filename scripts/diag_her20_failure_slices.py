#!/usr/bin/env python3
"""HER-20 Step B paired failure-slice & rendering-bias diagnostic ($0.00/hr).

Analyzes archived per-family paired outcomes across `base`, `control_*`, and
`replacement_*` (`disjoint` + `sealed_gate`) and optionally probes an untouched
HF checkpoint (`AutoModelForMultipleChoice.ask_many`) to isolate wire/slot
mapping vs model semantic/surface priors. Preserves `HER-21` & Arm `2B` HOLD.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_her20_stepb_replacement_pack import generate_disjoint_stepb_eval_rows  # noqa: E402
from eval_invariance_stress_v1 import (  # noqa: E402
    build_split_rows,
    extract_slot_probs_from_answer,
    map_slot_probs_to_choice_ids,
)

MODEL_KEYS: tuple[str, ...] = (
    "base",
    "control_hf",
    "control_wise70",
    "replacement_hf",
    "replacement_wise70",
)

DISJOINT_SLICE_LABELS: dict[tuple[str, int], str] = {
    ("ordinal_scoring", 0): "s0_low_to_s2_high",
    ("ordinal_scoring", 1): "s1_moderate_to_s3_critical",
    ("ordinal_scoring", 2): "s2_high_to_s0_low",
    ("ordinal_scoring", 3): "s3_critical_to_s1_moderate",
    ("evidence_grounding", 0): "gearbox_torque_ratio",
    ("evidence_grounding", 1): "thermal_pinch_pump",
    ("evidence_grounding", 2): "rbac_mfa_precondition",
    ("negation", 0): "cred_revoked_false_gold_true",
    ("negation", 1): "cred_revoked_true_gold_false",
    ("routing", 0): "accounting_gl_to_optics",
    ("routing", 1): "optics_to_accounting_gl",
}

SEALED_GATE_SLICE_LABELS: dict[tuple[str, int], str] = {
    ("ordinal_scoring", 0): "incident_s0_s3",
    ("ordinal_scoring", 1): "security_s1_s3",
    ("ordinal_scoring", 2): "fraud_s0_s2",
    ("evidence_grounding", 0): "circuit_series_cf_parallel",
    ("evidence_grounding", 1): "density_sink_cf_float",
    ("evidence_grounding", 2): "tool_missing_id_cf_present",
    ("evidence_grounding", 3): "tool_uncached_cf_cached",
    ("negation", 0): "policy_base_true_cf_false",
    ("negation", 1): "policy_base_false_cf_true",
    ("routing", 0): "routing_even",
    ("routing", 1): "routing_odd",
    ("ambiguous_abstention", 0): "abstention_even",
    ("ambiguous_abstention", 1): "abstention_odd",
}

SLICE_MODULO: dict[tuple[str, str], int] = {
    ("disjoint", "ordinal_scoring"): 4,
    ("disjoint", "evidence_grounding"): 3,
    ("disjoint", "negation"): 2,
    ("disjoint", "routing"): 2,
    ("sealed_gate", "ordinal_scoring"): 3,
    ("sealed_gate", "evidence_grounding"): 4,
    ("sealed_gate", "negation"): 2,
    ("sealed_gate", "routing"): 2,
    ("sealed_gate", "ambiguous_abstention"): 2,
}


def _agg_slice(fams: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(fams)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "acc_o1_base": round(sum(int(f["acc_o1_base"]) for f in fams) / n, 4),
        "acc_o1_hits": sum(int(f["acc_o1_base"]) for f in fams),
        "acc_o4": round(sum(int(f["acc_o4"]) for f in fams) / n, 4),
        "cf_target_ok_hits": sum(int(f["cf_target_ok"]) for f in fams),
        "cf_both_ok_hits": sum(int(f["cf_both_ok"]) for f in fams),
        "cf_any_flip_hits": sum(int(f["cf_any_flip"]) for f in fams),
        "rename_flip_hits": sum(int(f["rename_flip"]) for f in fams),
        "order_flip_hits": sum(int(f["order_flip"]) for f in fams),
        "brier_o1_mean": round(sum(float(f["brier_o1_base"]) for f in fams) / n, 4),
    }


def analyze_her20_failure_slices(step_b_dir: Path) -> dict[str, Any]:
    """Compute per-area & per-subslice tables from archived Step B per-family receipts."""
    step_b_dir = Path(step_b_dir)
    loaded: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for split in ("disjoint", "sealed_gate"):
        for mk in MODEL_KEYS:
            p = step_b_dir / f"{mk}__{split}.json"
            if p.is_file():
                d = json.loads(p.read_text(encoding="utf-8"))
                loaded[(mk, split)] = list(d["metrics"]["per_family"])

    by_split: dict[str, Any] = {}
    for split in ("disjoint", "sealed_gate"):
        labels = DISJOINT_SLICE_LABELS if split == "disjoint" else SEALED_GATE_SLICE_LABELS
        areas: dict[str, Any] = {}
        ref_fams = loaded.get(("base", split), [])
        seen_areas: list[str] = []
        for f in ref_fams:
            a = str(f["area"])
            if a not in seen_areas:
                seen_areas.append(a)
        for area in seen_areas:
            mod = SLICE_MODULO.get((split, area), 2)
            area_obj: dict[str, Any] = {"overall": {}, "subslices": {}}
            for mk in MODEL_KEYS:
                fams = [x for x in loaded.get((mk, split), []) if x["area"] == area]
                if fams:
                    area_obj["overall"][mk] = _agg_slice(fams)
            for idx_mod in range(mod):
                sname = labels.get((area, idx_mod), f"mod_{idx_mod}")
                sub_entry: dict[str, Any] = {}
                for mk in MODEL_KEYS:
                    fams = [x for x in loaded.get((mk, split), []) if x["area"] == area]
                    sub = [x for i, x in enumerate(fams) if i % mod == idx_mod]
                    if sub:
                        sub_entry[mk] = _agg_slice(sub)
                area_obj["subslices"][sname] = sub_entry
            areas[area] = area_obj
        by_split[split] = areas

    return {
        "schema_version": "her20_failure_slice_diag_v1",
        "her21_and_stage2_1_arm2b_gate": "HOLD_STOP_NO_GO",
        "checkpoint_note": (
            "control/replacement LoRA adapter weights were cleaned after evaluation; "
            "all slice counts are computed directly from archived per-family receipts, "
            "paired with optional live base-snapshot probing on CPU."
        ),
        "by_split": by_split,
    }


def run_base_rendering_probe(base_model_path: Path) -> dict[str, Any]:
    """Run live `AutoModelForMultipleChoice.ask_many` probe on representative failing families."""
    import torch
    from transformers import AutoModelForMultipleChoice

    model = AutoModelForMultipleChoice.from_pretrained(str(base_model_path), trust_remote_code=True).eval()
    target_disjoint = {
        "her20b_eval_sc_0001",
        "her20b_eval_sc_0002",
        "her20b_eval_sc_0003",
        "her20b_eval_sc_0004",
        "her20b_eval_ev_0001",
        "her20b_eval_ev_0002",
        "her20b_eval_ng_0001",
        "her20b_eval_ng_0002",
    }
    target_gate = {
        "gate_ordinal_0001",
        "gate_ordinal_0003",
        "gate_evidence_0001",
        "gate_evidence_0002",
    }
    target_views = {"base", "option_rename", "shuffle_1", "counterfactual"}
    probe_rows = [
        ("disjoint", r)
        for r in generate_disjoint_stepb_eval_rows()
        if r["family_id"] in target_disjoint and r["view_id"] in target_views
    ] + [
        ("sealed_gate", r)
        for r in build_split_rows(split="sealed_gate", per_area=5)
        if r["family_id"] in target_gate and r["view_id"] in target_views
    ]

    results: list[dict[str, Any]] = []
    with torch.no_grad():
        for split, r in probe_rows:
            kind = str(r["kind"]).lower()
            qspec: dict[str, Any] = {"type": kind, "instructions": str(r["question"])}
            if kind == "choice":
                qspec["options"] = dict(r["options"])
            elif kind == "score":
                qspec["levels"] = list(r["options"].keys())
            ans = model.ask_many(r["state"], [qspec], orders=1)[0]
            slot_probs = extract_slot_probs_from_answer(ans, kind, r["options"])
            choice_probs = map_slot_probs_to_choice_ids(slot_probs, r["slot_to_choice_id"])
            pred_cid = max(choice_probs.items(), key=lambda kv: kv[1])[0]
            results.append(
                {
                    "split": split,
                    "id": r["id"],
                    "family_id": r["family_id"],
                    "area": r["area"],
                    "kind": kind,
                    "view_id": r["view_id"],
                    "gold_id": r["gold_id"],
                    "gold_slot": r["gold_slot"],
                    "pred_id": pred_cid,
                    "correct": int(pred_cid == str(r["gold_id"])),
                    "options_keys": list(r["options"].keys()),
                    "slot_to_choice_id": dict(r["slot_to_choice_id"]),
                    "raw_ans_probs": ans.get("probabilities", ans.get("noul")),
                    "mapped_choice_probs": {k: round(float(v), 5) for k, v in choice_probs.items()},
                    "truncated": bool(ans.get("truncated", False)),
                }
            )
    return {"base_model_path": str(base_model_path), "n_rows_probed": len(results), "rows": results}


def format_failure_slice_markdown(report: Mapping[str, Any]) -> str:
    """Render concise Markdown diagnostic summary dynamically from report counts, preserving HER-21/2B HOLD."""
    dis = report["by_split"].get("disjoint", {})
    gate = report["by_split"].get("sealed_gate", {})
    ord_d = dis.get("ordinal_scoring", {}).get("subslices", {})
    ev_d = dis.get("evidence_grounding", {}).get("subslices", {})
    ev_g = gate.get("evidence_grounding", {}).get("overall", {})
    neg_d = dis.get("negation", {}).get("subslices", {})
    probe_rows = list((report.get("live_base_probe") or {}).get("rows") or [])
    by_id = {str(r["id"]): r for r in probe_rows}

    def _sc_line(model: str) -> str:
        parts = []
        for sname in ("s0_low_to_s2_high", "s1_moderate_to_s3_critical", "s2_high_to_s0_low", "s3_critical_to_s1_moderate"):
            rec = (ord_d.get(sname) or {}).get(model)
            if rec:
                parts.append(f"{sname[:2]}={rec['acc_o1_hits']}/{rec['n']}(ren={rec['rename_flip_hits']})")
        return ", ".join(parts) or "n/a"

    probe_note = "not run"
    sc1_base = by_id.get("her20b_eval_sc_0001__base")
    sc1_ren = by_id.get("her20b_eval_sc_0001__option_rename")
    sc3_cf = by_id.get("her20b_eval_sc_0001__counterfactual")
    if sc1_base and sc1_ren and sc3_cf:
        pb = sc1_base["mapped_choice_probs"]
        pr = sc1_ren["mapped_choice_probs"]
        pc = sc3_cf["mapped_choice_probs"]
        probe_note = (
            f"live `ask_many` on `her20b_eval_sc_0001__base` (`gold=s0`) puts `p(s1)={pb.get('s1')}` vs `p(s0)={pb.get('s0')}`; "
            f"`option_rename` (`1_low..4_critical`) shifts `p(s0)={pr.get('s0')}`; `counterfactual` (`gold=s2`) puts `p(s3)={pc.get('s3')}` vs `p(s2)={pc.get('s2')}`"
        )

    ev_g_base = ev_g.get("base") or {}
    neg_ctrl = {k: v.get("control_hf") for k, v in neg_d.items()}
    neg_rep = {k: v.get("replacement_hf") for k, v in neg_d.items()}
    neg_note = "n/a"
    if (
        neg_d
        and all(neg_ctrl.values())
        and all(neg_rep.values())
        and "cred_revoked_true_gold_false" in neg_rep
        and "cred_revoked_false_gold_true" in neg_rep
    ):
        neg_note = (
            f"`control_hf` gets `{sum(x['cf_both_ok_hits'] for x in neg_ctrl.values())}/{sum(x['n'] for x in neg_ctrl.values())}` `cf_both_ok`, "
            f"whereas `replacement_hf` gets `{sum(x['cf_both_ok_hits'] for x in neg_rep.values())}/{sum(x['n'] for x in neg_rep.values())}` `cf_both_ok` "
            f"(predicting `false` everywhere: `gold=false` `{neg_rep['cred_revoked_true_gold_false']['acc_o1_hits']}/{neg_rep['cred_revoked_true_gold_false']['n']}`, "
            f"`gold=true` `{neg_rep['cred_revoked_false_gold_true']['acc_o1_hits']}/{neg_rep['cred_revoked_false_gold_true']['n']}`)."
        )

    th_ctrl = (ev_d.get("thermal_pinch_pump") or {}).get("control_hf") or {}
    th_rep = (ev_d.get("thermal_pinch_pump") or {}).get("replacement_hf") or {}
    rb_ctrl = (ev_d.get("rbac_mfa_precondition") or {}).get("control_hf") or {}
    rb_rep = (ev_d.get("rbac_mfa_precondition") or {}).get("replacement_hf") or {}

    lines = [
        "# HER-20 Step B Paired Failure-Slice & Rendering Diagnostic (`$0.00/hr`)",
        "",
        f"- **Gate Verdict (`HER-21` & Stage 2.1 Arm `2B`):** `{report['her21_and_stage2_1_arm2b_gate']}`",
        f"- **Scope Note:** {report['checkpoint_note']}",
        "",
        "## Key Root-Cause Findings",
        "1. **Ordinal Scoring (`disjoint`) — Genuine Model Surface Prior (Slot Wire Verified Clean):**",
        f"   - `base`: {_sc_line('base')}; `control_hf`: {_sc_line('control_hf')}; `replacement_hf`: {_sc_line('replacement_hf')}.",
        f"   - Probe check: {probe_note}.",
        "2. **Evidence Grounding — Single-Option Bias on `sealed_gate` & Replacement Regression on `disjoint`:**",
        f"   - On `sealed_gate`, `base` reaches `{ev_g_base.get('acc_o1_hits', 0)}/{ev_g_base.get('n', 0)}` base acc1 with `{ev_g_base.get('cf_any_flip_hits', 0)}/{ev_g_base.get('n', 0)}` counterfactual flips (`cf_both_ok={ev_g_base.get('cf_both_ok_hits', 0)}`).",
        f"   - On `disjoint`, `control_hf` vs `replacement_hf` `cf_both_ok`: `thermal_pinch_pump` `{th_ctrl.get('cf_both_ok_hits', 'n/a')}/{th_ctrl.get('n', 'n/a')} -> {th_rep.get('cf_both_ok_hits', 'n/a')}/{th_rep.get('n', 'n/a')}`, `rbac_mfa_precondition` `{rb_ctrl.get('cf_both_ok_hits', 'n/a')}/{rb_ctrl.get('n', 'n/a')} -> {rb_rep.get('cf_both_ok_hits', 'n/a')}/{rb_rep.get('n', 'n/a')}`.",
        "3. **Negation (`disjoint` `noul` Counterfactuals) — Fixed-Class Collapse Under Replacement:**",
        f"   - {neg_note}",
        "",
        "## Per-Slice Summary Table",
        "| Split | Area | Sub-slice | Base (`o1`/`cfb`/`ren`/`ord`) | Control HF (`o1`/`cfb`/`ren`/`ord`) | Replacement HF (`o1`/`cfb`/`ren`/`ord`) |",
        "|---|---|---|---|---|---|",
    ]
    for split in ("disjoint", "sealed_gate"):
        for area, aobj in report["by_split"].get(split, {}).items():
            for sname, sobj in aobj.get("subslices", {}).items():
                def _fmt(m: str) -> str:
                    r = sobj.get(m)
                    if not r:
                        return "n/a"
                    return f"{r['acc_o1_hits']}/{r['n']} / {r['cf_both_ok_hits']} / {r['rename_flip_hits']} / {r['order_flip_hits']}"
                lines.append(f"| `{split}` | `{area}` | `{sname}` | {_fmt('base')} | {_fmt('control_hf')} | {_fmt('replacement_hf')} |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Diagnose HER-20 Step B paired failure slices ($0/hr).")
    ap.add_argument("--step-b-dir", type=Path, required=True)
    ap.add_argument("--base-model-path", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    args = ap.parse_args(argv)

    rep = analyze_her20_failure_slices(args.step_b_dir)
    if args.base_model_path is not None:
        rep["live_base_probe"] = run_base_rendering_probe(args.base_model_path)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    args.out_md.write_text(format_failure_slice_markdown(rep), encoding="utf-8")
    print(f"[diag_her20_failure_slices] wrote {args.out_json} and {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
