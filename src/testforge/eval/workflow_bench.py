"""216-case workflow presentation & over-deferral benchmark + disjoint training exporter.

Supports paired evaluation across:
  - `json`: exact serialized `WorkflowRecord.state`
  - `field_lines`: recursive plain-text `key: value` lines (`render_state_field_lines`)
  - `memo`: realistic domain ticket / memo prose covering all 6 workflow mechanisms
  - optional external `--memo-jsonl` (e.g. locked `testforge-216-memos.jsonl`)

Also exports disjoint paired training data (`export-train`) with strict guard against
contaminating evaluation seed `3407`.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from testforge.core.rendering import render_option_compact, render_question_compact, render_state_field_lines
from testforge.core.types import DecisionQuestion, WorkflowRecord, softmax_np
from testforge.modeling.sequence import build_prefix_tree_sequence
from testforge.schemalab.workflow_generator import ACTIONS, generate_workflows

try:
    import torch

    from testforge.modeling.decision_model import TypedDecisionModel

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False

_DOMAIN_MEMO_HEADER = {
    "repair": ("Repair ticket", "Service desk · Bench notes", "Work instruction"),
    "accounts_payable": ("Invoice", "Accounts payable · Review memo", "Payment rule"),
    "facilities": ("Facilities work order", "Facilities dispatch · Work notes", "Dispatch rule"),
}


def _truth_word(val: Any) -> str:
    return "passed" if val else "failed"


def _render_mechanism_prose(mechanism: str, subject: str, ev: Mapping[str, Any]) -> list[str]:
    if mechanism == "entity_binding":
        req = ev.get("requested_ref")
        app = ev.get("approval_ref")
        out = [f"The {subject} requests work against reference {req}."]
        if app is not None:
            out.append(f"The approval names reference {app}.")
        return out

    if mechanism == "latest_revision":
        lines = []
        for row in ev.get("revisions", ()):
            rev = row.get("revision")
            app = row.get("approved")
            if app is None:
                lines.append(f"Revision {rev} approval decision is unreadable.")
            else:
                lines.append(f"Revision {rev} records decision: {'approved' if app else 'declined'}.")
        return lines

    if mechanism == "corroboration":
        lines = []
        for tag, key in (("Primary report", "primary"), ("Secondary report", "secondary")):
            val = ev.get(key)
            if val is not None:
                lines.append(f"{tag}: {'confirmed support' if val else 'did not support'}.")
        return lines

    if mechanism == "approval_limit":
        cur = ev.get("currency", "USD")
        req = ev.get("requested")
        lim = ev.get("approved_limit")
        out = [f"Requested amount: {cur} {req}."]
        if lim is not None:
            out.append(f"Approved limit on file: {cur} {lim}.")
        return out

    if mechanism == "prerequisites":
        lines = []
        if ev.get("inspection_complete") is not None:
            lines.append(f"Inspection status: {_truth_word(ev['inspection_complete'])}.")
        if ev.get("signoff_complete") is not None:
            lines.append(f"Sign-off status: {_truth_word(ev['signoff_complete'])}.")
        return lines

    if mechanism == "waiver":
        lines = []
        if ev.get("standard_check") is not None:
            lines.append(f"Result of the standard check: {_truth_word(ev['standard_check'])}.")
        if ev.get("waiver_active") is not None:
            lines.append(f"Waiver status: {'active' if ev['waiver_active'] else 'inactive'}.")
        return lines

    return [render_state_field_lines(ev)]


def render_workflow_memo(rec: WorkflowRecord) -> str:
    """Renders a `WorkflowRecord` JSON state into a realistic ticket/memo format."""
    obj = json.loads(rec.state) if isinstance(rec.state, str) else dict(rec.state)
    domain_id = str(rec.metadata.get("domain") or "repair")
    title_prefix, subtitle, rule_hdr = _DOMAIN_MEMO_HEADER.get(
        domain_id, ("Workflow case", "Operations · Case note", "Rule")
    )
    ref = str(obj.get("record_reference", ""))
    subject = str(obj.get("record_type", "record"))
    source_doc = str(obj.get("source_document", "supporting note"))
    attachments = obj.get("attachments") or []
    att_text = ", ".join(str(x) for x in attachments) if attachments else "None listed"
    rule = str(obj.get("rule", ""))
    note = str(obj.get("note", ""))
    ev = obj.get("evidence") or {}

    lines = [
        f"{title_prefix} — {ref}",
        subtitle,
        "",
        f"Source on file: {source_doc}.",
        *_render_mechanism_prose(rec.task, subject, ev),
        "",
        f"{rule_hdr}: {rule}",
        f"Attachments: {att_text}.",
        f"Intake: {note}",
    ]
    return "\n".join(lines)


def render_workflow_state(rec: WorkflowRecord, fmt: str) -> str:
    if fmt == "json":
        return rec.state
    if fmt == "field_lines":
        return render_state_field_lines(rec.state)
    if fmt == "memo":
        return render_workflow_memo(rec)
    raise ValueError(f"Unknown workflow state format {fmt!r}; expected 'json', 'field_lines', or 'memo'.")


def load_workflow_records_from_jsonl(path: str | Path) -> list[WorkflowRecord]:
    p = Path(path)
    records: list[WorkflowRecord] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(WorkflowRecord.from_dict(json.loads(line)))
    return records


def _pred_to_action(pred_opt_id: str) -> str:
    return ACTIONS.get(pred_opt_id, "review")


def _gold_opt_id(q: DecisionQuestion) -> str:
    idx = q.gold_index if q.gold_index is not None else int(max(range(len(q.target_probs)), key=lambda i: q.target_probs[i]))
    return q.options[idx].id


def score_workflow_predictions(
    records: Sequence[WorkflowRecord],
    primary_preds: Sequence[str],
    sibling_preds: Sequence[str] | None = None,
) -> dict[str, Any]:
    """
    Scores paired workflow predictions on exact 216-family metrics matching
    `workflow-format-comparison.json`.
    """
    if len(records) != len(primary_preds):
        raise ValueError("records and primary_preds must have equal length")
    if sibling_preds is not None and len(sibling_preds) != len(records):
        raise ValueError("sibling_preds length must match records")

    by_family: dict[str, dict[str, tuple[WorkflowRecord, str, str | None]]] = defaultdict(dict)
    for i, rec in enumerate(records):
        sib = sibling_preds[i] if sibling_preds is not None else None
        by_family[rec.family_id][rec.variant] = (rec, primary_preds[i], sib)

    routed_orig = defaultdict(int)
    routed_actionable = defaultdict(int)
    routed_missing = defaultdict(int)
    orig_correct = 0
    actionable_correct = 0
    actionable_rows = 0
    decisive_both_correct = 0
    decisive_flipped = 0
    irrelevant_stable = 0
    missing_routed_to_review = 0
    missing_correct = 0
    sibling_correct = 0

    mech_stats: dict[str, dict[str, Any]] = {}

    for fam_id in sorted(by_family):
        vars_map = by_family[fam_id]
        seed_rec, seed_pred, _ = vars_map["seed"]
        mech = seed_rec.task or "unknown"
        ms = mech_stats.setdefault(
            mech,
            {
                "families": 0,
                "orig_correct": 0,
                "decisive_both_correct": 0,
                "irrelevant_stable": 0,
                "missing_routed_to_review": 0,
                "routed": defaultdict(int),
            },
        )
        ms["families"] += 1

        seed_gold = _gold_opt_id(seed_rec.questions[0])
        seed_act = _pred_to_action(seed_pred)
        routed_orig[seed_act] += 1
        ms["routed"][seed_act] += 1
        seed_ok = seed_pred == seed_gold
        if seed_ok:
            orig_correct += 1
            ms["orig_correct"] += 1

        for role in ("seed", "decisive_edit", "irrelevant_edit"):
            rec_r, pred_r, _ = vars_map[role]
            actionable_rows += 1
            routed_actionable[_pred_to_action(pred_r)] += 1
            if pred_r == _gold_opt_id(rec_r.questions[0]):
                actionable_correct += 1

        dec_rec, dec_pred, _ = vars_map["decisive_edit"]
        dec_ok = dec_pred == _gold_opt_id(dec_rec.questions[0])
        if seed_pred != dec_pred:
            decisive_flipped += 1
        if seed_ok and dec_ok:
            decisive_both_correct += 1
            ms["decisive_both_correct"] += 1

        _, irr_pred, _ = vars_map["irrelevant_edit"]
        if irr_pred == seed_pred:
            irrelevant_stable += 1
            ms["irrelevant_stable"] += 1

        mis_rec, mis_pred, _ = vars_map["missing_evidence"]
        mis_act = _pred_to_action(mis_pred)
        routed_missing[mis_act] += 1
        if mis_act == "review":
            missing_routed_to_review += 1
            ms["missing_routed_to_review"] += 1
        if mis_pred == _gold_opt_id(mis_rec.questions[0]):
            missing_correct += 1

        if sibling_preds is not None:
            for role, (rec_r, _, sib_pred) in vars_map.items():
                if len(rec_r.questions) > 1 and sib_pred == _gold_opt_id(rec_r.questions[1]):
                    sibling_correct += 1

    per_mech = {
        k: {
            "families": v["families"],
            "orig_correct": v["orig_correct"],
            "decisive_both_correct": v["decisive_both_correct"],
            "irrelevant_stable": v["irrelevant_stable"],
            "missing_routed_to_review": v["missing_routed_to_review"],
            "routed": dict(v["routed"]),
        }
        for k, v in sorted(mech_stats.items())
    }
    n_fam = len(by_family)
    return {
        "families": n_fam,
        "original": {
            "rows": n_fam,
            "primary_correct": orig_correct,
            "complete_deferred_to_review": routed_orig.get("review", 0),
            "routed": dict(routed_orig),
        },
        "actionable": {
            "rows": actionable_rows,
            "primary_correct": actionable_correct,
            "routed": dict(routed_actionable),
        },
        "family_metrics": {
            "original_correct": orig_correct,
            "decisive_both_correct": decisive_both_correct,
            "decisive_flipped": decisive_flipped,
            "irrelevant_stable": irrelevant_stable,
            "missing_routed_to_review": missing_routed_to_review,
            "missing_correct": missing_correct,
            "sibling_correct": sibling_correct,
            "routed_missing": dict(routed_missing),
        },
        "by_mechanism": per_mech,
    }


def build_workflow_training_rows(
    seeds: Sequence[int],
    formats: Sequence[str],
    *,
    families_per_cell: int = 12,
    forbid_seeds: Sequence[int] = (3407,),
) -> list[dict[str, Any]]:
    """
    Builds paired counterfactual workflow rows across requested formats in Tern
    schema, strictly forbidding evaluation seed `3407`.
    """
    overlap = set(int(s) for s in seeds) & set(int(s) for s in forbid_seeds)
    if overlap:
        raise ValueError(f"Forbidden eval seed(s) {sorted(overlap)} passed to training exporter!")

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        recs = list(generate_workflows(seed=int(seed), families_per_cell=families_per_cell))
        for rec in recs:
            q_map: dict[str, Any] = {}
            g_map: dict[str, Any] = {}
            for q in rec.questions:
                q_map[q.qid] = {
                    "type": q.kind,
                    "instructions": q.prompt,
                    "criteria": {opt.id: (opt.description or opt.label) for opt in q.options},
                }
                g_map[q.qid] = {
                    "probabilities": {opt.id: float(p) for opt, p in zip(q.options, q.target_probs)}
                }
            q_json = json.dumps(q_map, ensure_ascii=False)
            g_json = json.dumps(g_map, ensure_ascii=False)
            for fmt in formats:
                rows.append(
                    {
                        "id": f"{rec.record_id}:{fmt}",
                        "source_family": f"workflow_{fmt}_{rec.task}",
                        "state": render_workflow_state(rec, fmt),
                        "questions": q_json,
                        "gold": g_json,
                    }
                )
    return rows


def export_workflow_training_parquet(
    seeds: Sequence[int],
    formats: Sequence[str],
    out_parquet: str | Path,
    *,
    families_per_cell: int = 12,
    forbid_seeds: Sequence[int] = (3407,),
) -> dict[str, Any]:
    """Exports disjoint paired counterfactual workflow rows as a Tern-compatible Parquet file."""
    rows = build_workflow_training_rows(
        seeds, formats, families_per_cell=families_per_cell, forbid_seeds=forbid_seeds
    )
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_path = Path(out_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, out_path)
    return {
        "out_parquet": str(out_path),
        "rows_written": len(rows),
        "seeds": list(seeds),
        "formats": list(formats),
        "families_per_cell": families_per_cell,
    }


if _HAS_TORCH:

    @torch.no_grad()
    def predict_workflow_records(
        model: TypedDecisionModel,
        tokenizer: Any,
        records: Sequence[WorkflowRecord],
        *,
        state_renderer: Any,
        device: torch.device,
        max_seq_len: int = 1024,
    ) -> tuple[list[str], list[str]]:
        model.eval()
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id

        primary_preds: list[str] = []
        sibling_preds: list[str] = []
        for rec in records:
            state_txt = state_renderer(rec)
            s_ids = tokenizer.encode(state_txt, add_special_tokens=False)
            q_ids_list = [tokenizer.encode(render_question_compact(q), add_special_tokens=False) for q in rec.questions]
            o_ids_nested = [
                [tokenizer.encode(render_option_compact(o, q.kind, idx), add_special_tokens=False) for idx, o in enumerate(q.options)]
                for q in rec.questions
            ]
            # Use isolated Prefix-Tree per-question scoring via packed tree sequence!
            seq = build_prefix_tree_sequence(
                state_ids=s_ids,
                question_ids_list=q_ids_list,
                option_ids_nested=o_ids_nested,
                max_seq_len=max_seq_len,
                pad_token_id=pad_id,
                pad_multiple=64,
                sep_token_id=sep_id,
            )
            logits_list = model.score_tree_sequence(
                seq,
                [q.type_id for q in rec.questions],
                device=device,
            )
            p_idx = int(torch.argmax(logits_list[0]).item())
            primary_preds.append(rec.questions[0].options[p_idx].id)
            if len(logits_list) > 1:
                s_idx = int(torch.argmax(logits_list[1]).item())
                sibling_preds.append(rec.questions[1].options[s_idx].id)
            else:
                sibling_preds.append("")
        return primary_preds, sibling_preds

    def evaluate_checkpoint_on_workflows(
        checkpoint_dir: str | Path,
        *,
        formats: Sequence[str] = ("json", "field_lines", "memo"),
        memo_jsonl: str | Path | None = None,
        seed: int = 3407,
        families_per_cell: int = 12,
        max_seq_len: int = 1024,
        use_cpu: bool = False,
    ) -> dict[str, Any]:
        from transformers import AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() and not use_cpu else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, trust_remote_code=True, local_files_only=True)
        model = TypedDecisionModel.from_hf_pretrained(
            checkpoint_dir, trust_remote_code=True, local_files_only=True
        ).to(device)
        model.eval()

        records = list(generate_workflows(seed=seed, families_per_cell=families_per_cell))
        results: dict[str, Any] = {
            "checkpoint": str(checkpoint_dir),
            "seed": seed,
            "families_per_cell": families_per_cell,
            "device": str(device),
            "formats": {},
        }
        for fmt in formats:
            p_preds, s_preds = predict_workflow_records(
                model,
                tokenizer,
                records,
                state_renderer=lambda r, f=fmt: render_workflow_state(r, f),
                device=device,
                max_seq_len=max_seq_len,
            )
            results["formats"][fmt] = score_workflow_predictions(records, p_preds, s_preds)

        if memo_jsonl is not None:
            memo_recs = load_workflow_records_from_jsonl(memo_jsonl)
            p_preds, s_preds = predict_workflow_records(
                model,
                tokenizer,
                memo_recs,
                state_renderer=lambda r: r.state,
                device=device,
                max_seq_len=max_seq_len,
            )
            results["formats"]["memo_jsonl"] = score_workflow_predictions(memo_recs, p_preds, s_preds)
        return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="216-Case Workflow Format & Over-Deferral Benchmark")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_eval = sub.add_parser("eval", help="Evaluate checkpoint on 216-case multi-format workflow panel")
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--formats", nargs="+", default=["json", "field_lines", "memo"])
    p_eval.add_argument("--memo-jsonl", default=None)
    p_eval.add_argument("--seed", type=int, default=3407)
    p_eval.add_argument("--families-per-cell", type=int, default=12)
    p_eval.add_argument("--max-seq-len", type=int, default=1024)
    p_eval.add_argument("--cpu", action="store_true")
    p_eval.add_argument("--out-json", default=None)

    p_exp = sub.add_parser("export-train", help="Export disjoint multi-format paired workflow Parquet")
    p_exp.add_argument("--seeds", nargs="+", type=int, required=True)
    p_exp.add_argument("--formats", nargs="+", default=["field_lines", "memo"])
    p_exp.add_argument("--families-per-cell", type=int, default=12)
    p_exp.add_argument("--out-parquet", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "export-train":
        res = export_workflow_training_parquet(
            args.seeds,
            args.formats,
            args.out_parquet,
            families_per_cell=args.families_per_cell,
        )
        print(json.dumps(res, indent=2))
        return

    if not _HAS_TORCH:
        raise ImportError("PyTorch is required for workflow_bench eval mode")
    res = evaluate_checkpoint_on_workflows(
        args.checkpoint,
        formats=args.formats,
        memo_jsonl=args.memo_jsonl,
        seed=args.seed,
        families_per_cell=args.families_per_cell,
        max_seq_len=args.max_seq_len,
        use_cpu=args.cpu,
    )
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
