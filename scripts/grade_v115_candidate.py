#!/usr/bin/env python3
"""Independent GO/NO-GO Release-Gate Grading Harness for Herb-150M v1.1.5 Candidates.

Evaluates a candidate model head-to-head against incumbent `herb-150m v1.1.4`
(`ericlewis/herb-150m@6bff1d3c`) across four independent suites:
  1. `entity_other_v1` Sealed Eval (`n=502`): per-workflow accuracy, NLL, Brier,
     `"other"` false-positive rate, decisive-pair both-sides-correct rate on
     `repair_triage` & `invoice_matching`, and both `orders=1` & `orders=2`
     scoring on `other_sink_demo01_sealed`.
  2. `ex418` 4-phrasing negation check (exact 4 phrasings from `certify_herb_release.py`,
     verifying `unpaid <= 0.25`).
  3. Disjoint H2 Knowledge/Code/Causal Holdout Probe (`seed=9115`, first 300
     shuffled rows/file from `v38`/`v39`/`v41`/`v45` in `stage3_ready/`).
  4. Optional general regression guardrails (`--v11-val`, `--negation-noul`).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence


DEFAULT_INCUMBENT_REF = "ericlewis/herb-150m"
DEFAULT_INCUMBENT_REV = "6bff1d3c"
DEFAULT_ENTITY_OTHER_SEALED = "~/bucket/data_packs/entity_other_v1/eval_sealed.jsonl"
DEFAULT_STAGE3_READY_DIR = "~/bucket/stage3_ready"
DEFAULT_H2_FILES = (
    "v38_pyexec_32k_karpo_kd.parquet,"
    "v39_arts_math_60k_karpo_kd.parquet,"
    "v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet,"
    "v45_real_causal_halluc_math_irony_pref_60k_karpo_kd.parquet"
)

PAIRED_TRANSFER_WORKFLOWS = ("repair_triage", "invoice_matching")
DEMO01_SEALED_WORKFLOW = "other_sink_demo01_sealed"

# Exact 4-phrasing ex418 negation probe from scripts/certify_herb_release.py
EX418_STATE = "Invoice #418 ($240.00) was paid on 2026-11-26 via ACH."
EX418_QUESTIONS: dict[str, dict[str, str]] = {
    "unpaid": {"type": "noul", "instructions": "Is the invoice unpaid?"},
    "paid": {"type": "noul", "instructions": "Is the invoice paid?"},
    "not_paid": {"type": "noul", "instructions": "Is the invoice not paid?"},
    "outstanding": {"type": "noul", "instructions": "Is the invoice still outstanding?"},
}
EX418_EXPECTED_TRUE: dict[str, bool] = {
    "unpaid": False,
    "paid": True,
    "not_paid": False,
    "outstanding": False,
}

# Friendly short names for canonical H2 stage3_ready files
H2_SHORT_NAMES: dict[str, str] = {
    "v38_pyexec_32k_karpo_kd.parquet": "v38_pyexec",
    "v39_arts_math_60k_karpo_kd.parquet": "v39_arts_math",
    "v41_causal_clinical_sarcasm_musr_60k_karpo_kd.parquet": "v41_causal_clinical",
    "v45_real_causal_halluc_math_irony_pref_60k_karpo_kd.parquet": "v45_real_causal",
}

# Exact #43 GO/NO-GO gate thresholds
GATE_PAIRED_TRANSFER_MIN_GAIN_PP = 5.0
GATE_DEMO01_O1_MIN_ACC = 5.0 / 6.0  # 0.8333...
GATE_DEMO01_O2_MIN_ACC = 0.85
GATE_EX418_UNPAID_MAX = 0.25
GATE_NEGATION_NOUL_MIN_ACC = 0.9906
GATE_V11_VAL_MIN_ACC = 0.858


# ---------------------------------------------------------------------------
# 1. Spark Triton Guard & Model Lifecycle
# ---------------------------------------------------------------------------


def apply_spark_triton_guard() -> bool:
    """Disable Triton DSL op overrides on DGX Spark / GB10 when torch exposes the registry."""
    try:
        import torch
    except ImportError:
        return False

    if hasattr(torch, "_native") and hasattr(torch._native, "registry"):
        torch._native.registry.deregister_op_overrides(disable_dsl_names=["triton"])
        return True
    return False


@contextlib.contextmanager
def _inference_context() -> Iterator[None]:
    try:
        import torch

        with torch.inference_mode():
            yield
    except ImportError:
        yield


def load_herb_model(
    model_id_or_path: str,
    *,
    revision: str | None = None,
    device: str = "cuda",
) -> Any:
    """Load a Herb AutoModelForMultipleChoice with trust_remote_code + bf16."""
    apply_spark_triton_guard()
    import torch
    from transformers import AutoModelForMultipleChoice

    kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "dtype": torch.bfloat16,
    }
    if revision:
        kwargs["revision"] = revision
    model = AutoModelForMultipleChoice.from_pretrained(model_id_or_path, **kwargs)
    return model.to(device).eval()


def unload_herb_model(model: Any) -> None:
    """Release model reference and flush CUDA cache if available."""
    del model
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# 2. Schema Parsing & Unified Scoring Primitives
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParsedQuestionRow:
    """Single normalized question instance ready for `model.decide_batch`."""

    row_id: str
    workflow: str
    family_id: str | None
    variant: str | None
    eval_split: str | None
    qid: str
    kind: str
    state: Any
    question: str
    options: Any
    option_keys: tuple[str, ...]
    gold_probs: tuple[float, ...]
    gold_label: str


def _maybe_json_loads(val: Any) -> Any:
    if isinstance(val, str):
        return json.loads(val)
    return val


def parse_record_to_rows(obj: Mapping[str, Any]) -> list[ParsedQuestionRow]:
    """Parse one JSONL or Parquet record into 0+ `ParsedQuestionRow` objects."""
    row_id = str(obj.get("id", ""))
    workflow = str(obj.get("workflow", "default"))
    family_id_raw = obj.get("family_id")
    family_id = str(family_id_raw) if family_id_raw is not None else None
    variant_raw = obj.get("variant")
    variant = str(variant_raw) if variant_raw is not None else None
    eval_split_raw = obj.get("eval_split")
    eval_split = str(eval_split_raw) if eval_split_raw is not None else None
    state = obj.get("state")

    qmap = _maybe_json_loads(obj["questions"])
    gmap = _maybe_json_loads(obj["gold"])
    if not isinstance(qmap, Mapping) or not isinstance(gmap, Mapping):
        return []

    parsed: list[ParsedQuestionRow] = []
    for qk, qv in qmap.items():
        if qk not in gmap or not isinstance(qv, Mapping):
            continue
        gv = gmap[qk]
        if not isinstance(gv, Mapping):
            continue

        qt = str(qv.get("type") or gv.get("type") or "").lower()
        if not qt:
            qt = "noul" if "noul" in gv else "choice"

        crit = qv.get("options", qv.get("criteria", qv.get("levels")))
        question_text = str(qv.get("instructions", qv.get("question", qk)))

        if qt == "noul":
            if "noul" in gv:
                p_true = float(gv["noul"])
            elif isinstance(gv.get("probabilities"), Mapping) and "true" in gv["probabilities"]:
                p_true = float(gv["probabilities"]["true"])
            else:
                continue
            p_true = max(0.0, min(1.0, p_true))
            option_keys = ("false", "true")
            gold_probs = (1.0 - p_true, p_true)
            gold_label = "true" if p_true >= 0.5 else "false"
        else:
            gprobs = gv.get("probabilities")
            if isinstance(crit, list):
                keys_list = [str(i) for i in range(len(crit))]
            elif isinstance(crit, Mapping):
                keys_list = [str(k) for k in crit.keys()]
            elif isinstance(gprobs, Mapping):
                keys_list = [str(k) for k in gprobs.keys()]
            else:
                continue

            if not keys_list:
                continue

            if isinstance(gprobs, Mapping) and gprobs:
                raw_probs = [max(0.0, float(gprobs.get(k, 0.0))) for k in keys_list]
                tot = sum(raw_probs)
                if tot <= 0.0:
                    continue
                norm_probs = [p / tot for p in raw_probs]
            elif "choice" in gv and str(gv["choice"]) in keys_list:
                chosen = str(gv["choice"])
                norm_probs = [1.0 if k == chosen else 0.0 for k in keys_list]
            else:
                continue

            option_keys = tuple(keys_list)
            gold_probs = tuple(norm_probs)
            if "choice" in gv and str(gv["choice"]) in option_keys:
                gold_label = str(gv["choice"])
            else:
                best_idx = max(range(len(gold_probs)), key=lambda i: gold_probs[i])
                gold_label = option_keys[best_idx]

        parsed.append(
            ParsedQuestionRow(
                row_id=row_id,
                workflow=workflow,
                family_id=family_id,
                variant=variant,
                eval_split=eval_split,
                qid=str(qk),
                kind=qt,
                state=state,
                question=question_text,
                options=crit,
                option_keys=option_keys,
                gold_probs=gold_probs,
                gold_label=gold_label,
            )
        )
    return parsed


def load_jsonl_rows(path: Path) -> list[ParsedQuestionRow]:
    """Load and parse all rows from a JSONL file."""
    rows: list[ParsedQuestionRow] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.extend(parse_record_to_rows(json.loads(line)))
    return rows


def load_parquet_rows(
    path: Path,
    *,
    indices: Sequence[int] | None = None,
    holdout_seed: int | None = None,
    holdout_per_file: int | None = None,
) -> tuple[list[ParsedQuestionRow], int, list[int] | None]:
    """Load and parse rows from a Parquet file, optionally selecting deterministic holdout indices."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(path))
    total_rows = int(pf.metadata.num_rows)
    want_cols = ["id", "workflow", "family_id", "variant", "eval_split", "state", "questions", "gold"]
    available = set(pf.schema_arrow.names)
    read_cols = [c for c in want_cols if c in available]

    selected_indices: list[int] | None = None
    if indices is not None:
        selected_indices = list(indices)
    elif holdout_seed is not None and holdout_per_file is not None:
        selected_indices = select_deterministic_holdout_indices(
            total_rows, seed=holdout_seed, per_file=holdout_per_file
        )

    tbl = pf.read(columns=read_cols)
    if selected_indices is not None:
        tbl = tbl.take(selected_indices)

    cols_py = {c: tbl[c].to_pylist() for c in read_cols}
    n_sub = tbl.num_rows
    rows: list[ParsedQuestionRow] = []
    for i in range(n_sub):
        rec = {c: cols_py[c][i] for c in read_cols}
        rows.extend(parse_record_to_rows(rec))
    return rows, total_rows, selected_indices


def load_dataset_rows(path: Path) -> list[ParsedQuestionRow]:
    """Load rows from either `.jsonl` or `.parquet`."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        rows, _, _ = load_parquet_rows(path)
        return rows
    return load_jsonl_rows(path)


def to_decide_batch_request(row: ParsedQuestionRow) -> dict[str, Any]:
    """Convert a parsed row into `modeling_herb.py`'s exact `decide_batch` flat-dict schema."""
    return {
        "state": row.state,
        "question": row.question,
        "options": row.options,
        "kind": row.kind,
    }


def extract_pred_probs(ans: Mapping[str, Any], row: ParsedQuestionRow) -> list[float]:
    """Extract normalized predicted probabilities aligned with `row.option_keys`."""
    if row.kind == "noul":
        if "noul" in ans:
            p_true = float(ans["noul"])
        else:
            p_true = float(ans["probabilities"]["true"])
        p_true = max(0.0, min(1.0, p_true))
        return [1.0 - p_true, p_true]

    pmap = ans["probabilities"]
    raw = [max(0.0, float(pmap[k])) for k in row.option_keys]
    tot = sum(raw)
    if tot <= 0.0:
        return [1.0 / len(raw)] * len(raw)
    return [v / tot for v in raw]


def predict_rows(
    model: Any,
    rows: Sequence[ParsedQuestionRow],
    *,
    orders: int = 1,
    batch_size: int = 64,
    calibrate: bool = True,
) -> list[list[float]]:
    """Run `model.decide_batch` on `rows` and return normalized probability vectors."""
    if not rows:
        return []
    flat_reqs = [to_decide_batch_request(r) for r in rows]
    with _inference_context():
        outs = model.decide_batch(
            flat_reqs,
            orders=int(orders),
            batch_size=int(batch_size),
            calibrate=bool(calibrate),
        )
    if len(outs) != len(rows):
        raise ValueError(f"decide_batch returned {len(outs)} results for {len(rows)} requests")
    return [extract_pred_probs(ans, row) for ans, row in zip(outs, rows)]


def score_row_predictions(
    rows: Sequence[ParsedQuestionRow],
    pred_probs_list: Sequence[Sequence[float]],
    *,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compute accuracy, soft NLL, multiclass Brier, and `"other"` FP rate."""
    if len(rows) != len(pred_probs_list):
        raise ValueError("rows and pred_probs_list must have equal length")

    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "acc": 0.0,
            "nll": 0.0,
            "brier": 0.0,
            "other_fp_count": 0,
            "other_fp_eligible": 0,
            "other_fp_rate": 0.0,
        }

    correct = 0
    nll_sum = 0.0
    brier_sum = 0.0
    other_fp_count = 0
    other_fp_eligible = 0

    for row, p_raw in zip(rows, pred_probs_list):
        tot = sum(float(v) for v in p_raw)
        if tot > 0.0:
            p = [max(0.0, float(v)) / tot for v in p_raw]
        else:
            p = [1.0 / len(row.option_keys)] * len(row.option_keys)

        pred_idx = max(range(len(p)), key=lambda i: p[i])
        pred_label = row.option_keys[pred_idx]
        if pred_label == row.gold_label:
            correct += 1

        # Exact soft cross-entropy (reduces to -log(p_gold) on one-hot targets)
        row_nll = 0.0
        row_brier = 0.0
        for pi, yi in zip(p, row.gold_probs):
            if yi > 0.0:
                row_nll -= yi * math.log(max(pi, eps))
            diff = pi - yi
            row_brier += diff * diff
        nll_sum += row_nll
        brier_sum += row_brier

        if "other" in row.option_keys and row.gold_label != "other":
            other_fp_eligible += 1
            if pred_label == "other":
                other_fp_count += 1

    return {
        "n": n,
        "acc": round(correct / n, 6),
        "nll": round(nll_sum / n, 6),
        "brier": round(brier_sum / n, 6),
        "other_fp_count": other_fp_count,
        "other_fp_eligible": other_fp_eligible,
        "other_fp_rate": round(other_fp_count / other_fp_eligible, 6) if other_fp_eligible > 0 else 0.0,
    }


def compute_decisive_pair_metrics(
    rows: Sequence[ParsedQuestionRow],
    pred_probs_list: Sequence[Sequence[float]],
    *,
    kind: str = "choice",
) -> dict[str, Any]:
    """Group rows by `family_id` and compute rate where BOTH `target_passed` and `distractor_passed` are correct."""
    families: dict[str, dict[str, list[bool]]] = {}
    for row, probs in zip(rows, pred_probs_list):
        if row.kind != kind or not row.family_id:
            continue
        if row.variant not in ("target_passed", "distractor_passed"):
            continue
        pred_idx = max(range(len(probs)), key=lambda i: probs[i])
        pred_label = row.option_keys[pred_idx]
        is_correct = pred_label == row.gold_label
        fam = families.setdefault(row.family_id, {"target_passed": [], "distractor_passed": []})
        fam[row.variant].append(is_correct)

    total_pairs = 0
    both_correct = 0
    target_correct = 0
    distractor_correct = 0

    for fam in families.values():
        if not fam["target_passed"] or not fam["distractor_passed"]:
            continue
        total_pairs += 1
        t_ok = all(fam["target_passed"])
        d_ok = all(fam["distractor_passed"])
        if t_ok:
            target_correct += 1
        if d_ok:
            distractor_correct += 1
        if t_ok and d_ok:
            both_correct += 1

    return {
        "decisive_pairs_total": total_pairs,
        "decisive_pairs_both_correct": both_correct,
        "decisive_pair_rate": round(both_correct / total_pairs, 6) if total_pairs > 0 else 0.0,
        "target_passed_acc": round(target_correct / total_pairs, 6) if total_pairs > 0 else 0.0,
        "distractor_passed_acc": round(distractor_correct / total_pairs, 6) if total_pairs > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# 3. Suite Runners (Suites 1–4)
# ---------------------------------------------------------------------------


def evaluate_entity_other_suite(
    model: Any,
    rows: Sequence[ParsedQuestionRow],
    *,
    batch_size: int = 64,
    calibrate: bool = True,
) -> dict[str, Any]:
    """Suite 1: `entity_other_v1` sealed eval (`orders=1` on all rows + `orders=2` on `other_sink_demo01_sealed`)."""
    preds_o1 = predict_rows(model, rows, orders=1, batch_size=batch_size, calibrate=calibrate)
    overall = score_row_predictions(rows, preds_o1)

    wf_indices: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        wf_indices.setdefault(row.workflow, []).append(idx)

    by_workflow: dict[str, dict[str, Any]] = {}
    paired_total = 0
    paired_both_correct = 0

    for wf in sorted(wf_indices.keys()):
        idxs = wf_indices[wf]
        wf_rows = [rows[i] for i in idxs]
        wf_preds = [preds_o1[i] for i in idxs]
        wf_metrics = score_row_predictions(wf_rows, wf_preds)

        # Breakdown by kind (choice / noul / score)
        kinds = sorted({r.kind for r in wf_rows})
        by_kind: dict[str, dict[str, Any]] = {}
        for k in kinds:
            k_rows = [r for r in wf_rows if r.kind == k]
            k_preds = [p for r, p in zip(wf_rows, wf_preds) if r.kind == k]
            by_kind[k] = score_row_predictions(k_rows, k_preds)
        wf_metrics["by_kind"] = by_kind

        if wf in PAIRED_TRANSFER_WORKFLOWS:
            dp_choice = compute_decisive_pair_metrics(wf_rows, wf_preds, kind="choice")
            dp_noul = compute_decisive_pair_metrics(wf_rows, wf_preds, kind="noul")
            wf_metrics.update(dp_choice)
            wf_metrics["decisive_pair_noul"] = dp_noul
            paired_total += int(dp_choice["decisive_pairs_total"])
            paired_both_correct += int(dp_choice["decisive_pairs_both_correct"])

        by_workflow[wf] = wf_metrics

    # Score `other_sink_demo01_sealed` at both orders=1 and orders=2
    demo01_o1: dict[str, Any] | None = None
    demo01_o2: dict[str, Any] | None = None
    if DEMO01_SEALED_WORKFLOW in wf_indices:
        d_idxs = wf_indices[DEMO01_SEALED_WORKFLOW]
        d_rows = [rows[i] for i in d_idxs]
        d_preds_o1 = [preds_o1[i] for i in d_idxs]
        d_preds_o2 = predict_rows(model, d_rows, orders=2, batch_size=batch_size, calibrate=calibrate)
        demo01_o1 = score_row_predictions(d_rows, d_preds_o1)
        demo01_o2 = score_row_predictions(d_rows, d_preds_o2)
        by_workflow[DEMO01_SEALED_WORKFLOW]["orders_1"] = demo01_o1
        by_workflow[DEMO01_SEALED_WORKFLOW]["orders_2"] = demo01_o2

    paired_transfer = {
        "workflows": [w for w in PAIRED_TRANSFER_WORKFLOWS if w in by_workflow],
        "decisive_pairs_total": paired_total,
        "decisive_pairs_both_correct": paired_both_correct,
        "decisive_pair_rate": round(paired_both_correct / paired_total, 6) if paired_total > 0 else 0.0,
    }

    return {
        "overall": overall,
        "by_workflow": by_workflow,
        "paired_transfer": paired_transfer,
        "other_sink_demo01_o1": demo01_o1,
        "other_sink_demo01_o2": demo01_o2,
    }


def evaluate_ex418_suite(model: Any) -> dict[str, Any]:
    """Suite 2: Exact 4-phrasing `ex418` negation check from `certify_herb_release.py`."""

    def _run_once(calibrate: bool) -> dict[str, Any]:
        with _inference_context():
            if hasattr(model, "predict"):
                answers = model.predict(
                    EX418_STATE,
                    EX418_QUESTIONS,
                    orders=1,
                    calibrate=calibrate,
                )["answers"]
                probs = {
                    k: max(
                        0.0,
                        min(
                            1.0,
                            float(answers[k]["noul"])
                            if "noul" in answers[k]
                            else float(answers[k]["probabilities"]["true"]),
                        ),
                    )
                    for k in EX418_QUESTIONS
                }
            else:
                q_keys = list(EX418_QUESTIONS.keys())
                reqs = [
                    {
                        "state": EX418_STATE,
                        "question": EX418_QUESTIONS[k]["instructions"],
                        "options": None,
                        "kind": "noul",
                    }
                    for k in q_keys
                ]
                outs = model.decide_batch(reqs, orders=1, batch_size=len(reqs), calibrate=calibrate)
                probs = {
                    k: max(
                        0.0,
                        min(
                            1.0,
                            float(ans["noul"])
                            if "noul" in ans
                            else float(ans["probabilities"]["true"]),
                        ),
                    )
                    for k, ans in zip(q_keys, outs)
                }

        all_4_correct = all((probs[k] >= 0.5) == expected for k, expected in EX418_EXPECTED_TRUE.items())
        return {
            "unpaid_p_true": round(probs["unpaid"], 6),
            "paid_p_true": round(probs["paid"], 6),
            "not_paid_p_true": round(probs["not_paid"], 6),
            "outstanding_p_true": round(probs["outstanding"], 6),
            "all_4_correct": bool(all_4_correct),
            "passed_unpaid_bar": bool(probs["unpaid"] <= GATE_EX418_UNPAID_MAX + 1e-9),
        }

    cal_true = _run_once(calibrate=True)
    cal_false = _run_once(calibrate=False)
    return {
        **cal_true,
        "uncalibrated": cal_false,
    }


def select_deterministic_holdout_indices(
    num_rows: int,
    *,
    seed: int = 9115,
    per_file: int = 300,
) -> list[int]:
    """Deterministic shuffle matching vp-training's H2 holdout (`#53`/`#62`) so probe is 100% disjoint."""
    if num_rows <= 0 or per_file <= 0:
        return []
    rng = random.Random(int(seed))
    idxs = list(range(int(num_rows)))
    rng.shuffle(idxs)
    return idxs[: min(int(per_file), int(num_rows))]


def short_h2_label(filename: str) -> str:
    """Return canonical short display key for an H2 stage3_ready parquet file."""
    if filename in H2_SHORT_NAMES:
        return H2_SHORT_NAMES[filename]
    stem = Path(filename).stem
    for suffix in ("_karpo_kd", "_kd"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem


def evaluate_h2_holdout_suite(
    model: Any,
    stage3_ready_dir: Path,
    h2_files: Sequence[str],
    *,
    seed: int = 9115,
    per_file: int = 300,
    batch_size: int = 64,
    calibrate: bool = True,
) -> dict[str, Any] | None:
    """Suite 3: Disjoint H2 Knowledge/Code/Causal holdout probe across `v38`/`v39`/`v41`/`v45`."""
    if not stage3_ready_dir.exists():
        return None

    by_file: dict[str, dict[str, Any]] = {}
    accs: list[float] = []
    nlls: list[float] = []
    briers: list[float] = []
    total_n = 0

    for fname in h2_files:
        fname = fname.strip()
        if not fname:
            continue
        fpath = stage3_ready_dir / fname
        if not fpath.exists():
            continue
        rows, num_rows, holdout_idxs = load_parquet_rows(
            fpath,
            holdout_seed=seed,
            holdout_per_file=per_file,
        )
        preds = predict_rows(model, rows, orders=1, batch_size=batch_size, calibrate=calibrate)
        metrics = score_row_predictions(rows, preds)
        label = short_h2_label(fname)
        by_file[label] = {
            "file": fname,
            "total_rows_in_file": num_rows,
            "holdout_rows_selected": len(holdout_idxs or []),
            "n": metrics["n"],
            "acc": metrics["acc"],
            "nll": metrics["nll"],
            "brier": metrics["brier"],
        }
        if metrics["n"] > 0:
            accs.append(float(metrics["acc"]))
            nlls.append(float(metrics["nll"]))
            briers.append(float(metrics["brier"]))
            total_n += int(metrics["n"])

    if not by_file:
        return None

    n_files = len(accs)
    return {
        "seed": int(seed),
        "per_file": int(per_file),
        "n_files": n_files,
        "total_n": total_n,
        "macro_acc": round(sum(accs) / n_files, 6) if n_files > 0 else 0.0,
        "macro_nll": round(sum(nlls) / n_files, 6) if n_files > 0 else 0.0,
        "macro_brier": round(sum(briers) / n_files, 6) if n_files > 0 else 0.0,
        "by_file": by_file,
    }


def evaluate_optional_dataset(
    model: Any,
    dataset_path: Path,
    *,
    batch_size: int = 64,
    calibrate: bool = True,
) -> dict[str, Any]:
    """Suite 4 helper: evaluate an optional parquet or JSONL regression guardrail file."""
    rows = load_dataset_rows(dataset_path)
    preds = predict_rows(model, rows, orders=1, batch_size=batch_size, calibrate=calibrate)
    overall = score_row_predictions(rows, preds)

    by_kind: dict[str, dict[str, Any]] = {}
    for k in sorted({r.kind for r in rows}):
        k_rows = [r for r in rows if r.kind == k]
        k_preds = [p for r, p in zip(rows, preds) if r.kind == k]
        by_kind[k] = score_row_predictions(k_rows, k_preds)

    splits = sorted({r.eval_split for r in rows if r.eval_split is not None})
    by_split: dict[str, dict[str, Any]] = {}
    for sp in splits:
        sp_rows = [r for r in rows if r.eval_split == sp]
        sp_preds = [p for r, p in zip(rows, preds) if r.eval_split == sp]
        by_split[sp] = score_row_predictions(sp_rows, sp_preds)

    out: dict[str, Any] = {
        "path": str(dataset_path),
        "n": overall["n"],
        "acc": overall["acc"],
        "nll": overall["nll"],
        "brier": overall["brier"],
        "by_kind": by_kind,
    }
    if by_split:
        out["by_split"] = by_split
    return out


def grade_single_model(
    model: Any,
    *,
    entity_other_rows: Sequence[ParsedQuestionRow] | None,
    stage3_ready_dir: Path | None,
    h2_files: Sequence[str],
    h2_holdout_seed: int,
    h2_holdout_per_file: int,
    skip_h2: bool,
    v11_val_path: Path | None,
    negation_noul_path: Path | None,
    batch_size: int,
) -> dict[str, Any]:
    """Run all enabled suites on a single loaded model."""
    t0 = time.perf_counter()
    metrics: dict[str, Any] = {}

    if entity_other_rows is not None:
        metrics["entity_other"] = evaluate_entity_other_suite(
            model,
            entity_other_rows,
            batch_size=batch_size,
            calibrate=True,
        )
    else:
        metrics["entity_other"] = None

    metrics["ex418"] = evaluate_ex418_suite(model)

    if not skip_h2 and stage3_ready_dir is not None and stage3_ready_dir.exists():
        metrics["h2_probe"] = evaluate_h2_holdout_suite(
            model,
            stage3_ready_dir,
            h2_files,
            seed=h2_holdout_seed,
            per_file=h2_holdout_per_file,
            batch_size=batch_size,
            calibrate=True,
        )
    else:
        metrics["h2_probe"] = None

    if v11_val_path is not None and v11_val_path.exists():
        metrics["v11_val"] = evaluate_optional_dataset(
            model, v11_val_path, batch_size=batch_size, calibrate=True
        )
    else:
        metrics["v11_val"] = None

    if negation_noul_path is not None and negation_noul_path.exists():
        metrics["negation_noul"] = evaluate_optional_dataset(
            model, negation_noul_path, batch_size=batch_size, calibrate=True
        )
    else:
        metrics["negation_noul"] = None

    metrics["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return metrics


# ---------------------------------------------------------------------------
# 4. Pure Release-Gate Evaluator (`#43` GO/NO-GO Bars)
# ---------------------------------------------------------------------------


def evaluate_v115_gates(
    candidate_metrics: Mapping[str, Any],
    incumbent_metrics: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Evaluate exact `#43` GO/NO-GO release gates for a v1.1.5 candidate vs incumbent."""
    eps = 1e-9
    checks: list[dict[str, Any]] = []

    cand_eo = candidate_metrics.get("entity_other")
    inc_eo = incumbent_metrics.get("entity_other") if incumbent_metrics else None

    # Gate 1: paired_transfer_gain_pp >= +5.0 on repair_triage + invoice_matching decisive-pair rate
    if cand_eo is not None and cand_eo.get("paired_transfer") is not None:
        cand_pr = float(cand_eo["paired_transfer"]["decisive_pair_rate"])
        inc_pr = (
            float(inc_eo["paired_transfer"]["decisive_pair_rate"])
            if (inc_eo is not None and inc_eo.get("paired_transfer") is not None)
            else None
        )
        if inc_pr is not None:
            gain_pp = round((cand_pr - inc_pr) * 100.0, 4)
            passed = gain_pp >= GATE_PAIRED_TRANSFER_MIN_GAIN_PP - eps
            detail = f"gain={gain_pp:+.2f}pp (cand={cand_pr*100:.2f}% vs inc={inc_pr*100:.2f}%)"
        else:
            gain_pp = None
            passed = False
            detail = f"incumbent baseline missing (cand={cand_pr*100:.2f}%)"
        checks.append(
            {
                "name": "paired_transfer_gain_pp",
                "passed": bool(passed),
                "candidate": round(cand_pr, 6),
                "incumbent": round(inc_pr, 6) if inc_pr is not None else None,
                "delta_pp": gain_pp,
                "threshold": f">= +{GATE_PAIRED_TRANSFER_MIN_GAIN_PP:.1f}pp",
                "detail": detail,
            }
        )

    # Gate 2: other_sink_demo01 o1 >= 5/6 (0.8333) AND o2 >= 0.85 (or >= incumbent + lower "other" FP rate)
    if cand_eo is not None and cand_eo.get("other_sink_demo01_o1") is not None:
        c_o1 = cand_eo["other_sink_demo01_o1"]
        c_o2 = cand_eo.get("other_sink_demo01_o2")
        i_o1 = inc_eo.get("other_sink_demo01_o1") if inc_eo else None
        i_o2 = inc_eo.get("other_sink_demo01_o2") if inc_eo else None

        c_o1_acc = float(c_o1["acc"])
        i_o1_acc = float(i_o1["acc"]) if i_o1 is not None else None
        o1_delta_pp = round((c_o1_acc - i_o1_acc) * 100.0, 4) if i_o1_acc is not None else None
        o1_passed = c_o1_acc >= GATE_DEMO01_O1_MIN_ACC - eps
        checks.append(
            {
                "name": "other_sink_demo01_o1_acc",
                "passed": bool(o1_passed),
                "candidate": round(c_o1_acc, 6),
                "incumbent": round(i_o1_acc, 6) if i_o1_acc is not None else None,
                "delta_pp": o1_delta_pp,
                "threshold": ">= 5/6 (0.8333)",
                "detail": (
                    f"o1_acc={c_o1_acc:.4f}, other_fp={float(c_o1.get('other_fp_rate', 0.0)):.4f}"
                ),
            }
        )

        if c_o2 is not None:
            c_o2_acc = float(c_o2["acc"])
            c_o2_fp = float(c_o2.get("other_fp_rate", 0.0))
            i_o2_acc = float(i_o2["acc"]) if i_o2 is not None else None
            i_o2_fp = float(i_o2.get("other_fp_rate", 0.0)) if i_o2 is not None else None
            o2_delta_pp = round((c_o2_acc - i_o2_acc) * 100.0, 4) if i_o2_acc is not None else None

            abs_ok = c_o2_acc >= GATE_DEMO01_O2_MIN_ACC - eps
            rel_ok = (
                i_o2_acc is not None
                and i_o2_fp is not None
                and c_o2_acc >= i_o2_acc - eps
                and c_o2_fp < i_o2_fp - eps
            )
            o2_passed = abs_ok or rel_ok
            mode = "abs>=0.85" if abs_ok else ("rel>=inc & lower_other_fp" if rel_ok else "failed")
            checks.append(
                {
                    "name": "other_sink_demo01_o2_acc",
                    "passed": bool(o2_passed),
                    "candidate": round(c_o2_acc, 6),
                    "incumbent": round(i_o2_acc, 6) if i_o2_acc is not None else None,
                    "delta_pp": o2_delta_pp,
                    "threshold": ">= 0.85 (or >= inc & lower other_fp)",
                    "detail": (
                        f"o2_acc={c_o2_acc:.4f}, other_fp={c_o2_fp:.4f}"
                        + (f" vs inc_fp={i_o2_fp:.4f}" if i_o2_fp is not None else "")
                        + f" [{mode}]"
                    ),
                }
            )

    # Gate 3: ex418_unpaid <= 0.25
    cand_418 = candidate_metrics.get("ex418")
    inc_418 = incumbent_metrics.get("ex418") if incumbent_metrics else None
    if cand_418 is not None:
        c_unpaid = float(cand_418["unpaid_p_true"])
        i_unpaid = float(inc_418["unpaid_p_true"]) if inc_418 is not None else None
        delta_pp = round((c_unpaid - i_unpaid) * 100.0, 4) if i_unpaid is not None else None
        passed = c_unpaid <= GATE_EX418_UNPAID_MAX + eps
        checks.append(
            {
                "name": "ex418_unpaid",
                "passed": bool(passed),
                "candidate": round(c_unpaid, 6),
                "incumbent": round(i_unpaid, 6) if i_unpaid is not None else None,
                "delta_pp": delta_pp,
                "threshold": f"<= {GATE_EX418_UNPAID_MAX:.2f}",
                "detail": (
                    f"unpaid={c_unpaid:.4f}, paid={float(cand_418.get('paid_p_true', 0.0)):.4f}, "
                    f"not_paid={float(cand_418.get('not_paid_p_true', 0.0)):.4f}, "
                    f"outstanding={float(cand_418.get('outstanding_p_true', 0.0)):.4f}"
                ),
            }
        )

    # Gate 4: If negation_noul present: acc >= 0.9906
    cand_neg = candidate_metrics.get("negation_noul")
    inc_neg = incumbent_metrics.get("negation_noul") if incumbent_metrics else None
    if cand_neg is not None:
        c_acc = float(cand_neg["acc"])
        i_acc = float(inc_neg["acc"]) if inc_neg is not None else None
        delta_pp = round((c_acc - i_acc) * 100.0, 4) if i_acc is not None else None
        passed = c_acc >= GATE_NEGATION_NOUL_MIN_ACC - eps
        checks.append(
            {
                "name": "negation_noul_acc",
                "passed": bool(passed),
                "candidate": round(c_acc, 6),
                "incumbent": round(i_acc, 6) if i_acc is not None else None,
                "delta_pp": delta_pp,
                "threshold": f">= {GATE_NEGATION_NOUL_MIN_ACC:.4f}",
                "detail": f"n={cand_neg.get('n', 0)}, acc={c_acc:.4f}",
            }
        )

    # Gate 5: If v11_val present: acc >= 0.858
    cand_v11 = candidate_metrics.get("v11_val")
    inc_v11 = incumbent_metrics.get("v11_val") if incumbent_metrics else None
    if cand_v11 is not None:
        c_acc = float(cand_v11["acc"])
        i_acc = float(inc_v11["acc"]) if inc_v11 is not None else None
        delta_pp = round((c_acc - i_acc) * 100.0, 4) if i_acc is not None else None
        passed = c_acc >= GATE_V11_VAL_MIN_ACC - eps
        checks.append(
            {
                "name": "v11_val_acc",
                "passed": bool(passed),
                "candidate": round(c_acc, 6),
                "incumbent": round(i_acc, 6) if i_acc is not None else None,
                "delta_pp": delta_pp,
                "threshold": f">= {GATE_V11_VAL_MIN_ACC:.3f}",
                "detail": f"n={cand_v11.get('n', 0)}, acc={c_acc:.4f}",
            }
        )

    # Gate 6: If h2_probe present: macro_acc >= incumbent_macro_acc
    cand_h2 = candidate_metrics.get("h2_probe")
    inc_h2 = incumbent_metrics.get("h2_probe") if incumbent_metrics else None
    if cand_h2 is not None:
        c_macro = float(cand_h2["macro_acc"])
        i_macro = float(inc_h2["macro_acc"]) if inc_h2 is not None else None
        if i_macro is not None:
            delta_pp = round((c_macro - i_macro) * 100.0, 4)
            passed = c_macro >= i_macro - eps
            detail = f"macro_acc={c_macro:.4f} vs inc={i_macro:.4f} ({delta_pp:+.2f}pp)"
        else:
            delta_pp = None
            passed = True
            detail = f"macro_acc={c_macro:.4f} (no incumbent H2 baseline)"
        checks.append(
            {
                "name": "h2_probe_macro_acc",
                "passed": bool(passed),
                "candidate": round(c_macro, 6),
                "incumbent": round(i_macro, 6) if i_macro is not None else None,
                "delta_pp": delta_pp,
                "threshold": ">= incumbent_macro_acc",
                "detail": detail,
            }
        )

    passed_count = sum(1 for c in checks if c["passed"])
    failed_count = len(checks) - passed_count
    verdict = "GO" if (len(checks) > 0 and failed_count == 0) else "NO-GO"

    return {
        "verdict": verdict,
        "passed_count": passed_count,
        "failed_count": failed_count,
        "total_checked": len(checks),
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# 5. Markdown Report Renderer
# ---------------------------------------------------------------------------


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100.0:.2f}%"


def _fmt_num(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}"


def _fmt_delta_pp(cand: float | None, inc: float | None) -> str:
    if cand is None or inc is None:
        return "—"
    return f"{(cand - inc) * 100.0:+.2f}pp"


def render_markdown_summary(report: Mapping[str, Any]) -> str:
    """Render a crisp GitHub-flavored Markdown release-gate scorecard."""
    lines: list[str] = []
    baseline_only = bool(report.get("baseline_only", False))
    gates = report.get("gates")
    verdict = "BASELINE_ONLY" if baseline_only else (gates["verdict"] if gates else "N/A")

    cand_label = report.get("candidate_ref") or "—"
    inc_label = report.get("incumbent_ref") or "—"
    lines.append(f"# Herb-150M v1.1.5 Release Gate Scorecard — **{verdict}**")
    lines.append("")
    lines.append(f"- **Candidate:** `{cand_label}`")
    lines.append(f"- **Incumbent:** `{inc_label}`")
    lines.append("")

    # Gate checks table
    if gates and gates.get("checks"):
        lines.append("## GO / NO-GO Gates")
        lines.append("")
        lines.append("| Gate | Candidate | Incumbent | Delta | Threshold | Status |")
        lines.append("|---|---:|---:|---:|---|---|")
        for chk in gates["checks"]:
            c_val = chk.get("candidate")
            i_val = chk.get("incumbent")
            d_pp = chk.get("delta_pp")
            if chk["name"] == "ex418_unpaid":
                c_str = _fmt_num(c_val, 4)
                i_str = _fmt_num(i_val, 4)
                d_str = f"{d_pp:+.2f}pp" if d_pp is not None else "—"
            else:
                c_str = _fmt_pct(c_val)
                i_str = _fmt_pct(i_val)
                d_str = f"{d_pp:+.2f}pp" if d_pp is not None else "—"
            status = "PASS" if chk["passed"] else "FAIL"
            lines.append(
                f"| `{chk['name']}` | {c_str} | {i_str} | {d_str} | {chk['threshold']} | **{status}** |"
            )
        lines.append("")

    cand = report.get("candidate") or {}
    inc = report.get("incumbent") or {}
    primary = inc if baseline_only else cand
    comp = None if baseline_only else inc

    # Suite 1: entity_other_v1
    p_eo = primary.get("entity_other")
    c_eo = comp.get("entity_other") if comp else None
    if p_eo:
        lines.append("## Suite 1: `entity_other_v1` Sealed Eval")
        lines.append("")
        lines.append(
            "| Workflow | N | Acc | Inc Acc | Δ Acc | NLL | Brier | Other-FP | Inc Other-FP | Decisive Pair | Inc Decisive Pair |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        by_wf = p_eo.get("by_workflow", {})
        c_by_wf = (c_eo or {}).get("by_workflow", {})
        for wf in sorted(by_wf.keys()):
            m = by_wf[wf]
            im = c_by_wf.get(wf)
            dp_c = m.get("decisive_pair_rate")
            dp_i = im.get("decisive_pair_rate") if im else None
            lines.append(
                f"| `{wf}` | {m['n']} | {_fmt_pct(m['acc'])} | "
                f"{_fmt_pct(im['acc']) if im else '—'} | "
                f"{_fmt_delta_pp(m['acc'], im['acc']) if im else '—'} | "
                f"{_fmt_num(m['nll'])} | {_fmt_num(m['brier'])} | "
                f"{_fmt_pct(m['other_fp_rate'])} | "
                f"{_fmt_pct(im['other_fp_rate']) if im else '—'} | "
                f"{_fmt_pct(dp_c)} | {_fmt_pct(dp_i)} |"
            )
        # Paired transfer summary row
        pt = p_eo.get("paired_transfer")
        c_pt = (c_eo or {}).get("paired_transfer")
        if pt and pt.get("decisive_pairs_total", 0) > 0:
            lines.append(
                f"| **paired_transfer (combined)** | {pt['decisive_pairs_total']} pairs | — | — | "
                f"{_fmt_delta_pp(pt['decisive_pair_rate'], c_pt['decisive_pair_rate']) if c_pt else '—'} | "
                f"— | — | — | — | **{_fmt_pct(pt['decisive_pair_rate'])}** | "
                f"{_fmt_pct(c_pt['decisive_pair_rate']) if c_pt else '—'} |"
            )
        # Demo01 o1 vs o2 rows
        d_o1 = p_eo.get("other_sink_demo01_o1")
        d_o2 = p_eo.get("other_sink_demo01_o2")
        cd_o1 = (c_eo or {}).get("other_sink_demo01_o1")
        cd_o2 = (c_eo or {}).get("other_sink_demo01_o2")
        if d_o1 and d_o2:
            lines.append("")
            lines.append("### `other_sink_demo01_sealed` (`orders=1` vs `orders=2`)")
            lines.append("")
            lines.append("| Orders | N | Acc | Inc Acc | Δ Acc | Other-FP | Inc Other-FP | NLL | Brier |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for tag, dm, idm in (("o1", d_o1, cd_o1), ("o2", d_o2, cd_o2)):
                lines.append(
                    f"| `{tag}` | {dm['n']} | {_fmt_pct(dm['acc'])} | "
                    f"{_fmt_pct(idm['acc']) if idm else '—'} | "
                    f"{_fmt_delta_pp(dm['acc'], idm['acc']) if idm else '—'} | "
                    f"{_fmt_pct(dm['other_fp_rate'])} | "
                    f"{_fmt_pct(idm['other_fp_rate']) if idm else '—'} | "
                    f"{_fmt_num(dm['nll'])} | {_fmt_num(dm['brier'])} |"
                )
        lines.append("")

    # Suite 2: ex418
    p_418 = primary.get("ex418")
    c_418 = comp.get("ex418") if comp else None
    if p_418:
        lines.append("## Suite 2: `ex418` 4-Phrasing Negation Check")
        lines.append("")
        lines.append("| Phrasing | Expected | P(true) | Inc P(true) |")
        lines.append("|---|---|---:|---:|")
        for key, exp_true in EX418_EXPECTED_TRUE.items():
            field = f"{key}_p_true"
            lines.append(
                f"| `{key}` | `{str(exp_true).lower()}` | {_fmt_num(p_418.get(field))} | "
                f"{_fmt_num(c_418.get(field)) if c_418 else '—'} |"
            )
        lines.append("")

    # Suite 3: H2 Knowledge/Code/Causal Holdout
    p_h2 = primary.get("h2_probe")
    c_h2 = comp.get("h2_probe") if comp else None
    if p_h2:
        lines.append(
            f"## Suite 3: Disjoint H2 Holdout Probe (`seed={p_h2.get('seed')}`, `per_file={p_h2.get('per_file')}`)"
        )
        lines.append("")
        lines.append("| Split | N | Acc | Inc Acc | Δ Acc | NLL | Brier |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        p_files = p_h2.get("by_file", {})
        c_files = (c_h2 or {}).get("by_file", {})
        for label in sorted(p_files.keys()):
            fm = p_files[label]
            ifm = c_files.get(label)
            lines.append(
                f"| `{label}` | {fm['n']} | {_fmt_pct(fm['acc'])} | "
                f"{_fmt_pct(ifm['acc']) if ifm else '—'} | "
                f"{_fmt_delta_pp(fm['acc'], ifm['acc']) if ifm else '—'} | "
                f"{_fmt_num(fm['nll'])} | {_fmt_num(fm['brier'])} |"
            )
        lines.append(
            f"| **macro** | {p_h2.get('total_n', 0)} | **{_fmt_pct(p_h2['macro_acc'])}** | "
            f"{_fmt_pct(c_h2['macro_acc']) if c_h2 else '—'} | "
            f"{_fmt_delta_pp(p_h2['macro_acc'], c_h2['macro_acc']) if c_h2 else '—'} | "
            f"{_fmt_num(p_h2['macro_nll'])} | {_fmt_num(p_h2['macro_brier'])} |"
        )
        lines.append("")

    # Suite 4: Optional general regression guardrails
    opt_entries = []
    for key, label in (("v11_val", "v11_val"), ("negation_noul", "negation_noul")):
        pm = primary.get(key)
        im = comp.get(key) if comp else None
        if pm:
            opt_entries.append((label, pm, im))
    if opt_entries:
        lines.append("## Suite 4: General Regression Guardrails")
        lines.append("")
        lines.append("| Dataset | N | Acc | Inc Acc | Δ Acc | NLL | Brier |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for label, pm, im in opt_entries:
            lines.append(
                f"| `{label}` | {pm['n']} | {_fmt_pct(pm['acc'])} | "
                f"{_fmt_pct(im['acc']) if im else '—'} | "
                f"{_fmt_delta_pp(pm['acc'], im['acc']) if im else '—'} | "
                f"{_fmt_num(pm['nll'])} | {_fmt_num(pm['brier'])} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Independent GO/NO-GO release-gate grading harness for Herb-150M v1.1.5 candidates."
    )
    ap.add_argument(
        "--candidate",
        type=str,
        default=None,
        help="Path or HF repo ref for candidate model (required unless --baseline-only).",
    )
    ap.add_argument("--candidate-rev", type=str, default=None, help="Optional HF revision for candidate.")
    ap.add_argument(
        "--incumbent",
        type=str,
        default=DEFAULT_INCUMBENT_REF,
        help=f"Path or HF repo ref for incumbent model (default: {DEFAULT_INCUMBENT_REF}).",
    )
    ap.add_argument(
        "--incumbent-rev",
        type=str,
        default=DEFAULT_INCUMBENT_REV,
        help=f"HF revision for incumbent model (default: {DEFAULT_INCUMBENT_REV}).",
    )
    ap.add_argument(
        "--incumbent-json",
        type=Path,
        default=None,
        help="Optional cached JSON report from a prior --baseline-only run to avoid re-running incumbent.",
    )
    ap.add_argument(
        "--entity-other-sealed",
        type=Path,
        default=Path(DEFAULT_ENTITY_OTHER_SEALED).expanduser(),
        help="Path to entity_other_v1/eval_sealed.jsonl.",
    )
    ap.add_argument(
        "--stage3-ready-dir",
        type=Path,
        default=Path(DEFAULT_STAGE3_READY_DIR).expanduser(),
        help="Directory containing stage3_ready H2 parquet files.",
    )
    ap.add_argument("--h2-holdout-seed", type=int, default=9115, help="Deterministic H2 holdout shuffle seed.")
    ap.add_argument("--h2-holdout-per-file", type=int, default=300, help="Holdout rows per H2 parquet file.")
    ap.add_argument(
        "--h2-files",
        type=str,
        default=DEFAULT_H2_FILES,
        help="Comma-separated list of H2 stage3_ready parquet filenames.",
    )
    ap.add_argument("--skip-h2", action="store_true", help="Skip Suite 3 (H2 Knowledge/Code/Causal holdout).")
    ap.add_argument("--v11-val", type=Path, default=None, help="Optional v11_val parquet/jsonl path.")
    ap.add_argument("--negation-noul", type=Path, default=None, help="Optional negation_noul parquet/jsonl path.")
    ap.add_argument("--baseline-only", action="store_true", help="Grade incumbent baseline only.")
    ap.add_argument("--batch-size", type=int, default=64, help="Inference batch size for decide_batch.")
    ap.add_argument("--device", type=str, default="cuda", help="Torch device (default: cuda).")
    ap.add_argument("--out", type=Path, default=None, help="Optional output JSON report path.")
    ap.add_argument("--markdown-out", type=Path, default=None, help="Optional output Markdown summary path.")
    return ap


def _format_ref(ref: str | None, rev: str | None) -> str | None:
    if not ref:
        return None
    return f"{ref}@{rev}" if rev else ref


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if not args.baseline_only and not args.candidate:
        ap.error("--candidate is required unless --baseline-only is specified")

    t0 = time.perf_counter()
    entity_other_path = args.entity_other_sealed.expanduser() if args.entity_other_sealed else None
    stage3_dir = args.stage3_ready_dir.expanduser() if args.stage3_ready_dir else None
    v11_val_path = args.v11_val.expanduser() if args.v11_val else None
    negation_path = args.negation_noul.expanduser() if args.negation_noul else None
    h2_files = [f.strip() for f in args.h2_files.split(",") if f.strip()]

    entity_other_rows: list[ParsedQuestionRow] | None = None
    if entity_other_path and entity_other_path.exists():
        entity_other_rows = load_jsonl_rows(entity_other_path)
        print(f"[grade_v115] loaded {len(entity_other_rows)} rows from {entity_other_path}", flush=True)
    else:
        print(f"[grade_v115] WARNING: entity_other_sealed not found at {entity_other_path}", flush=True)

    incumbent_metrics: dict[str, Any] | None = None
    candidate_metrics: dict[str, Any] | None = None

    # 1. Incumbent (from cache JSON or live model evaluation)
    if args.incumbent_json is not None and not args.baseline_only:
        cached = json.loads(args.incumbent_json.expanduser().read_text(encoding="utf-8"))
        incumbent_metrics = cached.get("incumbent", cached)
        print(f"[grade_v115] loaded cached incumbent metrics from {args.incumbent_json}", flush=True)
    else:
        inc_ref = _format_ref(args.incumbent, args.incumbent_rev)
        print(f"[grade_v115] loading incumbent {inc_ref} on {args.device} ...", flush=True)
        inc_model = load_herb_model(args.incumbent, revision=args.incumbent_rev, device=args.device)
        incumbent_metrics = grade_single_model(
            inc_model,
            entity_other_rows=entity_other_rows,
            stage3_ready_dir=stage3_dir,
            h2_files=h2_files,
            h2_holdout_seed=args.h2_holdout_seed,
            h2_holdout_per_file=args.h2_holdout_per_file,
            skip_h2=args.skip_h2,
            v11_val_path=v11_val_path,
            negation_noul_path=negation_path,
            batch_size=args.batch_size,
        )
        unload_herb_model(inc_model)

    # 2. Candidate (unless --baseline-only)
    gates: dict[str, Any] | None = None
    if not args.baseline_only:
        cand_ref = _format_ref(args.candidate, args.candidate_rev)
        print(f"[grade_v115] loading candidate {cand_ref} on {args.device} ...", flush=True)
        cand_model = load_herb_model(args.candidate, revision=args.candidate_rev, device=args.device)
        candidate_metrics = grade_single_model(
            cand_model,
            entity_other_rows=entity_other_rows,
            stage3_ready_dir=stage3_dir,
            h2_files=h2_files,
            h2_holdout_seed=args.h2_holdout_seed,
            h2_holdout_per_file=args.h2_holdout_per_file,
            skip_h2=args.skip_h2,
            v11_val_path=v11_val_path,
            negation_noul_path=negation_path,
            batch_size=args.batch_size,
        )
        unload_herb_model(cand_model)
        gates = evaluate_v115_gates(candidate_metrics, incumbent_metrics)

    report: dict[str, Any] = {
        "schema_version": "v115_release_gate_v1",
        "baseline_only": bool(args.baseline_only),
        "candidate_ref": _format_ref(args.candidate, args.candidate_rev),
        "incumbent_ref": _format_ref(args.incumbent, args.incumbent_rev),
        "config": {
            "entity_other_sealed": str(entity_other_path) if entity_other_path else None,
            "stage3_ready_dir": str(stage3_dir) if stage3_dir else None,
            "h2_holdout_seed": args.h2_holdout_seed,
            "h2_holdout_per_file": args.h2_holdout_per_file,
            "h2_files": h2_files,
            "skip_h2": bool(args.skip_h2),
            "v11_val": str(v11_val_path) if v11_val_path else None,
            "negation_noul": str(negation_path) if negation_path else None,
            "batch_size": args.batch_size,
            "device": args.device,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "incumbent": incumbent_metrics,
        "candidate": candidate_metrics,
        "gates": gates,
    }

    md = render_markdown_summary(report)
    print("\n" + md, flush=True)

    if args.out is not None:
        out_path = args.out.expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[grade_v115] wrote JSON report -> {out_path}", flush=True)

    if args.markdown_out is not None:
        md_path = args.markdown_out.expanduser()
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")
        print(f"[grade_v115] wrote Markdown summary -> {md_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
