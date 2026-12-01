#!/usr/bin/env python3
"""Pod 4A Commercial-Clean Reasoning v2 Pack Builder (`#916` / `#944` / `#953`).

Builds and firewall-certifies `commercial_clean_reasoning_v2.parquet` (`60k–100k`,
default `80,000` `stage_decision_v1` rows; strictly `Apache-2.0`/`MIT`/`CC-BY-4.0`
/`synthetic-internal`) targeting the 5 weak Decision Index 0.3 slices:
  1. `ragtruth_long_ctx_noul` (16%): `jakobsnel/RAGTruth_Xtended` (`split=="train"`
     only, MIT), `router-signal-suite/ragtruth` (`train.jsonl`, MIT), + long-ctx
     `build_grounded_noul_pair` contrasts (`50/50` true/false `noul`).
  2. `causal_dag` (22%): programmatic Bayes-Ball/backdoor/do(X)/counterfactuals +
     optional `Cloudflare/clairic-flash` NL causal items.
  3. `python_exec_trace` (22%): safe sandbox-executed Python trace rows +
     `google-research-datasets/mbpp` (`full/train`, CC-BY-4.0) traced calls.
  4. `sci_clinical_nli` (22%): `qiaojin/PubMedQA` (`pqa_artificial/train`, MIT),
     `router-signal-suite` `nf-cats` / `open-question-type` (`train.jsonl`), +
     `generate_sci_clinical_nli_rows` + `build_grounded_noul_pair`.
  5. `irony_sarcasm` (18%): `generate_irony_sarcasm_rows` + optional
     `Cloudflare/clairic-flash` irony/sarcasm items.

Enforces fail-closed `eval_firewall_v1.json`, `SixGramFirewall(n=6)` across
`state` inner leaves, `questions`, AND `options` against `fixed-1k` + all 7
`eval_cal/*.parquet`, zero-mass gold quarantine, exact deduplication, and
balanced `25–35%` `noul` (`50/50 ± 2%` true/false).
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (_SRC_ROOT, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_commercial_clean_broad_qa_pack import (  # noqa: E402
    DEFAULT_EVAL_CAL_DIR,
    DEFAULT_FIREWALL_PATH,
    DEFAULT_FIXED1K_PATH,
    OUTPUT_COLUMNS,
    SourceSpec,
    _convert_router_slice_row,
    _iter_records_from_file,
    _make_stage_row,
    _resolve_source_file,
    assert_commercial_clean_license,
    build_eval_six_gram_firewall,
    convert_pubmedqa_row,
    load_fail_closed_firewall,
)
from testforge.data.firewall import SixGramFirewall  # noqa: E402
from testforge.data.from_scratch_mix import _row_has_zero_mass_or_incomplete_gold  # noqa: E402
from testforge.data.master_pack import (  # noqa: E402
    MASTER_SCHEMA_VERSION,
    PROTECTED_REPLAY_FLOORS,
    adapt_row_to_canonical,
)
from testforge.data.reasoning_synth_v2 import (  # noqa: E402
    DOMAIN_BUCKETS,
    build_grounded_noul_pair,
    convert_clairic_reasoning_record,
    generate_causal_dag_rows,
    generate_irony_sarcasm_rows,
    generate_python_trace_rows,
    generate_sci_clinical_nli_rows,
    trace_python_function_call,
)
from testforge.eval.eval_firewall import (  # noqa: E402
    EvalFirewallIndex,
    audit_training_rows,
    classify_license_tier,
    file_sha256,
    text_fingerprint,
)

DEFAULT_TARGET_ROWS = 80_000
MIN_TARGET_ROWS = 60_000
MAX_TARGET_ROWS = 100_000
DEFAULT_SEED = 20261201

# Target domain shares & noul fractions yielding ~29.3% total noul (centered in 25-35%) at 50/50 balance
BUCKET_ALLOCATION: dict[str, tuple[float, float]] = {
    # domain_bucket: (total_share, noul_frac_within_bucket)
    "ragtruth_long_ctx_noul": (0.16, 1.00),
    "causal_dag": (0.22, 0.14),
    "python_exec_trace": (0.22, 0.14),
    "sci_clinical_nli": (0.22, 0.16),
    "irony_sarcasm": (0.18, 0.20),
}

_MBPP_ASSERT_RE = re.compile(r"^\s*assert\s+([A-Za-z_][A-Za-z0-9_]*\([^;]+\))\s*==\s*(.+?)\s*$")

ROUTER_REASONING_SLICES: tuple[tuple[str, str, str, str], ...] = (
    ("text/ragtruth/hallucination/train.jsonl", "hallucination", "MIT", "ragtruth_long_ctx_noul"),
    ("text/nf-cats/fact_check/train.jsonl", "fact_check", "MIT", "sci_clinical_nli"),
    ("text/open-question-type/fact_check/train.jsonl", "fact_check", "CC-BY-4.0", "sci_clinical_nli"),
)


def extract_all_row_text_fragments(row: Mapping[str, Any]) -> list[str]:
    """Extract state (plus JSON leaves), question instructions, AND option strings."""
    frags: list[str] = []

    def _collect(val: Any) -> None:
        if isinstance(val, str):
            s = val.strip()
            if s:
                frags.append(s)
                if s.startswith("{") or s.startswith("["):
                    try:
                        _collect(json.loads(s))
                    except Exception:
                        pass
        elif isinstance(val, Mapping):
            for v in val.values():
                _collect(v)
        elif isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray)):
            for v in val:
                _collect(v)

    for key in ("state", "questions", "options", "question", "instructions", "prompt"):
        if key in row and row[key] is not None:
            if isinstance(row[key], str) and row[key].strip():
                frags.append(row[key].strip())
            _collect(row[key])
    return frags


def _extract_noul_is_true(row: Mapping[str, Any]) -> bool | None:
    """Return True/False for `noul` rows, or None for non-`noul` rows."""
    if str(row.get("task_type") or "").lower() != "noul":
        return None
    raw_gold = row.get("gold")
    if isinstance(raw_gold, str):
        try:
            raw_gold = json.loads(raw_gold)
        except Exception:
            return None
    if not isinstance(raw_gold, Mapping):
        return None
    g0 = raw_gold.get("q0") if isinstance(raw_gold.get("q0"), Mapping) else raw_gold
    probs = g0.get("probabilities") if isinstance(g0, Mapping) else None
    if isinstance(probs, Mapping):
        p_t = float(probs.get("true", 0.0))
        p_f = float(probs.get("false", 0.0))
        return p_t >= p_f
    val = g0.get("noul") if isinstance(g0, Mapping) else None
    if val is not None:
        return float(val) >= 0.5
    return None


def _validate_admit_reasoning_row(
    row: Mapping[str, Any],
    *,
    fw_idx: EvalFirewallIndex,
    six_fw: SixGramFirewall,
    seen_hashes: set[str],
    seen_ids: set[str],
    drop_stats: Counter[str],
) -> dict[str, Any] | None:
    """Fail-closed per-row check across license, zero-mass, `eval_firewall_v1`, `SixGramFirewall`, and dedup."""
    try:
        assert_commercial_clean_license(str(row.get("license") or ""))
    except ValueError:
        drop_stats["blocked_license"] += 1
        return None

    if _row_has_zero_mass_or_incomplete_gold(row):
        drop_stats["zero_mass_or_incomplete"] += 1
        return None

    try:
        canon = adapt_row_to_canonical(row, schema_adapter="stage_decision_v1")
    except Exception:
        drop_stats["adapt_error"] += 1
        return None

    tt = str(canon.get("task_type") or "").lower()
    if tt not in ("choice", "noul", "score"):
        drop_stats["invalid_task_type"] += 1
        return None

    opts = canon.get("options")
    if not isinstance(opts, (Mapping, Sequence)) or isinstance(opts, (str, bytes)) or len(opts) < 2:
        drop_stats["lt_2_options"] += 1
        return None

    fw_res = audit_training_rows([row], fw_idx, required_license_tier="commercial_clean")
    if int(fw_res["total_violations"]) > 0:
        drop_stats["eval_firewall_collision"] += 1
        return None

    for frag in extract_all_row_text_fragments(row):
        fp = text_fingerprint(frag)
        if fp and fp in fw_idx.text_hashes:
            drop_stats["eval_firewall_collision"] += 1
            return None
        hit, _ = six_fw.check_contaminated(frag, dedup_train=False)
        if hit:
            drop_stats["six_gram_collision"] += 1
            return None

    rid = str(row.get("id") or "")
    state_s = str(row.get("state") or "")
    q_s = str(row.get("questions") or "")
    dedup_h = hashlib.blake2b(f"{state_s}||{q_s}".encode("utf-8"), digest_size=16).hexdigest()
    if dedup_h in seen_hashes or (rid and rid in seen_ids):
        drop_stats["exact_duplicate"] += 1
        return None
    seen_hashes.add(dedup_h)
    if rid:
        seen_ids.add(rid)

    out = dict(row)
    out.setdefault("teacher_probs", None)
    out.setdefault("teacher_logits", None)
    out["license_tier"] = "commercial_clean"
    out["split"] = "train"
    return out


def _load_ragtruth_xtended_rows(
    *,
    local_fixtures_dir: Path | None,
    rng: random.Random,
    max_rows: int,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]], int]:
    """Load strictly `split == 'train'` rows from `jakobsnel/RAGTruth_Xtended` (`MIT`).

    Returns `(noul_rows, grounded_passages_for_contrast, dropped_non_train)`.
    """
    src_path = _resolve_source_file(
        "jakobsnel/RAGTruth_Xtended",
        "RAGTruth/source_info.jsonl",
        local_fixtures_dir=local_fixtures_dir,
    )
    resp_path = _resolve_source_file(
        "jakobsnel/RAGTruth_Xtended",
        "RAGTruth/response.jsonl",
        local_fixtures_dir=local_fixtures_dir,
    )

    sources_by_id: dict[str, dict[str, Any]] = {}
    for rec in _iter_records_from_file(src_path):
        sources_by_id[str(rec.get("source_id") or "")] = rec

    out_rows: list[dict[str, Any]] = []
    grounded_pool: list[tuple[str, str, str]] = []
    dropped_non_train = 0

    for idx, resp in enumerate(_iter_records_from_file(resp_path)):
        if str(resp.get("split") or "").strip().lower() != "train":
            dropped_non_train += 1
            continue
        src_id = str(resp.get("source_id") or "")
        src_rec = sources_by_id.get(src_id)
        if not src_rec:
            continue

        task_type = str(src_rec.get("task_type") or "")
        raw_info = src_rec.get("source_info")
        if task_type == "QA" and isinstance(raw_info, Mapping):
            context_txt = str(raw_info.get("passages") or "").strip()
            prompt_q = str(raw_info.get("question") or "").strip()
        elif task_type == "QA" and isinstance(raw_info, str):
            context_txt = raw_info.strip()
            prompt_q = ""
        elif task_type == "Summary" and isinstance(raw_info, str):
            context_txt = raw_info.strip()
            prompt_q = ""
        elif task_type == "Data2Text" and raw_info is not None:
            context_txt = json.dumps(raw_info, ensure_ascii=False) if isinstance(raw_info, Mapping) else str(raw_info)
            prompt_q = ""
        else:
            continue

        resp_txt = str(resp.get("response") or "").strip()
        if len(context_txt) < 40 or not resp_txt:
            continue

        labels = resp.get("labels") or []
        is_hallucinated = bool(labels)
        state_obj: dict[str, Any] = {"source_context": context_txt, "assistant_response": resp_txt}
        if prompt_q:
            state_obj["user_question"] = prompt_q

        out_rows.append(
            _make_stage_row(
                row_id=f"cc_r2_ragtruth_{src_id}_{idx:06d}",
                source_family="ragtruth_xtended",
                source="jakobsnel/RAGTruth_Xtended",
                workflow=f"ragtruth_{task_type.lower()}_noul",
                state=state_obj,
                q_type="noul",
                instructions="Does the assistant response contain any hallucination or unsupported claim relative to the source context?",
                criteria={
                    "false": "No, the assistant response is fully grounded in the source context.",
                    "true": "Yes, the assistant response contains at least one hallucination or unsupported claim.",
                },
                probs={"false": 0.0 if is_hallucinated else 1.0, "true": 1.0 if is_hallucinated else 0.0},
                gold_choice=1.0 if is_hallucinated else 0.0,
                license_str="MIT",
                domain_bucket="ragtruth_long_ctx_noul",
            )
        )
        if not is_hallucinated:
            grounded_pool.append((src_id, context_txt, resp_txt))

    rng.shuffle(out_rows)
    if len(out_rows) > max_rows * 2:
        out_rows = out_rows[: max_rows * 2]
    return out_rows, grounded_pool, dropped_non_train


def _mbpp_distractors(expected_str: str) -> list[str]:
    """Generate 3 deterministic plausible Python repr distractors for `mbpp` values."""
    s = expected_str.strip()
    out: list[str] = []
    try:
        import ast

        val = ast.literal_eval(s)
        if isinstance(val, bool):
            return ["False" if val else "True", "None", "0"]
        if isinstance(val, int):
            cands = [repr(val + 1), repr(val - 1), repr(val * 2 if val != 0 else 2), repr(val + 3)]
            return [c for c in cands if c != s][:3]
        if isinstance(val, float):
            cands = [repr(round(val + 1.0, 4)), repr(round(val - 0.5, 4)), repr(round(val * 2.0, 4))]
            return [c for c in cands if c != s][:3]
        if isinstance(val, list):
            cands = [
                repr(list(reversed(val)) if len(val) > 1 else [*val, 0]),
                repr(val[:-1] if val else [0]),
                repr([*val, val[0]] if val else [1]),
            ]
            for c in cands:
                if c != s and c not in out:
                    out.append(c)
        elif isinstance(val, tuple):
            cands = [
                repr(tuple(reversed(val)) if len(val) > 1 else (*val, 0)),
                repr(val[:-1] if val else (0,)),
                repr((*val, 1)),
            ]
            for c in cands:
                if c != s and c not in out:
                    out.append(c)
        elif isinstance(val, str):
            cands = [repr(val[::-1] if len(val) > 1 else val + "_"), repr(val.upper()), repr(val + "!")]
            for c in cands:
                if c != s and c not in out:
                    out.append(c)
    except Exception:
        pass
    for fallback in ("None", "[]", "0", "True"):
        if len(out) >= 3:
            break
        if fallback != s and fallback not in out:
            out.append(fallback)
    return out[:3]


def _load_mbpp_trace_rows(
    *,
    local_fixtures_dir: Path | None,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Trace runnable `google-research-datasets/mbpp` `full/train` tasks safely (`CC-BY-4.0`)."""
    fpath = _resolve_source_file(
        "google-research-datasets/mbpp",
        "full/train-00000-of-00001.parquet",
        local_fixtures_dir=local_fixtures_dir,
    )
    rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(_iter_records_from_file(fpath)):
        code = str(rec.get("code") or "").strip()
        tests = rec.get("test_list") or ()
        task_id = rec.get("task_id") or idx
        if not code or not tests:
            continue
        for t_idx, test_stmt in enumerate(tests):
            m = _MBPP_ASSERT_RE.match(str(test_stmt))
            if not m:
                continue
            call_expr, expected_s = m.group(1).strip(), m.group(2).strip()
            distractors = _mbpp_distractors(expected_s)
            as_noul = ((idx + t_idx) % 3) == 0
            want_true = ((idx + t_idx) % 2) == 0
            traced = trace_python_function_call(
                code,
                call_expr,
                distractor_reprs=distractors,
                row_id=f"cc_r2_mbpp_{task_id}_{t_idx}",
                source="google-research-datasets/mbpp",
                workflow="mbpp_python_trace",
                license_str="CC-BY-4.0",
                as_noul=as_noul,
                want_true=want_true,
                rng=rng,
            )
            if traced is not None:
                rows.append(traced)
    return rows


def _select_balanced_bucket_rows(
    candidates: Sequence[Mapping[str, Any]],
    *,
    bucket_target: int,
    noul_target: int,
    fw_idx: EvalFirewallIndex,
    six_fw: SixGramFirewall,
    seen_hashes: set[str],
    seen_ids: set[str],
    drop_stats: Counter[str],
    rng: random.Random,
    preserve_order: bool = False,
) -> list[dict[str, Any]]:
    """Filter candidates through firewall and select balanced `50/50` `noul` + `choice` rows."""
    noul_true: list[dict[str, Any]] = []
    noul_false: list[dict[str, Any]] = []
    non_noul: list[dict[str, Any]] = []

    pool = list(candidates)
    if not preserve_order:
        rng.shuffle(pool)
    half_noul = noul_target // 2
    actual_noul_target = 2 * half_noul
    choice_target = max(0, bucket_target - actual_noul_target)

    for raw in pool:
        if len(noul_true) >= half_noul + 1 and len(noul_false) >= half_noul + 1 and len(non_noul) >= choice_target:
            break
        admitted = _validate_admit_reasoning_row(
            raw,
            fw_idx=fw_idx,
            six_fw=six_fw,
            seen_hashes=seen_hashes,
            seen_ids=seen_ids,
            drop_stats=drop_stats,
        )
        if admitted is None:
            continue
        is_t = _extract_noul_is_true(admitted)
        if is_t is True:
            noul_true.append(admitted)
        elif is_t is False:
            noul_false.append(admitted)
        else:
            non_noul.append(admitted)

    # Enforce strict 50/50 noul pairing inside this bucket
    n_pair = min(len(noul_true), len(noul_false), half_noul if noul_target > 0 else 0)
    selected = noul_true[:n_pair] + noul_false[:n_pair]

    rem_needed = max(0, bucket_target - len(selected))
    selected.extend(non_noul[:rem_needed])
    if len(selected) < bucket_target:
        # If non_noul was smaller than choice_target (e.g. small fixture tests), add balanced noul pairs
        extra_pair = min(len(noul_true) - n_pair, len(noul_false) - n_pair, (bucket_target - len(selected)) // 2)
        if extra_pair > 0:
            selected.extend(noul_true[n_pair : n_pair + extra_pair])
            selected.extend(noul_false[n_pair : n_pair + extra_pair])
    return selected[:bucket_target]


def build_commercial_clean_reasoning_v2_pack(
    *,
    out_dir: Path,
    firewall_path: Path,
    target_rows: int = DEFAULT_TARGET_ROWS,
    seed: int = DEFAULT_SEED,
    fixed1k_path: Path | None = DEFAULT_FIXED1K_PATH,
    eval_cal_dir: Path | None = DEFAULT_EVAL_CAL_DIR,
    extra_eval_paths: Sequence[Path] = (),
    local_fixtures_dir: Path | None = None,
    clairic_jsonl: Path | None = None,
    bucket_root: Path | None = None,
) -> dict[str, Any]:
    """Build, firewall-filter, balance, and write `commercial_clean_reasoning_v2.parquet` + receipts."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    fw_idx, fw_sha = load_fail_closed_firewall(firewall_path)
    six_fw, six_seed_counts = build_eval_six_gram_firewall(
        fixed1k_path=fixed1k_path,
        eval_cal_dir=eval_cal_dir,
        extra_eval_paths=extra_eval_paths,
    )
    # Also seed 6-grams from list-valued questions/options/state dicts if present in eval files.
    from build_commercial_clean_broad_qa_pack import EVAL_CAL_SEED_FILES

    seed_paths: list[Path] = []
    if fixed1k_path is not None and Path(fixed1k_path).expanduser().is_file():
        seed_paths.append(Path(fixed1k_path).expanduser())
    if eval_cal_dir is not None:
        ec_dir = Path(eval_cal_dir).expanduser()
        seed_paths.extend(ec_dir / f for f in EVAL_CAL_SEED_FILES if (ec_dir / f).is_file())
    seed_paths.extend(Path(p).expanduser() for p in extra_eval_paths if Path(p).expanduser().is_file())
    for sp in seed_paths:
        for obj in _iter_records_from_file(sp):
            for frag in extract_all_row_text_fragments(obj):
                if len(frag.split()) >= 6:
                    six_fw.add_protected(frag)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(seed))
    seen_hashes: set[str] = set()
    seen_ids: set[str] = set()
    drop_stats: Counter[str] = Counter()

    # Optional Clairic Apache-2.0 teacher records grouped by domain_bucket
    clairic_by_bucket: dict[str, list[dict[str, Any]]] = {b: [] for b in DOMAIN_BUCKETS}
    if clairic_jsonl is not None and Path(clairic_jsonl).expanduser().is_file():
        c_path = Path(clairic_jsonl).expanduser()
        for idx, obj in enumerate(_iter_records_from_file(c_path)):
            conv = convert_clairic_reasoning_record(obj, idx=idx)
            if conv is None:
                lic = str(obj.get("license") or "Apache-2.0")
                if classify_license_tier(lic) != "commercial_clean":
                    drop_stats["blocked_license"] += 1
                continue
            clairic_by_bucket[str(conv["domain_bucket"])].append(conv)

    # Load permissive HF datasets (respecting local_fixtures_dir fallback)
    ragtruth_rows: list[dict[str, Any]] = []
    ragtruth_grounded: list[tuple[str, str, str]] = []
    try:
        ragtruth_rows, ragtruth_grounded, dropped_non_train = _load_ragtruth_xtended_rows(
            local_fixtures_dir=local_fixtures_dir,
            rng=rng,
            max_rows=int(round(target_rows * BUCKET_ALLOCATION["ragtruth_long_ctx_noul"][0])),
        )
        drop_stats["non_train_split_excluded"] += dropped_non_train
    except FileNotFoundError:
        if local_fixtures_dir is None:
            raise

    router_by_bucket: dict[str, list[dict[str, Any]]] = {b: [] for b in DOMAIN_BUCKETS}
    for r_file, signal, lic, dbucket in ROUTER_REASONING_SLICES:
        assert_commercial_clean_license(lic)
        try:
            fpath = _resolve_source_file("vllm-sr/router-signal-suite", r_file, local_fixtures_dir=local_fixtures_dir)
        except FileNotFoundError:
            if local_fixtures_dir is not None:
                continue
            raise
        for idx, raw in enumerate(_iter_records_from_file(fpath)):
            conv = _convert_router_slice_row(raw, signal=signal, license_str=lic, domain_bucket=dbucket, idx=idx)
            if conv is not None:
                router_by_bucket[dbucket].append(conv)

    pubmedqa_rows: list[dict[str, Any]] = []
    pubmedqa_contrast: list[dict[str, Any]] = []
    try:
        pqa_path = _resolve_source_file(
            "qiaojin/PubMedQA",
            "pqa_artificial/train-00000-of-00001.parquet",
            local_fixtures_dir=local_fixtures_dir,
        )
        pqa_spec = SourceSpec(
            name="pubmedqa_artificial",
            repo_id="qiaojin/PubMedQA",
            repo_file="pqa_artificial/train-00000-of-00001.parquet",
            license="MIT",
            target_share=0.20,
            domain_bucket="sci_clinical_nli",
        )
        for idx, raw in enumerate(_iter_records_from_file(pqa_path)):
            conv = convert_pubmedqa_row(raw, idx, pqa_spec, rng)
            if conv is not None:
                pubmedqa_rows.append(conv)
            ctx_obj = raw.get("context") or {}
            ctxs = ctx_obj.get("contexts") if isinstance(ctx_obj, Mapping) else ctx_obj
            passage = " ".join(str(x).strip() for x in (ctxs or ())) if isinstance(ctxs, Sequence) and not isinstance(ctxs, (str, bytes)) else ""
            long_ans = str(raw.get("long_answer") or "").strip()
            if passage and long_ans and len(pubmedqa_contrast) < max(400, target_rows // 4):
                pair = build_grounded_noul_pair(
                    doc_id=f"pqa_{raw.get('pubid') or idx}",
                    passage=passage,
                    grounded_claim=long_ans,
                    source="qiaojin/PubMedQA",
                    license_str="MIT",
                    domain_bucket="sci_clinical_nli",
                    rng=rng,
                    emit_true=(idx % 2 == 0),
                )
                if pair is not None:
                    pubmedqa_contrast.append(pair)
            if len(pubmedqa_rows) >= max(2000, int(target_rows * 0.50)):
                break
    except FileNotFoundError:
        if local_fixtures_dir is None:
            raise

    mbpp_rows: list[dict[str, Any]] = []
    try:
        mbpp_rows = _load_mbpp_trace_rows(local_fixtures_dir=local_fixtures_dir, rng=rng)
    except FileNotFoundError:
        if local_fixtures_dir is None:
            raise

    # Assemble candidate pools per domain bucket: shuffle Clairic + real HF priority tier FIRST,
    # then append shuffled programmatic fallback tier so real/Clairic data is never drowned out.
    admitted: list[dict[str, Any]] = []
    for b_idx, bucket in enumerate(DOMAIN_BUCKETS):
        share, noul_frac = BUCKET_ALLOCATION[bucket]
        b_target = max(1, int(round(target_rows * share)))
        noul_tgt = int(round(b_target * noul_frac))
        b_seed = int(seed) + b_idx * 997

        priority_cands: list[dict[str, Any]] = list(clairic_by_bucket[bucket])
        fallback_cands: list[dict[str, Any]] = []
        if bucket == "ragtruth_long_ctx_noul":
            priority_cands.extend(ragtruth_rows)
            priority_cands.extend(router_by_bucket[bucket])
            contrast_needed = max(0, b_target * 2 - len(priority_cands))
            if ragtruth_grounded and contrast_needed > 0:
                for ci, (sid, passage, resp_txt) in enumerate(ragtruth_grounded[:contrast_needed]):
                    sent = next((s.strip() for s in re.split(r"(?<=[.!?])\s+", resp_txt) if len(s.split()) >= 6), resp_txt)
                    pair = build_grounded_noul_pair(
                        doc_id=f"rt_pert_{sid}_{ci}",
                        passage=passage,
                        grounded_claim=sent,
                        source="jakobsnel/RAGTruth_Xtended",
                        license_str="MIT",
                        domain_bucket="ragtruth_long_ctx_noul",
                        rng=rng,
                        emit_true=(ci % 2 == 0),
                    )
                    if pair is not None:
                        fallback_cands.append(pair)
            if len(priority_cands) + len(fallback_cands) < b_target * 2:
                extra = generate_sci_clinical_nli_rows(b_target * 6, seed=b_seed + 11)
                for row in extra:
                    if str(row.get("task_type")) == "noul":
                        r_copy = dict(row)
                        r_copy["id"] = f"cc_r2_rtfallback_{r_copy['id']}"
                        r_copy["domain_bucket"] = "ragtruth_long_ctx_noul"
                        fallback_cands.append(r_copy)
        elif bucket == "causal_dag":
            fallback_cands.extend(generate_causal_dag_rows(max(b_target * 6, 512), seed=b_seed))
        elif bucket == "python_exec_trace":
            priority_cands.extend(mbpp_rows)
            fallback_cands.extend(generate_python_trace_rows(max(b_target * 3, 512), seed=b_seed))
        elif bucket == "sci_clinical_nli":
            priority_cands.extend(pubmedqa_rows)
            priority_cands.extend(pubmedqa_contrast)
            priority_cands.extend(router_by_bucket[bucket])
            fallback_cands.extend(generate_sci_clinical_nli_rows(max(b_target * 2, 256), seed=b_seed))
        elif bucket == "irony_sarcasm":
            fallback_cands.extend(generate_irony_sarcasm_rows(max(b_target * 6, 512), seed=b_seed))

        rng.shuffle(priority_cands)
        rng.shuffle(fallback_cands)
        cands = priority_cands + fallback_cands

        selected = _select_balanced_bucket_rows(
            cands,
            bucket_target=b_target,
            noul_target=noul_tgt,
            fw_idx=fw_idx,
            six_fw=six_fw,
            seen_hashes=seen_hashes,
            seen_ids=seen_ids,
            drop_stats=drop_stats,
            rng=rng,
            preserve_order=True,
        )
        admitted.extend(selected)

    if not admitted:
        raise RuntimeError("Zero commercial_clean rows admitted after firewall filtering.")

    rng.shuffle(admitted)
    if len(admitted) > int(target_rows):
        admitted = admitted[: int(target_rows)]

    # Post-build independent full-pack verification (eval_firewall_v1 + leaf/option hashes + SixGramFirewall)
    post_audit = audit_training_rows(admitted, fw_idx, required_license_tier="commercial_clean")
    post_leaf_hits = 0
    post_six_hits = 0
    for row in admitted:
        for frag in extract_all_row_text_fragments(row):
            fp = text_fingerprint(frag)
            if fp and fp in fw_idx.text_hashes:
                post_leaf_hits += 1
                break
            hit, _ = six_fw.check_contaminated(frag, dedup_train=False)
            if hit:
                post_six_hits += 1
                break
    total_post_violations = int(post_audit["total_violations"]) + post_leaf_hits + post_six_hits
    if total_post_violations != 0:
        raise RuntimeError(
            f"Post-build firewall verification failed: {post_audit}, leaf_hits={post_leaf_hits}, six_gram={post_six_hits}"
        )

    parquet_path = out_dir / "commercial_clean_reasoning_v2.parquet"
    schema = pa.schema([(col, pa.string()) for col in OUTPUT_COLUMNS])
    columns_data = {
        col: [
            None
            if r.get(col) is None
            else (r[col] if isinstance(r[col], str) else json.dumps(r[col], ensure_ascii=False))
            for r in admitted
        ]
        for col in OUTPUT_COLUMNS
    }
    pq.write_table(pa.Table.from_pydict(columns_data, schema=schema), str(parquet_path), compression="zstd")

    pq_sha = file_sha256(parquet_path)
    pq_bytes = parquet_path.stat().st_size

    resolved_bucket = (bucket_root or Path("~/bucket")).expanduser().resolve()
    try:
        rel_path = str(parquet_path.resolve().relative_to(resolved_bucket))
    except ValueError:
        rel_path = parquet_path.name

    task_counts = Counter(str(r.get("task_type") or "choice") for r in admitted)
    license_counts = Counter(str(r.get("license") or "unknown") for r in admitted)
    source_counts = Counter(str(r.get("source") or "unknown") for r in admitted)
    domain_counts = Counter(str(r.get("domain_bucket") or "unknown") for r in admitted)

    noul_true_cnt = sum(1 for r in admitted if _extract_noul_is_true(r) is True)
    noul_false_cnt = sum(1 for r in admitted if _extract_noul_is_true(r) is False)
    noul_tot = noul_true_cnt + noul_false_cnt

    manifest_obj = {
        "schema_version": MASTER_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bucket_uri": "hf://buckets/ericlewis/tern-decisions-master-v20-bucket",
        "recipes": {
            "text_commercial_clean": {
                "description": "Frontier commercial-clean reasoning v2 pack (RAGTruth noul, causal DAG, Python trace, clinical NLI, irony).",
                "license_tier": "commercial_clean",
                "pillars": ["text_core"],
                "modalities": ["text"],
                "include_eval": False,
                "protected_replay_floors": dict(PROTECTED_REPLAY_FLOORS),
            }
        },
        "shards": [
            {
                "id": "commercial_clean_reasoning_v2",
                "rel_path": rel_path,
                "path": str(parquet_path),
                "role": "train",
                "split": "train",
                "pillar": "text_core",
                "modality": "text",
                "modalities": ["text"],
                "task_types": sorted(k for k in task_counts if k in ("choice", "noul", "score")) or ["choice", "noul"],
                "schema_adapter": "stage_decision_v1",
                "license": "Apache-2.0+MIT+CC-BY-4.0+synthetic-internal",
                "license_tier": "commercial_clean",
                "num_rows": len(admitted),
                "size_bytes": pq_bytes,
                "sha256": pq_sha,
                "firewall_status": "PASS",
                "protected_replay": True,
                "protected_replay_bucket": "calibration_hallucination",
            }
        ],
    }
    manifest_out = out_dir / "manifest.json"
    manifest_out.write_text(json.dumps(manifest_obj, indent=2) + "\n", encoding="utf-8")

    receipt = {
        "schema_version": "commercial_clean_reasoning_v2_receipt_v1",
        "verdict": "GO",
        "total_violations": 0,
        "six_gram_collisions": post_six_hits,
        "rows_emitted": len(admitted),
        "parquet_path": str(parquet_path),
        "parquet_size_bytes": pq_bytes,
        "parquet_sha256": pq_sha,
        "manifest_path": str(manifest_out),
        "firewall_path": str(Path(firewall_path).expanduser()),
        "firewall_sha256": fw_sha,
        "firewall_text_hash_count": len(fw_idx.text_hashes),
        "firewall_case_id_count": len(fw_idx.case_ids),
        "six_gram_seed_counts": six_seed_counts,
        "license_counts": dict(license_counts),
        "source_counts": dict(source_counts),
        "domain_bucket_counts": dict(domain_counts),
        "task_type_counts": dict(task_counts),
        "noul_label_balance": {
            "total": noul_tot,
            "frac_of_pack": round(noul_tot / max(1, len(admitted)), 6),
            "true_count": noul_true_cnt,
            "false_count": noul_false_cnt,
            "true_frac": round(noul_true_cnt / max(1, noul_tot), 6),
            "false_frac": round(noul_false_cnt / max(1, noul_tot), 6),
        },
        "dropped_counts": dict(drop_stats),
        "post_audit": post_audit,
    }
    (out_dir / "eval_firewall_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build commercial_clean_reasoning_v2 pack.")
    parser.add_argument("--target-rows", type=int, default=DEFAULT_TARGET_ROWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out-dir", "--output-dir", dest="out_dir", type=Path, required=True)
    parser.add_argument("--firewall", "--firewall-path", dest="firewall", type=Path, default=DEFAULT_FIREWALL_PATH)
    parser.add_argument("--fixed1k-path", type=Path, default=DEFAULT_FIXED1K_PATH)
    parser.add_argument("--eval-cal-dir", type=Path, default=DEFAULT_EVAL_CAL_DIR)
    parser.add_argument("--extra-six-gram-eval", type=Path, nargs="*", default=())
    parser.add_argument("--local-fixtures-dir", type=Path, default=None)
    parser.add_argument("--clairic-jsonl", type=Path, default=None)
    parser.add_argument("--bucket-root", type=Path, default=Path("~/bucket"))
    parser.add_argument("--allow-small-total", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.allow_small_total and not (MIN_TARGET_ROWS <= int(args.target_rows) <= MAX_TARGET_ROWS):
        raise SystemExit(
            f"--target-rows must be in [{MIN_TARGET_ROWS}, {MAX_TARGET_ROWS}] (got {args.target_rows}); "
            "pass --allow-small-total for unit/smoke tests."
        )
    receipt = build_commercial_clean_reasoning_v2_pack(
        out_dir=args.out_dir.expanduser(),
        firewall_path=args.firewall.expanduser(),
        target_rows=int(args.target_rows),
        seed=int(args.seed),
        fixed1k_path=args.fixed1k_path,
        eval_cal_dir=args.eval_cal_dir,
        extra_eval_paths=args.extra_six_gram_eval,
        local_fixtures_dir=args.local_fixtures_dir,
        clairic_jsonl=args.clairic_jsonl,
        bucket_root=args.bucket_root,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
