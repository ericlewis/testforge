#!/usr/bin/env python3
"""Track 3B Commercial-Clean Broad-QA Pack Builder (`#774` / `#777` / `#792`).

Materializes a firewall-verified (`0.00%` `eval_firewall_v1` + `SixGramFirewall`
collisions), strictly `commercial_clean` (`Apache-2.0`, `MIT`, `CC-BY-4.0`)
multi-domain `stage_decision_v1` training pack (`80k–120k`, default `100,000`)
from permissive train-only Hugging Face datasets + optional `Cloudflare/clairic`
teacher rows:
  1. `cais/mmlu` (`auxiliary_train/train-00000-of-00001.parquet`, MIT)
  2. `tau/commonsense_qa` (`data/train-00000-of-00001.parquet`, MIT)
  3. `qiaojin/PubMedQA` (`pqa_artificial/train-00000-of-00001.parquet`, MIT)
  4. `openai/gsm8k` (`main/train-00000-of-00001.parquet`, MIT)
  5. `argilla/distilabel-capybara-dpo-7k-binarized` (`data/train-00000-of-00001.parquet`, Apache-2.0)
  6. `nvidia/HelpSteer2` (`train.jsonl.gz`, CC-BY-4.0)
  7. `vllm-sr/router-signal-suite` strict CLEAR `train.jsonl` slices (Apache-2.0 / MIT)
  8. Optional `--clairic-jsonl` (`Apache-2.0` `Cloudflare/clairic-flash` broad QA)

Uses `huggingface_hub.hf_hub_download` + `pyarrow.parquet` + `gzip`/`json`
(zero `datasets` dependency) and enforces fail-closed `eval_firewall_v1` +
`SixGramFirewall` filtering against `fixed-1k.jsonl.gz` and `eval_cal/*.parquet`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (_SRC_ROOT, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from testforge.data.firewall import SixGramFirewall  # noqa: E402
from testforge.data.from_scratch_mix import _row_has_zero_mass_or_incomplete_gold  # noqa: E402
from testforge.data.master_pack import (  # noqa: E402
    MASTER_SCHEMA_VERSION,
    PROTECTED_REPLAY_FLOORS,
    adapt_row_to_canonical,
)
from testforge.eval.eval_firewall import (  # noqa: E402
    EvalFirewallIndex,
    audit_training_rows,
    classify_license_tier,
    file_sha256,
    text_fingerprint,
)

DEFAULT_TARGET_ROWS = 100_000
MIN_TARGET_ROWS = 80_000
MAX_TARGET_ROWS = 120_000
DEFAULT_SEED = 20261201

DEFAULT_FIREWALL_PATH = Path("~/bucket/eval_harness/eval_firewall_v1.json")
DEFAULT_FIXED1K_PATH = Path("~/bucket/eval_harness/eval/fixed-1k.jsonl.gz")
DEFAULT_EVAL_CAL_DIR = Path("~/bucket/eval_cal")
EVAL_CAL_SEED_FILES: tuple[str, ...] = (
    "v11_val_balanced.parquet",
    "public_core_val.parquet",
    "amber_gold_val.parquet",
    "v11_ood_cal.parquet",
    "when2call_pref_val.parquet",
    "routing_cal.parquet",
    "nli_144_confirmation.parquet",
)

OUTPUT_COLUMNS: tuple[str, ...] = (
    "id",
    "source_family",
    "source",
    "workflow",
    "state",
    "questions",
    "gold",
    "teacher_probs",
    "teacher_logits",
    "license",
    "license_tier",
    "split",
    "task_type",
    "domain_bucket",
)

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class SourceSpec:
    name: str
    repo_id: str
    repo_file: str
    license: str
    target_share: float
    domain_bucket: str


BROAD_QA_SOURCES: tuple[SourceSpec, ...] = (
    SourceSpec(
        name="mmlu_aux",
        repo_id="cais/mmlu",
        repo_file="auxiliary_train/train-00000-of-00001.parquet",
        license="MIT",
        target_share=0.40,
        domain_bucket="mmlu_broad_qa",
    ),
    SourceSpec(
        name="commonsense_qa",
        repo_id="tau/commonsense_qa",
        repo_file="data/train-00000-of-00001.parquet",
        license="MIT",
        target_share=0.10,
        domain_bucket="commonsense_qa",
    ),
    SourceSpec(
        name="pubmedqa_artificial",
        repo_id="qiaojin/PubMedQA",
        repo_file="pqa_artificial/train-00000-of-00001.parquet",
        license="MIT",
        target_share=0.15,
        domain_bucket="biomedical_qa",
    ),
    SourceSpec(
        name="gsm8k_train",
        repo_id="openai/gsm8k",
        repo_file="main/train-00000-of-00001.parquet",
        license="MIT",
        target_share=0.075,
        domain_bucket="math_reasoning",
    ),
    SourceSpec(
        name="capybara_dpo",
        repo_id="argilla/distilabel-capybara-dpo-7k-binarized",
        repo_file="data/train-00000-of-00001.parquet",
        license="Apache-2.0",
        target_share=0.075,
        domain_bucket="multi_turn_pref",
    ),
    SourceSpec(
        name="helpsteer2",
        repo_id="nvidia/HelpSteer2",
        repo_file="train.jsonl.gz",
        license="CC-BY-4.0",
        target_share=0.10,
        domain_bucket="helpfulness_score",
    ),
    SourceSpec(
        name="router_signal_clear",
        repo_id="vllm-sr/router-signal-suite",
        repo_file="multi_slice",
        license="Apache-2.0",
        target_share=0.10,
        domain_bucket="router_tool_calibration",
    ),
)

ROUTER_CLEAR_SLICES: tuple[tuple[str, str, str, str], ...] = (
    # (repo_file, signal, license, domain_bucket) — verified against sources.json
    ("text/k-qa/domain/train.jsonl", "domain", "MIT", "router_domain"),
    ("text/webinstruct/domain/train.jsonl", "domain", "Apache-2.0", "router_domain"),
    ("text/ragtruth/hallucination/train.jsonl", "hallucination", "MIT", "calibration_hallucination"),
    ("text/when2call/tool_need/train.jsonl", "tool_need", "CC-BY-4.0", "tool_calling"),
    ("text/toolace/tool_need/train.jsonl", "tool_need", "Apache-2.0", "tool_calling"),
    ("text/toucan/tool_need/train.jsonl", "tool_need", "Apache-2.0", "tool_calling"),
    ("text/open-question-type/fact_check/train.jsonl", "fact_check", "CC-BY-4.0", "calibration_hallucination"),
    ("text/nf-cats/fact_check/train.jsonl", "fact_check", "MIT", "calibration_hallucination"),
)


def assert_commercial_clean_license(license_str: str | None, *, gated: bool = False) -> str:
    """Fail-closed license gate: returns `'commercial_clean'` or raises `ValueError`."""
    tier = classify_license_tier(license_str, gated=gated)
    if tier != "commercial_clean":
        raise ValueError(
            f"Disallowed license {license_str!r} (classified as {tier!r}; strictly commercial_clean required)"
        )
    return tier


def load_fail_closed_firewall(firewall_path: Path) -> tuple[EvalFirewallIndex, str]:
    """Load `eval_firewall_v1.json` and fail closed if missing, unreadable, or empty."""
    path = Path(firewall_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Fail-closed: eval_firewall_v1.json not found at {path}")
    fw_idx = EvalFirewallIndex.load(path)
    if not fw_idx.text_hashes or not fw_idx.case_ids:
        raise ValueError(
            f"Fail-closed: eval_firewall_v1.json at {path} has empty index "
            f"(text_hashes={len(fw_idx.text_hashes)}, case_ids={len(fw_idx.case_ids)})"
        )
    return fw_idx, file_sha256(path)


def _extract_eval_text_fragments(obj: Mapping[str, Any]) -> list[str]:
    """Extract state, inner JSON leaves, and question text fragments for firewall & 6-gram checks."""
    frags: list[str] = []
    for key in ("state", "text", "question", "instructions", "prompt"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            s = val.strip()
            frags.append(s)
            if key == "state" and s.startswith("{"):
                try:
                    parsed = json.loads(s)
                    if isinstance(parsed, Mapping):
                        for leaf in parsed.values():
                            if isinstance(leaf, str) and leaf.strip():
                                frags.append(leaf.strip())
                except Exception:
                    pass
        elif isinstance(val, Mapping):
            frags.append(json.dumps(val, sort_keys=True, ensure_ascii=False))
            for leaf in val.values():
                if isinstance(leaf, str) and leaf.strip():
                    frags.append(leaf.strip())
    qs = obj.get("questions")
    if isinstance(qs, str) and qs.strip().startswith("{"):
        try:
            qs = json.loads(qs)
        except Exception:
            qs = None
    if isinstance(qs, Mapping):
        for qv in qs.values():
            if isinstance(qv, Mapping):
                inst = qv.get("instructions") or qv.get("question")
                if isinstance(inst, str) and inst.strip():
                    frags.append(inst.strip())
    return frags


def build_eval_six_gram_firewall(
    *,
    fixed1k_path: Path | None = None,
    eval_cal_dir: Path | None = None,
    extra_eval_paths: Sequence[Path] = (),
) -> tuple[SixGramFirewall, dict[str, int]]:
    """Seed `SixGramFirewall` from `fixed-1k.jsonl.gz` and `eval_cal/*.parquet`."""
    fw = SixGramFirewall(n=6, max_eval_df_frac=0.05)
    seed_counts: dict[str, int] = {}

    if fixed1k_path is not None:
        fx = Path(fixed1k_path).expanduser()
        if fx.is_file():
            cnt = 0
            opener = gzip.open if fx.suffix.lower() == ".gz" else Path.open
            with opener(fx, "rt", encoding="utf-8") as fh:  # type: ignore[arg-type]
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    for frag in _extract_eval_text_fragments(obj):
                        fw.add_protected(frag)
                        cnt += 1
            seed_counts[fx.name] = cnt

    eval_files: list[Path] = []
    if eval_cal_dir is not None:
        ec_dir = Path(eval_cal_dir).expanduser()
        for fname in EVAL_CAL_SEED_FILES:
            p = ec_dir / fname
            if p.is_file():
                eval_files.append(p)
    eval_files.extend(Path(p).expanduser() for p in extra_eval_paths if Path(p).expanduser().is_file())

    for p in eval_files:
        cnt = 0
        if p.suffix.lower() in (".jsonl", ".ndjson", ".gz"):
            opener = gzip.open if p.suffix.lower() == ".gz" else Path.open
            with opener(p, "rt", encoding="utf-8") as fh:  # type: ignore[arg-type]
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    for frag in _extract_eval_text_fragments(obj):
                        fw.add_protected(frag)
                        cnt += 1
        elif p.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq

            pf = pq.ParquetFile(str(p))
            for batch in pf.iter_batches(batch_size=4096):
                for row in batch.to_pylist():
                    for frag in _extract_eval_text_fragments(row):
                        fw.add_protected(frag)
                        cnt += 1
        seed_counts[p.name] = cnt

    return fw, seed_counts


def _make_stage_row(
    *,
    row_id: str,
    source_family: str,
    source: str,
    workflow: str,
    state: Any,
    q_type: str,
    instructions: str,
    criteria: Mapping[str, str],
    probs: Mapping[str, float],
    gold_choice: str | float | None,
    license_str: str,
    domain_bucket: str,
    teacher_probs: Mapping[str, float] | None = None,
    teacher_logits: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Construct a canonical `stage_decision_v1` row aligned to `lean_start` rendering."""
    assert_commercial_clean_license(license_str)
    state_str = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, sort_keys=True)
    questions_obj = {
        "q0": {
            "type": q_type,
            "instructions": instructions,
            "criteria": dict(criteria),
        }
    }
    gold_inner: dict[str, Any] = {
        "type": q_type,
        "probabilities": {str(k): float(v) for k, v in probs.items()},
    }
    if q_type == "choice" and gold_choice is not None:
        gold_inner["choice"] = str(gold_choice)
    elif q_type == "noul" and gold_choice is not None:
        gold_inner["noul"] = float(gold_choice)
    elif q_type == "score" and gold_choice is not None:
        gold_inner["score"] = str(gold_choice)

    return {
        "id": row_id,
        "source_family": source_family,
        "source": source,
        "workflow": workflow,
        "state": state_str,
        "questions": json.dumps(questions_obj, ensure_ascii=False),
        "gold": json.dumps({"q0": gold_inner}, ensure_ascii=False),
        "teacher_probs": json.dumps({"q0": dict(teacher_probs)}, ensure_ascii=False) if teacher_probs else None,
        "teacher_logits": json.dumps({"q0": dict(teacher_logits)}, ensure_ascii=False) if teacher_logits else None,
        "license": license_str,
        "license_tier": "commercial_clean",
        "split": "train",
        "task_type": q_type,
        "domain_bucket": domain_bucket,
    }


def convert_mmlu_row(raw: Mapping[str, Any], idx: int, spec: SourceSpec) -> dict[str, Any] | None:
    inner = raw.get("train") if isinstance(raw.get("train"), Mapping) else raw
    q = str(inner.get("question") or "").strip()
    choices = [str(c).strip() for c in (inner.get("choices") or ()) if str(c).strip()]
    if not q or len(choices) < 2:
        return None
    try:
        ans_idx = int(inner.get("answer"))
    except (TypeError, ValueError):
        return None
    if not (0 <= ans_idx < len(choices)):
        return None
    subject = str(inner.get("subject") or "general_knowledge").replace("_", " ").strip()
    criteria = {f"opt_{i}": c for i, c in enumerate(choices)}
    probs = {f"opt_{i}": (1.0 if i == ans_idx else 0.0) for i in range(len(choices))}
    return _make_stage_row(
        row_id=f"cc_mmlu_{idx:06d}",
        source_family="cais_mmlu_aux",
        source=spec.repo_id,
        workflow=f"mmlu_{subject.replace(' ', '_')}",
        state={"subject": subject, "question": q},
        q_type="choice",
        instructions=f"Select the correct answer for this {subject} multiple-choice question.",
        criteria=criteria,
        probs=probs,
        gold_choice=f"opt_{ans_idx}",
        license_str=spec.license,
        domain_bucket=spec.domain_bucket,
    )


def convert_commonsense_qa_row(raw: Mapping[str, Any], idx: int, spec: SourceSpec) -> dict[str, Any] | None:
    q = str(raw.get("question") or "").strip()
    concept = str(raw.get("question_concept") or "").strip()
    choices = raw.get("choices") or {}
    if isinstance(choices, Mapping):
        labels = [str(x).strip() for x in (choices.get("label") or ())]
        texts = [str(x).strip() for x in (choices.get("text") or ())]
    else:
        return None
    if not q or len(labels) < 2 or len(labels) != len(texts):
        return None
    ans_key = str(raw.get("answerKey") or "").strip()
    if ans_key not in labels:
        return None
    criteria = {lbl: txt for lbl, txt in zip(labels, texts)}
    probs = {lbl: (1.0 if lbl == ans_key else 0.0) for lbl in labels}
    rid = str(raw.get("id") or f"csqa_{idx:06d}")
    return _make_stage_row(
        row_id=f"cc_csqa_{rid}",
        source_family="tau_commonsense_qa",
        source=spec.repo_id,
        workflow="commonsense_qa",
        state={"concept": concept, "question": q} if concept else q,
        q_type="choice",
        instructions="Choose the most plausible answer based on everyday commonsense.",
        criteria=criteria,
        probs=probs,
        gold_choice=ans_key,
        license_str=spec.license,
        domain_bucket=spec.domain_bucket,
    )


def convert_pubmedqa_row(raw: Mapping[str, Any], idx: int, spec: SourceSpec, rng: random.Random) -> dict[str, Any] | None:
    q = str(raw.get("question") or "").strip()
    dec = str(raw.get("final_decision") or "").strip().lower()
    if not q or dec not in ("yes", "no", "maybe"):
        return None
    ctx = raw.get("context") or {}
    if isinstance(ctx, Mapping):
        ctxs = [str(c).strip() for c in (ctx.get("contexts") or ()) if str(c).strip()]
    elif isinstance(ctx, Sequence) and not isinstance(ctx, (str, bytes)):
        ctxs = [str(c).strip() for c in ctx if str(c).strip()]
    else:
        ctxs = [str(ctx).strip()] if str(ctx).strip() else []
    if not ctxs:
        return None
    abstract = " ".join(ctxs)
    pubid = str(raw.get("pubid") or idx)

    if dec in ("yes", "no") and rng.random() < 0.30:
        is_yes = dec == "yes"
        return _make_stage_row(
            row_id=f"cc_pqa_noul_{pubid}_{idx}",
            source_family="qiaojin_pubmedqa",
            source=spec.repo_id,
            workflow="biomedical_noul",
            state={"abstract": abstract, "research_question": q},
            q_type="noul",
            instructions=f"Does the biomedical abstract support a 'yes' answer to: {q}",
            criteria={
                "false": "No, the biomedical findings do not support a yes answer.",
                "true": "Yes, the biomedical findings support a yes answer.",
            },
            probs={"false": 0.0 if is_yes else 1.0, "true": 1.0 if is_yes else 0.0},
            gold_choice=1.0 if is_yes else 0.0,
            license_str=spec.license,
            domain_bucket=spec.domain_bucket,
        )

    criteria = {
        "yes": "The study findings support an affirmative answer.",
        "no": "The study findings support a negative answer.",
        "maybe": "The evidence is mixed, conditional, or inconclusive.",
    }
    probs = {k: (1.0 if k == dec else 0.0) for k in criteria}
    return _make_stage_row(
        row_id=f"cc_pqa_choice_{pubid}_{idx}",
        source_family="qiaojin_pubmedqa",
        source=spec.repo_id,
        workflow="biomedical_choice",
        state={"abstract": abstract, "research_question": q},
        q_type="choice",
        instructions="Based on the biomedical abstract, what is the final research decision?",
        criteria=criteria,
        probs=probs,
        gold_choice=dec,
        license_str=spec.license,
        domain_bucket=spec.domain_bucket,
    )


def _format_gsm_num(val: float, is_int: bool) -> str:
    if is_int:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def convert_gsm8k_row(raw: Mapping[str, Any], idx: int, spec: SourceSpec, rng: random.Random) -> dict[str, Any] | None:
    q = str(raw.get("question") or "").strip()
    ans_raw = str(raw.get("answer") or "")
    if not q or "####" not in ans_raw:
        return None
    final_part = ans_raw.split("####")[-1].strip()
    m = _NUM_RE.search(final_part)
    if not m:
        return None
    gold_str = m.group(0).replace(",", "")
    try:
        gold_num = float(gold_str)
    except ValueError:
        return None
    is_int = "." not in gold_str

    # Build 3 distinct perturbed distractors
    step = max(1.0, abs(round(gold_num * 0.15))) if is_int else max(0.5, abs(round(gold_num * 0.15, 2)))
    offsets = [-2 * step, -step, step, 2 * step, step + 3, -step - 2]
    rng.shuffle(offsets)
    distractors: list[str] = []
    seen_vals = {gold_str}
    for off in offsets:
        cand_num = gold_num + off
        if gold_num >= 0 and cand_num < 0:
            cand_num = abs(cand_num) + step
        cand_s = _format_gsm_num(cand_num, is_int)
        if cand_s not in seen_vals:
            seen_vals.add(cand_s)
            distractors.append(cand_s)
        if len(distractors) == 3:
            break
    if len(distractors) < 3:
        return None

    if rng.random() < 0.30:
        is_true = rng.random() < 0.50
        proposed = gold_str if is_true else distractors[0]
        return _make_stage_row(
            row_id=f"cc_gsm8k_noul_{idx:06d}",
            source_family="openai_gsm8k",
            source=spec.repo_id,
            workflow="math_verify_noul",
            state={"problem": q, "proposed_answer": proposed},
            q_type="noul",
            instructions="Is the proposed final numeric answer correct for the math word problem?",
            criteria={
                "false": "No, the proposed numeric answer is incorrect.",
                "true": "Yes, the proposed numeric answer is exact.",
            },
            probs={"false": 0.0 if is_true else 1.0, "true": 1.0 if is_true else 0.0},
            gold_choice=1.0 if is_true else 0.0,
            license_str=spec.license,
            domain_bucket=spec.domain_bucket,
        )

    all_opts = [gold_str, *distractors]
    rng.shuffle(all_opts)
    ans_idx = all_opts.index(gold_str)
    criteria = {f"opt_{i}": v for i, v in enumerate(all_opts)}
    probs = {f"opt_{i}": (1.0 if i == ans_idx else 0.0) for i in range(len(all_opts))}
    return _make_stage_row(
        row_id=f"cc_gsm8k_choice_{idx:06d}",
        source_family="openai_gsm8k",
        source=spec.repo_id,
        workflow="math_choice",
        state={"problem": q},
        q_type="choice",
        instructions="What is the final numeric answer to the math word problem?",
        criteria=criteria,
        probs=probs,
        gold_choice=f"opt_{ans_idx}",
        license_str=spec.license,
        domain_bucket=spec.domain_bucket,
    )


def _extract_last_assistant_text(msgs: Any) -> str:
    if isinstance(msgs, str):
        return msgs.strip()
    if isinstance(msgs, Sequence):
        for item in reversed(msgs):
            if isinstance(item, Mapping) and str(item.get("role", "")).lower() == "assistant":
                txt = str(item.get("content") or "").strip()
                if txt:
                    return txt
        if msgs and isinstance(msgs[-1], Mapping):
            return str(msgs[-1].get("content") or "").strip()
    return ""


def convert_capybara_row(raw: Mapping[str, Any], idx: int, spec: SourceSpec, rng: random.Random) -> dict[str, Any] | None:
    prompt = str(raw.get("prompt") or "").strip()
    chosen_txt = _extract_last_assistant_text(raw.get("chosen"))
    rejected_txt = _extract_last_assistant_text(raw.get("rejected"))
    if not prompt or not chosen_txt or not rejected_txt or chosen_txt == rejected_txt:
        return None
    chosen_first = rng.random() < 0.5
    resp_a, resp_b = (chosen_txt, rejected_txt) if chosen_first else (rejected_txt, chosen_txt)
    gold_key = "response_a" if chosen_first else "response_b"
    return _make_stage_row(
        row_id=f"cc_capybara_{idx:06d}",
        source_family="argilla_capybara_dpo",
        source=spec.repo_id,
        workflow="multi_turn_preference",
        state={"user_prompt": prompt},
        q_type="choice",
        instructions="Which candidate assistant response is more accurate, helpful, and complete?",
        criteria={"response_a": resp_a, "response_b": resp_b},
        probs={"response_a": 1.0 if chosen_first else 0.0, "response_b": 0.0 if chosen_first else 1.0},
        gold_choice=gold_key,
        license_str=spec.license,
        domain_bucket=spec.domain_bucket,
    )


def convert_helpsteer2_row(raw: Mapping[str, Any], idx: int, spec: SourceSpec, rng: random.Random) -> dict[str, Any] | None:
    prompt = str(raw.get("prompt") or "").strip()
    response = str(raw.get("response") or "").strip()
    if not prompt or not response:
        return None
    attr = "helpfulness" if (idx % 2 == 0) else "correctness"
    raw_score = raw.get(attr)
    if raw_score is None or isinstance(raw_score, bool):
        return None
    score_val = int(raw_score)
    if not (0 <= score_val <= 4):
        return None

    if rng.random() < 0.25:
        tier = "low" if score_val <= 1 else ("medium" if score_val == 2 else "high")
        criteria = {
            "low": "Poor or unhelpful response with major omissions or errors.",
            "medium": "Partially helpful response that addresses part of the prompt.",
            "high": "Helpful, accurate, and well-structured response.",
        }
        return _make_stage_row(
            row_id=f"cc_hs2_choice_{idx:06d}",
            source_family="nvidia_helpsteer2",
            source=spec.repo_id,
            workflow=f"helpsteer2_{attr}_choice",
            state={"prompt": prompt, "response": response},
            q_type="choice",
            instructions=f"Classify the {attr} quality tier of the assistant response.",
            criteria=criteria,
            probs={k: (1.0 if k == tier else 0.0) for k in criteria},
            gold_choice=tier,
            license_str=spec.license,
            domain_bucket=spec.domain_bucket,
        )

    criteria = {str(k): f"Level {k} out of 4 on {attr}" for k in range(5)}
    probs = {str(k): (1.0 if k == score_val else 0.0) for k in range(5)}
    return _make_stage_row(
        row_id=f"cc_hs2_score_{idx:06d}",
        source_family="nvidia_helpsteer2",
        source=spec.repo_id,
        workflow=f"helpsteer2_{attr}_score",
        state={"prompt": prompt, "response": response},
        q_type="score",
        instructions=f"Rate the {attr} of the assistant response on an ordinal 0-4 scale.",
        criteria=criteria,
        probs=probs,
        gold_choice=str(score_val),
        license_str=spec.license,
        domain_bucket=spec.domain_bucket,
    )


def _convert_router_slice_row(
    raw: Mapping[str, Any],
    *,
    signal: str,
    license_str: str,
    domain_bucket: str,
    idx: int,
) -> dict[str, Any] | None:
    from eval_router_signal_suite import SIGNAL_SPECS, format_signal_state

    spec = SIGNAL_SPECS[signal]
    state = format_signal_state(signal, raw)
    raw_lbl = str(raw.get("label") or "").strip()
    rid = str(raw.get("id") or f"{signal}_{idx:06d}")
    src = f"vllm-sr/router-signal-suite:{raw.get('source') or signal}"

    if spec["kind"] == "noul":
        pos_lbl = str(spec["positive"])
        if not raw_lbl:
            return None
        is_pos = raw_lbl == pos_lbl
        return _make_stage_row(
            row_id=f"cc_router_{signal}_{rid}_{idx}",
            source_family=f"router_{signal}",
            source=src,
            workflow=f"router_{signal}",
            state=state,
            q_type="noul",
            instructions=str(spec["question"]),
            criteria={"false": str(spec["false"]), "true": str(spec["true"])},
            probs={"false": 0.0 if is_pos else 1.0, "true": 1.0 if is_pos else 0.0},
            gold_choice=1.0 if is_pos else 0.0,
            license_str=license_str,
            domain_bucket=domain_bucket,
        )

    opts = dict(spec["options"])
    if raw_lbl not in opts:
        return None
    return _make_stage_row(
        row_id=f"cc_router_{signal}_{rid}_{idx}",
        source_family=f"router_{signal}",
        source=src,
        workflow=f"router_{signal}",
        state=state,
        q_type="choice",
        instructions=str(spec["question"]),
        criteria=opts,
        probs={k: (1.0 if k == raw_lbl else 0.0) for k in opts},
        gold_choice=raw_lbl,
        license_str=license_str,
        domain_bucket=domain_bucket,
    )


def _resolve_source_file(
    repo_id: str,
    repo_file: str,
    *,
    local_fixtures_dir: Path | None = None,
) -> Path:
    if local_fixtures_dir is not None:
        base = Path(local_fixtures_dir)
        slug = repo_id.replace("/", "__")
        candidates = (
            base / slug / repo_file,
            base / repo_id / repo_file,
            base / Path(repo_file).name,
            base / f"{slug}__{Path(repo_file).name}",
        )
        for cand in candidates:
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"Fixture not found for {repo_id}/{repo_file} under {base}")

    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(repo_id=repo_id, filename=repo_file, repo_type="dataset")
    return Path(downloaded)


def _iter_records_from_file(path: Path) -> Iterator[dict[str, Any]]:
    suf = path.suffix.lower()
    if suf == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(str(path))
        for batch in pf.iter_batches(batch_size=4096):
            for row in batch.to_pylist():
                if isinstance(row, dict):
                    yield row
        return

    opener = gzip.open if suf == ".gz" else Path.open
    with opener(path, "rt", encoding="utf-8") as fh:  # type: ignore[arg-type]
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, dict):
                yield obj


def _reservoir_sample_stream(
    records: Iterator[dict[str, Any]],
    *,
    target_n: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if target_n <= 0:
        return []
    reservoir: list[dict[str, Any]] = []
    seen = 0
    for rec in records:
        seen += 1
        if len(reservoir) < target_n:
            reservoir.append(rec)
        else:
            j = rng.randint(0, seen - 1)
            if j < target_n:
                reservoir[j] = rec
    return reservoir


def _validate_admit_row(
    row: Mapping[str, Any],
    *,
    fw_idx: EvalFirewallIndex,
    six_fw: SixGramFirewall,
    seen_hashes: set[str],
    seen_ids: set[str],
    drop_stats: Counter[str],
) -> dict[str, Any] | None:
    """Strictly validate license, zero-mass, `eval_firewall_v1`, `SixGramFirewall`, and dedup."""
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

    # Check inner JSON leaves (e.g. raw MMLU/GSM8K question strings) against eval_firewall_v1 and SixGramFirewall
    for frag in _extract_eval_text_fragments(row):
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

    return dict(row)


def build_commercial_clean_broad_qa_pack(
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
    """Build, firewall-filter, and write `commercial_clean_broad_qa_v1.parquet` + receipts."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    fw_idx, fw_sha = load_fail_closed_firewall(firewall_path)
    six_fw, six_seed_counts = build_eval_six_gram_firewall(
        fixed1k_path=fixed1k_path,
        eval_cal_dir=eval_cal_dir,
        extra_eval_paths=extra_eval_paths,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(seed))

    seen_hashes: set[str] = set()
    seen_ids: set[str] = set()
    drop_stats: Counter[str] = Counter()
    admitted: list[dict[str, Any]] = []

    def _admit_stream(converted_iter: Iterator[dict[str, Any]], cap: int) -> int:
        # Filter stream before reservoir sampling so dropped rows don't starve target quota
        def _filtered() -> Iterator[dict[str, Any]]:
            for r in converted_iter:
                ok = _validate_admit_row(
                    r,
                    fw_idx=fw_idx,
                    six_fw=six_fw,
                    seen_hashes=seen_hashes,
                    seen_ids=seen_ids,
                    drop_stats=drop_stats,
                )
                if ok is not None:
                    yield ok

        chosen = _reservoir_sample_stream(_filtered(), target_n=cap, rng=rng)
        admitted.extend(chosen)
        return len(chosen)

    # Optional Clairic Apache-2.0 broad QA teacher rows
    clairic_count = 0
    if clairic_jsonl is not None and Path(clairic_jsonl).expanduser().is_file():
        c_path = Path(clairic_jsonl).expanduser()

        def _iter_clairic() -> Iterator[dict[str, Any]]:
            for idx, obj in enumerate(_iter_records_from_file(c_path)):
                lic = str(obj.get("license") or "Apache-2.0")
                if classify_license_tier(lic) != "commercial_clean":
                    drop_stats["blocked_license"] += 1
                    continue
                if "questions" in obj and "gold" in obj:
                    row = dict(obj)
                    row.setdefault("id", f"cc_clairic_{idx:06d}")
                    row.setdefault("source_family", "clairic_broad_qa")
                    row.setdefault("source", "Cloudflare/clairic-flash")
                    row.setdefault("workflow", "clairic_broad_qa")
                    row["license"] = lic
                    row["license_tier"] = "commercial_clean"
                    row["split"] = "train"
                    row.setdefault("teacher_probs", None)
                    row.setdefault("teacher_logits", None)
                    row.setdefault("task_type", "choice")
                    row.setdefault("domain_bucket", "clairic_broad_qa")
                    yield row

        clairic_cap = max(0, int(round(target_rows * 0.10)))
        clairic_count = _admit_stream(_iter_clairic(), clairic_cap)

    rem_target = max(0, int(target_rows) - clairic_count)
    share_sum = sum(s.target_share for s in BROAD_QA_SOURCES)

    for s_idx, spec in enumerate(BROAD_QA_SOURCES):
        assert_commercial_clean_license(spec.license)
        cap = max(1, int(round(rem_target * (spec.target_share / share_sum))))
        s_rng = random.Random(int(seed) + s_idx * 101)

        if spec.name == "router_signal_clear":
            per_slice = max(1, cap // len(ROUTER_CLEAR_SLICES))
            for r_file, signal, lic, dbucket in ROUTER_CLEAR_SLICES:
                assert_commercial_clean_license(lic)
                try:
                    fpath = _resolve_source_file(spec.repo_id, r_file, local_fixtures_dir=local_fixtures_dir)
                except FileNotFoundError:
                    if local_fixtures_dir is not None:
                        continue
                    raise

                def _iter_router(p: Path = fpath, sig: str = signal, l_str: str = lic, db: str = dbucket) -> Iterator[dict[str, Any]]:
                    for idx, raw in enumerate(_iter_records_from_file(p)):
                        conv = _convert_router_slice_row(raw, signal=sig, license_str=l_str, domain_bucket=db, idx=idx)
                        if conv is not None:
                            yield conv

                _admit_stream(_iter_router(), per_slice)
            continue

        try:
            fpath = _resolve_source_file(spec.repo_id, spec.repo_file, local_fixtures_dir=local_fixtures_dir)
        except FileNotFoundError:
            if local_fixtures_dir is not None:
                continue
            raise

        def _iter_source(p: Path = fpath, sp: SourceSpec = spec, sr: random.Random = s_rng) -> Iterator[dict[str, Any]]:
            for idx, raw in enumerate(_iter_records_from_file(p)):
                if sp.name == "mmlu_aux":
                    conv = convert_mmlu_row(raw, idx, sp)
                elif sp.name == "commonsense_qa":
                    conv = convert_commonsense_qa_row(raw, idx, sp)
                elif sp.name == "pubmedqa_artificial":
                    conv = convert_pubmedqa_row(raw, idx, sp, sr)
                elif sp.name == "gsm8k_train":
                    conv = convert_gsm8k_row(raw, idx, sp, sr)
                elif sp.name == "capybara_dpo":
                    conv = convert_capybara_row(raw, idx, sp, sr)
                elif sp.name == "helpsteer2":
                    conv = convert_helpsteer2_row(raw, idx, sp, sr)
                else:
                    conv = None
                if conv is not None:
                    yield conv

        _admit_stream(_iter_source(), cap)

    if not admitted:
        raise RuntimeError("Zero commercial_clean rows admitted after firewall filtering.")

    rng.shuffle(admitted)
    if len(admitted) > int(target_rows):
        admitted = admitted[: int(target_rows)]

    # Post-build independent full-pack verification (eval_firewall_v1 + inner-leaf hashes + SixGramFirewall)
    post_audit = audit_training_rows(admitted, fw_idx, required_license_tier="commercial_clean")
    post_leaf_hits = 0
    post_six_hits = 0
    for row in admitted:
        for frag in _extract_eval_text_fragments(row):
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

    parquet_path = out_dir / "commercial_clean_broad_qa_v1.parquet"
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

    manifest_obj = {
        "schema_version": MASTER_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bucket_uri": "hf://buckets/ericlewis/tern-decisions-master-v20-bucket",
        "recipes": {
            "text_commercial_clean": {
                "description": "Broad multi-domain commercial-clean QA/NLI/math/score/router shard (Apache-2.0/MIT/CC-BY-4.0).",
                "license_tier": "commercial_clean",
                "pillars": ["text_core"],
                "modalities": ["text"],
                "include_eval": False,
                "protected_replay_floors": dict(PROTECTED_REPLAY_FLOORS),
            }
        },
        "shards": [
            {
                "id": "commercial_clean_broad_qa_v1",
                "rel_path": rel_path,
                "path": str(parquet_path),
                "role": "train",
                "split": "train",
                "pillar": "text_core",
                "modality": "text",
                "modalities": ["text"],
                "task_types": sorted(k for k in task_counts if k in ("choice", "noul", "score")) or ["choice"],
                "schema_adapter": "stage_decision_v1",
                "license": "Apache-2.0+MIT+CC-BY-4.0",
                "license_tier": "commercial_clean",
                "num_rows": len(admitted),
                "size_bytes": pq_bytes,
                "sha256": pq_sha,
                "firewall_status": "PASS",
                "protected_replay": True,
                "protected_replay_bucket": "tool_calling",
            }
        ],
    }
    manifest_out = out_dir / "manifest.json"
    manifest_out.write_text(json.dumps(manifest_obj, indent=2) + "\n", encoding="utf-8")

    receipt = {
        "schema_version": "commercial_clean_broad_qa_receipt_v1",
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
        "dropped_counts": dict(drop_stats),
        "post_audit": post_audit,
    }
    (out_dir / "eval_firewall_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build commercial_clean_broad_qa_v1 pack.")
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
    receipt = build_commercial_clean_broad_qa_pack(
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
