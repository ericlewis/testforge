"""Herb-150M Autoresearch Data-Discovery & Distillation Flywheel.

Converts the iterative autoresearch discovery loop into a reusable Herb-150M
weight-improvement flywheel:
  1. An LLM proposer reads Herb-150M's worst misses, best hits, weak-topic
     deficits, and rejected history strictly on the `read` split, and proposes
     `add` / `revise` / `drop` actions on weak-topic training data slices
     generating fresh `(state, questions)` episodes (`choice`, `score`, `noul`).
  2. A 6-gram + exact-hash contamination firewall (`SixGramFirewall`) strips any
     episode overlapping `read` / `check` / `test` (or extra protected eval
     files) BEFORE calling Jev.
  3. Jev (`TypeSafeJevTeacher` -> `POST https://api.typesafe.ai/v1/systemone`,
     `jev-latest`, with strict zero-mass/refusal quarantine) answers every clean
     generated episode to produce calibrated soft probability targets.
  4. Herb-150M trains on the accepted Jev-answered slices (+ optional replay
     anchor via `train_from_scratch.py`), is evaluated on the unseen `check`
     split (via local HF/TestForge checkpoint OR `HerbEndpointScorer`), and
     keeps a slice change ONLY if the `check` metric improves by >= `min_gain`
     with zero calibration/accuracy guardrail regression.
  5. After the loop finishes, every kept step snapshot is evaluated ONCE on the
     sealed `test` split with family-clustered paired bootstrap 95% CI.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

import numpy as np

from testforge.core.rendering import render_state_lean_start
from testforge.core.types import (
    KIND_TO_TYPE_ID,
    DecisionQuestion,
    OptionSpec,
    PrimitiveKind,
)
from testforge.data.firewall import SixGramFirewall
from testforge.distill.decision_teachers import (
    DEFAULT_SECRETS_PATH,
    DecisionTeacherResponse,
    HttpPostFn,
    TypeSafeJevTeacher,
    load_local_secrets,
)
from testforge.distill.reasoning_generator import OpenAIReasoningGenerator
from testforge.eval.prob_quality import (
    format_prob_quality_markdown,
    summarize_probability_quality,
)
from testforge.flywheel.active_miner import compute_mining_priority
from testforge.flywheel.orchestrator import HypothesisLedger, HypothesisRecord
from testforge.flywheel.turn_runner import diagnose_decision_index_deficits
from testforge.training.encoder_soup import soup_encoder_only_on_disk

_LOWER_IS_BETTER_METRICS = frozenset({"soft_nll", "brier", "ece"})
_HIGHER_IS_BETTER_METRICS = frozenset({"accuracy", "modal_accuracy", "mean_p_gold"})
_POSITIVE_NOUL_KEYS = frozenset({"true", "yes", "1"})
_NEGATIVE_NOUL_KEYS = frozenset({"false", "no", "0"})


# -----------------------------------------------------------------------------
# 1. Atomic Disk Cache
# -----------------------------------------------------------------------------


class JsonDiskCache:
    """Atomic SHA-256 JSON file cache (tmp + os.replace) with zero ResourceWarnings."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @staticmethod
    def make_key(namespace: str, payload: Any) -> str:
        canonical = json.dumps(
            {"ns": str(namespace), "payload": payload},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _path_for(self, key: str) -> Path:
        digest = key if len(key) == 64 and all(c in "0123456789abcdef" for c in key) else self.make_key("raw", key)
        return self.cache_dir / f"{digest}.json"

    def __contains__(self, key: str) -> bool:
        return self._path_for(key).is_file()

    def get(self, key: str, default: Any = None) -> Any:
        path = self._path_for(key)
        if not path.is_file():
            return default
        try:
            with path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, json.JSONDecodeError):
            return default

    def set(self, key: str, value: Any) -> Path:
        target = self._path_for(key)
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True)
        with self._lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_name = f".{target.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp"
            tmp_path = target.parent / tmp_name
            try:
                with tmp_path.open("w", encoding="utf-8") as fh:
                    fh.write(encoded)
                    fh.flush()
                os.replace(str(tmp_path), str(target))
            finally:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
        return target

    def get_or_compute(self, key: str, fn: Callable[[], Any]) -> Any:
        sentinel = object()
        hit = self.get(key, sentinel)
        if hit is not sentinel:
            return hit
        value = fn()
        self.set(key, value)
        return value


# -----------------------------------------------------------------------------
# 2. Eval Data, Family-Disjoint Splits & Weak-Topic Deficits
# -----------------------------------------------------------------------------


@dataclass
class EvalItem:
    """Single validated decision question item for read / check / test evaluation."""

    item_id: str
    family_id: str
    topic: str
    kind: PrimitiveKind
    state: Any
    state_text: str
    question: DecisionQuestion
    gold_probs: list[float]
    gold_index: int
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalSplit:
    """Family-disjoint evaluation split: `read` (proposer), `check` (gate), `test` (sealed)."""

    read: list[EvalItem]
    check: list[EvalItem]
    test: list[EvalItem]

    @property
    def dev(self) -> list[EvalItem]:
        return list(self.read) + list(self.check)

    def validate_family_disjointness(self) -> None:
        read_fams = {it.family_id for it in self.read}
        check_fams = {it.family_id for it in self.check}
        test_fams = {it.family_id for it in self.test}
        overlaps: list[str] = []
        rc = sorted(read_fams & check_fams)
        rt = sorted(read_fams & test_fams)
        ct = sorted(check_fams & test_fams)
        if rc:
            overlaps.append(f"read&check({len(rc)}: {rc[:3]})")
        if rt:
            overlaps.append(f"read&test({len(rt)}: {rt[:3]})")
        if ct:
            overlaps.append(f"check&test({len(ct)}: {ct[:3]})")
        if overlaps:
            raise ValueError(f"EvalSplit family overlap detected: {', '.join(overlaps)}")


def _maybe_json(val: Any) -> Any:
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return None
    return val


def _validate_prob_vector(vec: Sequence[Any], expected_len: int) -> list[float] | None:
    if len(vec) != expected_len or expected_len < 2:
        return None
    out: list[float] = []
    for x in vec:
        if x is None or isinstance(x, bool):
            return None
        try:
            fv = float(x)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fv) or fv < 0.0:
            return None
        out.append(fv)
    tot = math.fsum(out)
    if not math.isfinite(tot) or tot <= 1e-12:
        return None
    return [v / tot for v in out]


def _resolve_mapping_probs(
    spec: Mapping[Any, Any],
    options: Sequence[OptionSpec],
    *,
    allow_sparse_unit_sum: bool = True,
) -> list[float] | None:
    str_map: dict[str, Any] = {str(k): v for k, v in spec.items()}
    if not str_map:
        return None
    all_ids = {opt.id for opt in options}
    all_labels = {opt.label for opt in options}
    vals: list[float | None] = []
    used_keys: set[str] = set()
    missing = 0
    for idx, opt in enumerate(options):
        key: str | None = None
        if opt.id in str_map:
            key = opt.id
        elif opt.label in str_map and opt.label not in all_ids:
            key = opt.label
        elif str(idx) in str_map and str(idx) not in all_ids and str(idx) not in all_labels:
            key = str(idx)
        if key is None:
            vals.append(None)
            missing += 1
            continue
        raw_v = str_map[key]
        if raw_v is None or isinstance(raw_v, bool):
            return None
        try:
            fv = float(raw_v)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fv) or fv < 0.0:
            return None
        used_keys.add(key)
        vals.append(fv)

    if missing == 0:
        return _validate_prob_vector([float(v) for v in vals if v is not None], len(options))
    if allow_sparse_unit_sum and used_keys == set(str_map.keys()):
        observed_sum = math.fsum(float(v) for v in vals if v is not None)
        if abs(observed_sum - 1.0) <= 1e-4:
            return _validate_prob_vector([0.0 if v is None else float(v) for v in vals], len(options))
    return None


def _extract_gold_probs_strict(
    g_spec: Mapping[str, Any],
    kind: str,
    options: Sequence[OptionSpec],
) -> list[float] | None:
    """Strictly extracts normalized gold probabilities; never fabricates uniform on zero-mass/partial."""
    if g_spec.get("score_complete") is False or g_spec.get("quarantined") is True:
        return None
    probs_raw = g_spec.get("probabilities")
    if isinstance(probs_raw, Mapping):
        bins_map = probs_raw.get("bins") if isinstance(probs_raw.get("bins"), Mapping) else probs_raw
        return _resolve_mapping_probs(bins_map, options, allow_sparse_unit_sum=True)
    if isinstance(probs_raw, Sequence) and not isinstance(probs_raw, (str, bytes)):
        return _validate_prob_vector(probs_raw, len(options))
    if kind == "noul" and g_spec.get("noul") is not None:
        raw_noul = g_spec["noul"]
        if isinstance(raw_noul, bool):
            p_true = 1.0 if raw_noul else 0.0
            return [1.0 - p_true, p_true]
        try:
            p_true = float(raw_noul)
        except (TypeError, ValueError):
            return None
        if math.isfinite(p_true) and 0.0 <= p_true <= 1.0:
            return [1.0 - p_true, p_true]
        return None
    lbl = g_spec.get("label", g_spec.get("choice"))
    if lbl is not None:
        s_lbl = str(lbl)
        for idx, opt in enumerate(options):
            if opt.id == s_lbl or opt.label == s_lbl or str(idx) == s_lbl:
                vec = [0.0] * len(options)
                vec[idx] = 1.0
                return vec
    return None


def _parse_row_to_eval_items(
    row: Mapping[str, Any],
    *,
    row_idx: int,
    source_name: str,
    topic_override: str | None = None,
) -> tuple[list[EvalItem], int]:
    """Parses one JSONL/Parquet row into validated EvalItems matching `parse_tern_parquet_row`."""
    q_dict = _maybe_json(row.get("questions"))
    g_dict = _maybe_json(row.get("gold"))
    if not isinstance(q_dict, Mapping) or not isinstance(g_dict, Mapping):
        return [], 1

    raw_state = row.get("state")
    if raw_state is None:
        state_text = ""
    else:
        state_text = render_state_lean_start(raw_state)

    base_row_id = str(row.get("id") or row.get("example_id") or f"{source_name}_{row_idx}")
    family_id = str(
        row.get("family_id")
        or row.get("triplet_id")
        or row.get("pair_id")
        or row.get("source_family")
        or base_row_id
    )
    topic = str(
        topic_override
        or row.get("domain")
        or row.get("workflow")
        or row.get("source_family")
        or row.get("source")
        or source_name
    )
    source = str(row.get("source") or row.get("workflow") or source_name)

    admitted: list[EvalItem] = []
    quarantined = 0

    for qid, raw_q in q_dict.items():
        if not isinstance(raw_q, Mapping):
            quarantined += 1
            continue
        kind = str(raw_q.get("type") or raw_q.get("kind") or "").strip().lower()
        if kind == "verify":
            kind = "noul"
        if kind not in KIND_TO_TYPE_ID:
            quarantined += 1
            continue

        raw_instr = raw_q.get("instructions") if raw_q.get("instructions") is not None else raw_q.get("prompt")
        if isinstance(raw_instr, Mapping):
            prompt = json.dumps(raw_instr, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        else:
            prompt = str(raw_instr or "").strip() or str(qid)

        criteria = raw_q.get("criteria")
        if criteria is None and kind == "choice":
            criteria = raw_q.get("options")
        elif criteria is None and kind == "score":
            criteria = raw_q.get("levels")

        options: list[OptionSpec] = []
        if isinstance(criteria, Mapping):
            keys = list(criteria.keys())
            if kind == "noul":
                low_map = {str(k).strip().lower(): k for k in keys}
                if "false" in low_map and "true" in low_map:
                    keys = [low_map["false"], low_map["true"]]
                elif "no" in low_map and "yes" in low_map:
                    keys = [low_map["no"], low_map["yes"]]
            for k in keys:
                options.append(OptionSpec(id=str(k), label=str(k), description=str(criteria[k] or "")))
        elif isinstance(criteria, Sequence) and not isinstance(criteria, (str, bytes)):
            for idx, desc in enumerate(criteria):
                if isinstance(desc, Mapping):
                    oid = str(desc.get("id", idx))
                    olabel = str(desc.get("label", oid))
                    odesc = str(desc.get("description", ""))
                    options.append(OptionSpec(id=oid, label=olabel, description=odesc))
                else:
                    options.append(OptionSpec(id=str(idx), label=str(idx), description=str(desc or "")))
        elif kind == "noul":
            options = [
                OptionSpec(id="false", label="false", description="The proposition is false or the answer is no."),
                OptionSpec(id="true", label="true", description="The proposition is true or the answer is yes."),
            ]
        else:
            quarantined += 1
            continue

        raw_g = g_dict.get(qid)
        if not isinstance(raw_g, Mapping):
            quarantined += 1
            continue

        probs = _extract_gold_probs_strict(raw_g, kind, options)
        if probs is None:
            quarantined += 1
            continue

        dq = DecisionQuestion(
            qid=str(qid),
            kind=kind,  # type: ignore[arg-type]
            prompt=prompt,
            options=options,
            target_probs=list(probs),
            gold_index=int(np.argmax(probs)),
        ).normalize_(allow_uniform_fallback=False)

        if not dq.eligible_soft_target:
            quarantined += 1
            continue

        item_id = f"{base_row_id}:{qid}" if len(q_dict) > 1 else base_row_id
        admitted.append(
            EvalItem(
                item_id=item_id,
                family_id=family_id,
                topic=topic,
                kind=kind,  # type: ignore[arg-type]
                state=raw_state,
                state_text=state_text,
                question=dq,
                gold_probs=list(dq.target_probs),
                gold_index=int(np.argmax(dq.target_probs)),
                source=source,
                metadata={
                    k: v
                    for k, v in row.items()
                    if k not in ("state", "questions", "gold", "teacher_probs", "teacher_logits")
                },
            )
        )

    return admitted, quarantined


def load_eval_items(
    paths: str | Path | Sequence[str | Path],
    *,
    max_items: int | None = None,
    topic_override: str | None = None,
    seed: int = 0,
) -> tuple[list[EvalItem], int]:
    """Loads `.jsonl` and lazy `.parquet` eval packs with strict zero-mass quarantine."""
    path_list = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    items: list[EvalItem] = []
    total_quarantined = 0

    for p in path_list:
        if not p.is_file():
            raise FileNotFoundError(f"Eval pack not found: {p}")
        suffix = p.suffix.lower()
        source_name = p.stem
        if suffix == ".jsonl":
            with p.open("r", encoding="utf-8") as fh:
                for row_idx, line in enumerate(fh):
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        total_quarantined += 1
                        continue
                    if not isinstance(obj, Mapping):
                        total_quarantined += 1
                        continue
                    parsed, q_cnt = _parse_row_to_eval_items(
                        obj, row_idx=row_idx, source_name=source_name, topic_override=topic_override
                    )
                    items.extend(parsed)
                    total_quarantined += q_cnt
        elif suffix == ".parquet":
            import pyarrow.parquet as pq

            table = pq.read_table(str(p))
            for row_idx, obj in enumerate(table.to_pylist()):
                parsed, q_cnt = _parse_row_to_eval_items(
                    obj, row_idx=row_idx, source_name=source_name, topic_override=topic_override
                )
                items.extend(parsed)
                total_quarantined += q_cnt
        else:
            raise ValueError(f"Unsupported eval pack format {suffix!r} for {p}; expected .jsonl or .parquet.")

    # Ensure globally unique item_ids across combined packs
    seen_ids: dict[str, int] = {}
    for it in items:
        cnt = seen_ids.get(it.item_id, 0)
        if cnt > 0:
            it.item_id = f"{it.item_id}__{cnt}"
        seen_ids[it.item_id] = cnt + 1

    if max_items is not None and len(items) > int(max_items):
        # Sample whole families deterministically so family structure stays intact
        fam_map: dict[str, list[EvalItem]] = {}
        for it in items:
            fam_map.setdefault(it.family_id, []).append(it)
        fam_keys = list(fam_map.keys())
        rng = random.Random(int(seed))
        rng.shuffle(fam_keys)
        sampled: list[EvalItem] = []
        cap = max(0, int(max_items))
        for fk in fam_keys:
            grp = fam_map[fk]
            if len(sampled) + len(grp) <= cap or not sampled:
                sampled.extend(grp[: max(0, cap - len(sampled))])
            if len(sampled) >= cap:
                break
        items = sampled

    return items, total_quarantined


def build_family_stratified_split(
    items: Sequence[EvalItem],
    *,
    read_frac: float = 0.45,
    check_frac: float = 0.25,
    test_frac: float = 0.30,
    seed: int = 0,
) -> EvalSplit:
    """Splits items into strictly family-disjoint `read`, `check`, and `test` partitions stratified by topic."""
    if read_frac < 0.0 or check_frac < 0.0 or test_frac < 0.0:
        raise ValueError("Split fractions must be non-negative.")
    total_frac = float(read_frac + check_frac + test_frac)
    if total_frac <= 0.0:
        raise ValueError("Sum of split fractions must be positive.")
    rf = float(read_frac) / total_frac
    cf = float(check_frac) / total_frac

    fam_items: dict[str, list[EvalItem]] = {}
    for it in items:
        fam_items.setdefault(it.family_id, []).append(it)

    # Group families by their primary topic
    topic_fams: dict[str, list[str]] = {}
    for fid, grp in fam_items.items():
        primary_topic = grp[0].topic
        topic_fams.setdefault(primary_topic, []).append(fid)

    rng = random.Random(int(seed))
    read_list: list[EvalItem] = []
    check_list: list[EvalItem] = []
    test_list: list[EvalItem] = []
    single_topic_fams: list[str] = []
    pair_topic_fams: list[tuple[str, str]] = []

    for topic in sorted(topic_fams.keys()):
        fids = list(topic_fams[topic])
        rng.shuffle(fids)
        n = len(fids)
        if n == 1:
            single_topic_fams.append(fids[0])
            continue
        if n == 2:
            pair_topic_fams.append((fids[0], fids[1]))
            continue
        n_read = max(1, int(round(n * rf)))
        n_check = max(1, int(round(n * cf)))
        if n_read + n_check >= n:
            n_check = max(1, min(n_check, n - 2))
            n_read = max(1, n - n_check - 1)
        for fid in fids[:n_read]:
            read_list.extend(fam_items[fid])
        for fid in fids[n_read : n_read + n_check]:
            check_list.extend(fam_items[fid])
        for fid in fids[n_read + n_check :]:
            test_list.extend(fam_items[fid])

    # Distribute 2-family topics across distinct split pairs so topics span read/check/test while staying family-disjoint
    if pair_topic_fams:
        rng.shuffle(pair_topic_fams)
        pair_cycle = [("read", "check"), ("read", "test"), ("check", "test")]
        for idx, (f0, f1) in enumerate(pair_topic_fams):
            s0, s1 = pair_cycle[idx % len(pair_cycle)]
            for target_split, fid in ((s0, f0), (s1, f1)):
                if target_split == "read":
                    read_list.extend(fam_items[fid])
                elif target_split == "check":
                    check_list.extend(fam_items[fid])
                else:
                    test_list.extend(fam_items[fid])

    if single_topic_fams:
        rng.shuffle(single_topic_fams)
        m = len(single_topic_fams)
        if m == 1:
            read_list.extend(fam_items[single_topic_fams[0]])
        elif m == 2:
            read_list.extend(fam_items[single_topic_fams[0]])
            if not test_list and test_frac > 0.0:
                test_list.extend(fam_items[single_topic_fams[1]])
            else:
                check_list.extend(fam_items[single_topic_fams[1]])
        else:
            n_read = max(1, int(round(m * rf)))
            n_check = max(1, int(round(m * cf)))
            if n_read + n_check >= m:
                n_check = max(1, min(n_check, m - 2))
                n_read = max(1, m - n_check - 1)
            for fid in single_topic_fams[:n_read]:
                read_list.extend(fam_items[fid])
            for fid in single_topic_fams[n_read : n_read + n_check]:
                check_list.extend(fam_items[fid])
            for fid in single_topic_fams[n_read + n_check :]:
                test_list.extend(fam_items[fid])

    split = EvalSplit(read=read_list, check=check_list, test=test_list)
    split.validate_family_disjointness()
    return split


def build_presplit_eval(
    read_items: Sequence[EvalItem],
    check_items: Sequence[EvalItem],
    test_items: Sequence[EvalItem],
) -> EvalSplit:
    """Constructs an `EvalSplit` from pre-split sequences and validates family disjointness."""
    split = EvalSplit(read=list(read_items), check=list(check_items), test=list(test_items))
    split.validate_family_disjointness()
    return split


def load_weak_topic_deficits(scores_json_path: str | Path) -> dict[str, Any]:
    """Loads a Decision Index 0.3 scores JSON and ranks weak-topic deficits vs Amber 150M."""
    p = Path(scores_json_path)
    with p.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return diagnose_decision_index_deficits(payload)


# -----------------------------------------------------------------------------
# 3. Proposer Schema, Prompting, Selection & LLM Backends
# -----------------------------------------------------------------------------


SLICE_PROPOSAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "op": {"type": "string", "enum": ["add", "revise", "drop"]},
                    "target": {"type": "string"},
                    "name": {"type": "string"},
                    "topic": {"type": "string"},
                    "rationale": {"type": "string"},
                    "episodes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "state": {"type": "string"},
                                "questions": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "qid": {"type": "string"},
                                            "kind": {"type": "string", "enum": ["noul", "choice", "score"]},
                                            "instructions": {"type": "string"},
                                            "options": {
                                                "type": "array",
                                                "items": {
                                                    "type": "object",
                                                    "properties": {
                                                        "id": {"type": "string"},
                                                        "label": {"type": "string"},
                                                        "description": {"type": "string"},
                                                    },
                                                    "required": ["id", "label", "description"],
                                                    "additionalProperties": False,
                                                },
                                            },
                                        },
                                        "required": ["qid", "kind", "instructions", "options"],
                                        "additionalProperties": False,
                                    },
                                },
                            },
                            "required": ["state", "questions"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["op", "target", "name", "topic", "rationale", "episodes"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["actions"],
    "additionalProperties": False,
}

DEFAULT_PROPOSER_TASK = """You are designing targeted synthetic training data slices to improve Herb-150M, a typed-decision model that answers `noul` (binary truth probability), `choice` (multi-option selection), and `score` (ordered rubric levels) questions over structured or prose states.

You will inspect Herb-150M's worst misses and best hits on the `read` split, along with per-topic metrics, weak-topic deficits, and previously rejected slice changes.

Return structured actions (`add`, `revise`, or `drop`) on training data slices:
- `add`: create a new slice targeting a specific failure mode with fresh `(state, questions)` episodes.
- `revise`: replace an existing slice named in `target` with sharper, higher-contrast episodes.
- `drop`: remove an existing slice named in `target` that is hurting or redundant (`episodes: []`).

Strict anti-contamination & quality rules:
1. NEVER copy, quote, or closely paraphrase any example state shown below — every generated episode must use brand-new entities, numbers, and wording (a 6-gram firewall will strip any overlap before Jev answers).
2. Write self-contained, unambiguous states and clear `noul` / `choice` / `score` questions whose ground truth is fully determined by the state. Keep `rationale` to 1 concise sentence.
3. For `noul` questions, you may pass `"options": []` (the pipeline fills canonical `false`/`true` options automatically) to save output tokens.
4. Include 10 to 14 diverse, high-contrast episodes per slice (covering contrasting polarity, distractors, and multi-option/ordinal rubrics) so Jev produces diverse, non-degenerate soft targets with strong training signal."""


@dataclass
class DataSlice:
    """Accepted Jev-answered training data slice."""

    slice_id: str
    name: str
    topic: str
    rationale: str
    rows: list[dict[str, Any]]
    stats: dict[str, Any] = field(default_factory=dict)


def slug_name(name: str, taken: set[str] | frozenset[str] = frozenset()) -> str:
    """Produces a plain lowercase alphanumeric+underscore identifier unique against `taken`."""
    base = "".join(c if c.isalnum() else "_" for c in str(name or "").lower()).strip("_")
    while "__" in base:
        base = base.replace("__", "_")
    if not base:
        base = "slice"
    candidate = base
    n = 2
    while candidate in taken:
        candidate = f"{base}_{n}"
        n += 1
    return candidate


def to_slice_candidates(
    actions: Sequence[Mapping[str, Any]],
    accepted: Sequence[DataSlice],
    tag: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Splits proposal actions into `(candidates_to_answer, drop_names)`."""
    live = {s.name for s in accepted}
    drops: list[str] = []
    seen_drops: set[str] = set()
    replacing: set[str] = set()
    for a in actions:
        op = str(a.get("op") or "").strip().lower()
        target = str(a.get("target") or "").strip()
        if op == "drop" and target in live and target not in seen_drops:
            drops.append(target)
            seen_drops.add(target)
        elif op == "revise" and target in live:
            replacing.add(target)

    taken = set(live - replacing)
    candidates: list[dict[str, Any]] = []
    for a in actions:
        op = str(a.get("op") or "").strip().lower()
        target = str(a.get("target") or "").strip()
        if op == "drop":
            continue
        if op == "revise" and target not in live:
            continue
        raw_name = str(a.get("name") or target or "slice")
        name = slug_name(raw_name, taken)
        taken.add(name)
        candidates.append(
            {
                "id": f"{name}@{tag}",
                "name": name,
                "topic": str(a.get("topic") or "general").strip() or "general",
                "rationale": str(a.get("rationale") or "").strip(),
                "replaces": target if op == "revise" else "",
                "episodes": list(a.get("episodes") or []),
            }
        )
    return candidates, drops


def select_example_rows(
    split: EvalSplit,
    predictions: Mapping[str, Sequence[float]] | None,
    n: int,
) -> list[EvalItem]:
    """Selects `n` examples strictly from `split.read` (never `check` or `test`), ranked by mining priority."""
    read_items = list(split.read)
    cap = max(0, int(n))
    if not read_items or cap == 0:
        return []
    if len(read_items) <= cap and predictions is None:
        return read_items

    if predictions is None:
        # Evenly spread across topics/order in `split.read`
        indices = [round(q * (len(read_items) - 1)) for q in np.linspace(0.0, 1.0, min(cap, len(read_items)))]
        seen: set[int] = set()
        out: list[EvalItem] = []
        for idx in indices:
            if idx not in seen:
                seen.add(idx)
                out.append(read_items[idx])
        return out

    scored: list[tuple[float, int, EvalItem]] = []
    for idx, it in enumerate(read_items):
        pred = predictions.get(it.item_id)
        if pred is None:
            continue
        _pg, _cw, _wrong, _hard, prio = compute_mining_priority(it.gold_probs, pred)
        scored.append((prio, idx, it))

    if not scored:
        return read_items[:cap]

    scored.sort(key=lambda x: (-x[0], x[1]))
    if len(scored) <= cap:
        return [x[2] for x in scored]

    n_worst = cap // 2
    n_best = cap - n_worst
    worst = [x[2] for x in scored[:n_worst]]
    best = [x[2] for x in scored[-n_best:]] if n_best > 0 else []
    return worst + best


def format_example_block(
    items: Sequence[EvalItem],
    predictions: Mapping[str, Sequence[float]] | None,
    previous_predictions: Mapping[str, Sequence[float]] | None = None,
    *,
    max_state_chars: int = 360,
) -> str:
    """Formats selected `split.read` examples for the proposer prompt."""
    if not items:
        return "No read-split examples available."
    if predictions is None:
        lines = ["Read-split examples (baseline not yet scored):"]
    else:
        lines = [
            "Read-split examples, worst Herb-150M misses first followed by best hits. "
            "Focus new/revised slices on what separates the misses from the hits:"
        ]

    for it in items:
        st_snip = " ".join(it.state_text.split())
        if len(st_snip) > max_state_chars:
            st_snip = st_snip[: max_state_chars - 3] + "..."
        gold_opt = it.question.options[it.gold_index].id
        if predictions is not None and it.item_id in predictions:
            pred = predictions[it.item_id]
            pred_idx = int(np.argmax(pred))
            pred_opt = it.question.options[pred_idx].id
            p_gold = float(pred[it.gold_index])
            delta_str = ""
            if previous_predictions is not None and it.item_id in previous_predictions:
                prev_p = float(previous_predictions[it.item_id][it.gold_index])
                delta_str = f" (prev P(gold)={prev_p:.2f})"
            header = (
                f"- [{it.topic} | {it.kind}] gold={gold_opt} pred={pred_opt} "
                f"P(gold)={p_gold:.2f}{delta_str} | Q: {it.question.prompt}"
            )
        else:
            header = f"- [{it.topic} | {it.kind}] gold={gold_opt} | Q: {it.question.prompt}"
        lines.append(f"{header}\n  State: {st_snip}")
    return "\n".join(lines)


def build_feedback_report(
    history: Sequence[Mapping[str, Any]],
    accepted_slices: Sequence[DataSlice],
    current_read_metrics: Mapping[str, Any],
    previous_read_metrics: Mapping[str, Any] | None = None,
    weak_topic_deficits: Mapping[str, Any] | None = None,
) -> str:
    """Builds the rounded scoreboard feedback report for the next proposer call."""
    lines: list[str] = []
    if history:
        lines.append("Check-split progression so far:")
        for entry in history:
            step = entry.get("step", 0)
            ov = entry.get("overall") or {}
            lines.append(
                f"  step {step}: acc={float(ov.get('accuracy', 0.0)):.4f}, "
                f"soft_nll={float(ov.get('soft_nll', 0.0)):.4f}, "
                f"brier={float(ov.get('brier', 0.0)):.4f}, "
                f"ece={float(ov.get('ece', 0.0)):.4f}"
            )

    by_topic = current_read_metrics.get("by_topic") or {}
    if by_topic:
        lines.append("\nRead-split performance by topic (worst soft_nll first):")
        prev_topics = (previous_read_metrics or {}).get("by_topic") or {}
        ranked = sorted(by_topic.items(), key=lambda kv: -float(kv[1].get("soft_nll", 0.0)))
        for topic, m in ranked:
            prev_note = ""
            if topic in prev_topics:
                prev_nll = float(prev_topics[topic].get("soft_nll", 0.0))
                diff = float(m.get("soft_nll", 0.0)) - prev_nll
                prev_note = f" (delta_nll={diff:+.4f})"
            lines.append(
                f"  {topic}: n={m.get('n', 0)}, acc={float(m.get('accuracy', 0.0)):.4f}, "
                f"soft_nll={float(m.get('soft_nll', 0.0)):.4f}, ece={float(m.get('ece', 0.0)):.4f}{prev_note}"
            )

    if weak_topic_deficits:
        areas = weak_topic_deficits.get("area_deficits") or weak_topic_deficits.get("areas_ranked_by_gap") or []
        benches = (
            weak_topic_deficits.get("top_benchmark_deficits")
            or weak_topic_deficits.get("top_deficit_benchmarks")
            or []
        )
        if areas:
            lines.append("\nDecision Index 0.3 weak areas vs comparator:")
            for a in areas[:5]:
                lines.append(
                    f"  {a.get('area_id')}: ours={a.get('ours_skill')}, "
                    f"comparator={a.get('amber_150m_skill')}, gap={a.get('gap_to_amber')}"
                )
        if benches:
            lines.append("\nTop deficit benchmarks:")
            for b in benches[:5]:
                lines.append(
                    f"  {b.get('dataset')}: ours={b.get('ours_skill')}, gap={b.get('gap_to_amber')}"
                )

    if accepted_slices:
        lines.append("\nActive training slices:")
        for s in accepted_slices:
            lines.append(f"  {s.name} (topic={s.topic}, rows={len(s.rows)}): {s.rationale}")

    return "\n".join(lines)


def build_proposal_prompt(
    examples_block: str,
    feedback: str,
    accepted_slices: Sequence[DataSlice],
    rejected_notes: Sequence[str],
    *,
    task: str = DEFAULT_PROPOSER_TASK,
    min_gain: float = 0.005,
    max_actions: int = 6,
) -> str:
    """Assembles the complete proposer prompt."""
    parts = [task.strip(), f"\nReturn up to {int(max_actions)} actions.", "\n" + examples_block]
    if accepted_slices:
        parts.append(
            "\nCurrent accepted slices (`add` must not duplicate these names; `revise`/`drop` reference `target` by name):\n"
            + "\n".join(f"- {s.name} [topic={s.topic}, rows={len(s.rows)}]: {s.rationale}" for s in accepted_slices)
        )
    if feedback:
        parts.append("\nCurrent Herb-150M scoreboard:\n" + feedback)
    if rejected_notes:
        parts.append(
            f"\nPreviously tried and rejected changes (a change must improve check metric by >= {min_gain:.4f} "
            "without regressing ECE or accuracy). Do not repeat these:\n"
            + "\n".join(rejected_notes[-20:])
        )
    return "\n".join(parts)


class AnthropicSliceProposer:
    """Anthropic Claude slice proposer (default `claude-sonnet-5`, lazy `anthropic` import)."""

    def __init__(
        self,
        *,
        model: str = "claude-sonnet-5",
        api_key: str | None = None,
        secrets_path: str | Path = DEFAULT_SECRETS_PATH,
        max_tokens: int = 8192,
        cache: JsonDiskCache | None = None,
        client: Any = None,
    ) -> None:
        self.model = str(model)
        secrets = load_local_secrets(secrets_path)
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY") or secrets.get("ANTHROPIC_API_KEY", "")
        self.max_tokens = int(max_tokens)
        self.cache = cache
        self._client = client

    def close(self) -> None:
        if self._client is not None and hasattr(self._client, "close"):
            try:
                self._client.close()
            except Exception:
                pass

    def __enter__(self) -> "AnthropicSliceProposer":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _get_client(self) -> Any:
        if self._client is None:
            import anthropic

            if not self._api_key:
                raise RuntimeError(
                    "Missing ANTHROPIC_API_KEY; set it in ~/.config/testforge/secrets.env or environment."
                )
            self._client = anthropic.Anthropic(api_key=self._api_key)
        return self._client

    def propose(self, prompt: str, *, call_idx: int = 1, max_actions: int = 6) -> dict[str, Any]:
        cache_key = (
            self.cache.make_key("anthropic_propose", {"model": self.model, "prompt": prompt, "max_actions": max_actions})
            if self.cache is not None
            else ""
        )
        if self.cache is not None:
            cached = self.cache.get(cache_key)
            if isinstance(cached, dict) and "actions" in cached:
                return cached

        client = self._get_client()
        response = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            output_config={
                "effort": "medium",
                "format": {"type": "json_schema", "schema": SLICE_PROPOSAL_SCHEMA},
            },
            messages=[{"role": "user", "content": prompt}],
        )
        body = next((block.text for block in response.content if getattr(block, "type", "") == "text"), "{}")
        parsed = json.loads(body)
        usage_obj = getattr(response, "usage", None)
        out = {
            "actions": list(parsed.get("actions") or [])[:max_actions],
            "model": self.model,
            "usage": {
                "input_tokens": int(getattr(usage_obj, "input_tokens", 0) or 0),
                "output_tokens": int(getattr(usage_obj, "output_tokens", 0) or 0),
            },
        }
        if self.cache is not None:
            self.cache.set(cache_key, out)
        return out


class OpenAISliceProposer:
    """OpenAI Responses API slice proposer wrapping `OpenAIReasoningGenerator` (`gpt-5.4` / `gpt-5.6-luna`)."""

    def __init__(
        self,
        *,
        model: str = "gpt-5.4",
        api_key: str | None = None,
        reasoning_effort: str = "medium",
        max_output_tokens: int = 16000,
        max_cost_usd: float = 50.0,
        secrets_path: str | Path = DEFAULT_SECRETS_PATH,
        cache: JsonDiskCache | None = None,
        http_post_fn: HttpPostFn | None = None,
    ) -> None:
        self.model = str(model)
        self.cache = cache
        self._gen = OpenAIReasoningGenerator(
            api_key=api_key,
            model=self.model,
            reasoning_effort=reasoning_effort,
            max_output_tokens=max_output_tokens,
            max_cost_usd=max_cost_usd,
            secrets_path=secrets_path,
            http_post_fn=http_post_fn,
        )

    def close(self) -> None:
        self._gen.close()

    def __enter__(self) -> "OpenAISliceProposer":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def propose(self, prompt: str, *, call_idx: int = 1, max_actions: int = 6) -> dict[str, Any]:
        cache_key = (
            self.cache.make_key("openai_propose", {"model": self.model, "prompt": prompt, "max_actions": max_actions})
            if self.cache is not None
            else ""
        )
        if self.cache is not None:
            cached = self.cache.get(cache_key)
            if isinstance(cached, dict) and "actions" in cached:
                return cached

        parsed = self._gen.generate_structured_sync(
            system_prompt="You are a rigorous synthetic data architect for Herb-150M decision distillation.",
            user_prompt=prompt,
            schema_name="herb_autoresearch_slice_proposal",
            json_schema=SLICE_PROPOSAL_SCHEMA,
        )
        out = {
            "actions": list((parsed or {}).get("actions") or [])[:max_actions],
            "model": self.model,
            "usage": self._gen.get_usage_summary(),
        }
        if self.cache is not None:
            self.cache.set(cache_key, out)
        return out


def _extract_json_object_text(raw: str) -> dict[str, Any]:
    s = str(raw or "").strip()
    if not s:
        raise ValueError("Empty response text from OpenAI-compatible proposer.")
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Strip markdown fences or leading/trailing prose around outermost JSON object
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(s[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Could not extract JSON object from proposer response: {s[:240]!r}")


class OpenAICompatibleChatProposer:
    """Stdlib `/chat/completions` proposer for local/remote OpenAI-compatible servers (e.g. DGX Spark edge0-120b-fp4)."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 12000,
        timeout_s: float = 360.0,
        use_json_schema: bool = True,
        max_retries: int = 2,
        cache: JsonDiskCache | None = None,
        http_post_fn: Callable[[str, Mapping[str, str], Mapping[str, Any], float], dict[str, Any]] | None = None,
    ) -> None:
        self.model = str(model)
        self.base_url = str(base_url).rstrip("/")
        self._api_key = str(api_key or "").strip()
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_s = float(timeout_s)
        self.use_json_schema = bool(use_json_schema)
        self.max_retries = max(0, int(max_retries))
        self.cache = cache
        self._http_post = http_post_fn or _default_endpoint_post

    def close(self) -> None:
        return None

    def __enter__(self) -> "OpenAICompatibleChatProposer":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "herb-autoresearch-proposer",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def propose(self, prompt: str, *, call_idx: int = 1, max_actions: int = 6) -> dict[str, Any]:
        cache_key = (
            self.cache.make_key(
                "openai_compat_propose",
                {
                    "base_url": self.base_url,
                    "model": self.model,
                    "prompt": prompt,
                    "max_actions": max_actions,
                },
            )
            if self.cache is not None
            else ""
        )
        if self.cache is not None:
            cached = self.cache.get(cache_key)
            if isinstance(cached, dict) and "actions" in cached:
                return cached

        endpoint = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        modes: list[bool] = [True, False] if self.use_json_schema else [False]
        last_exc: Exception | None = None
        parsed: dict[str, Any] | None = None
        usage: dict[str, Any] = {}

        for attempt in range(self.max_retries + 1):
            use_schema = modes[min(attempt, len(modes) - 1)]
            user_content = (
                prompt
                if use_schema
                else (
                    prompt
                    + "\n\nReply with ONLY a valid JSON object matching this schema (no markdown fences, no commentary):\n"
                    + json.dumps(SLICE_PROPOSAL_SCHEMA)
                )
            )
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a rigorous synthetic data architect for Herb-150M decision distillation.",
                    },
                    {"role": "user", "content": user_content},
                ],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
            if use_schema:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "herb_autoresearch_slice_proposal",
                        "strict": True,
                        "schema": SLICE_PROPOSAL_SCHEMA,
                    },
                }
            try:
                raw_resp = self._http_post(endpoint, self._headers(), payload, self.timeout_s)
                if isinstance(raw_resp, Mapping) and raw_resp.get("error"):
                    raise RuntimeError(f"Proposer endpoint error: {raw_resp['error']!r}")
                choices = (raw_resp or {}).get("choices") or []
                if not choices:
                    raise ValueError(f"OpenAI-compatible response missing choices: {raw_resp!r}")
                msg = choices[0].get("message") or {}
                content = msg.get("content") or ""
                parsed = _extract_json_object_text(str(content))
                usage = dict((raw_resp or {}).get("usage") or {})
                break
            except Exception as exc:
                last_exc = exc
                continue

        if parsed is None:
            raise RuntimeError(f"OpenAICompatibleChatProposer failed after retries: {last_exc}") from last_exc

        out = {
            "actions": list(parsed.get("actions") or [])[:max_actions],
            "model": self.model,
            "usage": usage,
        }
        if self.cache is not None:
            self.cache.set(cache_key, out)
        return out


class OpenAIRealtimeResponsesProposer:
    """Persistent WebSocket Responses API proposer with delta turns, reasoning/verbosity controls, and TTFT telemetry."""

    supports_delta_turns: bool = True

    def __init__(
        self,
        *,
        model: str = "gpt-6.2-sol",
        service_tier: str | None = "ultrafast",
        reasoning_effort: str | None = "low",
        text_verbosity: str | None = "low",
        instructions: str = "You are a rigorous synthetic data architect for Herb-150M decision distillation.",
        store: bool = False,
        use_delta_turns: bool = True,
        api_key: str | None = None,
        secrets_path: str | Path = DEFAULT_SECRETS_PATH,
        max_output_tokens: int = 16000,
        use_json_schema: bool = True,
        cache: JsonDiskCache | None = None,
        client: Any = None,
    ) -> None:
        self.model = str(model)
        self.service_tier = str(service_tier).strip() if service_tier else None
        self.reasoning_effort = str(reasoning_effort).strip() if reasoning_effort else None
        self.text_verbosity = str(text_verbosity).strip() if text_verbosity else None
        self.instructions = str(instructions)
        self.store = bool(store)
        self.use_delta_turns = bool(use_delta_turns)
        secrets = load_local_secrets(secrets_path)
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY") or secrets.get("OPENAI_API_KEY", "")
        self.max_output_tokens = int(max_output_tokens)
        self.use_json_schema = bool(use_json_schema)
        self.cache = cache
        self._client = client
        self._owns_client = client is None
        self._conn_cm: Any = None
        self._conn: Any = None
        self.previous_response_id: str | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            if not self._api_key:
                raise RuntimeError(
                    "Missing OPENAI_API_KEY; set it in ~/.config/testforge/secrets.env or environment."
                )
            self._client = OpenAI(api_key=self._api_key)
        return self._client

    def _ensure_connection(self) -> Any:
        if self._conn is None:
            client = self._get_client()
            self._conn_cm = client.responses.connect()
            self._conn = self._conn_cm.__enter__()
        return self._conn

    def _close_connection(self) -> None:
        if self._conn_cm is not None:
            try:
                self._conn_cm.__exit__(None, None, None)
            except Exception:
                pass
            self._conn_cm = None
            self._conn = None

    def close(self) -> None:
        self._close_connection()
        if self._owns_client and self._client is not None and hasattr(self._client, "close"):
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None

    def __enter__(self) -> "OpenAIRealtimeResponsesProposer":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _send_once(self, create_kwargs: dict[str, Any]) -> tuple[str, Any, float | None, float]:
        connection = self._ensure_connection()
        t0 = time.perf_counter()
        connection.response.create(**create_kwargs)
        chunks: list[str] = []
        completed_resp: Any = None
        ttft_ms: float | None = None
        for event in connection:
            etype = getattr(event, "type", "")
            if etype == "response.output_text.delta":
                delta = getattr(event, "delta", "")
                if delta:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    chunks.append(str(delta))
            elif etype == "response.completed":
                completed_resp = getattr(event, "response", None)
                break
            elif etype in {"response.failed", "response.incomplete", "error"}:
                detail = event.to_json() if hasattr(event, "to_json") else str(event)
                raise RuntimeError(f"OpenAIRealtimeResponsesProposer failed ({etype}): {detail}")
        else:
            self._close_connection()
            raise RuntimeError("Connection closed before the response finished.")
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        body = "".join(chunks).strip()
        if not body and completed_resp is not None:
            body = str(getattr(completed_resp, "output_text", "") or "").strip()
        return body, completed_resp, ttft_ms, e2e_ms

    def propose(
        self,
        prompt: str,
        *,
        call_idx: int = 1,
        max_actions: int = 6,
        delta_prompt: str | None = None,
    ) -> dict[str, Any]:
        sent_input = (
            str(delta_prompt)
            if (self.use_delta_turns and self.previous_response_id and delta_prompt)
            else str(prompt)
        )
        cache_key = (
            self.cache.make_key(
                "openai_ws_propose_v2",
                {
                    "model": self.model,
                    "service_tier": self.service_tier,
                    "reasoning_effort": self.reasoning_effort,
                    "text_verbosity": self.text_verbosity,
                    "store": self.store,
                    "previous_response_id": self.previous_response_id,
                    "input": sent_input,
                    "max_actions": max_actions,
                },
            )
            if self.cache is not None
            else ""
        )
        if self.cache is not None:
            cached = self.cache.get(cache_key)
            if isinstance(cached, dict) and "actions" in cached:
                if cached.get("response_id"):
                    self.previous_response_id = str(cached["response_id"])
                return cached

        create_kwargs: dict[str, Any] = {
            "model": self.model,
            "store": self.store,
            "previous_response_id": self.previous_response_id,
            "instructions": self.instructions,
            "input": sent_input,
            "max_output_tokens": self.max_output_tokens,
        }
        if self.service_tier:
            create_kwargs["service_tier"] = self.service_tier
        if self.reasoning_effort:
            create_kwargs["reasoning"] = {"effort": self.reasoning_effort}
        text_cfg: dict[str, Any] = {}
        if self.use_json_schema:
            text_cfg["format"] = {
                "type": "json_schema",
                "name": "herb_autoresearch_slice_proposal",
                "strict": True,
                "schema": SLICE_PROPOSAL_SCHEMA,
            }
        if self.text_verbosity:
            text_cfg["verbosity"] = self.text_verbosity
        if text_cfg:
            create_kwargs["text"] = text_cfg

        try:
            body, completed_resp, ttft_ms, e2e_ms = self._send_once(create_kwargs)
        except RuntimeError as exc:
            # Graceful fallback if endpoint rejects text.verbosity combined with json_schema
            if "verbosity" in str(exc).lower() and "text" in create_kwargs and "verbosity" in create_kwargs["text"]:
                retry_kwargs = dict(create_kwargs)
                retry_text = dict(create_kwargs["text"])
                retry_text.pop("verbosity", None)
                if retry_text:
                    retry_kwargs["text"] = retry_text
                else:
                    retry_kwargs.pop("text", None)
                body, completed_resp, ttft_ms, e2e_ms = self._send_once(retry_kwargs)
            else:
                raise

        if completed_resp is not None and getattr(completed_resp, "id", None):
            self.previous_response_id = str(completed_resp.id)

        parsed = _extract_json_object_text(body)
        usage_obj = getattr(completed_resp, "usage", None)
        usage: dict[str, Any] = {}
        if usage_obj is not None:
            in_det = getattr(usage_obj, "input_tokens_details", None)
            out_det = getattr(usage_obj, "output_tokens_details", None)
            usage = {
                "input_tokens": int(getattr(usage_obj, "input_tokens", 0) or 0),
                "cached_tokens": int(getattr(in_det, "cached_tokens", 0) or 0),
                "output_tokens": int(getattr(usage_obj, "output_tokens", 0) or 0),
                "reasoning_tokens": int(getattr(out_det, "reasoning_tokens", 0) or 0),
            }
        out_toks = int(usage.get("output_tokens", 0) or 0)
        gen_ms = max(1.0, e2e_ms - (ttft_ms if ttft_ms is not None else 0.0))
        tok_per_s = round(out_toks / (gen_ms / 1000.0), 1) if out_toks > 0 else 0.0
        tier_ret = getattr(completed_resp, "service_tier", None) if completed_resp is not None else self.service_tier
        latency = {
            "ttft_ms": round(float(ttft_ms), 1) if ttft_ms is not None else None,
            "e2e_ms": round(float(e2e_ms), 1),
            "output_tok_per_sec": tok_per_s,
            "service_tier_returned": str(tier_ret) if tier_ret else None,
            "delta_turn": bool(self.use_delta_turns and delta_prompt and sent_input == str(delta_prompt)),
        }

        out = {
            "actions": list(parsed.get("actions") or [])[:max_actions],
            "model": self.model,
            "service_tier": tier_ret or self.service_tier,
            "response_id": self.previous_response_id,
            "usage": usage,
            "latency": latency,
        }
        if self.cache is not None:
            self.cache.set(cache_key, out)
        return out


class ParallelOpenAISliceProposer:
    """Fans out concurrent single-slice Responses API workers (`gpt-6-luna` / `gpt-6.2-sol`) for low-latency synthesis."""

    supports_delta_turns: bool = True

    def __init__(
        self,
        *,
        model: str = "gpt-6-luna",
        service_tier: str | None = None,
        reasoning_effort: str | None = "none",
        text_verbosity: str | None = "low",
        episodes_per_slice: int = 12,
        max_workers: int = 4,
        api_key: str | None = None,
        secrets_path: str | Path = DEFAULT_SECRETS_PATH,
        max_output_tokens: int = 6000,
        cache: JsonDiskCache | None = None,
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.model = str(model)
        self.service_tier = str(service_tier).strip() if service_tier else None
        self.reasoning_effort = str(reasoning_effort).strip() if reasoning_effort else None
        self.text_verbosity = str(text_verbosity).strip() if text_verbosity else None
        self.episodes_per_slice = max(4, int(episodes_per_slice))
        self.max_workers = max(1, int(max_workers))
        secrets = load_local_secrets(secrets_path)
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY") or secrets.get("OPENAI_API_KEY", "")
        self.max_output_tokens = int(max_output_tokens)
        self.cache = cache
        self._client_factory = client_factory

    def close(self) -> None:
        return None

    def __enter__(self) -> "ParallelOpenAISliceProposer":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _run_one_brief(self, brief_prompt: str, call_idx: int, worker_idx: int) -> dict[str, Any]:
        client = self._client_factory() if self._client_factory is not None else None
        worker = OpenAIRealtimeResponsesProposer(
            model=self.model,
            service_tier=self.service_tier,
            reasoning_effort=self.reasoning_effort,
            text_verbosity=self.text_verbosity,
            store=False,
            use_delta_turns=False,
            api_key=self._api_key,
            max_output_tokens=self.max_output_tokens,
            cache=self.cache,
            client=client,
        )
        with worker:
            return worker.propose(brief_prompt, call_idx=call_idx * 100 + worker_idx, max_actions=1)

    @staticmethod
    def _extract_safe_scoreboard(prompt: str) -> str:
        """Extracts only scoreboard / rejected notes, stripping raw `Read-split examples` snippets."""
        marker = "Current Herb-150M scoreboard:"
        if marker in prompt:
            return prompt[prompt.index(marker) :][:1800]
        return ""

    def _run_one_brief_safe(
        self, brief_prompt: str, call_idx: int, worker_idx: int
    ) -> tuple[dict[str, Any] | None, str | None]:
        try:
            return self._run_one_brief(brief_prompt, call_idx, worker_idx), None
        except Exception as exc:
            return None, f"worker_{worker_idx + 1}: {exc}"

    def propose(
        self,
        prompt: str,
        *,
        call_idx: int = 1,
        max_actions: int = 3,
        delta_prompt: str | None = None,
        triage_result: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        n_slices = max(1, int(max_actions))
        briefs: list[str] = []
        failure_modes = list((triage_result or {}).get("failure_modes") or [])
        directive_note = f"\n\nStrategy directive & metrics:\n{delta_prompt}" if delta_prompt else ""
        safe_board = self._extract_safe_scoreboard(prompt)
        board_note = f"\n\nScoreboard summary:\n{safe_board}" if (safe_board and not delta_prompt) else ""

        if failure_modes:
            for idx in range(n_slices):
                fm = failure_modes[idx % len(failure_modes)]
                topics = fm.get("top_topics") or ["general"]
                topic = str(topics[min(idx // max(1, len(failure_modes)), len(topics) - 1)])
                briefs.append(
                    f"Generate EXACTLY 1 high-contrast training slice (`op='add'`, `target=''`, `topic='{topic}'`) "
                    f"targeting failure mode `{fm['failure_mode']}`: {fm['description']}\n"
                    f"Invent {self.episodes_per_slice} diverse, self-contained benign enterprise, operational, "
                    f"or analytical scenarios (with brand-new entities, IDs, dates, and wording — zero overlap with "
                    f"any benchmark). Mix contrasting polarities, near-miss distractors, and clear `noul` / `choice` / "
                    f"`score` questions whose ground truth is 100% settled by the state. For `noul` questions you may "
                    f"set `options: []`. Keep `rationale` to 1 concise sentence. "
                    f"Variation seed: call={call_idx}, worker={idx + 1}."
                    f"{directive_note}{board_note}"
                )
        else:
            for idx in range(n_slices):
                briefs.append(
                    f"Generate EXACTLY 1 distinct high-contrast training slice (`op='add'`, `target=''`, "
                    f"shard {idx + 1} of {n_slices}, targeting a DIFFERENT weak topic/failure mode than other shards) "
                    f"with {self.episodes_per_slice} fresh benign operational/analytical episodes. "
                    f"For `noul` questions you may set `options: []`. Keep `rationale` to 1 concise sentence."
                    f"{directive_note}{board_note}"
                )

        t0 = time.perf_counter()
        if self.max_workers > 1 and len(briefs) > 1:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(briefs))) as pool:
                outcomes = list(
                    pool.map(lambda pair: self._run_one_brief_safe(pair[1], call_idx, pair[0]), enumerate(briefs))
                )
        else:
            outcomes = [self._run_one_brief_safe(b, call_idx, i) for i, b in enumerate(briefs)]

        e2e_ms = (time.perf_counter() - t0) * 1000.0
        actions: list[dict[str, Any]] = []
        worker_errors: list[str] = []
        tot_usage = {"input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
        ttfts: list[float] = []
        for res, err in outcomes:
            if err is not None:
                worker_errors.append(err)
                continue
            assert res is not None
            actions.extend(list(res.get("actions") or [])[:1])
            u = res.get("usage") or {}
            for k in tot_usage:
                tot_usage[k] += int(u.get(k, 0) or 0)
            lat = res.get("latency") or {}
            if lat.get("ttft_ms") is not None:
                ttfts.append(float(lat["ttft_ms"]))

        if not actions and worker_errors:
            raise RuntimeError(f"All {len(briefs)} parallel proposer workers failed: {'; '.join(worker_errors[:3])}")

        return {
            "actions": actions[:n_slices],
            "model": self.model,
            "service_tier": self.service_tier or "fast",
            "usage": tot_usage,
            "worker_errors": worker_errors,
            "latency": {
                "ttft_ms": round(min(ttfts), 1) if ttfts else None,
                "e2e_ms": round(e2e_ms, 1),
                "workers": len(briefs),
                "workers_ok": len(briefs) - len(worker_errors),
                "output_tok_per_sec": round(tot_usage["output_tokens"] / max(0.001, e2e_ms / 1000.0), 1),
            },
        }


class OpenAIBatchSliceGenerator:
    """OpenAI Batch API (`/v1/responses`) generator for 50%-cost bulk weak-topic slice factories."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        secrets_path: str | Path = DEFAULT_SECRETS_PATH,
        client: Any = None,
    ) -> None:
        secrets = load_local_secrets(secrets_path)
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY") or secrets.get("OPENAI_API_KEY", "")
        self._client = client
        self._owns_client = client is None

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            if not self._api_key:
                raise RuntimeError("Missing OPENAI_API_KEY; set it in ~/.config/testforge/secrets.env or environment.")
            self._client = OpenAI(api_key=self._api_key)
        return self._client

    def close(self) -> None:
        if self._owns_client and self._client is not None and hasattr(self._client, "close"):
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None

    def __enter__(self) -> "OpenAIBatchSliceGenerator":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    @staticmethod
    def build_batch_jsonl(
        briefs: Sequence[Mapping[str, Any]],
        out_jsonl: str | Path,
        *,
        model: str = "gpt-6-luna",
        reasoning_effort: str | None = "none",
        max_output_tokens: int = 4096,
        instructions: str = "You are a rigorous synthetic data architect for Herb-150M decision distillation.",
    ) -> Path:
        """Writes a Batch API `.jsonl` file targeting `/v1/responses` with strict `SLICE_PROPOSAL_SCHEMA`."""
        p = Path(out_jsonl)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as fh:
            for idx, brief in enumerate(briefs):
                cid = str(brief.get("custom_id") or f"slice-req-{idx + 1}")
                user_input = str(brief.get("prompt") or brief.get("input") or "").strip()
                body: dict[str, Any] = {
                    "model": str(model),
                    "instructions": instructions,
                    "input": user_input,
                    "max_output_tokens": int(max_output_tokens),
                    "text": {
                        "format": {
                            "type": "json_schema",
                            "name": "herb_autoresearch_slice_proposal",
                            "strict": True,
                            "schema": SLICE_PROPOSAL_SCHEMA,
                        }
                    },
                }
                if reasoning_effort:
                    body["reasoning"] = {"effort": str(reasoning_effort)}
                line = {"custom_id": cid, "method": "POST", "url": "/v1/responses", "body": body}
                fh.write(json.dumps(line, ensure_ascii=False) + "\n")
        return p

    def submit_batch(
        self,
        jsonl_path: str | Path,
        *,
        metadata: Mapping[str, str] | None = None,
        completion_window: str = "24h",
    ) -> dict[str, Any]:
        """Uploads `.jsonl` (`purpose='batch'`) and creates an `/v1/responses` batch job."""
        client = self._get_client()
        with Path(jsonl_path).open("rb") as fh:
            uploaded = client.files.create(file=fh, purpose="batch")
        kwargs: dict[str, Any] = {
            "input_file_id": uploaded.id,
            "endpoint": "/v1/responses",
            "completion_window": str(completion_window),
        }
        if metadata:
            kwargs["metadata"] = dict(metadata)
        batch = client.batches.create(**kwargs)
        return {
            "batch_id": str(batch.id),
            "input_file_id": str(uploaded.id),
            "status": str(getattr(batch, "status", "")),
            "endpoint": "/v1/responses",
        }

    def get_status(self, batch_id: str) -> dict[str, Any]:
        batch = self._get_client().batches.retrieve(str(batch_id))
        rc = getattr(batch, "request_counts", None)
        return {
            "batch_id": str(getattr(batch, "id", batch_id)),
            "status": str(getattr(batch, "status", "")),
            "output_file_id": getattr(batch, "output_file_id", None),
            "error_file_id": getattr(batch, "error_file_id", None),
            "request_counts": {
                "total": int(getattr(rc, "total", 0) or 0),
                "completed": int(getattr(rc, "completed", 0) or 0),
                "failed": int(getattr(rc, "failed", 0) or 0),
            }
            if rc is not None
            else {},
        }

    def cancel_batch(self, batch_id: str) -> dict[str, Any]:
        batch = self._get_client().batches.cancel(str(batch_id))
        return {"batch_id": str(getattr(batch, "id", batch_id)), "status": str(getattr(batch, "status", ""))}

    def list_batches(self, *, limit: int = 10) -> list[dict[str, Any]]:
        resp = self._get_client().batches.list(limit=int(limit))
        items = getattr(resp, "data", resp)
        return [
            {
                "batch_id": str(getattr(b, "id", "")),
                "status": str(getattr(b, "status", "")),
                "output_file_id": getattr(b, "output_file_id", None),
            }
            for b in items
        ]

    @staticmethod
    def parse_batch_output_jsonl(content: str) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
        """Parses Batch API output `.jsonl` keyed strictly by `custom_id`, returning `(actions_by_id, errors)`."""
        actions_by_id: dict[str, list[dict[str, Any]]] = {}
        errors: list[dict[str, Any]] = []
        for raw_line in str(content or "").splitlines():
            if not raw_line.strip():
                continue
            row = json.loads(raw_line)
            cid = str(row.get("custom_id") or "")
            if row.get("error"):
                errors.append({"custom_id": cid, "error": row["error"]})
                continue
            resp = row.get("response") or {}
            status_code = int(resp.get("status_code") or 0)
            if status_code != 200:
                errors.append({"custom_id": cid, "status_code": status_code, "body": resp.get("body")})
                continue
            body = resp.get("body") or {}
            text_parts: list[str] = []
            for item in body.get("output") or []:
                if item.get("type") == "message":
                    for c in item.get("content") or []:
                        if c.get("type") == "output_text" and c.get("text"):
                            text_parts.append(str(c["text"]))
            raw_txt = "".join(text_parts).strip() or str(body.get("output_text") or "").strip()
            try:
                parsed = _extract_json_object_text(raw_txt)
                actions_by_id[cid] = list(parsed.get("actions") or [])
            except Exception as exc:
                errors.append({"custom_id": cid, "error": f"parse_error: {exc}"})
        return actions_by_id, errors

    def wait_and_collect(
        self,
        batch_id: str,
        *,
        poll_interval_s: float = 30.0,
        timeout_s: float = 86400.0,
    ) -> dict[str, Any]:
        """Polls a batch until terminal status and parses output/error files by `custom_id`."""
        t0 = time.monotonic()
        status_info = self.get_status(batch_id)
        while status_info["status"] not in {"completed", "failed", "expired", "cancelled"}:
            if time.monotonic() - t0 >= float(timeout_s):
                raise TimeoutError(f"Batch {batch_id} did not finish within {timeout_s}s (status={status_info['status']})")
            time.sleep(max(0.01, float(poll_interval_s)))
            status_info = self.get_status(batch_id)

        client = self._get_client()
        actions_by_id: dict[str, list[dict[str, Any]]] = {}
        errors: list[dict[str, Any]] = []
        if status_info.get("output_file_id"):
            out_txt = client.files.content(status_info["output_file_id"]).text
            actions_by_id, parse_errs = self.parse_batch_output_jsonl(out_txt)
            errors.extend(parse_errs)
        if status_info.get("error_file_id"):
            err_txt = client.files.content(status_info["error_file_id"]).text
            _a, file_errs = self.parse_batch_output_jsonl(err_txt)
            errors.extend(file_errs)
        return {
            "status": status_info,
            "actions_by_id": actions_by_id,
            "all_actions": [a for acts in actions_by_id.values() for a in acts],
            "errors": errors,
        }


class CallableSliceProposer:
    """In-process / offline callable proposer wrapper."""

    def __init__(
        self,
        fn: Callable[[str, int], dict[str, Any] | list[dict[str, Any]]],
        *,
        name: str = "callable_proposer",
        cache: JsonDiskCache | None = None,
    ) -> None:
        self._fn = fn
        self.model = str(name)
        self.cache = cache

    def close(self) -> None:
        return None

    def __enter__(self) -> "CallableSliceProposer":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def propose(self, prompt: str, *, call_idx: int = 1, max_actions: int = 6) -> dict[str, Any]:
        cache_key = (
            self.cache.make_key("callable_propose", {"model": self.model, "call_idx": call_idx, "prompt": prompt})
            if self.cache is not None
            else ""
        )
        if self.cache is not None:
            cached = self.cache.get(cache_key)
            if isinstance(cached, dict) and "actions" in cached:
                return cached

        raw = self._fn(prompt, call_idx)
        if isinstance(raw, list):
            out = {"actions": list(raw)[:max_actions], "model": self.model, "usage": {}}
        elif isinstance(raw, Mapping):
            out = {
                "actions": list(raw.get("actions") or [])[:max_actions],
                "model": str(raw.get("model") or self.model),
                "usage": dict(raw.get("usage") or {}),
            }
        else:
            raise TypeError(f"CallableSliceProposer expected dict or list, got {type(raw).__name__}")
        if self.cache is not None:
            self.cache.set(cache_key, out)
        return out


# -----------------------------------------------------------------------------
# 4. Contamination Firewall, Jev Answering & Dataset Export
# -----------------------------------------------------------------------------


def build_eval_firewall(
    split: EvalSplit,
    extra_protected_paths: Sequence[str | Path] = (),
) -> SixGramFirewall:
    """Seeds `SixGramFirewall` with all `read`, `check`, and `test` states plus optional external eval packs."""
    fw = SixGramFirewall()
    for it in list(split.read) + list(split.check) + list(split.test):
        if it.state_text:
            fw.add_protected(it.state_text)
        if isinstance(it.state, Mapping):
            fw.add_protected(json.dumps(it.state, ensure_ascii=False, sort_keys=True))
        elif isinstance(it.state, str) and it.state != it.state_text:
            fw.add_protected(it.state)

    for raw_path in extra_protected_paths:
        p = Path(raw_path)
        if not p.is_file():
            raise FileNotFoundError(f"Protected eval path not found: {p}")
        if p.suffix.lower() == ".jsonl":
            fw.load_jsonl(p)
        elif p.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq

            table = pq.read_table(str(p))
            for obj in table.to_pylist():
                st = obj.get("state")
                if isinstance(st, str) and st.strip():
                    fw.add_protected(st)
                elif isinstance(st, Mapping):
                    fw.add_protected(json.dumps(st, ensure_ascii=False, sort_keys=True))
    return fw


def _episode_to_questions(ep: Mapping[str, Any], ep_idx: int) -> tuple[str, list[DecisionQuestion]]:
    state = str(ep.get("state") or "").strip()
    questions: list[DecisionQuestion] = []
    for q_idx, raw_q in enumerate(ep.get("questions") or []):
        if not isinstance(raw_q, Mapping):
            continue
        kind = str(raw_q.get("kind") or raw_q.get("type") or "").strip().lower()
        if kind == "verify":
            kind = "noul"
        if kind not in KIND_TO_TYPE_ID:
            continue
        qid = str(raw_q.get("qid") or f"q{ep_idx}_{q_idx}").strip()
        instr = str(raw_q.get("instructions") or raw_q.get("prompt") or "").strip()
        if not instr:
            continue
        raw_opts = raw_q.get("options") or []
        options: list[OptionSpec] = []
        if kind == "noul":
            # Canonical order strictly ["false", "true"] matching parse_tern_parquet_row
            desc_false = "The proposition is false or the answer is no."
            desc_true = "The proposition is true or the answer is yes."
            for o in raw_opts:
                if isinstance(o, Mapping):
                    oid = str(o.get("id") or o.get("label") or "").strip().lower()
                    if oid in _NEGATIVE_NOUL_KEYS and o.get("description"):
                        desc_false = str(o["description"])
                    elif oid in _POSITIVE_NOUL_KEYS and o.get("description"):
                        desc_true = str(o["description"])
            options = [
                OptionSpec(id="false", label="false", description=desc_false),
                OptionSpec(id="true", label="true", description=desc_true),
            ]
        else:
            for o_idx, o in enumerate(raw_opts):
                if isinstance(o, Mapping):
                    oid = str(o.get("id") or o_idx).strip()
                    olabel = str(o.get("label") or oid).strip()
                    odesc = str(o.get("description") or olabel).strip()
                    options.append(OptionSpec(id=oid, label=olabel, description=odesc))
                else:
                    options.append(OptionSpec(id=str(o_idx), label=str(o_idx), description=str(o)))
        if len(options) < 2:
            continue
        questions.append(
            DecisionQuestion(
                qid=qid,
                kind=kind,  # type: ignore[arg-type]
                prompt=instr,
                options=options,
                target_probs=[],
            )
        )
    return state, questions


def _serialize_answered_row(
    *,
    row_id: str,
    slice_name: str,
    topic: str,
    state: str,
    q: DecisionQuestion,
    probs: Sequence[float],
) -> dict[str, Any]:
    """Serializes one Jev-answered question row compatible with `parse_tern_parquet_row`."""
    if q.kind == "noul":
        q_dict = {
            q.qid: {
                "type": "noul",
                "instructions": q.prompt,
                "criteria": {
                    "false": q.options[0].description or "false",
                    "true": q.options[1].description or "true",
                },
            }
        }
        p_false = round(float(probs[0]), 6)
        p_true = round(float(probs[1]), 6)
        g_dict = {
            q.qid: {
                "type": "noul",
                "noul": p_true,
                "probabilities": {"false": p_false, "true": p_true},
            }
        }
        tp_dict = {q.qid: {"probabilities": {"false": p_false, "true": p_true}}}
    elif q.kind == "score":
        q_dict = {
            q.qid: {
                "type": "score",
                "instructions": q.prompt,
                "criteria": [opt.description or opt.label or opt.id for opt in q.options],
            }
        }
        pmap = {str(idx): round(float(p), 6) for idx, p in enumerate(probs)}
        g_dict = {q.qid: {"type": "score", "probabilities": pmap}}
        tp_dict = {q.qid: {"probabilities": pmap}}
    else:
        q_dict = {
            q.qid: {
                "type": "choice",
                "instructions": q.prompt,
                "criteria": {opt.id: (opt.description or opt.label or opt.id) for opt in q.options},
            }
        }
        pmap = {opt.id: round(float(p), 6) for opt, p in zip(q.options, probs)}
        g_dict = {q.qid: {"type": "choice", "probabilities": pmap}}
        tp_dict = {q.qid: {"probabilities": pmap}}

    return {
        "id": row_id,
        "source_family": f"autoresearch/{slice_name}",
        "source": f"autoresearch/{topic}",
        "workflow": topic,
        "state": state,
        "questions": json.dumps(q_dict, ensure_ascii=False),
        "gold": json.dumps(g_dict, ensure_ascii=False),
        "teacher_probs": json.dumps(tp_dict, ensure_ascii=False),
    }


_JEV_META_SELF_CONTAINED = "__jev_meta_self_contained"
_JEV_META_NONTRIVIAL = "__jev_meta_nontrivial"
_JEV_META_CONTRAST = "__jev_meta_contrast"
_JEV_META_QIDS: frozenset[str] = frozenset(
    {_JEV_META_SELF_CONTAINED, _JEV_META_NONTRIVIAL, _JEV_META_CONTRAST}
)


def _build_jev_quality_meta_questions(topic: str, rationale: str) -> list[DecisionQuestion]:
    """Atomic quality-gate meta-questions bundled into the same Jev labeling request."""
    focus = f"{topic}: {rationale}".strip(": ")
    return [
        DecisionQuestion(
            qid=_JEV_META_SELF_CONTAINED,
            kind="noul",
            prompt="Can a careful reader settle the questions from this state alone without guessing missing facts?",
            options=[
                OptionSpec(id="false", label="false", description="Key facts are missing, contradictory, or ambiguous."),
                OptionSpec(id="true", label="true", description="The state contains all facts needed to settle the questions clearly."),
            ],
            target_probs=[],
        ),
        DecisionQuestion(
            qid=_JEV_META_NONTRIVIAL,
            kind="noul",
            prompt="Does answering these questions require subtle reasoning over evidence, negation, or rubric boundaries rather than obvious keyword matching?",
            options=[
                OptionSpec(id="false", label="false", description="The answer is obvious from surface keywords or trivial phrasing."),
                OptionSpec(id="true", label="true", description="The answer requires careful reading of subtle evidence, constraints, or boundaries."),
            ],
            target_probs=[],
        ),
        DecisionQuestion(
            qid=_JEV_META_CONTRAST,
            kind="score",
            prompt=f"How sharply does this episode test the target distinction ({focus or 'decision boundary'})?",
            options=[
                OptionSpec(id="0", label="0", description="Generic boilerplate that does not test a clear decision boundary."),
                OptionSpec(id="1", label="1", description="Tests the topic moderately but with weak or predictable distractors."),
                OptionSpec(id="2", label="2", description="Sharp, realistic contrast that directly stresses the target failure mode."),
            ],
            target_probs=[],
        ),
    ]


class JevSliceAnswerer:
    """Firewalled Jev teacher answerer wrapping `TypeSafeJevTeacher` (or `answer_fn`) + `JsonDiskCache`."""

    def __init__(
        self,
        *,
        model: str = "jev-latest",
        api_key: str | None = None,
        secrets_path: str | Path = DEFAULT_SECRETS_PATH,
        teacher: TypeSafeJevTeacher | None = None,
        answer_fn: Callable[[Any, Sequence[DecisionQuestion]], DecisionTeacherResponse] | None = None,
        cache: JsonDiskCache | None = None,
        max_concurrency: int = 8,
        min_prob_spread: float = 0.01,
        enable_quality_gate: bool = False,
        min_self_contained: float = 0.55,
        min_nontrivial: float = 0.45,
    ) -> None:
        self.model = str(model)
        self._answer_fn = answer_fn
        self._owns_teacher = teacher is None and answer_fn is None
        self._teacher = teacher
        self._api_key = api_key
        self._secrets_path = secrets_path
        self.cache = cache
        self.max_concurrency = max(1, int(max_concurrency))
        self.min_prob_spread = float(min_prob_spread)
        self.enable_quality_gate = bool(enable_quality_gate)
        self.min_self_contained = float(min_self_contained)
        self.min_nontrivial = float(min_nontrivial)

    def _get_teacher(self) -> TypeSafeJevTeacher:
        if self._teacher is None:
            self._teacher = TypeSafeJevTeacher(
                model=self.model,
                api_key=self._api_key,
                secrets_path=self._secrets_path,
                max_concurrency=self.max_concurrency,
            )
            self._owns_teacher = True
        return self._teacher

    def close(self) -> None:
        if self._owns_teacher and self._teacher is not None:
            self._teacher.close()
            self._teacher = None

    def __enter__(self) -> "JevSliceAnswerer":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _answer_one_episode(
        self,
        state: str,
        questions: Sequence[DecisionQuestion],
    ) -> DecisionTeacherResponse:
        if self.cache is not None:
            q_sig = [
                {
                    "qid": q.qid,
                    "kind": q.kind,
                    "prompt": q.prompt,
                    "options": [(o.id, o.label, o.description) for o in q.options],
                }
                for q in questions
            ]
            ckey = self.cache.make_key("jev_answer", {"model": self.model, "state": state, "questions": q_sig})
            cached = self.cache.get(ckey)
            if isinstance(cached, dict) and "answers" in cached and "score_complete" in cached:
                return DecisionTeacherResponse(
                    teacher_name=str(cached.get("teacher_name", "typesafe_jev")),
                    model=str(cached.get("model", self.model)),
                    answers={str(k): [float(x) for x in v] for k, v in cached["answers"].items()},
                    score_complete={str(k): bool(v) for k, v in cached["score_complete"].items()},
                    refusals=list(cached.get("refusals") or []),
                    usage=dict(cached.get("usage") or {}),
                    latency_ms=float(cached.get("latency_ms", 0.0)),
                    estimated_cost_usd=float(cached.get("estimated_cost_usd", 0.0)),
                )
        else:
            ckey = ""

        if self._answer_fn is not None:
            resp = self._answer_fn(state, questions)
        else:
            resp = self._get_teacher().score_sync(state, questions)

        if self.cache is not None:
            self.cache.set(ckey, resp.to_summary_dict())
        return resp

    def answer_candidate(
        self,
        candidate: Mapping[str, Any],
        firewall: SixGramFirewall,
    ) -> tuple[DataSlice | None, dict[str, Any]]:
        """Firewalls episodes BEFORE calling Jev, enforces zero-mass/refusal quarantine & flatness checks."""
        slice_id = str(candidate.get("id") or candidate.get("name") or "slice")
        slice_name = str(candidate.get("name") or "slice")
        topic = str(candidate.get("topic") or "general")
        rationale = str(candidate.get("rationale") or "")
        episodes = list(candidate.get("episodes") or [])

        stats: dict[str, Any] = {
            "episodes_seen": len(episodes),
            "episodes_clean": 0,
            "contaminated_dropped": 0,
            "contamination_reasons": {},
            "quality_dropped": 0,
            "mean_quality_score": 1.0,
            "row_quality": {},
            "questions_seen": 0,
            "questions_admitted": 0,
            "questions_quarantined": 0,
            "refusals": 0,
            "flat_rejected": False,
        }

        clean_jobs: list[tuple[int, str, list[DecisionQuestion]]] = []
        local_hashes: set[str] = set()
        for ep_idx, ep in enumerate(episodes):
            if not isinstance(ep, Mapping):
                continue
            state, questions = _episode_to_questions(ep, ep_idx)
            # Strip any accidental reserved meta-question IDs from proposer output
            questions = [q for q in questions if q.qid not in _JEV_META_QIDS]
            if not state or not questions:
                continue
            # Firewall check strictly BEFORE any Jev call!
            leaked, reason = firewall.check_contaminated(state, dedup_train=False)
            if leaked:
                stats["contaminated_dropped"] += 1
                stats["contamination_reasons"][reason] = stats["contamination_reasons"].get(reason, 0) + 1
                continue
            h = firewall.norm_hash(state)
            if h in local_hashes:
                stats["contaminated_dropped"] += 1
                stats["contamination_reasons"]["duplicate_in_slice"] = (
                    stats["contamination_reasons"].get("duplicate_in_slice", 0) + 1
                )
                continue
            local_hashes.add(h)
            clean_jobs.append((ep_idx, state, questions))

        stats["episodes_clean"] = len(clean_jobs)
        if not clean_jobs:
            return None, stats

        meta_qs = _build_jev_quality_meta_questions(topic, rationale) if self.enable_quality_gate else []

        def _run_job(job: tuple[int, str, list[DecisionQuestion]]) -> DecisionTeacherResponse:
            _idx, st, qs = job
            call_qs = list(qs) + list(meta_qs) if meta_qs else list(qs)
            return self._answer_one_episode(st, call_qs)

        # Answer clean episodes (parallelized via context-managed ThreadPoolExecutor)
        if self.max_concurrency > 1 and len(clean_jobs) > 1:
            with ThreadPoolExecutor(max_workers=min(self.max_concurrency, len(clean_jobs))) as pool:
                responses = list(pool.map(_run_job, clean_jobs))
        else:
            responses = [_run_job(job) for job in clean_jobs]

        rows: list[dict[str, Any]] = []
        admitted_probs_by_sig: list[list[float]] = []
        ep_qualities: list[float] = []

        for (ep_idx, state, questions), resp in zip(clean_jobs, responses):
            refusal_set = set(resp.refusals or ())
            stats["refusals"] += len([r for r in refusal_set if r not in _JEV_META_QIDS])

            q_score = 1.0
            if self.enable_quality_gate:
                p_sc_vec = _validate_prob_vector(resp.answers.get(_JEV_META_SELF_CONTAINED) or [], 2)
                p_nt_vec = _validate_prob_vector(resp.answers.get(_JEV_META_NONTRIVIAL) or [], 2)
                p_ct_vec = _validate_prob_vector(resp.answers.get(_JEV_META_CONTRAST) or [], 3)
                p_self_contained = float(p_sc_vec[1]) if p_sc_vec is not None else 1.0
                p_nontrivial = float(p_nt_vec[1]) if p_nt_vec is not None else 1.0
                if p_ct_vec is not None:
                    exp_contrast = (0.0 * p_ct_vec[0] + 0.5 * p_ct_vec[1] + 1.0 * p_ct_vec[2])
                else:
                    exp_contrast = 0.75
                q_score = p_self_contained * p_nontrivial * (0.4 + 0.6 * exp_contrast)
                if p_self_contained < self.min_self_contained or p_nontrivial < self.min_nontrivial:
                    stats["quality_dropped"] += 1
                    continue

            ep_qualities.append(q_score)
            for q in questions:
                if q.qid in _JEV_META_QIDS:
                    continue
                stats["questions_seen"] += 1
                if q.qid in refusal_set or not resp.score_complete.get(q.qid, False):
                    stats["questions_quarantined"] += 1
                    continue
                raw_vec = resp.answers.get(q.qid)
                if raw_vec is None:
                    stats["questions_quarantined"] += 1
                    continue
                valid_vec = _validate_prob_vector(raw_vec, len(q.options))
                if valid_vec is None:
                    stats["questions_quarantined"] += 1
                    continue

                row_id = f"{slice_id}_ep{ep_idx}_{q.qid}"
                rows.append(
                    _serialize_answered_row(
                        row_id=row_id,
                        slice_name=slice_name,
                        topic=topic,
                        state=state,
                        q=q,
                        probs=valid_vec,
                    )
                )
                stats["row_quality"][row_id] = round(float(q_score), 6)
                admitted_probs_by_sig.append(valid_vec)
                stats["questions_admitted"] += 1

        if ep_qualities:
            stats["mean_quality_score"] = round(float(np.mean(ep_qualities)), 4)

        if not rows:
            return None, stats

        # Flat / degenerate slice check (when >= 2 rows and min_prob_spread > 0)
        if len(admitted_probs_by_sig) >= 2 and self.min_prob_spread > 0.0:
            max_p_vals = [max(v) for v in admitted_probs_by_sig]
            first_p_vals = [v[0] for v in admitted_probs_by_sig]
            spread = max(float(np.std(max_p_vals)), float(np.std(first_p_vals)))
            same_argmax = len({int(np.argmax(v)) for v in admitted_probs_by_sig}) == 1
            if same_argmax and spread < self.min_prob_spread:
                stats["flat_rejected"] = True
                return None, stats

        return (
            DataSlice(
                slice_id=slice_id,
                name=slice_name,
                topic=topic,
                rationale=rationale,
                rows=rows,
                stats=stats,
            ),
            stats,
        )


# -----------------------------------------------------------------------------
# 4b. Jev-as-Selector ("Judgments from Jev, Decisions in Code")
# -----------------------------------------------------------------------------

_TRIAGE_FAILURE_MODES: tuple[tuple[str, str], ...] = (
    ("negation_or_exclusion", "Misreading negation, absence, exceptions, or exclusion clauses."),
    ("missing_vs_contradicted_evidence", "Confusing missing/unmentioned facts with explicitly contradicted claims."),
    ("tool_arg_readiness", "Calling a tool when required arguments are missing or failing to call when ready."),
    ("ordinal_boundary", "Mis-calibrating ordered score rubric boundaries or adjacent severity levels."),
    ("entity_role_binding", "Mixing up which entity, speaker, or timeline event holds a specific attribute."),
    ("arts_or_nuance_judgment", "Missing subtle tone, rhetorical stance, moral/social nuance, or preference criteria."),
    ("knowledge_recall_gap", "Lacking domain background facts needed beyond the literal text."),
)


def _kl_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    kl = 0.0
    for pi, qi in zip(p, q):
        pf = max(0.0, float(pi))
        if pf > 1e-12:
            qf = max(1e-9, float(qi))
            kl += pf * math.log(pf / qf)
    return max(0.0, float(kl))


class JevFailureTriager:
    """Uses Jev to classify Herb-150M's worst `read`-split misses; code ranks actionable failure modes."""

    def __init__(
        self,
        *,
        model: str = "jev-latest",
        api_key: str | None = None,
        secrets_path: str | Path = DEFAULT_SECRETS_PATH,
        teacher: TypeSafeJevTeacher | None = None,
        answer_fn: Callable[[Any, Sequence[DecisionQuestion]], DecisionTeacherResponse] | None = None,
        cache: JsonDiskCache | None = None,
        max_concurrency: int = 8,
        top_k: int = 24,
    ) -> None:
        self.model = str(model)
        self._answer_fn = answer_fn
        self._owns_teacher = teacher is None and answer_fn is None
        self._teacher = teacher
        self._api_key = api_key
        self._secrets_path = secrets_path
        self.cache = cache
        self.max_concurrency = max(1, int(max_concurrency))
        self.top_k = max(1, int(top_k))

    def _get_teacher(self) -> TypeSafeJevTeacher:
        if self._teacher is None:
            self._teacher = TypeSafeJevTeacher(
                model=self.model,
                api_key=self._api_key,
                secrets_path=self._secrets_path,
                max_concurrency=self.max_concurrency,
            )
            self._owns_teacher = True
        return self._teacher

    def close(self) -> None:
        if self._owns_teacher and self._teacher is not None:
            self._teacher.close()
            self._teacher = None

    def __enter__(self) -> "JevFailureTriager":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    @staticmethod
    def _build_triage_questions() -> list[DecisionQuestion]:
        return [
            DecisionQuestion(
                qid="failure_pattern",
                kind="choice",
                prompt="Which failure pattern best explains why `student_answer` disagreed with `gold_answer`?",
                options=[OptionSpec(id=fid, label=fid, description=desc) for fid, desc in _TRIAGE_FAILURE_MODES],
                target_probs=[],
            ),
            DecisionQuestion(
                qid="gold_unambiguous",
                kind="noul",
                prompt="Is `gold_answer` unambiguously settled by `state` alone without label noise?",
                options=[
                    OptionSpec(id="false", label="false", description="The state is ambiguous or experts could dispute the label."),
                    OptionSpec(id="true", label="true", description="The state clearly settles the gold answer."),
                ],
                target_probs=[],
            ),
            DecisionQuestion(
                qid="contrastive_fixable",
                kind="noul",
                prompt="Would contrasting minimal-pair synthetic training examples directly teach this distinction?",
                options=[
                    OptionSpec(id="false", label="false", description="This error mainly reflects pure trivia recall or unfixable noise."),
                    OptionSpec(id="true", label="true", description="Minimal-pair contrasting examples would directly sharpen this decision boundary."),
                ],
                target_probs=[],
            ),
        ]

    def _triage_one(self, miss_state: dict[str, Any], questions: Sequence[DecisionQuestion]) -> DecisionTeacherResponse:
        if self.cache is not None:
            ckey = self.cache.make_key("jev_triage_miss", {"model": self.model, "state": miss_state})
            cached = self.cache.get(ckey)
            if isinstance(cached, dict) and "answers" in cached and "score_complete" in cached:
                return DecisionTeacherResponse(
                    teacher_name=str(cached.get("teacher_name", "typesafe_jev")),
                    model=str(cached.get("model", self.model)),
                    answers={str(k): [float(x) for x in v] for k, v in cached["answers"].items()},
                    score_complete={str(k): bool(v) for k, v in cached["score_complete"].items()},
                    refusals=list(cached.get("refusals") or []),
                    usage=dict(cached.get("usage") or {}),
                    latency_ms=float(cached.get("latency_ms", 0.0)),
                    estimated_cost_usd=float(cached.get("estimated_cost_usd", 0.0)),
                )
        else:
            ckey = ""

        if self._answer_fn is not None:
            resp = self._answer_fn(miss_state, questions)
        else:
            resp = self._get_teacher().score_sync(miss_state, questions)

        if self.cache is not None:
            self.cache.set(ckey, resp.to_summary_dict())
        return resp

    def triage_misses(
        self,
        read_items: Sequence[EvalItem],
        predictions: Mapping[str, Sequence[float]],
        *,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """Triages Herb-150M's worst `read`-split misses with Jev and ranks actionable failure modes in code."""
        t0 = time.perf_counter()
        cap = max(1, int(top_k if top_k is not None else self.top_k))
        ranked_misses: list[tuple[float, float, EvalItem, list[float]]] = []
        for it in read_items:
            pred = predictions.get(it.item_id)
            if pred is None:
                continue
            p_list = [float(x) for x in pred]
            _pg, _cw, _wrong, _hard, prio = compute_mining_priority(it.gold_probs, p_list)
            kl = _kl_divergence(it.gold_probs, p_list)
            ranked_misses.append((prio, kl, it, p_list))

        ranked_misses.sort(key=lambda x: (-x[0], -x[1]))
        selected = ranked_misses[:cap]
        if not selected:
            return {
                "n_triaged": 0,
                "noisy_miss_fraction": 0.0,
                "failure_modes": [],
                "topic_weights": {},
                "brief": "No read-split misses available for triage.",
                "elapsed_s": 0.0,
            }

        questions = self._build_triage_questions()
        jobs: list[tuple[float, EvalItem, dict[str, Any]]] = []
        for _prio, kl, it, p_list in selected:
            gold_opt = it.question.options[it.gold_index]
            pred_idx = int(np.argmax(p_list))
            pred_opt = it.question.options[pred_idx]
            st_snip = " ".join(it.state_text.split())
            if len(st_snip) > 600:
                st_snip = st_snip[:597] + "..."
            miss_state = {
                "topic": it.topic,
                "question_kind": it.kind,
                "state": st_snip,
                "question": it.question.prompt,
                "gold_answer": f"{gold_opt.id}: {gold_opt.description}".strip(": "),
                "student_answer": f"{pred_opt.id}: {pred_opt.description}".strip(": "),
                "student_p_gold": round(float(p_list[it.gold_index]), 4),
            }
            jobs.append((kl, it, miss_state))

        if self.max_concurrency > 1 and len(jobs) > 1:
            with ThreadPoolExecutor(max_workers=min(self.max_concurrency, len(jobs))) as pool:
                responses = list(pool.map(lambda j: self._triage_one(j[2], questions), jobs))
        else:
            responses = [self._triage_one(j[2], questions) for j in jobs]

        mode_names = [m[0] for m in _TRIAGE_FAILURE_MODES]
        mode_weights: dict[str, float] = {m: 0.0 for m in mode_names}
        mode_topics: dict[str, dict[str, float]] = {m: {} for m in mode_names}
        topic_weights: dict[str, float] = {}
        noisy_count = 0

        for (kl, it, _ms), resp in zip(jobs, responses):
            p_unamb_vec = _validate_prob_vector(resp.answers.get("gold_unambiguous") or [], 2)
            p_fix_vec = _validate_prob_vector(resp.answers.get("contrastive_fixable") or [], 2)
            p_mode_vec = _validate_prob_vector(resp.answers.get("failure_pattern") or [], len(mode_names))
            p_unamb = float(p_unamb_vec[1]) if p_unamb_vec is not None else 0.75
            p_fix = float(p_fix_vec[1]) if p_fix_vec is not None else 0.75
            if p_unamb < 0.5:
                noisy_count += 1
            actionable_w = max(1e-4, kl) * p_unamb * p_fix
            topic_weights[it.topic] = topic_weights.get(it.topic, 0.0) + actionable_w
            if p_mode_vec is not None:
                for m_name, prob in zip(mode_names, p_mode_vec):
                    w = actionable_w * float(prob)
                    mode_weights[m_name] += w
                    mode_topics[m_name][it.topic] = mode_topics[m_name].get(it.topic, 0.0) + w

        tot_w = sum(mode_weights.values()) or 1.0
        desc_map = dict(_TRIAGE_FAILURE_MODES)
        ranked_modes = sorted(mode_weights.items(), key=lambda kv: -kv[1])
        failure_modes: list[dict[str, Any]] = []
        for m_name, w in ranked_modes:
            if w <= 0.0:
                continue
            top_t = sorted(mode_topics[m_name].items(), key=lambda kv: -kv[1])
            failure_modes.append(
                {
                    "failure_mode": m_name,
                    "description": desc_map[m_name],
                    "weight": round(float(w), 4),
                    "share": round(float(w / tot_w), 4),
                    "top_topics": [t for t, _tw in top_t[:3]],
                }
            )

        noisy_frac = round(float(noisy_count) / max(1, len(jobs)), 4)
        brief_lines = [
            f"Jev failure-mode triage over {len(jobs)} worst read misses (noisy_frac={noisy_frac:.2f}):"
        ]
        for fm in failure_modes[:5]:
            brief_lines.append(
                f"  - {fm['failure_mode']} ({fm['share']*100:.1f}% actionable KL, topics={','.join(fm['top_topics'])}): {fm['description']}"
            )
        return {
            "n_triaged": len(jobs),
            "noisy_miss_fraction": noisy_frac,
            "failure_modes": failure_modes,
            "topic_weights": {k: round(v, 4) for k, v in sorted(topic_weights.items(), key=lambda kv: -kv[1])},
            "brief": "\n".join(brief_lines),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }


def rank_and_filter_slices_with_herb(
    slices: Sequence[DataSlice],
    scorer: Any,
    model_ref: str,
    *,
    min_mean_kl: float = 0.02,
    min_row_kl: float = 0.005,
    top_k_slices: int | None = None,
) -> tuple[list[DataSlice], dict[str, Any]]:
    """Scores Jev-answered candidate slices with Herb-150M and prioritizes high-KL, high-quality rows."""
    if not slices:
        return [], {"slices_in": 0, "slices_kept": 0, "rows_in": 0, "rows_kept": 0, "mean_kl": 0.0}

    eval_items: list[EvalItem] = []
    row_lookup: list[tuple[int, int, str]] = []
    for s_idx, ds in enumerate(slices):
        for r_idx, row in enumerate(ds.rows):
            parsed, _q = _parse_row_to_eval_items(row, row_idx=r_idx, source_name=ds.name, topic_override=ds.topic)
            if parsed:
                it = parsed[0]
                it.item_id = f"prefilter_s{s_idx}_r{r_idx}_{it.item_id}"
                eval_items.append(it)
                row_lookup.append((s_idx, r_idx, str(row.get("id") or "")))

    if not eval_items:
        return list(slices), {"slices_in": len(slices), "slices_kept": len(slices), "rows_in": 0, "rows_kept": 0, "mean_kl": 0.0}

    preds = scorer.score(eval_items, model_ref=model_ref)
    per_slice_rows: dict[int, list[tuple[float, float, dict[str, Any]]]] = {i: [] for i in range(len(slices))}
    all_kls: list[float] = []

    for it, (s_idx, r_idx, orig_rid) in zip(eval_items, row_lookup):
        pred = preds.get(it.item_id)
        if pred is None:
            continue
        kl = _kl_divergence(it.gold_probs, pred)
        all_kls.append(kl)
        q_map = slices[s_idx].stats.get("row_quality") or {}
        q_score = float(q_map.get(orig_rid, 1.0))
        prio = q_score * kl
        per_slice_rows[s_idx].append((prio, kl, slices[s_idx].rows[r_idx]))

    scored_slices: list[tuple[float, DataSlice]] = []
    rows_in = sum(len(s.rows) for s in slices)
    rows_kept = 0
    for s_idx, ds in enumerate(slices):
        entries = per_slice_rows.get(s_idx) or []
        if not entries:
            continue
        mean_kl = float(np.mean([e[1] for e in entries]))
        mean_prio = float(np.mean([e[0] for e in entries]))
        if mean_kl < float(min_mean_kl):
            continue
        kept_entries = [e for e in entries if e[1] >= float(min_row_kl)] or sorted(entries, key=lambda x: -x[0])[: max(2, len(entries) // 2)]
        kept_entries.sort(key=lambda x: -x[0])
        new_stats = dict(ds.stats)
        new_stats["herb_mean_kl"] = round(mean_kl, 5)
        new_stats["herb_priority"] = round(mean_prio, 5)
        new_stats["rows_after_herb_filter"] = len(kept_entries)
        scored_slices.append(
            (
                mean_prio,
                DataSlice(
                    slice_id=ds.slice_id,
                    name=ds.name,
                    topic=ds.topic,
                    rationale=ds.rationale,
                    rows=[e[2] for e in kept_entries],
                    stats=new_stats,
                ),
            )
        )

    scored_slices.sort(key=lambda x: -x[0])
    if top_k_slices is not None and int(top_k_slices) > 0:
        scored_slices = scored_slices[: int(top_k_slices)]
    final_slices = [ds for _p, ds in scored_slices]
    rows_kept = sum(len(s.rows) for s in final_slices)
    return final_slices, {
        "slices_in": len(slices),
        "slices_kept": len(final_slices),
        "rows_in": rows_in,
        "rows_kept": rows_kept,
        "mean_kl": round(float(np.mean(all_kls)) if all_kls else 0.0, 5),
    }


@dataclass
class StrategyDirective:
    """Deterministic code-decided wave intervention derived from Jev judgments + telemetry."""

    action: str
    guidance: str
    suggested_batch_mode: str = "batch"
    lr_scale: float = 1.0
    jev_judgments: dict[str, Any] = field(default_factory=dict)


class JevStrategySelector:
    """Uses Jev to judge why recent slices missed; deterministic code truth table chooses the next intervention."""

    _MISMATCH_OPTIONS: tuple[tuple[str, str], ...] = (
        ("too_easy_for_student", "Synthetic episodes are too easy or obvious so the student already predicts them correctly."),
        ("off_target_failure_mode", "Synthetic episodes target different error patterns than the remaining misses."),
        ("over_narrow_or_overfit", "Synthetic slices are too narrow or repetitive, causing overfitting on check."),
        ("ambiguous_or_weak_contrast", "Synthetic questions lack crisp minimal-pair contrast or have ambiguous states."),
        ("calibration_or_lr_drift", "Accuracy held steady while probability calibration or NLL drifted slightly."),
    )

    def __init__(
        self,
        *,
        model: str = "jev-latest",
        api_key: str | None = None,
        secrets_path: str | Path = DEFAULT_SECRETS_PATH,
        teacher: TypeSafeJevTeacher | None = None,
        answer_fn: Callable[[Any, Sequence[DecisionQuestion]], DecisionTeacherResponse] | None = None,
        cache: JsonDiskCache | None = None,
    ) -> None:
        self.model = str(model)
        self._answer_fn = answer_fn
        self._owns_teacher = teacher is None and answer_fn is None
        self._teacher = teacher
        self._api_key = api_key
        self._secrets_path = secrets_path
        self.cache = cache

    def _get_teacher(self) -> TypeSafeJevTeacher:
        if self._teacher is None:
            self._teacher = TypeSafeJevTeacher(
                model=self.model,
                api_key=self._api_key,
                secrets_path=self._secrets_path,
                max_concurrency=2,
            )
            self._owns_teacher = True
        return self._teacher

    def close(self) -> None:
        if self._owns_teacher and self._teacher is not None:
            self._teacher.close()
            self._teacher = None

    def __enter__(self) -> "JevStrategySelector":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def select(
        self,
        rejected_notes: Sequence[str],
        *,
        triage_brief: str = "",
        mean_herb_jev_kl: float | None = None,
        ece_delta: float = 0.0,
    ) -> StrategyDirective:
        state = {
            "recent_rejections": list(rejected_notes[-8:]),
            "triage_summary": triage_brief[:800],
            "mean_herb_jev_kl": round(float(mean_herb_jev_kl), 4) if mean_herb_jev_kl is not None else None,
            "recent_ece_delta": round(float(ece_delta), 4),
        }
        questions = [
            DecisionQuestion(
                qid="slices_repetitive",
                kind="noul",
                prompt="Do the recent rejected candidate slices repeat overly similar scenarios or surface patterns?",
                options=[
                    OptionSpec(id="false", label="false", description="The rejected slices cover genuinely distinct scenarios."),
                    OptionSpec(id="true", label="true", description="The rejected slices are structurally repetitive or narrow."),
                ],
                target_probs=[],
            ),
            DecisionQuestion(
                qid="mismatch_cause",
                kind="choice",
                prompt="What is the primary mismatch between the rejected synthetic slices and the remaining misses?",
                options=[OptionSpec(id=oid, label=oid, description=desc) for oid, desc in self._MISMATCH_OPTIONS],
                target_probs=[],
            ),
        ]
        if self.cache is not None:
            ckey = self.cache.make_key("jev_strategy_select", {"model": self.model, "state": state})
            cached = self.cache.get(ckey)
            if isinstance(cached, dict) and "answers" in cached and "score_complete" in cached:
                resp = DecisionTeacherResponse(
                    teacher_name=str(cached.get("teacher_name", "typesafe_jev")),
                    model=str(cached.get("model", self.model)),
                    answers={str(k): [float(x) for x in v] for k, v in cached["answers"].items()},
                    score_complete={str(k): bool(v) for k, v in cached["score_complete"].items()},
                )
            else:
                resp = self._answer_fn(state, questions) if self._answer_fn is not None else self._get_teacher().score_sync(state, questions)
                self.cache.set(ckey, resp.to_summary_dict())
        else:
            resp = self._answer_fn(state, questions) if self._answer_fn is not None else self._get_teacher().score_sync(state, questions)

        p_rep_vec = _validate_prob_vector(resp.answers.get("slices_repetitive") or [], 2)
        p_cause_vec = _validate_prob_vector(resp.answers.get("mismatch_cause") or [], len(self._MISMATCH_OPTIONS))
        p_rep = float(p_rep_vec[1]) if p_rep_vec is not None else 0.0
        cause_id = (
            self._MISMATCH_OPTIONS[int(np.argmax(p_cause_vec))][0]
            if p_cause_vec is not None
            else "too_easy_for_student"
        )
        judgments = {
            "p_slices_repetitive": round(p_rep, 4),
            "top_mismatch_cause": cause_id,
            "mismatch_probs": (
                {self._MISMATCH_OPTIONS[i][0]: round(float(p), 4) for i, p in enumerate(p_cause_vec)}
                if p_cause_vec is not None
                else {}
            ),
        }

        # Deterministic code truth table
        if (mean_herb_jev_kl is not None and mean_herb_jev_kl < 0.03) or cause_id == "too_easy_for_student":
            return StrategyDirective(
                action="generate_harder_contrasts",
                guidance=(
                    "Previous episodes were too easy for Herb-150M. Generate harder boundary cases with "
                    "plausible distractors, negated clauses, and near-miss options where surface cues mislead."
                ),
                suggested_batch_mode="batch",
                lr_scale=1.0,
                jev_judgments=judgments,
            )
        if p_rep >= 0.65 or cause_id == "over_narrow_or_overfit":
            return StrategyDirective(
                action="increase_episode_diversity",
                guidance=(
                    "Previous slices were too narrow/repetitive. Broaden domains, sentence structures, "
                    "and question kinds (mix noul, choice, and score) across 12-16 varied episodes per slice."
                ),
                suggested_batch_mode="batch",
                lr_scale=0.85,
                jev_judgments=judgments,
            )
        if ece_delta > 0.008 or cause_id == "calibration_or_lr_drift":
            return StrategyDirective(
                action="lower_lr_or_anchor_soup",
                guidance=(
                    "Calibration drifted while accuracy held steady. Include balanced uncertain/moderate-evidence "
                    "cases alongside decisive contrasts so probabilities stay well-calibrated."
                ),
                suggested_batch_mode="batch",
                lr_scale=0.7,
                jev_judgments=judgments,
            )
        if cause_id == "off_target_failure_mode":
            return StrategyDirective(
                action="rebalance_topic_mix",
                guidance=(
                    "Previous slices missed the dominant error modes. Strictly focus each new slice on the "
                    "top ranked failure modes and weak topics from the Jev triage report."
                ),
                suggested_batch_mode="batch",
                lr_scale=1.0,
                jev_judgments=judgments,
            )
        return StrategyDirective(
            action="tighten_contrastive_pairs",
            guidance=(
                "Construct minimal-pair episodes where two states differ by a single critical fact, "
                "negation, or missing argument that flips the correct decision."
            ),
            suggested_batch_mode="batch",
            lr_scale=1.0,
            jev_judgments=judgments,
        )


def export_slices_dataset(
    slices: Sequence[DataSlice],
    out_dir: str | Path,
    *,
    stem: str = "autoresearch_train",
) -> dict[str, Any]:
    """Exports accepted slices to `.jsonl` (always) and `.parquet` (when `pyarrow` is installed)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    for s in slices:
        all_rows.extend(s.rows)

    jsonl_path = out / f"{stem}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    parquet_path_str: str | None = None
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq_path = out / f"{stem}.parquet"
        cols = ("id", "source_family", "source", "workflow", "state", "questions", "gold", "teacher_probs")
        table = pa.table({c: [str(r.get(c, "")) for r in all_rows] for c in cols})
        pq.write_table(table, str(pq_path), compression="zstd")
        parquet_path_str = str(pq_path)
    except ImportError:
        parquet_path_str = None

    with jsonl_path.open("rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()

    return {
        "jsonl_path": str(jsonl_path),
        "parquet_path": parquet_path_str,
        "num_rows": len(all_rows),
        "num_slices": len(slices),
        "sha256": digest,
    }


def _export_eval_items_to_parquet(items: Sequence[EvalItem], out_path: Path) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [
        _serialize_answered_row(
            row_id=it.item_id,
            slice_name=it.family_id,
            topic=it.topic,
            state=it.state_text,
            q=it.question,
            probs=it.gold_probs,
        )
        for it in items
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = ("id", "source_family", "source", "workflow", "state", "questions", "gold", "teacher_probs")
    table = pa.table({c: [str(r.get(c, "")) for r in rows] for c in cols})
    pq.write_table(table, str(out_path), compression="zstd")
    return out_path


# -----------------------------------------------------------------------------
# 5. Herb Scorers (Endpoint, Local Checkpoint, Callable)
# -----------------------------------------------------------------------------


def _default_endpoint_post(
    url: str,
    headers: Mapping[str, str],
    payload: Mapping[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST", headers=dict(headers))
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {err.code} from {url}: {detail}") from err


def _item_to_endpoint_question_spec(item: EvalItem) -> dict[str, Any]:
    q = item.question
    if q.kind == "noul":
        return {"type": "noul", "instructions": q.prompt}
    if q.kind == "score":
        return {
            "type": "score",
            "instructions": q.prompt,
            "criteria": [opt.description or opt.label or opt.id for opt in q.options],
        }
    return {
        "type": "choice",
        "instructions": q.prompt,
        "criteria": {opt.id: (opt.description or opt.label or opt.id) for opt in q.options},
    }


def _parse_endpoint_answer(ans: Any, item: EvalItem) -> list[float]:
    if not isinstance(ans, Mapping):
        raise ValueError(f"Malformed endpoint answer for {item.item_id}: expected mapping, got {type(ans).__name__}")
    q = item.question
    if q.kind == "noul":
        p_true: float | None = None
        if ans.get("noul") is not None and not isinstance(ans.get("noul"), bool):
            p_true = float(ans["noul"])
        elif isinstance(ans.get("probabilities"), Mapping):
            pmap = ans["probabilities"]
            if "true" in pmap and not isinstance(pmap["true"], bool):
                p_true = float(pmap["true"])
        if p_true is None or not math.isfinite(p_true) or p_true < -1e-6 or p_true > 1.0 + 1e-6:
            raise ValueError(f"Malformed noul probability for {item.item_id}: {ans!r}")
        p_clamped = min(1.0, max(0.0, p_true))
        return [1.0 - p_clamped, p_clamped]

    probs = ans.get("probabilities")
    if q.kind == "score" and isinstance(probs, Mapping) and isinstance(probs.get("bins"), Mapping):
        probs = probs["bins"]

    if isinstance(probs, Mapping):
        vec = _resolve_mapping_probs(probs, q.options, allow_sparse_unit_sum=False)
        if vec is None:
            raise ValueError(f"Malformed {q.kind} probability map for {item.item_id}: {probs!r}")
        return vec
    if isinstance(probs, Sequence) and not isinstance(probs, (str, bytes)):
        vec = _validate_prob_vector(probs, len(q.options))
        if vec is None:
            raise ValueError(f"Malformed {q.kind} probability vector for {item.item_id}: {probs!r}")
        return vec
    raise ValueError(f"Missing or malformed probabilities for {item.item_id}: {ans!r}")


class HerbEndpointScorer:
    """Stdlib `POST {url}/v1/predict` scorer matching `deploy/hf_endpoint/handler.py` & `client.py`."""

    def __init__(
        self,
        url: str,
        *,
        api_token: str | None = None,
        orders: int = 1,
        timeout_s: float = 120.0,
        scale_up_timeout_s: int = 300,
        max_concurrency: int = 4,
        cache: JsonDiskCache | None = None,
        http_post_fn: Callable[[str, Mapping[str, str], Mapping[str, Any], float], dict[str, Any]] | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.api_token = api_token or os.environ.get("HF_TOKEN") or os.environ.get("HERB_API_TOKEN")
        self.orders = max(1, int(orders))
        self.timeout_s = float(timeout_s)
        self.scale_up_timeout_s = int(scale_up_timeout_s)
        self.max_concurrency = max(1, int(max_concurrency))
        self.cache = cache
        self._http_post = http_post_fn or _default_endpoint_post

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Scale-Up-Timeout": str(self.scale_up_timeout_s),
            "User-Agent": "herb-autoresearch-scorer",
        }
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        return headers

    def _score_state_group(
        self,
        state: Any,
        group: Sequence[EvalItem],
        model_ref: str | None,
    ) -> dict[str, list[float]]:
        questions_payload = {it.item_id: _item_to_endpoint_question_spec(it) for it in group}
        payload: dict[str, Any] = {"state": state, "questions": questions_payload}
        if self.orders > 1:
            payload["orders"] = self.orders
        if model_ref:
            payload["model"] = model_ref

        if self.cache is not None:
            ckey = self.cache.make_key("herb_endpoint", {"url": self.url, "payload": payload})
            cached = self.cache.get(ckey)
            if isinstance(cached, dict):
                return {it.item_id: _validate_prob_vector(cached[it.item_id], len(it.question.options)) or [] for it in group}
        else:
            ckey = ""

        target_url = f"{self.url}/v1/predict"
        resp = self._http_post(target_url, self._build_headers(), payload, self.timeout_s)
        if not isinstance(resp, Mapping) or not isinstance(resp.get("answers"), Mapping):
            raise ValueError(f"Endpoint response missing 'answers' map: {resp!r}")
        answers = resp["answers"]
        out: dict[str, list[float]] = {}
        for it in group:
            if it.item_id not in answers:
                raise ValueError(f"Endpoint response missing answer for item_id={it.item_id!r}")
            out[it.item_id] = _parse_endpoint_answer(answers[it.item_id], it)

        if self.cache is not None:
            self.cache.set(ckey, out)
        return out

    def score(
        self,
        items: Sequence[EvalItem],
        *,
        model_ref: str | None = None,
    ) -> dict[str, list[float]]:
        """Groups items by shared state and scores via `POST /v1/predict`."""
        grouped: dict[str, tuple[Any, list[EvalItem]]] = {}
        for it in items:
            skey = json.dumps(it.state, ensure_ascii=False, sort_keys=True) if not isinstance(it.state, str) else it.state
            if skey not in grouped:
                grouped[skey] = (it.state, [])
            grouped[skey][1].append(it)

        groups = list(grouped.values())
        results: dict[str, list[float]] = {}
        if self.max_concurrency > 1 and len(groups) > 1:
            with ThreadPoolExecutor(max_workers=min(self.max_concurrency, len(groups))) as pool:
                for sub in pool.map(lambda g: self._score_state_group(g[0], g[1], model_ref), groups):
                    results.update(sub)
        else:
            for st, grp in groups:
                results.update(self._score_state_group(st, grp, model_ref))
        return results


class LocalHerbCheckpointScorer:
    """Local HF / TestForge checkpoint scorer (lazy `torch` + `transformers`)."""

    def __init__(
        self,
        checkpoint_dir: str | Path | None = None,
        *,
        device: str = "auto",
        max_seq_len: int = 8192,
        batch_size: int = 8,
        attention_mode: str = "flat",
        render_format: str = "lean_start",
        orders: int = 1,
        cache: JsonDiskCache | None = None,
    ) -> None:
        self.checkpoint_dir = str(checkpoint_dir) if checkpoint_dir is not None else None
        self.device = str(device)
        self.max_seq_len = int(max_seq_len)
        self.batch_size = max(1, int(batch_size))
        self.attention_mode = str(attention_mode)
        self.render_format = str(render_format)
        self.orders = max(1, int(orders))
        self.cache = cache

    def _resolve_device(self, torch_mod: Any) -> Any:
        if self.device != "auto":
            return torch_mod.device(self.device)
        if torch_mod.cuda.is_available():
            return torch_mod.device("cuda")
        if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
            return torch_mod.device("mps")
        return torch_mod.device("cpu")

    def score(
        self,
        items: Sequence[EvalItem],
        *,
        model_ref: str | None = None,
    ) -> dict[str, list[float]]:
        ckpt = str(model_ref or self.checkpoint_dir or "")
        if not ckpt:
            raise ValueError("LocalHerbCheckpointScorer requires `checkpoint_dir` or `model_ref`.")

        if self.cache is not None:
            ckey = self.cache.make_key(
                "local_herb_score",
                {
                    "ckpt": ckpt,
                    "item_ids": [it.item_id for it in items],
                    "orders": self.orders,
                    "render_format": self.render_format,
                    "max_seq_len": self.max_seq_len,
                },
            )
            cached = self.cache.get(ckey)
            if isinstance(cached, dict) and all(it.item_id in cached for it in items):
                return {it.item_id: [float(x) for x in cached[it.item_id]] for it in items}
        else:
            ckey = ""

        import torch
        import torch.nn.functional as F
        from transformers import AutoModelForMultipleChoice, AutoTokenizer

        dev = self._resolve_device(torch)
        ckpt_path = Path(ckpt)
        has_decision_cfg = ckpt_path.is_dir() and (ckpt_path / "decision_config.json").is_file()

        out: dict[str, list[float]] = {}
        model: Any = None
        try:
            if has_decision_cfg:
                from testforge.modeling.decision_model import TypedDecisionModel
                from testforge.training.train_from_scratch import (
                    collate_tree_batch,
                    pretokenize_examples,
                    resolve_prepend_bos,
                    resolve_sep_token_id,
                )

                tokenizer = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True)
                try:
                    model = TypedDecisionModel.from_hf_pretrained(
                        ckpt, trust_remote_code=True, attn_implementation="sdpa"
                    ).to(dev)
                except TypeError:
                    model = TypedDecisionModel.from_hf_pretrained(ckpt, trust_remote_code=True).to(dev)
                model.eval()
                pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
                sep_id = resolve_sep_token_id(tokenizer, model.backbone_spec.model_type)
                bos_id = (
                    tokenizer.bos_token_id
                    if tokenizer.bos_token_id is not None
                    else tokenizer.cls_token_id
                )
                dec_cfg = model.decision_config
                cal_a = list(getattr(dec_cfg, "cal_a", [0.0, 0.0, 0.0]) or [0.0, 0.0, 0.0])
                cal_b = list(getattr(dec_cfg, "cal_b", [0.0, 0.0, 0.0]) or [0.0, 0.0, 0.0])
                r_fmt = str(getattr(dec_cfg, "render_format", self.render_format))
                seq_layout = str(getattr(dec_cfg, "layout", "state_first"))
                need_bos = resolve_prepend_bos(model.backbone_spec.model_type, r_fmt)

                def _make_ex(it: EvalItem, st_txt: str) -> dict[str, Any]:
                    rendered_st = (
                        render_state_lean_start(it.state)
                        if (r_fmt == "lean_start" and st_txt == it.state_text and it.state is not None)
                        else st_txt
                    )
                    return {
                        "row_id": it.item_id,
                        "source_family": it.family_id,
                        "source": it.source,
                        "raw_state": it.state,
                        "state_text": rendered_st,
                        "question": it.question,
                    }

                examples = [_make_ex(it, it.state_text) for it in items]
                pretok, _ = pretokenize_examples(
                    examples,
                    tokenizer,
                    max_seq_len=self.max_seq_len,
                    pad_token_id=pad_id,
                    sep_token_id=sep_id,
                    bos_token_id=bos_id,
                    render_format=r_fmt,
                    layout=seq_layout,
                    prepend_bos=need_bos,
                )
                if len(pretok) != len(items):
                    # Per-item fallback with progressive state truncation so every EvalItem stays strictly aligned
                    pretok = []
                    for it in items:
                        pt_one: list[Any] = []
                        st_cand = render_state_lean_start(it.state) if (r_fmt == "lean_start" and it.state is not None) else it.state_text
                        for frac in (1.0, 0.6, 0.3, 0.12, 0.0):
                            st_try = st_cand[: int(len(st_cand) * frac)] if frac < 1.0 else st_cand
                            pt_one, _ = pretokenize_examples(
                                [{
                                    "row_id": it.item_id,
                                    "source_family": it.family_id,
                                    "source": it.source,
                                    "raw_state": it.state,
                                    "state_text": st_try,
                                    "question": it.question,
                                }],
                                tokenizer,
                                max_seq_len=self.max_seq_len,
                                pad_token_id=pad_id,
                                sep_token_id=sep_id,
                                bos_token_id=bos_id,
                                render_format=r_fmt,
                                layout=seq_layout,
                                prepend_bos=need_bos,
                            )
                            if pt_one:
                                break
                        if not pt_one:
                            raise ValueError(f"Unable to pretokenize EvalItem {it.item_id} within max_seq_len={self.max_seq_len}")
                        pretok.append(pt_one[0])

                win = model.backbone_spec.local_window_radius
                allow_s2q = bool(getattr(dec_cfg, "allow_state_to_single_q", False))
                use_bf16 = dev.type == "cuda"

                with torch.no_grad():
                    for start in range(0, len(pretok), self.batch_size):
                        batch_pt = pretok[start : start + self.batch_size]
                        batch_orig = items[start : start + self.batch_size]
                        batch = collate_tree_batch(
                            batch_pt,
                            local_window_radius=win,
                            pad_token_id=pad_id,
                            allow_state_to_single_q=allow_s2q,
                            attention_mode=self.attention_mode,
                            device=dev,
                        )
                        if use_bf16:
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                logits = model.forward_tree_batch(batch)
                        else:
                            logits = model.forward_tree_batch(batch)
                        for j, it in enumerate(batch_orig):
                            k = len(it.question.options)
                            t_id = it.question.type_id
                            log_t = float(cal_a[t_id]) + float(cal_b[t_id]) * math.log(max(1.0, k / 2.0))
                            log_t = max(-2.5, min(2.5, log_t))
                            temp = max(1e-3, math.exp(log_t))
                            probs = F.softmax(logits[j, :k].float() / temp, dim=-1).cpu().tolist()
                            valid = _validate_prob_vector(probs, k)
                            if valid is None:
                                raise ValueError(f"Non-finite local model probabilities for {it.item_id}")
                            out[it.item_id] = valid
            else:
                # AutoModelForMultipleChoice fallback (supports HerbForDecisions custom methods if present)
                model = AutoModelForMultipleChoice.from_pretrained(ckpt, trust_remote_code=True).to(dev)
                model.eval()
                if hasattr(model, "ask_many"):
                    grouped: dict[str, tuple[Any, list[EvalItem]]] = {}
                    for it in items:
                        skey = json.dumps(it.state, ensure_ascii=False, sort_keys=True) if not isinstance(it.state, str) else it.state
                        grouped.setdefault(skey, (it.state, []))[1].append(it)
                    for st, grp in grouped.values():
                        q_list = [_item_to_endpoint_question_spec(it) for it in grp]
                        ans_list = model.ask_many(st, q_list, orders=self.orders)
                        if isinstance(ans_list, Mapping):
                            for it in grp:
                                out[it.item_id] = _parse_endpoint_answer(ans_list[it.item_id], it)
                        else:
                            for it, ans in zip(grp, ans_list):
                                out[it.item_id] = _parse_endpoint_answer(ans, it)
                else:
                    tokenizer = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True)
                    with torch.no_grad():
                        for it in items:
                            k = len(it.question.options)
                            first = [f"{it.state_text}\nQuestion: {it.question.prompt}"] * k
                            second = [f"{o.label}: {o.description}".strip(": ") for o in it.question.options]
                            enc = tokenizer(
                                first,
                                second,
                                padding=True,
                                truncation=True,
                                max_length=self.max_seq_len,
                                return_tensors="pt",
                            )
                            enc = {ek: ev.unsqueeze(0).to(dev) for ek, ev in enc.items()}
                            logits = model(**enc).logits.squeeze(0).float()
                            probs = F.softmax(logits[:k], dim=-1).cpu().tolist()
                            valid = _validate_prob_vector(probs, k)
                            if valid is None:
                                raise ValueError(f"Non-finite AutoModelForMultipleChoice probabilities for {it.item_id}")
                            out[it.item_id] = valid
        finally:
            if model is not None:
                del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        if self.cache is not None:
            self.cache.set(ckey, out)
        return out


class CallableHerbScorer:
    """In-process / offline callable scorer wrapper."""

    def __init__(
        self,
        fn: Callable[..., Mapping[str, Sequence[float]]],
    ) -> None:
        self._fn = fn

    def score(
        self,
        items: Sequence[EvalItem],
        *,
        model_ref: str | None = None,
    ) -> dict[str, list[float]]:
        try:
            raw = self._fn(items, model_ref)
        except TypeError:
            raw = self._fn(items)
        out: dict[str, list[float]] = {}
        for it in items:
            if it.item_id not in raw:
                raise KeyError(f"CallableHerbScorer missing prediction for item_id={it.item_id!r}")
            vec = _validate_prob_vector(raw[it.item_id], len(it.question.options))
            if vec is None:
                raise ValueError(f"CallableHerbScorer returned invalid probs for {it.item_id}: {raw[it.item_id]!r}")
            out[it.item_id] = vec
        return out


# -----------------------------------------------------------------------------
# 6. Herb Trainers (Local train_from_scratch + Callable)
# -----------------------------------------------------------------------------


class LocalTrainFromScratchTrainer:
    """Micro-wave steep-LLRD trainer invoking `python -m testforge.training.train_from_scratch`."""

    def __init__(
        self,
        base_backbone: str = "ericlewis/herb-150m",
        *,
        work_dir: str | Path,
        val_items: Sequence[EvalItem] | None = None,
        replay_parquets: Sequence[str | Path] = (),
        cal_parquet: str | Path | None = None,
        max_steps: int = 400,
        frozen_warmup_steps: int = 0,
        batch_size: int = 8,
        grad_accum: int = 2,
        max_seq_len: int = 1024,
        encoder_lr: float = 2e-5,
        head_lr: float = 1.5e-4,
        llrd: float = 0.68,
        eval_every: int = 100,
        attn_implementation: str = "sdpa",
        distill_mode: str = "temp_kl",
        scalar_mix_stride: int | None = None,
        slice_upsample_ratio: float = 0.45,
        anchor_soup_weight: float = 0.0,
        python_executable: str | None = None,
        exec_fn: Callable[[list[str], Path], str | Path | None] | None = None,
    ) -> None:
        self.base_backbone = str(base_backbone)
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.val_items = list(val_items) if val_items is not None else []
        self.replay_parquets = [str(p) for p in replay_parquets]
        self.cal_parquet = str(cal_parquet) if cal_parquet is not None else None
        self.max_steps = int(max_steps)
        self.frozen_warmup_steps = int(frozen_warmup_steps)
        self.batch_size = int(batch_size)
        self.grad_accum = int(grad_accum)
        self.max_seq_len = int(max_seq_len)
        self.encoder_lr = float(encoder_lr)
        self.head_lr = float(head_lr)
        self.llrd = float(llrd)
        self.eval_every = int(eval_every)
        self.attn_implementation = str(attn_implementation)
        self.distill_mode = str(distill_mode)
        self.scalar_mix_stride = self._resolve_scalar_mix_stride(scalar_mix_stride)
        self.slice_upsample_ratio = float(slice_upsample_ratio)
        self.anchor_soup_weight = float(anchor_soup_weight)
        self.python_executable = str(python_executable or sys.executable)
        self._exec_fn = exec_fn

    def _resolve_scalar_mix_stride(self, override: int | None) -> int:
        if override is not None:
            return int(override)
        dc_path = Path(self.base_backbone) / "decision_config.json"
        if dc_path.is_file():
            try:
                with dc_path.open("r", encoding="utf-8") as fh:
                    dc = json.load(fh)
                if dc.get("scalar_mix_stride") is not None:
                    return int(dc["scalar_mix_stride"])
            except (OSError, json.JSONDecodeError, ValueError):
                pass
        return 2

    def build_command(
        self,
        train_parquets: Sequence[str | Path],
        val_parquet: str | Path,
        out_dir: str | Path,
    ) -> list[str]:
        all_train = [str(p) for p in train_parquets] + list(self.replay_parquets)
        cmd: list[str] = [
            self.python_executable,
            "-m",
            "testforge.training.train_from_scratch",
            "--backbone",
            self.base_backbone,
            "--train-parquet",
            *all_train,
            "--val-parquet",
            str(val_parquet),
        ]
        if self.cal_parquet:
            cmd.extend(["--cal-parquet", self.cal_parquet])
        cmd.extend(
            [
                "--out-dir",
                str(out_dir),
                "--head",
                "hybrid_sab",
                "--head-width",
                "384",
                "--scalar-mix-stride",
                str(self.scalar_mix_stride),
                "--per-type-scalar-mix",
                "--render-format",
                "lean_start",
                "--layout",
                "state_first",
                "--attention-mode",
                "flat",
                "--attn-implementation",
                self.attn_implementation,
                "--distill-mode",
                self.distill_mode,
                "--distill-alpha",
                "0.78",
                "--distill-temp",
                "1.6",
                "--distill-wclip",
                "--permute-choice-options",
                "--frozen-warmup-steps",
                str(self.frozen_warmup_steps),
                "--batch-size",
                str(self.batch_size),
                "--grad-accum",
                str(self.grad_accum),
                "--max-seq-len",
                str(self.max_seq_len),
                "--max-steps",
                str(self.max_steps),
                "--encoder-lr",
                f"{self.encoder_lr:g}",
                "--head-lr",
                f"{self.head_lr:g}",
                "--llrd",
                f"{self.llrd:g}",
                "--eval-every",
                str(self.eval_every),
                "--save-eval-checkpoints",
                "--no-wandb",
            ]
        )
        return cmd

    def _upsample_slices_for_replay(self, slices: Sequence[DataSlice]) -> list[DataSlice]:
        if not self.replay_parquets or not slices or self.slice_upsample_ratio <= 0.0:
            return list(slices)
        n_slice_rows = sum(len(s.rows) for s in slices)
        if n_slice_rows <= 0:
            return list(slices)
        replay_rows = 0
        try:
            import pyarrow.parquet as pq

            for rp in self.replay_parquets:
                p = Path(rp)
                if p.is_file():
                    replay_rows += int(pq.ParquetFile(str(p)).metadata.num_rows)
        except Exception:
            replay_rows = 0
        if replay_rows <= 0:
            return list(slices)
        r = min(0.85, max(0.05, self.slice_upsample_ratio))
        target_slice_rows = replay_rows * r / (1.0 - r)
        mult = max(1, min(25, int(round(target_slice_rows / n_slice_rows))))
        if mult <= 1:
            return list(slices)
        upsampled: list[DataSlice] = []
        for s in slices:
            rep_rows: list[dict[str, Any]] = []
            for rep in range(mult):
                for row in s.rows:
                    if rep == 0:
                        rep_rows.append(dict(row))
                    else:
                        dup = dict(row)
                        dup["id"] = f"{row.get('id', 'r')}_u{rep}"
                        rep_rows.append(dup)
            upsampled.append(
                DataSlice(
                    slice_id=s.slice_id,
                    name=s.name,
                    topic=s.topic,
                    rationale=s.rationale,
                    rows=rep_rows,
                    stats=dict(s.stats),
                )
            )
        return upsampled

    def train(
        self,
        slices: Sequence[DataSlice],
        *,
        step_tag: str,
        val_items: Sequence[EvalItem] | None = None,
    ) -> str:
        run_dir = self.work_dir / f"train_{slug_name(step_tag)}"
        data_dir = run_dir / "data"
        ckpt_out = run_dir / "checkpoint"
        train_slices = self._upsample_slices_for_replay(slices)
        ds_info = export_slices_dataset(train_slices, data_dir, stem="slices_train")
        train_pq = ds_info["parquet_path"]
        if train_pq is None:
            raise RuntimeError("LocalTrainFromScratchTrainer requires `pyarrow` to write training Parquet.")

        v_items = list(val_items) if val_items is not None else self.val_items
        val_pq = _export_eval_items_to_parquet(v_items, data_dir / "val.parquet")
        cmd = self.build_command([train_pq], val_pq, ckpt_out)

        if self._exec_fn is not None:
            returned = self._exec_fn(cmd, ckpt_out)
            ckpt_dir = Path(returned) if returned is not None else (ckpt_out / "best_ema")
        else:
            subprocess.run(cmd, check=True)
            ckpt_dir = (
                ckpt_out / "best_ema"
                if (ckpt_out / "best_ema").is_dir()
                else (ckpt_out / "final_ema" if (ckpt_out / "final_ema").is_dir() else ckpt_out)
            )

        if self.anchor_soup_weight > 0.0 and Path(self.base_backbone).is_dir() and ckpt_dir.is_dir():
            w = min(0.95, max(0.0, self.anchor_soup_weight))
            soup_dir = run_dir / "souped_checkpoint"
            soup_encoder_only_on_disk(
                [ckpt_dir, Path(self.base_backbone)],
                head_source_index=0,
                weights=[1.0 - w, w],
                out_dir=soup_dir,
            )
            return str(soup_dir)
        return str(ckpt_dir)


class CallableHerbTrainer:
    """In-process / offline callable trainer wrapper."""

    def __init__(self, fn: Callable[[Sequence[DataSlice], str], str]) -> None:
        self._fn = fn

    def train(
        self,
        slices: Sequence[DataSlice],
        *,
        step_tag: str,
        val_items: Sequence[EvalItem] | None = None,
    ) -> str:
        return str(self._fn(slices, step_tag))


class WarmInProcessHerbBackend:
    """Persistent warm GPU trainer + scorer eliminating subprocess/reload overhead (~10-20s per wave)."""

    def __init__(
        self,
        base_backbone: str = "ericlewis/herb-150m",
        *,
        replay_parquets: Sequence[str | Path] = (),
        max_steps: int = 50,
        batch_size: int = 8,
        grad_accum: int = 2,
        max_seq_len: int = 1024,
        eval_max_seq_len: int = 8192,
        encoder_lr: float = 1e-5,
        head_lr: float = 8e-5,
        llrd: float = 0.68,
        attn_implementation: str = "sdpa",
        attention_mode: str = "flat",
        distill_mode: str = "temp_kl",
        slice_upsample_ratio: float = 0.35,
        anchor_soup_weight: float = 0.25,
        preserve_base_calibration: bool = True,
        device: str = "auto",
        seed: int = 0,
    ) -> None:
        self.base_backbone = str(base_backbone)
        self.replay_parquets = [str(p) for p in replay_parquets]
        self.max_steps = max(1, int(max_steps))
        self.batch_size = max(1, int(batch_size))
        self.grad_accum = max(1, int(grad_accum))
        self.max_seq_len = int(max_seq_len)
        self.eval_max_seq_len = max(int(max_seq_len), int(eval_max_seq_len))
        self.encoder_lr = float(encoder_lr)
        self.head_lr = float(head_lr)
        self.llrd = float(llrd)
        self.attn_implementation = str(attn_implementation)
        self.attention_mode = str(attention_mode)
        self.distill_mode = str(distill_mode)
        self.slice_upsample_ratio = float(slice_upsample_ratio)
        self.anchor_soup_weight = float(anchor_soup_weight)
        self.preserve_base_calibration = bool(preserve_base_calibration)
        self.device_spec = str(device)
        self.seed = int(seed)

        self._loaded = False
        self._device: Any = None
        self._tokenizer: Any = None
        self._model: Any = None
        self._pad_id: int = 0
        self._sep_id: int | None = None
        self._bos_id: int | None = None
        self._render_format: str = "lean_start"
        self._layout: str = "state_first"
        self._need_bos: bool = True
        self._base_state: dict[str, Any] = {}
        self._base_cal_a: list[float] = [0.0, 0.0, 0.0]
        self._base_cal_b: list[float] = [0.0, 0.0, 0.0]
        self._mem_states: dict[str, dict[str, Any]] = {}
        self._replay_pretok: list[Any] = []
        self._eval_pretok_cache: dict[tuple[str, ...], list[Any]] = {}
        self._active_ref: str = self.base_backbone

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        import torch
        from transformers import AutoTokenizer
        from testforge.modeling.decision_model import TypedDecisionModel
        from testforge.training.train_from_scratch import (
            load_tern_parquet_examples,
            pretokenize_examples,
            resolve_prepend_bos,
            resolve_sep_token_id,
        )

        if self.device_spec != "auto":
            self._device = torch.device(self.device_spec)
        elif torch.cuda.is_available():
            self._device = torch.device("cuda")
        else:
            self._device = torch.device("cpu")

        if self._device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        self._tokenizer = AutoTokenizer.from_pretrained(self.base_backbone, trust_remote_code=True)
        try:
            self._model = TypedDecisionModel.from_hf_pretrained(
                self.base_backbone,
                trust_remote_code=True,
                attn_implementation=self.attn_implementation,
            ).to(self._device)
        except TypeError:
            self._model = TypedDecisionModel.from_hf_pretrained(
                self.base_backbone,
                trust_remote_code=True,
            ).to(self._device)

        dc = self._model.decision_config
        self._render_format = str(getattr(dc, "render_format", "lean_start") or "lean_start")
        self._layout = str(getattr(dc, "layout", "state_first") or "state_first")
        self._pad_id = int(self._tokenizer.pad_token_id if self._tokenizer.pad_token_id is not None else 0)
        self._sep_id = resolve_sep_token_id(self._tokenizer, self._model.backbone_spec.model_type)
        self._bos_id = (
            self._tokenizer.bos_token_id
            if self._tokenizer.bos_token_id is not None
            else self._tokenizer.cls_token_id
        )
        self._need_bos = resolve_prepend_bos(self._model.backbone_spec.model_type, self._render_format)
        self._base_cal_a = list(getattr(dc, "cal_a", [0.0, 0.0, 0.0]) or [0.0, 0.0, 0.0])
        self._base_cal_b = list(getattr(dc, "cal_b", [0.0, 0.0, 0.0]) or [0.0, 0.0, 0.0])
        self._base_state = {k: v.detach().cpu().clone() for k, v in self._model.state_dict().items()}
        self._mem_states[self.base_backbone] = self._base_state
        self._mem_states["baseline"] = self._base_state

        if self.replay_parquets:
            rep_ex, _ = load_tern_parquet_examples(
                self.replay_parquets,
                seed=self.seed,
                render_format=self._render_format,
            )
            self._replay_pretok, _ = pretokenize_examples(
                rep_ex,
                self._tokenizer,
                max_seq_len=self.max_seq_len,
                pad_token_id=self._pad_id,
                sep_token_id=self._sep_id,
                bos_token_id=self._bos_id,
                render_format=self._render_format,
                layout=self._layout,
                prepend_bos=self._need_bos,
            )
        self._loaded = True

    def _load_state_ref(self, model_ref: str | None) -> None:
        self._ensure_loaded()
        ref = str(model_ref or self.base_backbone)
        if ref == self._active_ref:
            return
        if ref in self._mem_states:
            self._model.load_state_dict(self._mem_states[ref], strict=True)
            self._active_ref = ref
            return
        # Fallback: load weights from an external checkpoint directory on disk
        from testforge.modeling.decision_model import TypedDecisionModel

        ext = TypedDecisionModel.from_hf_pretrained(ref, trust_remote_code=True)
        sd = {k: v.detach().cpu().clone() for k, v in ext.state_dict().items()}
        del ext
        self._mem_states[ref] = sd
        self._model.load_state_dict(sd, strict=True)
        self._active_ref = ref

    def _pretokenize_eval_items(self, items: Sequence[EvalItem]) -> list[Any]:
        from testforge.training.train_from_scratch import pretokenize_examples

        key = tuple(it.item_id for it in items)
        if key in self._eval_pretok_cache:
            return self._eval_pretok_cache[key]

        def _make_ex(it: EvalItem, st_txt: str) -> dict[str, Any]:
            rendered = (
                render_state_lean_start(it.state)
                if (self._render_format == "lean_start" and st_txt == it.state_text and it.state is not None)
                else st_txt
            )
            return {
                "row_id": it.item_id,
                "source_family": it.family_id,
                "source": it.source,
                "raw_state": it.state,
                "state_text": rendered,
                "question": it.question,
            }

        examples = [_make_ex(it, it.state_text) for it in items]
        pretok, _ = pretokenize_examples(
            examples,
            self._tokenizer,
            max_seq_len=self.eval_max_seq_len,
            pad_token_id=self._pad_id,
            sep_token_id=self._sep_id,
            bos_token_id=self._bos_id,
            render_format=self._render_format,
            layout=self._layout,
            prepend_bos=self._need_bos,
        )
        if len(pretok) != len(items):
            pretok = []
            for it in items:
                pt_one: list[Any] = []
                st_cand = render_state_lean_start(it.state) if (self._render_format == "lean_start" and it.state is not None) else it.state_text
                for frac in (1.0, 0.6, 0.3, 0.12, 0.0):
                    st_try = st_cand[: int(len(st_cand) * frac)] if frac < 1.0 else st_cand
                    pt_one, _ = pretokenize_examples(
                        [{
                            "row_id": it.item_id,
                            "source_family": it.family_id,
                            "source": it.source,
                            "raw_state": it.state,
                            "state_text": st_try,
                            "question": it.question,
                        }],
                        self._tokenizer,
                        max_seq_len=self.eval_max_seq_len,
                        pad_token_id=self._pad_id,
                        sep_token_id=self._sep_id,
                        bos_token_id=self._bos_id,
                        render_format=self._render_format,
                        layout=self._layout,
                        prepend_bos=self._need_bos,
                    )
                    if pt_one:
                        break
                if not pt_one:
                    raise ValueError(f"Unable to pretokenize EvalItem {it.item_id} within eval_max_seq_len={self.eval_max_seq_len}")
                pretok.append(pt_one[0])

        if len(self._eval_pretok_cache) < 16:
            self._eval_pretok_cache[key] = pretok
        return pretok

    def score(
        self,
        items: Sequence[EvalItem],
        *,
        model_ref: str | None = None,
    ) -> dict[str, list[float]]:
        import torch
        import torch.nn.functional as F
        from testforge.training.train_from_scratch import collate_tree_batch

        self._load_state_ref(model_ref)
        self._model.eval()
        pretok = self._pretokenize_eval_items(items)
        win = self._model.backbone_spec.local_window_radius
        allow_s2q = bool(getattr(self._model.decision_config, "allow_state_to_single_q", False))
        cal_a = self._base_cal_a
        cal_b = self._base_cal_b
        use_bf16 = self._device.type == "cuda"
        eval_bs = max(self.batch_size * 2, 16)

        out: dict[str, list[float]] = {}
        with torch.no_grad():
            for start in range(0, len(pretok), eval_bs):
                batch_pt = pretok[start : start + eval_bs]
                batch_orig = items[start : start + eval_bs]
                batch = collate_tree_batch(
                    batch_pt,
                    local_window_radius=win,
                    pad_token_id=self._pad_id,
                    allow_state_to_single_q=allow_s2q,
                    attention_mode=self.attention_mode,
                    device=self._device,
                )
                if use_bf16:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = self._model.forward_tree_batch(batch)
                else:
                    logits = self._model.forward_tree_batch(batch)
                for j, it in enumerate(batch_orig):
                    k = len(it.question.options)
                    t_id = it.question.type_id
                    log_t = float(cal_a[t_id]) + float(cal_b[t_id]) * math.log(max(1.0, k / 2.0))
                    log_t = max(-2.5, min(2.5, log_t))
                    temp = max(1e-3, math.exp(log_t))
                    probs = F.softmax(logits[j, :k].float() / temp, dim=-1).cpu().tolist()
                    valid = _validate_prob_vector(probs, k)
                    if valid is None:
                        raise ValueError(f"Non-finite warm model probabilities for {it.item_id}")
                    out[it.item_id] = valid
        return out

    def train(
        self,
        slices: Sequence[DataSlice],
        *,
        step_tag: str,
        val_items: Sequence[EvalItem] | None = None,
    ) -> str:
        import torch
        from testforge.training.losses import logit_distillation_loss
        from testforge.training.train_from_scratch import (
            DEFAULT_ZERO_WD_PATTERNS,
            DualEDM2PowerEMA,
            build_optimizer_param_groups,
            collate_tree_batch,
            parse_tern_parquet_row,
            pretokenize_examples,
            wsd_lr_multiplier,
        )

        self._ensure_loaded()
        # Reset cleanly to base weights before training on cumulative `slices`
        self._model.load_state_dict(self._base_state, strict=True)
        self._active_ref = ""

        # Parse & pretokenize new slice rows
        slice_ex: list[dict[str, Any]] = []
        for s in slices:
            for row in s.rows:
                parsed, _q = parse_tern_parquet_row(row, render_format=self._render_format)
                slice_ex.extend(parsed)
        if not slice_ex:
            self._active_ref = self.base_backbone
            return self.base_backbone

        slice_pretok, _ = pretokenize_examples(
            slice_ex,
            self._tokenizer,
            max_seq_len=self.max_seq_len,
            pad_token_id=self._pad_id,
            sep_token_id=self._sep_id,
            bos_token_id=self._bos_id,
            render_format=self._render_format,
            layout=self._layout,
            permute_choice_options=True,
            seed=self.seed,
            prepend_bos=self._need_bos,
        )
        if not slice_pretok:
            self._active_ref = self.base_backbone
            return self.base_backbone

        # Upsample slice rows relative to replay so new Jev targets carry target signal
        combined: list[Any] = list(self._replay_pretok)
        if self._replay_pretok and self.slice_upsample_ratio > 0.0:
            r = min(0.85, max(0.05, self.slice_upsample_ratio))
            target_n = len(self._replay_pretok) * r / (1.0 - r)
            mult = max(1, min(20, int(round(target_n / len(slice_pretok)))))
        else:
            mult = 1
        for _ in range(mult):
            combined.extend(slice_pretok)

        param_groups = build_optimizer_param_groups(
            self._model,
            encoder_lr=self.encoder_lr,
            head_lr=self.head_lr,
            llrd=self.llrd,
            zero_wd_patterns=DEFAULT_ZERO_WD_PATTERNS,
        )
        base_lrs = [float(g["lr"]) for g in param_groups]
        optimizer = torch.optim.AdamW(
            [{k: v for k, v in g.items() if k != "param_names"} for g in param_groups],
            betas=(0.9, 0.98),
            eps=1e-6,
            fused=(self._device.type == "cuda"),
        )
        ema = DualEDM2PowerEMA(self._model, gammas=(16.97, 6.94))
        rng = random.Random(self.seed + abs(hash(step_tag)) % 10000)
        win = self._model.backbone_spec.local_window_radius
        allow_s2q = bool(getattr(self._model.decision_config, "allow_state_to_single_q", False))
        use_bf16 = self._device.type == "cuda"

        self._model.train()
        optimizer.zero_grad(set_to_none=True)
        order = list(range(len(combined)))
        ptr = 0
        rng.shuffle(order)

        for opt_step in range(self.max_steps):
            for _micro in range(self.grad_accum):
                if ptr + self.batch_size > len(order):
                    rng.shuffle(order)
                    ptr = 0
                idxs = order[ptr : ptr + self.batch_size]
                ptr += len(idxs)
                chunk = [combined[i] for i in idxs]
                batch = collate_tree_batch(
                    chunk,
                    local_window_radius=win,
                    pad_token_id=self._pad_id,
                    option_pad_multiple=4,
                    allow_state_to_single_q=allow_s2q,
                    attention_mode=self.attention_mode,
                    device=self._device,
                )
                if use_bf16:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out_m = self._model(batch)
                        logits = out_m[0] if isinstance(out_m, tuple) else out_m
                        loss_sum, _ = logit_distillation_loss(
                            logits,
                            batch["targets"],
                            batch["opt_valid"],
                            batch["q_types"],
                            batch["q_num_opts"],
                            teacher_probs=batch.get("teacher_probs"),
                            has_teacher_probs=batch.get("has_teacher_probs"),
                            teacher_logits=batch.get("teacher_logits"),
                            has_teacher_logits=batch.get("has_teacher_logits"),
                            mode=self.distill_mode,
                            alpha_kd=0.78,
                            tau=1.6,
                            use_wclip=True,
                            reduction="sum",
                        )
                        loss_mean = loss_sum / max(1, int(batch["targets"].size(0)))
                else:
                    out_m = self._model(batch)
                    logits = out_m[0] if isinstance(out_m, tuple) else out_m
                    loss_sum, _ = logit_distillation_loss(
                        logits,
                        batch["targets"],
                        batch["opt_valid"],
                        batch["q_types"],
                        batch["q_num_opts"],
                        teacher_probs=batch.get("teacher_probs"),
                        has_teacher_probs=batch.get("has_teacher_probs"),
                        teacher_logits=batch.get("teacher_logits"),
                        has_teacher_logits=batch.get("has_teacher_logits"),
                        mode=self.distill_mode,
                        alpha_kd=0.78,
                        tau=1.6,
                        use_wclip=True,
                        reduction="sum",
                    )
                    loss_mean = loss_sum / max(1, int(batch["targets"].size(0)))
                (loss_mean / self.grad_accum).backward()

            torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
            mult_lr = wsd_lr_multiplier(opt_step, self.max_steps, warmup_frac=0.05, stable_frac=0.75, cooldown_profile="1-sqrt")
            for gi, grp in enumerate(optimizer.param_groups):
                grp["lr"] = base_lrs[gi] * mult_lr
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            ema.update(self._model)

        # Build candidate CPU state_dict from EMA shadow (plus optional in-RAM encoder anchor soup)
        shadow = ema.shadows[0]
        cand_sd = {k: v.detach().cpu().clone() for k, v in self._model.state_dict().items()}
        for k, v in shadow.items():
            if k in cand_sd:
                cand_sd[k] = v.detach().cpu().clone()

        if self.anchor_soup_weight > 0.0:
            w = min(0.95, max(0.0, self.anchor_soup_weight))
            for k, v in cand_sd.items():
                if k.startswith("backbone.") and k in self._base_state and v.is_floating_point():
                    cand_sd[k] = ((1.0 - w) * v.float() + w * self._base_state[k].float()).to(v.dtype)

        ref = f"mem://{slug_name(step_tag)}"
        self._mem_states[ref] = cand_sd
        self._model.load_state_dict(cand_sd, strict=True)
        self._active_ref = ref
        del optimizer, ema
        if self._device.type == "cuda":
            torch.cuda.empty_cache()
        return ref

    def save_checkpoint(self, model_ref: str, out_dir: str | Path) -> Path:
        """Persists a promoted in-memory model_ref to a full HuggingFace/TestForge checkpoint directory."""
        import shutil

        self._load_state_ref(model_ref)
        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        self._model.decision_config.cal_a = list(self._base_cal_a)
        self._model.decision_config.cal_b = list(self._base_cal_b)
        self._model.save_pretrained(dst)
        self._tokenizer.save_pretrained(dst)
        src_dir = Path(self.base_backbone)
        if src_dir.is_dir():
            for py_file in src_dir.glob("*.py"):
                if py_file.is_file():
                    shutil.copy2(py_file, dst / py_file.name)
        return dst

    def close(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        self._mem_states.clear()
        self._base_state.clear()
        self._eval_pretok_cache.clear()
        self._replay_pretok.clear()
        self._loaded = False
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def __enter__(self) -> "WarmInProcessHerbBackend":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


# -----------------------------------------------------------------------------
# 7. Evaluation, Gating, Paired Bootstrap, Loop, Reporting, Charts & Demo
# -----------------------------------------------------------------------------


def evaluate_predictions(
    items: Sequence[EvalItem],
    predictions: Mapping[str, Sequence[float]],
    *,
    ece_bins: int = 10,
) -> dict[str, Any]:
    """Evaluates predictions via `summarize_probability_quality` + per-topic breakdown."""
    records: list[dict[str, Any]] = []
    by_topic_records: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        if it.item_id not in predictions:
            raise KeyError(f"Missing prediction for item_id={it.item_id!r}")
        rec = {
            "kind": it.kind,
            "probs": list(predictions[it.item_id]),
            "gold_probs": list(it.gold_probs),
        }
        records.append(rec)
        by_topic_records.setdefault(it.topic, []).append(rec)

    summary = summarize_probability_quality(records, ece_bins=ece_bins, on_invalid="raise")
    by_topic: dict[str, Any] = {}
    for topic in sorted(by_topic_records.keys()):
        by_topic[topic] = summarize_probability_quality(
            by_topic_records[topic], ece_bins=ece_bins, on_invalid="raise"
        )["overall"]

    summary["by_topic"] = by_topic
    summary["markdown"] = format_prob_quality_markdown(summary)
    return summary


@dataclass
class GateConfig:
    """Promotion gate requiring primary metric gain >= `min_gain` with ECE & accuracy guardrails."""

    primary_metric: str = "soft_nll"
    min_gain: float = 0.005
    max_ece_regression: float = 0.005
    max_acc_regression: float = 0.005


def _extract_overall(metrics: Mapping[str, Any]) -> Mapping[str, Any]:
    return metrics["overall"] if "overall" in metrics and isinstance(metrics["overall"], Mapping) else metrics


def _metric_gain(metric: str, base_val: float, cand_val: float) -> float:
    m = str(metric).strip().lower()
    if m in _LOWER_IS_BETTER_METRICS:
        return float(base_val - cand_val)
    if m in _HIGHER_IS_BETTER_METRICS:
        return float(cand_val - base_val)
    raise ValueError(f"Unsupported metric {metric!r}; expected one of {sorted(_LOWER_IS_BETTER_METRICS | _HIGHER_IS_BETTER_METRICS)}")


def check_promotion_gate(
    baseline_metrics: Mapping[str, Any],
    candidate_metrics: Mapping[str, Any],
    gate: GateConfig,
) -> tuple[bool, float, list[str]]:
    """Checks primary metric gain >= `min_gain` and zero ECE/accuracy regression beyond tolerance."""
    base_ov = _extract_overall(baseline_metrics)
    cand_ov = _extract_overall(candidate_metrics)
    pm = str(gate.primary_metric).strip().lower()
    if pm not in base_ov or pm not in cand_ov:
        raise KeyError(f"Primary metric {pm!r} not found in metrics.")

    base_v = float(base_ov[pm])
    cand_v = float(cand_ov[pm])
    gain = _metric_gain(pm, base_v, cand_v)

    reasons: list[str] = []
    if gain < float(gate.min_gain) - 1e-12:
        reasons.append(f"{pm} gain {gain:+.4f} < required +{gate.min_gain:.4f} ({base_v:.4f} -> {cand_v:.4f})")

    if "ece" in base_ov and "ece" in cand_ov:
        ece_reg = float(cand_ov["ece"]) - float(base_ov["ece"])
        if ece_reg > float(gate.max_ece_regression) + 1e-12:
            reasons.append(
                f"ECE regressed by {ece_reg:+.4f} > max {gate.max_ece_regression:.4f} "
                f"({float(base_ov['ece']):.4f} -> {float(cand_ov['ece']):.4f})"
            )

    if "accuracy" in base_ov and "accuracy" in cand_ov:
        acc_reg = float(base_ov["accuracy"]) - float(cand_ov["accuracy"])
        if acc_reg > float(gate.max_acc_regression) + 1e-12:
            reasons.append(
                f"Accuracy dropped by {acc_reg:+.4f} > max {gate.max_acc_regression:.4f} "
                f"({float(base_ov['accuracy']):.4f} -> {float(cand_ov['accuracy']):.4f})"
            )

    passed = len(reasons) == 0
    if passed:
        reasons = [f"PASS: {pm} {base_v:.4f} -> {cand_v:.4f} (gain {gain:+.4f})"]
    return passed, gain, reasons


def _item_metric_value(it: EvalItem, pred: Sequence[float], metric: str) -> float:
    m = str(metric).strip().lower()
    if m == "soft_nll":
        return -sum(g * math.log(max(1e-12, float(p))) for p, g in zip(pred, it.gold_probs))
    if m == "brier":
        return sum((float(p) - g) ** 2 for p, g in zip(pred, it.gold_probs))
    if m in ("accuracy", "modal_accuracy"):
        return 1.0 if int(np.argmax(pred)) == it.gold_index else 0.0
    if m == "mean_p_gold":
        return float(pred[it.gold_index])
    raise ValueError(f"Unsupported per-item bootstrap metric {metric!r}")


def paired_family_bootstrap(
    items: Sequence[EvalItem],
    before_preds: Mapping[str, Sequence[float]],
    after_preds: Mapping[str, Sequence[float]],
    *,
    metric: str = "soft_nll",
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Family-clustered paired bootstrap 95% CI comparing `before_preds` vs `after_preds`."""
    if not items:
        raise ValueError("Cannot run paired_family_bootstrap on empty items.")
    fam_groups: dict[str, list[EvalItem]] = {}
    for it in items:
        fam_groups.setdefault(it.family_id, []).append(it)
    fids = sorted(fam_groups.keys())

    m = str(metric).strip().lower()
    if m == "ece":
        # Cluster-level full recomputation for ECE
        before_val = float(evaluate_predictions(items, before_preds)["overall"]["ece"])
        after_val = float(evaluate_predictions(items, after_preds)["overall"]["ece"])
        rng = np.random.default_rng(int(seed))
        deltas = np.empty(int(n_boot), dtype=np.float64)
        for b in range(int(n_boot)):
            picked = rng.integers(0, len(fids), size=len(fids))
            sub_items = [it for idx in picked for it in fam_groups[fids[int(idx)]]]
            b_e = float(evaluate_predictions(sub_items, before_preds)["overall"]["ece"])
            a_e = float(evaluate_predictions(sub_items, after_preds)["overall"]["ece"])
            deltas[b] = a_e - b_e
    else:
        fam_before_sum = np.zeros(len(fids), dtype=np.float64)
        fam_after_sum = np.zeros(len(fids), dtype=np.float64)
        fam_counts = np.zeros(len(fids), dtype=np.float64)
        for idx, fid in enumerate(fids):
            grp = fam_groups[fid]
            fam_counts[idx] = float(len(grp))
            fam_before_sum[idx] = sum(_item_metric_value(it, before_preds[it.item_id], m) for it in grp)
            fam_after_sum[idx] = sum(_item_metric_value(it, after_preds[it.item_id], m) for it in grp)

        tot_n = float(fam_counts.sum())
        before_val = float(fam_before_sum.sum() / tot_n)
        after_val = float(fam_after_sum.sum() / tot_n)

        rng = np.random.default_rng(int(seed))
        draws = rng.integers(0, len(fids), size=(int(n_boot), len(fids)))
        boot_n = fam_counts[draws].sum(axis=1)
        boot_before = fam_before_sum[draws].sum(axis=1) / boot_n
        boot_after = fam_after_sum[draws].sum(axis=1) / boot_n
        deltas = boot_after - boot_before

    delta = float(after_val - before_val)
    gain = _metric_gain(m, before_val, after_val)
    gains = -deltas if m in _LOWER_IS_BETTER_METRICS else deltas
    return {
        "metric": m,
        "n_items": len(items),
        "n_families": len(fids),
        "n_boot": int(n_boot),
        "before": round(before_val, 6),
        "after": round(after_val, 6),
        "delta": round(delta, 6),
        "delta_ci_low": round(float(np.percentile(deltas, 2.5)), 6),
        "delta_ci_high": round(float(np.percentile(deltas, 97.5)), 6),
        "gain": round(gain, 6),
        "gain_ci_low": round(float(np.percentile(gains, 2.5)), 6),
        "gain_ci_high": round(float(np.percentile(gains, 97.5)), 6),
        "p_improved": round(float(np.mean(gains > 0.0)), 4),
    }


@dataclass
class AutoresearchConfig:
    """Configuration for `run_autoresearch_loop`."""

    max_steps: int = 5
    tries: int = 3
    max_proposals: int = 12
    examples: int = 12
    max_actions_per_proposal: int = 6
    candidate_eval_mode: Literal["per_action", "batch"] = "per_action"
    gate: GateConfig = field(default_factory=GateConfig)
    proposer_task: str = DEFAULT_PROPOSER_TASK
    ledger_path: str | Path | None = None
    out_dir: str | Path | None = None
    seed: int = 0
    herb_prefilter_min_kl: float | None = None
    parallel_jev_candidates: bool = True


@dataclass
class StepSnapshot:
    """State snapshot at Step 0 (baseline) or after each kept autoresearch step."""

    step: int
    model_ref: str
    slices: list[DataSlice]
    check_metrics: dict[str, Any]
    read_metrics: dict[str, Any]
    note: str = ""


@dataclass
class JournalEntry:
    """Single tried action record inside the autoresearch loop."""

    step: int
    attempt: int
    op: str
    slice_name: str
    accepted: bool
    gain: float
    note: str
    reasons: list[str] = field(default_factory=list)


@dataclass
class AutoresearchRun:
    """Full artifact returned by `run_autoresearch_loop`."""

    config: AutoresearchConfig
    accepted_slices: list[DataSlice]
    snapshots: list[StepSnapshot]
    journal: list[JournalEntry]
    rejected_notes: list[str]
    stop_reason: str
    proposal_calls: int
    firewall_stats: dict[str, int]
    sealed_test: dict[str, Any] | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)


def _record_ledger_outcome(
    ledger: HypothesisLedger | None,
    *,
    step: int,
    attempt: int,
    op: str,
    slice_name: str,
    topic: str,
    passed: bool,
    gain: float,
    metrics: Mapping[str, Any],
) -> None:
    if ledger is None:
        return
    ov = _extract_overall(metrics)
    rec = HypothesisRecord(
        hypothesis_id=f"ar_s{step}_a{attempt}_{slug_name(slice_name)}",
        target_slice=f"{topic}:{slice_name}",
        expected_delta=f"op={op} gain={gain:+.4f}",
        patch_scope={"op": op, "slice_name": slice_name, "topic": topic, "step": step, "attempt": attempt},
        rollback_rule="revert_slice_set",
        status="promoted" if passed else "rejected",
        metrics={
            "accuracy": float(ov.get("accuracy", 0.0)),
            "soft_nll": float(ov.get("soft_nll", 0.0)),
            "brier": float(ov.get("brier", 0.0)),
            "ece": float(ov.get("ece", 0.0)),
            "gain": float(gain),
        },
    )
    ledger.append(rec)


def run_autoresearch_loop(
    split: EvalSplit,
    *,
    proposer: Any,
    answerer: JevSliceAnswerer,
    trainer: Any,
    scorer: Any,
    config: AutoresearchConfig | None = None,
    baseline_model_ref: str = "baseline",
    weak_topic_deficits: Mapping[str, Any] | None = None,
    extra_protected_paths: Sequence[str | Path] = (),
    triager: JevFailureTriager | None = None,
    strategy_selector: JevStrategySelector | None = None,
    verbose: bool = False,
) -> AutoresearchRun:
    """Runs the bounded Herb-150M autoresearch data-discovery & distillation loop."""
    cfg = config or AutoresearchConfig()
    if cfg.candidate_eval_mode not in ("per_action", "batch"):
        raise ValueError(f"Unsupported candidate_eval_mode={cfg.candidate_eval_mode!r}")

    split.validate_family_disjointness()
    firewall = build_eval_firewall(split, extra_protected_paths=extra_protected_paths)
    ledger = HypothesisLedger(cfg.ledger_path) if cfg.ledger_path is not None else None

    # Step 0 baseline (strictly read + check, NEVER test!)
    current_model_ref = str(baseline_model_ref)
    current_read_preds = scorer.score(split.read, model_ref=current_model_ref)
    current_check_preds = scorer.score(split.check, model_ref=current_model_ref)
    current_read_metrics = evaluate_predictions(split.read, current_read_preds)
    current_check_metrics = evaluate_predictions(split.check, current_check_preds)
    if verbose:
        ov_c = current_check_metrics["overall"]
        print(
            f"[autoresearch] step 0 baseline check: acc={ov_c['accuracy']:.4f} "
            f"soft_nll={ov_c['soft_nll']:.4f} brier={ov_c['brier']:.4f} ece={ov_c['ece']:.4f}",
            flush=True,
        )
    previous_read_preds: dict[str, list[float]] | None = None
    previous_read_metrics: dict[str, Any] | None = None

    accepted_slices: list[DataSlice] = []
    snapshots: list[StepSnapshot] = [
        StepSnapshot(
            step=0,
            model_ref=current_model_ref,
            slices=[],
            check_metrics=current_check_metrics,
            read_metrics=current_read_metrics,
            note="baseline",
        )
    ]
    history_entries: list[dict[str, Any]] = [{"step": 0, "overall": current_check_metrics["overall"]}]
    journal: list[JournalEntry] = []
    rejected_notes: list[str] = []
    fw_totals: dict[str, int] = {
        "episodes_seen": 0,
        "episodes_clean": 0,
        "contaminated_dropped": 0,
        "quality_dropped": 0,
        "questions_admitted": 0,
        "questions_quarantined": 0,
        "refusals": 0,
    }
    telemetry: dict[str, Any] = {
        "proposer_calls": [],
        "triage_runs": [],
        "strategy_directives": [],
        "herb_prefilter_runs": [],
    }
    calls = 0
    stop_reason = f"stopped at cap of {cfg.max_steps} steps"
    last_mean_kl: float | None = None
    last_ece_delta: float = 0.0
    triage_cache_step: int = -1
    latest_triage: dict[str, Any] | None = None
    supports_delta = bool(getattr(proposer, "supports_delta_turns", False))

    def _merge_fw_stats(st: Mapping[str, Any]) -> None:
        for k in fw_totals:
            fw_totals[k] += int(st.get(k, 0))

    def _eval_trial(
        trial_slices: list[DataSlice],
        step: int,
        attempt: int,
        op_label: str,
        slice_name: str,
        topic: str,
    ) -> tuple[bool, float, str, dict[str, Any], list[str]]:
        nonlocal last_ece_delta
        t_tr = time.perf_counter()
        if not trial_slices:
            cand_ref = str(baseline_model_ref)
        else:
            cand_ref = trainer.train(trial_slices, step_tag=f"s{step}_a{attempt}_{slice_name}", val_items=split.check)
        cand_check_preds = scorer.score(split.check, model_ref=cand_ref)
        cand_check_metrics = evaluate_predictions(split.check, cand_check_preds)
        passed, gain, reasons = check_promotion_gate(current_check_metrics, cand_check_metrics, cfg.gate)
        last_ece_delta = float(cand_check_metrics["overall"]["ece"]) - float(current_check_metrics["overall"]["ece"])
        if verbose:
            ov_c = cand_check_metrics["overall"]
            print(
                f"[autoresearch]   gate {op_label} {slice_name}: {'KEEP' if passed else 'REJECT'} "
                f"(acc={ov_c['accuracy']:.4f} soft_nll={ov_c['soft_nll']:.4f} ece={ov_c['ece']:.4f}, "
                f"{time.perf_counter() - t_tr:.1f}s) -> {'; '.join(reasons)}",
                flush=True,
            )
        _record_ledger_outcome(
            ledger,
            step=step,
            attempt=attempt,
            op=op_label,
            slice_name=slice_name,
            topic=topic,
            passed=passed,
            gain=gain,
            metrics=cand_check_metrics,
        )
        return passed, gain, cand_ref, cand_check_metrics, reasons

    for step in range(1, cfg.max_steps + 1):
        step_kept = 0
        for attempt in range(1, cfg.tries + 1):
            if calls >= cfg.max_proposals:
                stop_reason = f"stopped at cap of {cfg.max_proposals} proposal calls"
                break
            calls += 1

            # Optional Jev Failure-Mode Triage (once per step when read preds updated)
            if triager is not None and triage_cache_step != step:
                latest_triage = triager.triage_misses(split.read, current_read_preds)
                triage_cache_step = step
                telemetry["triage_runs"].append({"step": step, **{k: v for k, v in latest_triage.items() if k != "brief"}})
                if verbose:
                    top_m = [f"{m['failure_mode']}({m['share']*100:.0f}%)" for m in (latest_triage.get("failure_modes") or [])[:3]]
                    print(
                        f"[autoresearch]   jev triage ({latest_triage.get('elapsed_s', 0):.2f}s, n={latest_triage.get('n_triaged', 0)}, "
                        f"noisy={latest_triage.get('noisy_miss_fraction', 0):.2f}): {', '.join(top_m)}",
                        flush=True,
                    )

            # Optional Jev Strategy Selector on retries / after rejections
            directive: StrategyDirective | None = None
            if strategy_selector is not None and rejected_notes and (attempt > 1 or step > 1):
                directive = strategy_selector.select(
                    rejected_notes,
                    triage_brief=(latest_triage or {}).get("brief", ""),
                    mean_herb_jev_kl=last_mean_kl,
                    ece_delta=last_ece_delta,
                )
                telemetry["strategy_directives"].append(
                    {"step": step, "attempt": attempt, "action": directive.action, "judgments": directive.jev_judgments}
                )
                if verbose:
                    print(
                        f"[autoresearch]   jev strategy: action={directive.action} "
                        f"(cause={directive.jev_judgments.get('top_mismatch_cause')}, "
                        f"p_rep={directive.jev_judgments.get('p_slices_repetitive')})",
                        flush=True,
                    )

            shown = select_example_rows(split, current_read_preds, cfg.examples)
            ex_block = format_example_block(shown, current_read_preds, previous_read_preds)
            feedback = build_feedback_report(
                history_entries,
                accepted_slices,
                current_read_metrics,
                previous_read_metrics,
                weak_topic_deficits=weak_topic_deficits,
            )
            if latest_triage and latest_triage.get("brief"):
                feedback = latest_triage["brief"] + "\n\n" + feedback
            if directive is not None:
                feedback = f"Jev Strategy Directive [{directive.action}]: {directive.guidance}\n\n" + feedback

            prompt = build_proposal_prompt(
                ex_block,
                feedback,
                accepted_slices,
                rejected_notes,
                task=cfg.proposer_task,
                min_gain=cfg.gate.min_gain,
                max_actions=cfg.max_actions_per_proposal,
            )

            # Compact delta prompt for WebSocket continuation turns (avoids re-sending full static prefix!)
            delta_prompt: str | None = None
            if calls > 1:
                d_parts = [
                    f"Step {step}, attempt {attempt}. Return up to {cfg.max_actions_per_proposal} new/revised actions.",
                    f"Current check metrics: acc={current_check_metrics['overall']['accuracy']:.4f}, "
                    f"soft_nll={current_check_metrics['overall']['soft_nll']:.4f}, "
                    f"ece={current_check_metrics['overall']['ece']:.4f} (need gain >= {cfg.gate.min_gain:.4f}).",
                ]
                if latest_triage and latest_triage.get("brief"):
                    d_parts.append(latest_triage["brief"])
                if directive is not None:
                    d_parts.append(f"Jev Strategy Directive [{directive.action}]: {directive.guidance}")
                if rejected_notes:
                    d_parts.append("Recent rejections (do NOT repeat):\n" + "\n".join(rejected_notes[-8:]))
                delta_prompt = "\n\n".join(d_parts)

            t_prop = time.perf_counter()
            if isinstance(proposer, ParallelOpenAISliceProposer):
                prop_resp = proposer.propose(
                    prompt,
                    call_idx=calls,
                    max_actions=cfg.max_actions_per_proposal,
                    delta_prompt=delta_prompt,
                    triage_result=latest_triage,
                )
            elif supports_delta:
                prop_resp = proposer.propose(
                    prompt,
                    call_idx=calls,
                    max_actions=cfg.max_actions_per_proposal,
                    delta_prompt=delta_prompt,
                )
            else:
                prop_resp = proposer.propose(prompt, call_idx=calls, max_actions=cfg.max_actions_per_proposal)
            prop_s = time.perf_counter() - t_prop
            actions = list(prop_resp.get("actions") or [])
            candidates, drops = to_slice_candidates(actions, accepted_slices, f"{step}.{attempt}")
            telemetry["proposer_calls"].append(
                {
                    "call": calls,
                    "step": step,
                    "attempt": attempt,
                    "elapsed_s": round(prop_s, 3),
                    "model": prop_resp.get("model"),
                    "usage": prop_resp.get("usage") or {},
                    "latency": prop_resp.get("latency") or {},
                    "candidates": [c["name"] for c in candidates],
                }
            )
            if verbose:
                u = prop_resp.get("usage") or {}
                lat = prop_resp.get("latency") or {}
                lat_note = (
                    f" ttft={lat.get('ttft_ms')}ms tok/s={lat.get('output_tok_per_sec')} "
                    f"in={u.get('input_tokens', 0)}(cached={u.get('cached_tokens', 0)}) "
                    f"out={u.get('output_tokens', 0)}(reason={u.get('reasoning_tokens', 0)})"
                    if u or lat
                    else ""
                )
                print(
                    f"[autoresearch] step {step} try {attempt} (call {calls}): proposed {len(candidates)} candidate(s), "
                    f"{len(drops)} drop(s) in {prop_s:.1f}s{lat_note} -> {[c['name'] for c in candidates]}",
                    flush=True,
                )

            answered_adds: list[DataSlice] = []
            answered_revises: list[tuple[str, DataSlice]] = []
            t_jev_all = time.perf_counter()
            if cfg.parallel_jev_candidates and len(candidates) > 1:
                with ThreadPoolExecutor(max_workers=min(len(candidates), 4)) as cpool:
                    jev_results = list(cpool.map(lambda c: answerer.answer_candidate(c, firewall), candidates))
            else:
                jev_results = [answerer.answer_candidate(c, firewall) for c in candidates]
            jev_all_s = time.perf_counter() - t_jev_all

            for cand, (ds, st) in zip(candidates, jev_results):
                _merge_fw_stats(st)
                if verbose:
                    print(
                        f"[autoresearch]   jev {cand['name']} [{cand['topic']}]: "
                        f"clean={st.get('episodes_clean', 0)}/{st.get('episodes_seen', 0)} "
                        f"q_drop={st.get('quality_dropped', 0)} "
                        f"admitted_q={st.get('questions_admitted', 0)} "
                        f"quarantined={st.get('questions_quarantined', 0)} "
                        f"flat={st.get('flat_rejected', False)} (batch {jev_all_s:.1f}s)",
                        flush=True,
                    )
                if ds is None:
                    reason_tag = "flat" if st.get("flat_rejected") else "contaminated"
                    note = (
                        "flat/degenerate teacher answers"
                        if st.get("flat_rejected")
                        else f"zero clean admitted rows (contaminated={st.get('contaminated_dropped', 0)}, quality_dropped={st.get('quality_dropped', 0)}, quarantined={st.get('questions_quarantined', 0)})"
                    )
                    journal.append(
                        JournalEntry(
                            step=step,
                            attempt=attempt,
                            op=reason_tag,
                            slice_name=cand["name"],
                            accepted=False,
                            gain=0.0,
                            note=note,
                            reasons=[note],
                        )
                    )
                    rejected_notes.append(f"- {cand['name']} ({note})")
                    continue
                if cand["replaces"]:
                    answered_revises.append((cand["replaces"], ds))
                else:
                    answered_adds.append(ds)

            # Optional Herb-150M pre-training KL ranking & filtering
            if cfg.herb_prefilter_min_kl is not None and answered_adds:
                filtered_adds, pf_stats = rank_and_filter_slices_with_herb(
                    answered_adds,
                    scorer,
                    current_model_ref,
                    min_mean_kl=float(cfg.herb_prefilter_min_kl),
                )
                last_mean_kl = float(pf_stats.get("mean_kl", 0.0))
                telemetry["herb_prefilter_runs"].append({"step": step, "attempt": attempt, **pf_stats})
                if verbose:
                    print(
                        f"[autoresearch]   herb prefilter: slices={pf_stats['slices_kept']}/{pf_stats['slices_in']} "
                        f"rows={pf_stats['rows_kept']}/{pf_stats['rows_in']} mean_kl={pf_stats['mean_kl']:.4f}",
                        flush=True,
                    )
                if filtered_adds:
                    answered_adds = filtered_adds
                else:
                    rejected_notes.append(
                        f"- step {step} try {attempt} slices too easy for Herb (mean_kl={last_mean_kl:.4f} < {cfg.herb_prefilter_min_kl:.4f})"
                    )
                    answered_adds = []

            if cfg.candidate_eval_mode == "batch":
                trial = list(accepted_slices)
                applied_labels: list[str] = []
                for target_name, rev_ds in answered_revises:
                    for idx, existing in enumerate(trial):
                        if existing.name == target_name:
                            trial[idx] = rev_ds
                            applied_labels.append(f"revise:{target_name}->{rev_ds.name}")
                            break
                for add_ds in answered_adds:
                    trial.append(add_ds)
                    applied_labels.append(f"add:{add_ds.name}")
                for drop_name in drops:
                    trial = [s for s in trial if s.name != drop_name]
                    applied_labels.append(f"drop:{drop_name}")

                if applied_labels:
                    batch_label = ",".join(applied_labels[:4])
                    passed, gain, cand_ref, cand_metrics, reasons = _eval_trial(
                        trial, step, attempt, "batch", batch_label, "batch"
                    )
                    journal.append(
                        JournalEntry(
                            step=step,
                            attempt=attempt,
                            op="batch",
                            slice_name=batch_label,
                            accepted=passed,
                            gain=gain,
                            note="; ".join(reasons),
                            reasons=reasons,
                        )
                    )
                    if passed:
                        accepted_slices = trial
                        current_model_ref = cand_ref
                        current_check_metrics = cand_metrics
                        step_kept += len(applied_labels)
                    else:
                        rejected_notes.append(f"- batch({batch_label}) ({'; '.join(reasons)})")
            else:
                # Per-action evaluation: adds -> revises -> drops
                for add_ds in answered_adds:
                    trial = list(accepted_slices) + [add_ds]
                    passed, gain, cand_ref, cand_metrics, reasons = _eval_trial(
                        trial, step, attempt, "add", add_ds.name, add_ds.topic
                    )
                    journal.append(
                        JournalEntry(
                            step=step,
                            attempt=attempt,
                            op="add" if passed else "skip",
                            slice_name=add_ds.name,
                            accepted=passed,
                            gain=gain,
                            note="; ".join(reasons),
                            reasons=reasons,
                        )
                    )
                    if passed:
                        accepted_slices = trial
                        current_model_ref = cand_ref
                        current_check_metrics = cand_metrics
                        step_kept += 1
                    else:
                        rejected_notes.append(f"- add {add_ds.name} [{add_ds.topic}] ({'; '.join(reasons)})")

                for target_name, rev_ds in answered_revises:
                    pos = next((i for i, s in enumerate(accepted_slices) if s.name == target_name), None)
                    if pos is None:
                        continue
                    trial = list(accepted_slices)
                    trial[pos] = rev_ds
                    passed, gain, cand_ref, cand_metrics, reasons = _eval_trial(
                        trial, step, attempt, "revise", rev_ds.name, rev_ds.topic
                    )
                    journal.append(
                        JournalEntry(
                            step=step,
                            attempt=attempt,
                            op="revise" if passed else "reject",
                            slice_name=rev_ds.name,
                            accepted=passed,
                            gain=gain,
                            note="; ".join(reasons),
                            reasons=reasons,
                        )
                    )
                    if passed:
                        accepted_slices = trial
                        current_model_ref = cand_ref
                        current_check_metrics = cand_metrics
                        step_kept += 1
                    else:
                        rejected_notes.append(f"- revise {target_name}->{rev_ds.name} ({'; '.join(reasons)})")

                for drop_name in drops:
                    trial = [s for s in accepted_slices if s.name != drop_name]
                    if len(trial) == len(accepted_slices):
                        continue
                    passed, gain, cand_ref, cand_metrics, reasons = _eval_trial(
                        trial, step, attempt, "drop", drop_name, "drop"
                    )
                    journal.append(
                        JournalEntry(
                            step=step,
                            attempt=attempt,
                            op="drop" if passed else "keep",
                            slice_name=drop_name,
                            accepted=passed,
                            gain=gain,
                            note="; ".join(reasons),
                            reasons=reasons,
                        )
                    )
                    if passed:
                        accepted_slices = trial
                        current_model_ref = cand_ref
                        current_check_metrics = cand_metrics
                        step_kept += 1
                    else:
                        rejected_notes.append(f"- drop {drop_name} ({'; '.join(reasons)})")

            if step_kept > 0:
                break

        if step_kept == 0:
            if calls >= cfg.max_proposals:
                stop_reason = f"stopped at cap of {cfg.max_proposals} proposal calls"
            else:
                stop_reason = f"stopped: step {step} kept nothing in {cfg.tries} tries"
            break

        previous_read_preds = current_read_preds
        previous_read_metrics = current_read_metrics
        current_read_preds = scorer.score(split.read, model_ref=current_model_ref)
        current_read_metrics = evaluate_predictions(split.read, current_read_preds)
        snapshots.append(
            StepSnapshot(
                step=step,
                model_ref=current_model_ref,
                slices=list(accepted_slices),
                check_metrics=current_check_metrics,
                read_metrics=current_read_metrics,
                note=f"kept {step_kept} change(s)",
            )
        )
        history_entries.append({"step": step, "overall": current_check_metrics["overall"]})

    run = AutoresearchRun(
        config=cfg,
        accepted_slices=accepted_slices,
        snapshots=snapshots,
        journal=journal,
        rejected_notes=rejected_notes,
        stop_reason=stop_reason,
        proposal_calls=calls,
        firewall_stats=fw_totals,
        telemetry=telemetry,
    )

    if cfg.out_dir is not None:
        out = Path(cfg.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        if accepted_slices:
            export_slices_dataset(accepted_slices, out, stem="accepted_slices")
        summary_payload = {
            "stop_reason": run.stop_reason,
            "proposal_calls": run.proposal_calls,
            "firewall_stats": run.firewall_stats,
            "telemetry": run.telemetry,
            "accepted_slice_names": [s.name for s in run.accepted_slices],
            "snapshots": [
                {
                    "step": snap.step,
                    "model_ref": snap.model_ref,
                    "num_slices": len(snap.slices),
                    "num_rows": sum(len(s.rows) for s in snap.slices),
                    "check_overall": snap.check_metrics["overall"],
                    "read_overall": snap.read_metrics["overall"],
                    "note": snap.note,
                }
                for snap in run.snapshots
            ],
            "journal": [asdict(j) for j in run.journal],
        }
        with (out / "run_summary.json").open("w", encoding="utf-8") as fh:
            json.dump(summary_payload, fh, indent=2)
        with (out / "report.md").open("w", encoding="utf-8") as fh:
            fh.write(format_run_report(run))

    return run


def evaluate_sealed_test(
    run: AutoresearchRun,
    split: EvalSplit,
    scorer: Any,
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluates EVERY kept step snapshot ONCE on the sealed `test` split with family-clustered paired bootstrap."""
    split.validate_family_disjointness()
    if not split.test:
        raise ValueError("Cannot evaluate sealed test: `split.test` is empty.")

    primary_metric = run.config.gate.primary_metric
    step_results: list[dict[str, Any]] = []
    baseline_preds: dict[str, list[float]] | None = None

    for snap in run.snapshots:
        preds = scorer.score(split.test, model_ref=snap.model_ref)
        metrics = evaluate_predictions(split.test, preds)
        boot: dict[str, Any] | None = None
        if baseline_preds is None:
            baseline_preds = preds
        else:
            boot = paired_family_bootstrap(
                split.test,
                baseline_preds,
                preds,
                metric=primary_metric,
                n_boot=n_boot,
                seed=seed,
            )
        step_results.append(
            {
                "step": snap.step,
                "model_ref": snap.model_ref,
                "num_slices": len(snap.slices),
                "overall": metrics["overall"],
                "by_topic": metrics["by_topic"],
                "bootstrap_vs_baseline": boot,
            }
        )

    final_boot = step_results[-1]["bootstrap_vs_baseline"] if len(step_results) > 1 else None
    sealed = {
        "primary_metric": primary_metric,
        "n_test_items": len(split.test),
        "n_test_families": len({it.family_id for it in split.test}),
        "steps": step_results,
        "final_vs_baseline": final_boot,
    }
    run.sealed_test = sealed
    if run.config.out_dir is not None:
        out = Path(run.config.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "sealed_test.json").open("w", encoding="utf-8") as fh:
            json.dump(sealed, fh, indent=2)
        with (out / "report.md").open("w", encoding="utf-8") as fh:
            fh.write(format_run_report(run))
    return sealed


def format_sealed_comparison_table(sealed_test: Mapping[str, Any]) -> str:
    """Formats sealed `test` step comparison table with paired bootstrap 95% CI."""
    pm = str(sealed_test.get("primary_metric", "soft_nll"))
    lines = [
        f"| Step | Slices | Accuracy | Soft NLL | Brier | ECE | Paired {pm} Gain (95% CI) |",
        "|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in sealed_test.get("steps") or []:
        ov = s.get("overall") or {}
        boot = s.get("bootstrap_vs_baseline")
        if boot:
            ci_str = f"{boot['gain']:+.4f} [{boot['gain_ci_low']:+.4f}, {boot['gain_ci_high']:+.4f}]"
        else:
            ci_str = "baseline"
        lines.append(
            f"| {s['step']} | {s['num_slices']} | {float(ov.get('accuracy', 0.0)):.4f} | "
            f"{float(ov.get('soft_nll', 0.0)):.4f} | {float(ov.get('brier', 0.0)):.4f} | "
            f"{float(ov.get('ece', 0.0)):.4f} | {ci_str} |"
        )
    return "\n".join(lines)


def format_run_report(run: AutoresearchRun) -> str:
    """Formats a complete Markdown summary of an `AutoresearchRun`."""
    pm = run.config.gate.primary_metric
    lines = [
        "# Herb-150M Autoresearch Data-Discovery Report",
        "",
        f"- **Stop reason**: {run.stop_reason}",
        f"- **Proposal calls**: {run.proposal_calls}",
        f"- **Primary metric**: `{pm}` (min_gain >= {run.config.gate.min_gain:.4f})",
        f"- **Kept steps**: {len(run.snapshots) - 1} (active slices: {len(run.accepted_slices)}, "
        f"rows: {sum(len(s.rows) for s in run.accepted_slices)})",
        f"- **Firewall**: clean={run.firewall_stats.get('episodes_clean', 0)}, "
        f"contaminated_dropped={run.firewall_stats.get('contaminated_dropped', 0)}, "
        f"admitted_q={run.firewall_stats.get('questions_admitted', 0)}, "
        f"quarantined_q={run.firewall_stats.get('questions_quarantined', 0)}",
        "",
        "## Check-Split Progression",
        "",
        "| Step | Model Ref | Slices | Rows | Accuracy | Soft NLL | Brier | ECE | Note |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for snap in run.snapshots:
        ov = snap.check_metrics["overall"]
        lines.append(
            f"| {snap.step} | `{snap.model_ref}` | {len(snap.slices)} | "
            f"{sum(len(s.rows) for s in snap.slices)} | {float(ov.get('accuracy', 0.0)):.4f} | "
            f"{float(ov.get('soft_nll', 0.0)):.4f} | {float(ov.get('brier', 0.0)):.4f} | "
            f"{float(ov.get('ece', 0.0)):.4f} | {snap.note} |"
        )

    if run.accepted_slices:
        lines.extend(["", "## Accepted Slices", ""])
        for s in run.accepted_slices:
            lines.append(f"- **{s.name}** (`{s.topic}`, {len(s.rows)} rows): {s.rationale}")

    if run.sealed_test:
        lines.extend(["", "## Sealed Test Comparison", "", format_sealed_comparison_table(run.sealed_test)])

    return "\n".join(lines) + "\n"


def plot_steps_chart(
    run: AutoresearchRun,
    out_path: str | Path | None = None,
    *,
    sealed_test: Mapping[str, Any] | None = None,
) -> Any:
    """Plots primary metric across kept steps on `check` (and optional sealed `test`) using lazy matplotlib."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    pm = run.config.gate.primary_metric
    steps = [snap.step for snap in run.snapshots]
    check_vals = [float(snap.check_metrics["overall"].get(pm, 0.0)) for snap in run.snapshots]

    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    ax.plot(steps, check_vals, marker="o", linewidth=2.0, color="#2a78d6", label=f"check ({pm})")

    st = sealed_test or run.sealed_test
    if st and st.get("steps"):
        t_steps = [int(s["step"]) for s in st["steps"]]
        t_vals = [float(s["overall"].get(pm, 0.0)) for s in st["steps"]]
        ax.plot(t_steps, t_vals, marker="s", linestyle="--", linewidth=2.0, color="#eb6834", label=f"sealed test ({pm})")

    ax.set_xlabel("Autoresearch Step")
    ax.set_ylabel(pm)
    ax.set_title(f"Herb-150M Autoresearch Progression ({pm})")
    ax.set_xticks(steps)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=False)
    fig.tight_layout()

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(p), dpi=150)
        plt.close(fig)
        return str(p)
    return fig


def plot_topic_heatmap(
    run: AutoresearchRun,
    out_path: str | Path | None = None,
    *,
    split_key: str = "read",
) -> Any:
    """Plots per-topic primary metric progression across kept steps using lazy matplotlib."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    pm = run.config.gate.primary_metric
    topics = sorted(
        {
            t
            for snap in run.snapshots
            for t in (
                (snap.check_metrics if split_key == "check" else snap.read_metrics).get("by_topic") or {}
            ).keys()
        }
    )
    if not topics:
        raise ValueError("No topic metrics available to plot.")

    mat = np.zeros((len(topics), len(run.snapshots)), dtype=np.float64)
    for j, snap in enumerate(run.snapshots):
        by_t = (snap.check_metrics if split_key == "check" else snap.read_metrics).get("by_topic") or {}
        for i, topic in enumerate(topics):
            mat[i, j] = float((by_t.get(topic) or {}).get(pm, 0.0))

    fig, ax = plt.subplots(figsize=(max(6.0, 1.4 * len(run.snapshots) + 2.5), max(3.5, 0.65 * len(topics) + 1.5)))
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd" if pm in _LOWER_IS_BETTER_METRICS else "YlGn")
    ax.set_xticks(range(len(run.snapshots)), [f"Step {s.step}" for s in run.snapshots])
    ax.set_yticks(range(len(topics)), topics)
    ax.set_title(f"Per-Topic {pm} ({split_key} split)")
    for i in range(len(topics)):
        for j in range(len(run.snapshots)):
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(p), dpi=150)
        plt.close(fig)
        return str(p)
    return fig


def build_offline_demo_backends(
    split: EvalSplit,
    *,
    seed: int = 0,
) -> tuple[CallableSliceProposer, JevSliceAnswerer, CallableHerbTrainer, CallableHerbScorer]:
    """Builds zero-network deterministic demo backends that measurably improve Herb-150M on `check` & `test`."""
    topic_counts: dict[str, int] = {}
    for it in split.read:
        topic_counts[it.topic] = topic_counts.get(it.topic, 0) + 1
    topics = sorted(topic_counts.keys(), key=lambda t: (-topic_counts[t], t)) or ["general"]

    def _propose(prompt: str, call_idx: int) -> dict[str, Any]:
        topic = topics[(call_idx - 1) % len(topics)]
        slug = slug_name(f"{topic}_contrast_v{call_idx}")
        # Fresh synthetic episodes guaranteed free of any eval 6-gram overlap
        episodes = [
            {
                "state": (
                    f"Synthetic calibration ledger #{call_idx}A for domain {topic}: "
                    f"audit marker alpha-{seed}-{call_idx} confirmed active compliance clearance."
                ),
                "questions": [
                    {
                        "qid": "q_noul_pos",
                        "kind": "noul",
                        "instructions": f"Is compliance clearance confirmed active for ledger #{call_idx}A?",
                        "options": [
                            {"id": "false", "label": "false", "description": "Not confirmed active."},
                            {"id": "true", "label": "true", "description": "Confirmed active."},
                        ],
                    }
                ],
            },
            {
                "state": (
                    f"Synthetic calibration ledger #{call_idx}B for domain {topic}: "
                    f"audit marker beta-{seed}-{call_idx} reported revoked clearance and missing signature."
                ),
                "questions": [
                    {
                        "qid": "q_noul_neg",
                        "kind": "noul",
                        "instructions": f"Is compliance clearance confirmed active for ledger #{call_idx}B?",
                        "options": [
                            {"id": "false", "label": "false", "description": "Not confirmed active."},
                            {"id": "true", "label": "true", "description": "Confirmed active."},
                        ],
                    },
                    {
                        "qid": "q_choice_action",
                        "kind": "choice",
                        "instructions": "Select the appropriate operational disposition.",
                        "options": [
                            {"id": "approve", "label": "approve", "description": "Approve immediately."},
                            {"id": "escalate", "label": "escalate", "description": "Escalate due to missing signature."},
                            {"id": "archive", "label": "archive", "description": "Archive closed record."},
                        ],
                    },
                ],
            },
        ]
        return {
            "actions": [
                {
                    "op": "add",
                    "target": "",
                    "name": slug,
                    "topic": topic,
                    "rationale": f"High-contrast synthetic episodes targeting {topic} decision errors.",
                    "episodes": episodes,
                }
            ]
        }

    def _jev_answer(state: Any, questions: Sequence[DecisionQuestion]) -> DecisionTeacherResponse:
        s_low = str(state).lower()
        answers: dict[str, list[float]] = {}
        complete: dict[str, bool] = {}
        for q in questions:
            if q.kind == "noul":
                p_true = 0.91 if "confirmed active" in s_low and "revoked" not in s_low else 0.08
                answers[q.qid] = [1.0 - p_true, p_true]
                complete[q.qid] = True
            elif q.kind == "choice":
                k = len(q.options)
                vec = [0.07 / max(1, k - 1)] * k
                target_idx = 1 if ("revoked" in s_low or "missing" in s_low) and k > 1 else 0
                vec[target_idx] = 0.93
                answers[q.qid] = vec
                complete[q.qid] = True
            else:
                k = len(q.options)
                weights = [1.0 / (abs(i - (k // 2)) + 1.0) for i in range(k)]
                tot = sum(weights)
                answers[q.qid] = [w / tot for w in weights]
                complete[q.qid] = True
        return DecisionTeacherResponse(
            teacher_name="offline_demo_jev",
            model="jev-offline-demo",
            answers=answers,
            score_complete=complete,
        )

    def _train(slices: Sequence[DataSlice], step_tag: str) -> str:
        covered = sorted({s.topic for s in slices})
        return f"demo_herb|n={len(slices)}|topics={','.join(covered)}|tag={step_tag}"

    def _score(items: Sequence[EvalItem], model_ref: str | None = None) -> dict[str, list[float]]:
        covered_topics: set[str] = set()
        n_slices = 0
        if model_ref and "topics=" in model_ref:
            for part in model_ref.split("|"):
                if part.startswith("topics="):
                    raw_t = part[len("topics=") :]
                    covered_topics = {t for t in raw_t.split(",") if t}
                elif part.startswith("n="):
                    n_slices = int(part[len("n=") :] or 0)

        preds: dict[str, list[float]] = {}
        for it in items:
            k = len(it.question.options)
            h = int(hashlib.sha256(f"{seed}:{it.item_id}".encode("utf-8")).hexdigest()[:8], 16)
            bucket = h % 100
            boosted = it.topic in covered_topics
            if boosted:
                # Well-calibrated improvement: ~92% accuracy at 0.92 confidence (zero bin-9 ECE inflation)
                p_conf = min(0.95, 0.91 + 0.01 * min(n_slices, 4))
                if bucket < int(round(p_conf * 100)):
                    vec = [(1.0 - p_conf) / max(1, k - 1)] * k
                    vec[it.gold_index] = p_conf
                else:
                    wrong_idx = (it.gold_index + 1) % k
                    vec = [(1.0 - p_conf) / max(1, k - 1)] * k
                    vec[wrong_idx] = p_conf
            elif bucket < 62:
                # Baseline ~62% accuracy at ~0.62 confidence
                p_gold = 0.62
                vec = [(1.0 - p_gold) / max(1, k - 1)] * k
                vec[it.gold_index] = p_gold
            else:
                wrong_idx = (it.gold_index + 1) % k
                p_wrong = 0.62
                vec = [(1.0 - p_wrong) / max(1, k - 1)] * k
                vec[wrong_idx] = p_wrong
            preds[it.item_id] = vec
        return preds

    return (
        CallableSliceProposer(_propose, name="offline_demo_proposer"),
        JevSliceAnswerer(model="jev-offline-demo", answer_fn=_jev_answer, max_concurrency=1),
        CallableHerbTrainer(_train),
        CallableHerbScorer(_score),
    )


__all__ = [
    "AnthropicSliceProposer",
    "AutoresearchConfig",
    "AutoresearchRun",
    "CallableHerbScorer",
    "CallableHerbTrainer",
    "CallableSliceProposer",
    "DEFAULT_PROPOSER_TASK",
    "DataSlice",
    "EvalItem",
    "EvalSplit",
    "GateConfig",
    "HerbEndpointScorer",
    "JevFailureTriager",
    "JevSliceAnswerer",
    "JevStrategySelector",
    "JournalEntry",
    "JsonDiskCache",
    "LocalHerbCheckpointScorer",
    "LocalTrainFromScratchTrainer",
    "OpenAIBatchSliceGenerator",
    "OpenAICompatibleChatProposer",
    "OpenAIRealtimeResponsesProposer",
    "OpenAISliceProposer",
    "ParallelOpenAISliceProposer",
    "SLICE_PROPOSAL_SCHEMA",
    "StepSnapshot",
    "StrategyDirective",
    "WarmInProcessHerbBackend",
    "build_eval_firewall",
    "build_family_stratified_split",
    "build_feedback_report",
    "build_offline_demo_backends",
    "build_presplit_eval",
    "build_proposal_prompt",
    "check_promotion_gate",
    "evaluate_predictions",
    "evaluate_sealed_test",
    "export_slices_dataset",
    "format_example_block",
    "format_run_report",
    "format_sealed_comparison_table",
    "load_eval_items",
    "load_weak_topic_deficits",
    "paired_family_bootstrap",
    "plot_steps_chart",
    "plot_topic_heatmap",
    "rank_and_filter_slices_with_herb",
    "run_autoresearch_loop",
    "select_example_rows",
    "slug_name",
    "to_slice_candidates",
]
