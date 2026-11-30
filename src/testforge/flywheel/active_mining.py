"""Clean, calibrated active mining and DI 0.3 deficit-aware proposer briefing.

Fixes four failure modes observed in naive active mining on Stage-2 Parquets:
  1. Unfiltered noisy/high-entropy teacher labels (`bekko/esci`, `pub_rel`,
     `bekko/helpsteer*`) -> enforces `min_teacher_confidence` (`max(gold_probs) >= 0.72`)
     and `max_teacher_entropy_ratio` BEFORE GPU scoring.
  2. Extreme-KL outliers (`kl > 1.25`) & trivial mastered rows (`kl < 0.12`) ->
     selects strictly inside a calibrated KL sweet-spot band (`0.12 <= kl <= 1.25`).
  3. Source dominance & domain imbalance -> enforces per-source caps
     (`max_per_source=35`), pre-scoring per-source pool caps, and balanced two-pass
     domain quotas (`arts_know`, `lang_nli`, `tools_retr`, `general`).
  4. Slow single-GPU unsorted scoring on single-row-group 260k Parquets ->
     chunked Arrow index sampling (`tbl.take`) without full-table `to_pylist()`,
     CPU pre-filtering before GPU, length-sorted batching, and optional multi-GPU
     sharded scoring (`--score-worker`).

Also provides `build_deficit_proposer_briefs`, which weights proposer worker
allocations toward lagging DI 0.3 areas (`knowledge`, `language`, `retrieval`,
`tools`, `arts`) with bounded simplex projection (`[min_area_weight, max_area_weight]`)
so proposers focus on real deficits and regressions without overfitting.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from testforge.core.types import DecisionQuestion, OptionSpec
from testforge.data.firewall import SixGramFirewall
from testforge.flywheel.autoresearch_data import (
    DataSlice,
    EvalItem,
    _kl_divergence,
    _parse_row_to_eval_items,
)

DOMAIN_TOPICS: tuple[str, ...] = ("arts_know", "lang_nli", "tools_retr", "general")
DI03_AREAS: tuple[str, ...] = ("knowledge", "language", "retrieval", "tools", "arts")

# Reference Amber-150M DI 0.3 area skills on normalized [0, 1] scale
# (matches `AMBER_150M_AREA_SKILLS` in `testforge.flywheel.turn_runner`).
DEFAULT_AREA_TARGETS: dict[str, float] = {
    "knowledge": 0.1375,
    "language": 0.4347,
    "retrieval": 0.6496,
    "tools": 0.6129,
    "arts": 0.3753,
}

# Mapping from DI 0.3 area -> (flywheel slice topic, targeted failure modes)
AREA_PROPOSER_SPECS: dict[str, tuple[str, tuple[tuple[str, str], ...]]] = {
    "arts": (
        "arts_know",
        (
            (
                "arts_or_nuance_judgment",
                "Long multi-paragraph aesthetic critique, subtle tonal shifts, competing rhetorical interpretations, and preference criteria (choice & score).",
            ),
            (
                "rhetorical_stance_and_subtext",
                "Multi-paragraph cultural/literary essays where implied stance, irony, or qualified praise flips the surface reading (noul & choice).",
            ),
        ),
    ),
    "knowledge": (
        "arts_know",
        (
            (
                "knowledge_recall_gap",
                "Multi-paragraph analytical tracing across scientific, historical, or quantitative domain rules with near-miss distractors (choice & noul).",
            ),
            (
                "domain_constraint_deduction",
                "Dense experimental/procedural dossiers requiring multi-step constraint propagation across physics, biology, economics, or formal logic (choice & score).",
            ),
        ),
    ),
    "language": (
        "lang_nli",
        (
            (
                "negation_or_exclusion",
                "Multi-paragraph contracts and policies with nested negations, double exclusions, quantifier scope, and late proviso overrides (noul & choice).",
            ),
            (
                "missing_vs_contradicted_evidence",
                "Multi-document memos distinguishing claims explicitly contradicted by later paragraphs vs merely unmentioned facts (noul & choice).",
            ),
            (
                "ordinal_boundary",
                "Detailed multi-paragraph incident/quality reports graded on ordered 3-4 level rubrics where adjacent tiers hinge on one crisp clause (score).",
            ),
            (
                "entity_role_binding",
                "Multi-speaker timelines and handoff logs testing which actor, clause, or timestamp holds an attribute without conflating entities (choice & noul).",
            ),
        ),
    ),
    "retrieval": (
        "tools_retr",
        (
            (
                "evidence_retrieval_reranking",
                "Multi-passage search/retrieval dossiers mixing relevant primary citations with high-lexical-overlap decoy snippets (choice & score).",
            ),
            (
                "cross_document_attribution",
                "Long multi-source technical briefings where the authoritative answer depends on reconciling updated vs superseded passages (choice & noul).",
            ),
        ),
    ),
    "tools": (
        "tools_retr",
        (
            (
                "tool_arg_readiness",
                "Long tool-use transcripts with schema catalogs where required arguments are subtly missing, malformed, or overridden (choice & noul).",
            ),
            (
                "tool_abstention_boundary",
                "Multi-turn assistant trajectories balancing when to invoke a tool, ask for missing parameters, abstain, or answer directly (choice & noul).",
            ),
        ),
    ),
}

LONG_CTX_THEMES: tuple[str, ...] = (
    "multi-paragraph editorial essays, literary critiques, and disputed framing notes with nuance distractors",
    "lengthy municipal policy briefings, committee minority reports, and conditional budget carve-outs",
    "multi-service production incident timelines, stack traces, canary metrics, and misleading log lines",
    "experimental protocol dossiers in chemistry, ecology, or materials labs with confounding controls",
    "multi-page procurement contracts, audit ledgers, amendment riders, and exception clauses",
    "regional clinical triage handoff notes and hospital supply cold-chain compliance reports",
    "complex multi-tool API orchestration logs mixing required schema keys, optional defaults, and stale fields",
    "architectural conservation dossiers and museum curatorial essays weighing competing aesthetic criteria",
    "enterprise SaaS incident escalations, SLA credit exceptions, and retroactive billing disputes",
    "comparative archival memos with conflicting witness statements and primary-source footnotes",
    "distributed consensus failover transcripts with split-brain timing windows and stale leases",
    "financial compliance case files contrasting explicit prohibitions, silent omissions, and carve-outs",
)


@dataclass
class ActiveMiningConfig:
    """Configuration for clean, calibrated, domain-balanced active mining."""

    candidate_pool_size: int = 6000
    top_k_rows: int = 600
    min_teacher_confidence: float = 0.72
    max_teacher_entropy: float | None = 0.75
    max_teacher_entropy_ratio: float = 0.88
    kl_min: float = 0.12
    kl_max: float = 1.25
    strict_kl_band: bool = True
    max_per_source: int = 35
    max_pool_per_source: int = 180
    max_prompt_chars: int = 4500
    max_state_chars: int = 24000
    max_seq_len: int = 8192
    domain_quotas: dict[str, float] | dict[str, int] | None = None
    excluded_sources: tuple[str, ...] = ()
    source_caps: dict[str, int] = field(
        default_factory=lambda: {"bekko/esci": 12, "bekko/helpsteer": 8, "pub_rel": 12}
    )
    dedup_states: bool = True
    max_scan_rows: int | None = None
    num_gpus: int = 1
    gpu_batch_size: int = 32
    seed: int = 0


@dataclass
class ProposerBrief:
    """Single deficit-weighted proposer brief assigned to one parallel worker."""

    worker_idx: int
    area: str
    topic: str
    mode_name: str
    theme: str
    area_weight: float
    prompt: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_domain_topic(source_str: str, workflow_str: str = "") -> str:
    """Maps a row's `(source, workflow)` metadata into one of the 4 flywheel domain buckets."""
    txt = f"{source_str} {workflow_str}".lower()
    # Keep noisy crowd/e-commerce/preference packs out of lang_nli & arts_know
    if any(k in txt for k in ("helpsteer", "esci", "pub_rel")):
        return "general"
    if any(k in txt for k in ("tool", "api-bank", "api_bank", "bfcl", "glaive", "amber", "when2call", "ret", "fc/")):
        return "tools_retr"
    if any(k in txt for k in ("arts", "limerick", "bpomp", "mmlu", "chess", "habermas", "crux", "sata", "vast", "know")):
        return "arts_know"
    if any(k in txt for k in ("nli", "contract", "hover", "acos", "stackexchange", "tsj", "email", "clinc")):
        return "lang_nli"
    return "general"


def _json_safe_row(row: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
        elif isinstance(v, (dict, list)):
            out[k] = json.dumps(v, ensure_ascii=False)
        else:
            out[k] = str(v)
    return out


def _state_to_str(state: Any) -> str:
    if state is None:
        return ""
    if isinstance(state, str):
        return state
    return json.dumps(state, ensure_ascii=False, sort_keys=True)


def teacher_label_metrics(gold_probs: Sequence[float]) -> dict[str, float]:
    """Computes confidence, top-2 margin, Shannon entropy, and normalized entropy ratio."""
    if not gold_probs or len(gold_probs) < 2:
        return {"valid": 0.0, "max_prob": 0.0, "margin": 0.0, "entropy": 0.0, "entropy_ratio": 1.0, "num_options": float(len(gold_probs or ()))}
    vals: list[float] = []
    for x in gold_probs:
        if x is None or isinstance(x, bool):
            return {"valid": 0.0, "max_prob": 0.0, "margin": 0.0, "entropy": 0.0, "entropy_ratio": 1.0, "num_options": float(len(gold_probs))}
        fv = float(x)
        if not math.isfinite(fv) or fv < 0.0:
            return {"valid": 0.0, "max_prob": 0.0, "margin": 0.0, "entropy": 0.0, "entropy_ratio": 1.0, "num_options": float(len(gold_probs))}
        vals.append(fv)
    tot = math.fsum(vals)
    if not math.isfinite(tot) or tot <= 1e-12:
        return {"valid": 0.0, "max_prob": 0.0, "margin": 0.0, "entropy": 0.0, "entropy_ratio": 1.0, "num_options": float(len(gold_probs))}
    norm = [v / tot for v in vals]
    sorted_p = sorted(norm, reverse=True)
    max_prob = sorted_p[0]
    margin = sorted_p[0] - sorted_p[1]
    entropy = -math.fsum(p * math.log(p) for p in norm if p > 1e-15)
    max_ent = math.log(len(norm))
    entropy_ratio = (entropy / max_ent) if max_ent > 1e-12 else 0.0
    return {
        "valid": 1.0,
        "max_prob": float(max_prob),
        "margin": float(margin),
        "entropy": float(max(0.0, entropy)),
        "entropy_ratio": float(max(0.0, min(1.0, entropy_ratio))),
        "num_options": float(len(norm)),
    }


def is_clean_teacher_label(
    gold_probs: Sequence[float],
    *,
    min_confidence: float = 0.72,
    max_entropy: float | None = 0.75,
    max_entropy_ratio: float = 0.88,
) -> tuple[bool, str]:
    """Validates that a teacher distribution is decisive enough for active distillation."""
    m = teacher_label_metrics(gold_probs)
    if m["valid"] < 0.5:
        return False, "invalid_probs"
    if m["max_prob"] < float(min_confidence) - 1e-9:
        return False, "low_confidence"
    if max_entropy is not None and m["entropy"] > float(max_entropy) + 1e-9:
        return False, "high_entropy"
    if m["entropy_ratio"] > float(max_entropy_ratio) + 1e-9:
        return False, "high_entropy"
    return True, "clean"


def estimate_item_length(item: EvalItem) -> int:
    """Fast character-length proxy used to sort scoring batches and avoid padding waste."""
    q_len = len(getattr(item.question, "prompt", "") or "")
    opts = getattr(item.question, "options", None) or ()
    o_len = sum(len(str(getattr(o, "label", "") or "")) + len(str(getattr(o, "description", "") or "")) for o in opts)
    return len(item.state_text or "") + q_len + o_len


def _resolve_domain_targets(
    domain_quotas: Mapping[str, float] | Mapping[str, int] | None,
    top_k_rows: int,
    area_scores: Mapping[str, float] | None = None,
) -> dict[str, int]:
    """Resolves integer target quotas across `DOMAIN_TOPICS` summing to `top_k_rows`."""
    budget = max(0, int(top_k_rows))
    if budget == 0:
        return {d: 0 for d in DOMAIN_TOPICS}

    raw_weights: dict[str, float]
    if domain_quotas:
        raw_weights = {d: max(0.0, float(domain_quotas.get(d, 0.0))) for d in DOMAIN_TOPICS}
        if sum(raw_weights.values()) <= 0.0:
            raw_weights = {d: 1.0 for d in DOMAIN_TOPICS}
    elif area_scores:
        # Gently tilt domain quotas toward lagging areas while keeping a 0.15 floor per domain.
        info = compute_area_deficit_weights(area_scores)
        aw = info["weights"]
        raw_weights = {
            "arts_know": max(0.15, float(aw.get("arts", 0.20)) + float(aw.get("knowledge", 0.20))),
            "lang_nli": max(0.15, float(aw.get("language", 0.20))),
            "tools_retr": max(0.15, float(aw.get("tools", 0.20)) + float(aw.get("retrieval", 0.20))),
            "general": 0.20,
        }
    else:
        raw_weights = {d: 1.0 for d in DOMAIN_TOPICS}

    tot = sum(raw_weights.values()) or 1.0
    exact = {d: budget * (raw_weights[d] / tot) for d in DOMAIN_TOPICS}
    floors = {d: int(math.floor(exact[d])) for d in DOMAIN_TOPICS}
    rem = budget - sum(floors.values())
    order = sorted(DOMAIN_TOPICS, key=lambda d: (-(exact[d] - floors[d]), d))
    for d in order[:rem]:
        floors[d] += 1
    return floors


def _iter_sampled_rows_from_file(
    source_path: Path,
    *,
    seed: int,
    wave_idx: int,
    chunk_size: int = 4096,
) -> Iterator[dict[str, Any]]:
    """Streams randomly ordered rows from Parquet (via Arrow `take`) or JSONL/JSONL.GZ."""
    rng = random.Random(int(seed) + int(wave_idx) * 997)
    name_low = source_path.name.lower()

    if name_low.endswith(".jsonl") or name_low.endswith(".jsonl.gz"):
        opener = gzip.open if name_low.endswith(".gz") else Path.open
        with opener(source_path, "rt", encoding="utf-8") as fh:  # type: ignore[call-overload]
            rows = [json.loads(line) for line in fh if line.strip()]
        rng.shuffle(rows)
        for r in rows:
            yield r
        return

    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(source_path))
    desired_cols = ["id", "source_family", "source", "workflow", "state", "questions", "gold", "teacher_probs"]
    schema_names = set(pf.schema_arrow.names)
    cols = [c for c in desired_cols if c in schema_names]

    total_rows = int(pf.metadata.num_rows or 0)
    if total_rows == 0:
        return

    if pf.num_row_groups <= 4:
        # Stream with iter_batches(4096) and take a stratified random slice per batch
        # for uniform coverage across sorted single-RG 260k Parquets in low memory.
        n_batches = max(1, math.ceil(total_rows / chunk_size))
        take_per_batch = max(256, min(chunk_size, math.ceil(max(total_rows // 4, 24000) / n_batches)))
        overflow_batches: list[tuple[int, list[dict[str, Any]]]] = []
        for batch in pf.iter_batches(batch_size=chunk_size, columns=cols):
            n_b = batch.num_rows
            if n_b == 0:
                continue
            idxs = list(range(n_b))
            rng.shuffle(idxs)
            primary_n = min(n_b, take_per_batch)
            for row in batch.take(idxs[:primary_n]).to_pylist():
                yield row
            if primary_n < n_b and len(overflow_batches) < 32:
                # Keep remainder indices lazily only as indices/batches if needed
                overflow_batches.append((n_b - primary_n, batch.take(idxs[primary_n:]).to_pylist()))
        for _cnt, rows_rem in overflow_batches:
            for row in rows_rem:
                yield row
        return

    rg_order = list(range(pf.num_row_groups))
    rng.shuffle(rg_order)
    for rg_idx in rg_order:
        for batch in pf.iter_batches(batch_size=chunk_size, row_groups=[rg_idx], columns=cols):
            n_b = batch.num_rows
            if n_b == 0:
                continue
            idxs = list(range(n_b))
            rng.shuffle(idxs)
            for row in batch.take(idxs).to_pylist():
                yield row


def _serialize_eval_item(item: EvalItem) -> dict[str, Any]:
    q = item.question
    return {
        "item_id": item.item_id,
        "family_id": item.family_id,
        "topic": item.topic,
        "kind": item.kind,
        "state": item.state,
        "state_text": item.state_text,
        "source": item.source,
        "gold_probs": list(item.gold_probs),
        "gold_index": int(item.gold_index),
        "question": {
            "qid": q.qid,
            "kind": q.kind,
            "prompt": q.prompt,
            "target_probs": list(q.target_probs),
            "gold_index": int(q.gold_index),
            "options": [{"id": o.id, "label": o.label, "description": o.description} for o in q.options],
        },
    }


def _deserialize_eval_item(obj: Mapping[str, Any]) -> EvalItem:
    qd = obj["question"]
    options = [
        OptionSpec(id=str(o["id"]), label=str(o["label"]), description=str(o.get("description") or ""))
        for o in qd["options"]
    ]
    dq = DecisionQuestion(
        qid=str(qd["qid"]),
        kind=str(qd["kind"]),  # type: ignore[arg-type]
        prompt=str(qd["prompt"]),
        options=options,
        target_probs=[float(x) for x in qd["target_probs"]],
        gold_index=int(qd["gold_index"]),
    )
    return EvalItem(
        item_id=str(obj["item_id"]),
        family_id=str(obj["family_id"]),
        topic=str(obj["topic"]),
        kind=str(obj["kind"]),  # type: ignore[arg-type]
        state=obj.get("state"),
        state_text=str(obj.get("state_text") or ""),
        question=dq,
        gold_probs=[float(x) for x in obj["gold_probs"]],
        gold_index=int(obj["gold_index"]),
        source=str(obj.get("source") or ""),
    )


def _score_multi_gpu_subprocess(
    sorted_items: Sequence[EvalItem],
    *,
    model_ref: str,
    num_gpus: int,
    gpu_ids: Sequence[int] | None,
    batch_size: int,
    eval_max_seq_len: int,
) -> dict[str, list[float]]:
    raw_cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    visible = [x.strip() for x in raw_cvd.split(",") if x.strip()] if raw_cvd else []
    if gpu_ids is not None:
        chosen_gpus = [str(g) for g in gpu_ids]
    elif visible:
        chosen_gpus = visible[:num_gpus]
    else:
        chosen_gpus = [str(i) for i in range(num_gpus)]

    ngpu = max(1, min(len(chosen_gpus), len(sorted_items)))
    chosen_gpus = chosen_gpus[:ngpu]

    src_dir = str(Path(__file__).resolve().parents[2])
    with tempfile.TemporaryDirectory(prefix="active_mine_gpu_") as tmp:
        tmp_dir = Path(tmp)
        in_paths = [tmp_dir / f"in_{i}.jsonl" for i in range(ngpu)]
        out_paths = [tmp_dir / f"out_{i}.jsonl" for i in range(ngpu)]
        fhs = [p.open("w", encoding="utf-8") for p in in_paths]
        try:
            # Round-robin after length sorting gives each GPU an identical length distribution
            for idx, it in enumerate(sorted_items):
                fhs[idx % ngpu].write(json.dumps(_serialize_eval_item(it), ensure_ascii=False) + "\n")
        finally:
            for fh in fhs:
                fh.close()

        def _launch(slot: int) -> tuple[int, int, str]:
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": chosen_gpus[slot],
                "PYTHONPATH": f"{src_dir}:{os.environ.get('PYTHONPATH', '')}".rstrip(":"),
                "TOKENIZERS_PARALLELISM": "false",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            }
            cmd = [
                sys.executable,
                "-m",
                "testforge.flywheel.active_mining",
                "--score-worker",
                "--model-ref",
                str(model_ref),
                "--in-jsonl",
                str(in_paths[slot]),
                "--out-jsonl",
                str(out_paths[slot]),
                "--batch-size",
                str(batch_size),
                "--eval-max-seq-len",
                str(eval_max_seq_len),
            ]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            err = (proc.stderr or proc.stdout or "").strip()[-400:] if proc.returncode != 0 else ""
            return slot, proc.returncode, err

        with ThreadPoolExecutor(max_workers=ngpu) as pool:
            results = list(pool.map(_launch, range(ngpu)))

        failed = [(slot, rc, err) for slot, rc, err in results if rc != 0]
        if failed:
            raise RuntimeError(f"Multi-GPU mining scorer worker failed: {failed}")

        preds: dict[str, list[float]] = {}
        for op in out_paths:
            with op.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    preds[str(obj["item_id"])] = [float(x) for x in obj["probs"]]
        return preds


def score_items_fast(
    items: Sequence[EvalItem],
    scorer: Any = None,
    *,
    model_ref: str = "",
    num_gpus: int = 1,
    gpu_ids: Sequence[int] | None = None,
    batch_size: int = 32,
    eval_max_seq_len: int = 8192,
) -> dict[str, list[float]]:
    """Scores `EvalItem`s with length-sorted batching and optional multi-GPU sharding."""
    if not items:
        return {}

    # Length-sorting minimizes attention padding waste across heterogeneous states
    sorted_items = sorted(items, key=estimate_item_length)

    model_dir = Path(model_ref) if model_ref else None
    has_weights_on_disk = bool(
        model_dir is not None
        and model_dir.is_dir()
        and ((model_dir / "model.safetensors").is_file() or (model_dir / "pytorch_model.bin").is_file())
    )
    can_multi_gpu = (
        int(num_gpus) > 1
        and has_weights_on_disk
        and len(sorted_items) >= int(num_gpus) * 4
    )
    if can_multi_gpu:
        return _score_multi_gpu_subprocess(
            sorted_items,
            model_ref=str(model_ref),
            num_gpus=int(num_gpus),
            gpu_ids=gpu_ids,
            batch_size=int(batch_size),
            eval_max_seq_len=int(eval_max_seq_len),
        )

    if scorer is None:
        raise ValueError("`scorer` must be provided when single-GPU scoring is used or `model_ref` is not a local checkpoint dir.")
    return dict(scorer.score(sorted_items, model_ref=model_ref or None))


def _filter_pretok_if_available(
    items: Sequence[EvalItem],
    scorer: Any,
    max_seq_len: int,
) -> tuple[list[EvalItem], int]:
    """Drops items exceeding `max_seq_len` tokens when a loaded tokenizer is available."""
    if not items or scorer is None or not hasattr(scorer, "_ensure_loaded") or not hasattr(scorer, "_tokenizer"):
        return list(items), 0
    try:
        from testforge.core.rendering import render_state_lean_start
        from testforge.training.train_from_scratch import pretokenize_examples
    except ImportError:
        return list(items), 0

    scorer._ensure_loaded()
    if scorer._tokenizer is None:
        return list(items), 0

    examples = [
        {
            "row_id": it.item_id,
            "source_family": it.family_id,
            "source": it.source,
            "raw_state": it.state,
            "state_text": (
                render_state_lean_start(it.state)
                if (getattr(scorer, "_render_format", "lean_start") == "lean_start" and it.state is not None)
                else it.state_text
            ),
            "question": it.question,
        }
        for it in items
    ]
    pretok_ok, _ = pretokenize_examples(
        examples,
        scorer._tokenizer,
        max_seq_len=int(max_seq_len),
        pad_token_id=int(getattr(scorer, "_pad_id", 0)),
        sep_token_id=getattr(scorer, "_sep_id", None),
        bos_token_id=getattr(scorer, "_bos_id", None),
        render_format=str(getattr(scorer, "_render_format", "lean_start")),
        layout=str(getattr(scorer, "_layout", "state_first")),
        prepend_bos=bool(getattr(scorer, "_need_bos", True)),
    )
    ok_idxs: set[int] = set()
    for pt in pretok_ok:
        if getattr(pt, "source_indices_list", None):
            ok_idxs.update(int(i) for i in pt.source_indices_list)
        elif getattr(pt, "source_index", None) is not None:
            ok_idxs.add(int(pt.source_index))
    kept = [items[i] for i in sorted(ok_idxs)]
    return kept, len(items) - len(kept)


def _select_balanced_in_band_rows(
    scored_rows: Sequence[tuple[float, dict[str, Any], str, str]],
    *,
    top_k_rows: int,
    kl_min: float,
    kl_max: float,
    strict_kl_band: bool,
    max_per_source: int,
    source_caps: Mapping[str, int],
    domain_targets: Mapping[str, int],
) -> tuple[list[tuple[float, dict[str, Any], str]], dict[str, int]]:
    """Two-pass domain-balanced selection inside `[kl_min, kl_max]` with per-source caps."""
    counts = {
        "kl_too_low_dropped": 0,
        "kl_outlier_dropped": 0,
        "in_band_eligible": 0,
        "source_capped_dropped": 0,
    }
    in_band_by_dom: dict[str, list[tuple[float, dict[str, Any], str, str]]] = {d: [] for d in DOMAIN_TOPICS}
    fallback_by_dom: dict[str, list[tuple[float, dict[str, Any], str, str]]] = {d: [] for d in DOMAIN_TOPICS}

    for entry in scored_rows:
        kl, row_dict, dom, src = entry
        if kl < float(kl_min):
            counts["kl_too_low_dropped"] += 1
            continue
        if kl > float(kl_max):
            counts["kl_outlier_dropped"] += 1
            if not strict_kl_band:
                fallback_by_dom.setdefault(dom, []).append(entry)
            continue
        counts["in_band_eligible"] += 1
        in_band_by_dom.setdefault(dom, []).append(entry)

    # Prefer higher in-band KL, break ties deterministically by row id
    for dom in in_band_by_dom:
        in_band_by_dom[dom].sort(key=lambda e: (-e[0], str(e[1].get("id") or "")))

    selected: list[tuple[float, dict[str, Any], str]] = []
    selected_ids: set[str] = set()
    src_used: Counter[str] = Counter()
    dom_used: Counter[str] = Counter()

    def _source_cap_for(src: str) -> int:
        if src in source_caps:
            return max(0, int(source_caps[src]))
        low = src.lower()
        for pat, cap in source_caps.items():
            if pat.lower() in low:
                return max(0, int(cap))
        return max(1, int(max_per_source))

    def _try_take(entry: tuple[float, dict[str, Any], str, str]) -> bool:
        kl, row_dict, dom, src = entry
        rid = str(row_dict.get("id") or "")
        if rid in selected_ids:
            return False
        if src_used[src] >= _source_cap_for(src):
            counts["source_capped_dropped"] += 1
            return False
        selected.append((kl, row_dict, dom))
        selected_ids.add(rid)
        src_used[src] += 1
        dom_used[dom] += 1
        return True

    # Pass 1: fill each domain up to its target quota
    dom_cursors: dict[str, int] = {d: 0 for d in DOMAIN_TOPICS}
    for dom in DOMAIN_TOPICS:
        target = int(domain_targets.get(dom, 0))
        pool = in_band_by_dom.get(dom, [])
        while dom_used[dom] < target and dom_cursors[dom] < len(pool) and len(selected) < top_k_rows:
            entry = pool[dom_cursors[dom]]
            dom_cursors[dom] += 1
            _try_take(entry)

    # Pass 2: round-robin redistribute unused budget across domains with remaining clean in-band rows
    while len(selected) < top_k_rows:
        progressed = False
        # Order domains by fewest rows taken so far to preserve balance
        for dom in sorted(DOMAIN_TOPICS, key=lambda d: (dom_used[d], d)):
            if len(selected) >= top_k_rows:
                break
            pool = in_band_by_dom.get(dom, [])
            while dom_cursors[dom] < len(pool):
                entry = pool[dom_cursors[dom]]
                dom_cursors[dom] += 1
                if _try_take(entry):
                    progressed = True
                    break
        if not progressed:
            break

    return selected, counts


def mine_clean_hard_slices(
    *,
    stage2_pq: str | Path | None = None,
    candidate_rows: Sequence[Mapping[str, Any]] | None = None,
    firewall: SixGramFirewall,
    scorer: Any = None,
    model_ref: str = "",
    wave_idx: int = 1,
    seed: int = 0,
    recent_row_ids: set[str] | frozenset[str] = frozenset(),
    config: ActiveMiningConfig | None = None,
    area_scores: Mapping[str, float] | None = None,
    candidate_pool_size: int | None = None,
    top_k_rows: int | None = None,
    min_teacher_confidence: float | None = None,
    max_teacher_entropy: float | None = None,
    max_teacher_entropy_ratio: float | None = None,
    kl_min: float | None = None,
    kl_max: float | None = None,
    max_per_source: int | None = None,
    source_caps: Mapping[str, int] | None = None,
    domain_quotas: Mapping[str, float] | Mapping[str, int] | None = None,
    excluded_sources: Sequence[str] | None = None,
    num_gpus: int | None = None,
) -> tuple[list[DataSlice], dict[str, Any]]:
    """Mines clean, calibrated, domain-balanced hard slices strictly inside `[kl_min, kl_max]`.

    Pipeline:
      1. Stream/sample candidate rows from `stage2_pq` or `candidate_rows`.
      2. Enforce `SixGramFirewall` + in-pool state dedup BEFORE parsing/scoring.
      3. Parse and reject noisy/ambiguous teacher labels (`max(gold_probs) < min_teacher_confidence`
         or `entropy > max_teacher_entropy` or `entropy_ratio > max_teacher_entropy_ratio`)
         and pre-cap per-source pool volume.
      4. Score clean pool with length-sorted batching (and optional multi-GPU sharding).
      5. Select up to `top_k_rows` via two-pass balanced domain quotas inside
         `kl_min <= kl <= kl_max` with strict per-source caps (`max_per_source`).
    """
    t0 = time.perf_counter()
    cfg = config or ActiveMiningConfig(seed=int(seed))
    eff_pool_size = max(1, int(candidate_pool_size if candidate_pool_size is not None else cfg.candidate_pool_size))
    eff_top_k = max(0, int(top_k_rows if top_k_rows is not None else cfg.top_k_rows))
    eff_min_conf = float(min_teacher_confidence if min_teacher_confidence is not None else cfg.min_teacher_confidence)
    eff_max_ent_abs = max_teacher_entropy if max_teacher_entropy is not None else cfg.max_teacher_entropy
    eff_max_ent = float(max_teacher_entropy_ratio if max_teacher_entropy_ratio is not None else cfg.max_teacher_entropy_ratio)
    eff_kl_min = float(kl_min if kl_min is not None else cfg.kl_min)
    eff_kl_max = float(kl_max if kl_max is not None else cfg.kl_max)
    eff_max_src = max(1, int(max_per_source if max_per_source is not None else cfg.max_per_source))
    eff_source_caps = dict(cfg.source_caps) if source_caps is None else dict(source_caps)
    eff_pool_src_cap = max(eff_max_src, int(cfg.max_pool_per_source))
    eff_excl = tuple(s.lower() for s in (excluded_sources if excluded_sources is not None else cfg.excluded_sources) if s)
    eff_num_gpus = max(1, int(num_gpus if num_gpus is not None else cfg.num_gpus))
    eff_quotas = domain_quotas if domain_quotas is not None else cfg.domain_quotas

    if candidate_rows is not None:
        rng = random.Random(int(seed) + int(wave_idx) * 997)
        row_iter: Iterator[Mapping[str, Any]] | list[Mapping[str, Any]] = list(candidate_rows)
        rng.shuffle(row_iter)
    elif stage2_pq is not None:
        row_iter = _iter_sampled_rows_from_file(Path(stage2_pq), seed=seed, wave_idx=wave_idx)
    else:
        raise ValueError("Either `stage2_pq` or `candidate_rows` must be provided.")

    pool_domain_targets = _resolve_domain_targets(eff_quotas, eff_pool_size, area_scores=area_scores)
    domain_pools: dict[str, list[tuple[dict[str, Any], str, str, list[EvalItem]]]] = {d: [] for d in DOMAIN_TOPICS}
    overflow_pool: list[tuple[dict[str, Any], str, str, list[EvalItem]]] = []
    pool_src_counts: Counter[str] = Counter()
    seen_state_hashes: set[str] = set()

    scanned = 0
    recent_dropped = 0
    excluded_source_dropped = 0
    contam_dropped = 0
    dup_state_dropped = 0
    parse_dropped = 0
    noisy_label_dropped = 0
    source_pool_capped = 0
    length_dropped = 0

    eff_scan_limit = (
        int(cfg.max_scan_rows)
        if cfg.max_scan_rows is not None
        else (max(eff_pool_size * 8, 40_000) if candidate_rows is None else None)
    )

    for raw_r in row_iter:
        if sum(len(v) for v in domain_pools.values()) >= eff_pool_size:
            break
        if eff_scan_limit is not None and scanned >= eff_scan_limit:
            break
        scanned += 1
        rid = str(raw_r.get("id") or f"mine_row_{scanned}")
        if rid in recent_row_ids:
            recent_dropped += 1
            continue

        src = str(raw_r.get("source") or "unknown")
        wf = str(raw_r.get("workflow") or "")
        src_low = f"{src} {wf}".lower()
        if eff_excl and any(pat in src_low for pat in eff_excl):
            excluded_source_dropped += 1
            continue

        if pool_src_counts[src] >= eff_pool_src_cap:
            source_pool_capped += 1
            continue

        raw_state = raw_r.get("state")
        st_s = _state_to_str(raw_state)
        if len(st_s) > cfg.max_state_chars:
            length_dropped += 1
            continue

        # 1. Enforce SixGramFirewall BEFORE parsing or scoring
        leaked, _reason = firewall.check_contaminated(st_s, dedup_train=False)
        if not leaked and isinstance(raw_state, Mapping):
            from testforge.core.rendering import render_state_lean_start

            leaked, _reason = firewall.check_contaminated(render_state_lean_start(raw_state), dedup_train=False)
        if leaked:
            contam_dropped += 1
            continue

        if cfg.dedup_states:
            sh = firewall.norm_hash(st_s)
            if sh in seen_state_hashes:
                dup_state_dropped += 1
                continue
            seen_state_hashes.add(sh)

        domain = classify_domain_topic(src, wf)
        parsed, _q = _parse_row_to_eval_items(raw_r, row_idx=scanned, source_name="stage2_mine", topic_override=domain)
        if not parsed:
            parse_dropped += 1
            continue

        # Filter over-long prompt/options and noisy/ambiguous teacher labels BEFORE GPU scoring
        len_ok: list[EvalItem] = []
        for it in parsed:
            q_chars = len(getattr(it.question, "prompt", "") or "") + sum(
                len(str(o)) for o in (getattr(it.question, "options", None) or ())
            )
            if q_chars < cfg.max_prompt_chars:
                len_ok.append(it)
        if not len_ok:
            length_dropped += 1
            continue

        clean_items: list[EvalItem] = []
        for it in len_ok:
            ok_lbl, _lbl_reason = is_clean_teacher_label(
                it.gold_probs,
                min_confidence=eff_min_conf,
                max_entropy=eff_max_ent_abs,
                max_entropy_ratio=eff_max_ent,
            )
            if ok_lbl:
                clean_items.append(it)
        if not clean_items:
            noisy_label_dropped += 1
            continue

        for qi, it in enumerate(clean_items):
            it.item_id = f"mine_{scanned}_{qi}_{rid}"

        clean_r = _json_safe_row(raw_r)
        clean_r["id"] = rid
        entry = (clean_r, domain, src, clean_items)
        pool_src_counts[src] += 1

        if len(domain_pools[domain]) < pool_domain_targets[domain]:
            domain_pools[domain].append(entry)
        elif len(overflow_pool) < eff_pool_size:
            overflow_pool.append(entry)

    # Assemble candidate pool up to eff_pool_size, topping up short domains from overflow
    pool: list[tuple[dict[str, Any], str, str, list[EvalItem]]] = []
    for d in DOMAIN_TOPICS:
        pool.extend(domain_pools[d])
    if len(pool) < eff_pool_size and overflow_pool:
        pool.extend(overflow_pool[: eff_pool_size - len(pool)])

    all_items: list[EvalItem] = []
    item_to_pool_idx: list[int] = []
    for p_idx, (_r, _dom, _src, items) in enumerate(pool):
        for it in items:
            all_items.append(it)
            item_to_pool_idx.append(p_idx)

    valid_items, pretok_dropped = _filter_pretok_if_available(all_items, scorer, cfg.max_seq_len)
    valid_id_to_pool = {it.item_id: p_idx for it, p_idx in zip(all_items, item_to_pool_idx)}

    row_kls: list[float | None] = [None] * len(pool)
    if valid_items:
        preds = score_items_fast(
            valid_items,
            scorer=scorer,
            model_ref=model_ref,
            num_gpus=eff_num_gpus,
            batch_size=cfg.gpu_batch_size,
            eval_max_seq_len=cfg.max_seq_len,
        )
        for it in valid_items:
            pr = preds.get(it.item_id)
            if pr is None:
                continue
            p_idx = valid_id_to_pool[it.item_id]
            kl = _kl_divergence(it.gold_probs, pr)
            cur = row_kls[p_idx]
            if cur is None or kl > cur:
                row_kls[p_idx] = kl

    scored_rows: list[tuple[float, dict[str, Any], str, str]] = []
    for p_idx, (row_dict, dom, src, _items) in enumerate(pool):
        kl_val = row_kls[p_idx]
        if kl_val is not None:
            scored_rows.append((kl_val, row_dict, dom, src))

    final_domain_targets = _resolve_domain_targets(eff_quotas, eff_top_k, area_scores=area_scores)
    selected, band_counts = _select_balanced_in_band_rows(
        scored_rows,
        top_k_rows=eff_top_k,
        kl_min=eff_kl_min,
        kl_max=eff_kl_max,
        strict_kl_band=cfg.strict_kl_band,
        max_per_source=eff_max_src,
        source_caps=eff_source_caps,
        domain_targets=final_domain_targets,
    )

    by_domain: dict[str, list[dict[str, Any]]] = {d: [] for d in DOMAIN_TOPICS}
    source_counts: Counter[str] = Counter()
    kept_kls: list[float] = []
    kept_ids: list[str] = []
    for kl, row_dict, dom in selected:
        by_domain.setdefault(dom, []).append(row_dict)
        source_counts[str(row_dict.get("source") or "unknown")] += 1
        kept_kls.append(kl)
        kept_ids.append(str(row_dict["id"]))

    slices: list[DataSlice] = []
    for dom in DOMAIN_TOPICS:
        d_rows = by_domain.get(dom) or []
        if not d_rows:
            continue
        slices.append(
            DataSlice(
                slice_id=f"mined_w{wave_idx}_{dom}",
                name=f"mined_{dom}",
                topic=dom,
                rationale=(
                    f"Clean calibrated active-mined Stage-2 rows for {dom} "
                    f"(conf>={eff_min_conf:.2f}, KL in [{eff_kl_min:.2f},{eff_kl_max:.2f}], src_cap<={eff_max_src})."
                ),
                rows=d_rows,
                stats={"source": "stage2_clean_active_mine", "domain": dom, "count": len(d_rows)},
            )
        )

    pool_kls = [e[0] for e in scored_rows]
    stats = {
        "scanned": scanned,
        "recent_dropped": recent_dropped,
        "excluded_source_dropped": excluded_source_dropped,
        "contam_dropped": contam_dropped,
        "dup_state_dropped": dup_state_dropped,
        "parse_dropped": parse_dropped,
        "noisy_label_dropped": noisy_label_dropped,
        "length_dropped": length_dropped,
        "source_pool_capped": source_pool_capped,
        "pretok_dropped": pretok_dropped,
        "pool_size": len(pool),
        "pool_domain_counts": dict(Counter(e[1] for e in pool)),
        "kl_too_low_dropped": band_counts["kl_too_low_dropped"],
        "kl_outlier_dropped": band_counts["kl_outlier_dropped"],
        "in_band_eligible": band_counts["in_band_eligible"],
        "source_capped_dropped": band_counts["source_capped_dropped"],
        "selected_rows": len(selected),
        "mean_pool_kl": round(sum(pool_kls) / max(1, len(pool_kls)), 4),
        "mean_selected_kl": round(sum(kept_kls) / max(1, len(kept_kls)), 4),
        "min_selected_kl": round(min(kept_kls), 4) if kept_kls else 0.0,
        "max_selected_kl": round(max(kept_kls), 4) if kept_kls else 0.0,
        "domain_counts": {k: len(v) for k, v in by_domain.items() if v},
        "domain_targets": final_domain_targets,
        "top_sources": source_counts.most_common(10),
        "max_source_count": max(source_counts.values()) if source_counts else 0,
        "kept_ids": kept_ids,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return slices, stats


# -----------------------------------------------------------------------------
# 2. Per-Area Deficit-Aware Prompt Generator
# -----------------------------------------------------------------------------


def _normalize_area_scores(scores: Mapping[str, float]) -> dict[str, float]:
    """Normalizes area scores onto `[0.0, 1.0]` whether input is `0..1` or `0..100`."""
    raw = {str(k).strip().lower(): float(v) for k, v in scores.items() if v is not None}
    if not raw:
        return {}
    scale = 100.0 if max(abs(v) for v in raw.values()) > 1.5 else 1.0
    return {k: max(0.0, min(1.0, v / scale)) for k, v in raw.items()}


def _project_bounded_simplex(
    raw_weights: Mapping[str, float],
    keys: Sequence[str],
    *,
    min_weight: float,
    max_weight: float,
) -> dict[str, float]:
    """Projects non-negative scores onto `{w_i in [min_w, max_w], sum w_i = 1}` via water-filling."""
    n = len(keys)
    if n == 0:
        return {}
    lo = max(0.0, min(float(min_weight), 1.0 / n))
    hi = max(1.0 / n, min(1.0, float(max_weight)))

    vals = {k: max(0.0, float(raw_weights.get(k, 0.0))) for k in keys}
    tot = sum(vals.values())
    if tot <= 1e-12:
        return {k: 1.0 / n for k in keys}
    r = {k: vals[k] / tot for k in keys}

    # Monotone bisection on scale lam > 0: f(lam) = sum_k clip(lam * r_k, lo, hi)
    def _clipped_sum(lam: float) -> float:
        return sum(max(lo, min(hi, lam * r[k])) for k in keys)

    lam_lo = 0.0
    pos_r = [v for v in r.values() if v > 1e-15]
    lam_hi = (hi / min(pos_r)) if pos_r else 1.0
    while _clipped_sum(lam_hi) < 1.0 - 1e-12:
        lam_hi *= 2.0

    for _ in range(80):
        mid = 0.5 * (lam_lo + lam_hi)
        if _clipped_sum(mid) < 1.0:
            lam_lo = mid
        else:
            lam_hi = mid

    lam_star = 0.5 * (lam_lo + lam_hi)
    w = {k: max(lo, min(hi, lam_star * r[k])) for k in keys}
    # Micro-normalize floating point rounding only within non-boundary entries if needed
    diff = 1.0 - sum(w.values())
    if abs(diff) > 1e-12:
        free = [k for k in keys if lo + 1e-9 < w[k] < hi - 1e-9]
        if free:
            for k in free:
                w[k] = max(lo, min(hi, w[k] + diff / len(free)))
    return w


def compute_area_deficit_weights(
    area_scores: Mapping[str, float] | None = None,
    *,
    prev_area_scores: Mapping[str, float] | None = None,
    target_area_scores: Mapping[str, float] | None = None,
    min_area_weight: float = 0.08,
    max_area_weight: float = 0.42,
    temperature: float = 0.08,
) -> dict[str, Any]:
    """Computes bounded deficit weights across the 5 DI 0.3 areas (`knowledge..arts`)."""
    cur_norm = _normalize_area_scores(area_scores or {})
    prev_norm = _normalize_area_scores(prev_area_scores or {})
    tgt_norm = _normalize_area_scores(target_area_scores or DEFAULT_AREA_TARGETS)
    for area in DI03_AREAS:
        tgt_norm.setdefault(area, DEFAULT_AREA_TARGETS[area])

    if not cur_norm:
        uniform = {a: round(1.0 / len(DI03_AREAS), 6) for a in DI03_AREAS}
        return {
            "weights": uniform,
            "deficits": {a: 0.0 for a in DI03_AREAS},
            "cur_scores": dict(tgt_norm),
            "target_scores": dict(tgt_norm),
            "regressions": {a: 0.0 for a in DI03_AREAS},
            "topic_weights": {"arts_know": 0.40, "lang_nli": 0.20, "tools_retr": 0.40},
        }

    deficits: dict[str, float] = {}
    regressions: dict[str, float] = {}
    raw_need: dict[str, float] = {}
    temp = max(1e-3, float(temperature))

    for area in DI03_AREAS:
        cur = cur_norm.get(area, tgt_norm[area])
        tgt = tgt_norm[area]
        gap = max(0.0, tgt - cur)
        reg = max(0.0, prev_norm[area] - cur) if area in prev_norm else 0.0
        headroom = max(0.0, 1.0 - cur)
        # Prioritize target deficits and regressions while retaining gentle headroom pressure
        need = gap + 2.0 * reg + 0.12 * headroom
        deficits[area] = round(tgt - cur, 4)
        regressions[area] = round(reg, 4)
        raw_need[area] = math.exp(need / temp)

    weights = _project_bounded_simplex(
        raw_need,
        DI03_AREAS,
        min_weight=min_area_weight,
        max_weight=max_area_weight,
    )
    topic_weights: dict[str, float] = {"arts_know": 0.0, "lang_nli": 0.0, "tools_retr": 0.0}
    for area, w in weights.items():
        topic = AREA_PROPOSER_SPECS[area][0]
        topic_weights[topic] = topic_weights.get(topic, 0.0) + w

    return {
        "weights": {a: round(weights[a], 6) for a in DI03_AREAS},
        "deficits": deficits,
        "cur_scores": {a: round(cur_norm.get(a, tgt_norm[a]), 4) for a in DI03_AREAS},
        "target_scores": {a: round(tgt_norm[a], 4) for a in DI03_AREAS},
        "regressions": regressions,
        "topic_weights": {t: round(v, 6) for t, v in topic_weights.items()},
    }


def _apportion_workers(weights: Mapping[str, float], num_workers: int) -> dict[str, int]:
    """Largest-remainder integer allocation of `num_workers` across `DI03_AREAS`."""
    n = max(1, int(num_workers))
    exact = {a: n * float(weights.get(a, 0.0)) for a in DI03_AREAS}
    counts = {a: int(math.floor(exact[a])) for a in DI03_AREAS}
    rem = n - sum(counts.values())
    order = sorted(DI03_AREAS, key=lambda a: (-(exact[a] - counts[a]), -float(weights.get(a, 0.0)), a))
    for a in order[:rem]:
        counts[a] += 1
    return counts


def build_deficit_proposer_briefs(
    *,
    area_scores: Mapping[str, float] | None = None,
    prev_area_scores: Mapping[str, float] | None = None,
    target_area_scores: Mapping[str, float] | None = None,
    triage_brief: str = "",
    strategy_guidance: str = "",
    max_workers: int = 12,
    wave_idx: int = 1,
    round_idx: int = 0,
    episodes_per_slice: int = 10,
    min_area_weight: float = 0.08,
    max_area_weight: float = 0.42,
    temperature: float = 0.08,
    triage_max_chars: int = 900,
) -> list[ProposerBrief]:
    """Builds `max_workers` deficit-weighted proposer briefs grounded in DI 0.3 area scores.

    Lagging or regressing DI 0.3 areas receive more proposer worker slots, bounded by
    `[min_area_weight, max_area_weight]` to avoid overfitting to a single domain.
    """
    n_workers = max(1, int(max_workers))
    deficit_info = compute_area_deficit_weights(
        area_scores,
        prev_area_scores=prev_area_scores,
        target_area_scores=target_area_scores,
        min_area_weight=min_area_weight,
        max_area_weight=max_area_weight,
        temperature=temperature,
    )
    weights = deficit_info["weights"]
    counts = _apportion_workers(weights, n_workers)

    # Interleave area assignments so worker slots stay diverse even if a subset finishes early
    ranked_areas = sorted(DI03_AREAS, key=lambda a: (-weights[a], a))
    remaining = dict(counts)
    assigned_areas: list[str] = []
    while len(assigned_areas) < n_workers:
        progressed = False
        for a in ranked_areas:
            if remaining.get(a, 0) > 0:
                assigned_areas.append(a)
                remaining[a] -= 1
                progressed = True
                if len(assigned_areas) >= n_workers:
                    break
        if not progressed:
            break

    tri_snip = (triage_brief or "").strip()[: max(0, int(triage_max_chars))]
    strat_block = f"\nStrategy directive: {strategy_guidance.strip()}" if (strategy_guidance or "").strip() else ""
    triage_block = f"\nActive Jev miss triage context:\n{tri_snip}" if tri_snip else ""

    area_summary = ", ".join(
        f"{a}={deficit_info['cur_scores'][a]:.3f} (wt={weights[a]:.2f})"
        for a in ranked_areas
    )

    briefs: list[ProposerBrief] = []
    area_mode_cursor: Counter[str] = Counter()
    for w_idx, area in enumerate(assigned_areas):
        topic, modes = AREA_PROPOSER_SPECS[area]
        m_idx = (int(wave_idx) * 3 + int(round_idx) * 2 + area_mode_cursor[area]) % len(modes)
        area_mode_cursor[area] += 1
        mode_name, mode_desc = modes[m_idx]
        theme = LONG_CTX_THEMES[(int(wave_idx) * 7 + int(round_idx) * 5 + w_idx) % len(LONG_CTX_THEMES)]

        cur_s = deficit_info["cur_scores"][area]
        tgt_s = deficit_info["target_scores"][area]
        reg_s = deficit_info["regressions"][area]
        reg_note = f", recent_drop=-{reg_s:.3f}" if reg_s > 0.0 else ""

        prompt = (
            f"Generate EXACTLY 1 high-contrast training slice (`op='add'`, `target=''`, `topic='{topic}'`) "
            f"targeting DI 0.3 area `{area}` (cur={cur_s:.3f}, target={tgt_s:.3f}{reg_note}, allocated_wt={weights[area]:.2f}) "
            f"and failure mode `{mode_name}`: {mode_desc}\n"
            f"DI 0.3 area scoreboard: {area_summary}.\n"
            f"Domain/setting theme: {theme}.\n"
            f"Long-context requirement: write EACH episode's `state` as 3-5 dense, realistic paragraphs "
            f"(~220-450 words total) with cross-paragraph interactions, late overrides, or subtle numerical/schema distractors "
            f"so a superficial keyword scan fails.\n"
            f"Invent {int(episodes_per_slice)} diverse, self-contained benign scenarios with brand-new entities, "
            f"numbers, and wording (zero overlap with any benchmark). Include clear questions (`choice`, `score`, `noul`) "
            f"whose ground truth is 100% settled by the full multi-paragraph state. "
            f"For `noul` questions you may set `options: []`. Keep `rationale` to 1 concise sentence."
            f"{triage_block}{strat_block}\n"
            f"Unique shard seed: wave={wave_idx}, round={round_idx}, worker={w_idx}."
        )
        briefs.append(
            ProposerBrief(
                worker_idx=w_idx,
                area=area,
                topic=topic,
                mode_name=mode_name,
                theme=theme,
                area_weight=float(weights[area]),
                prompt=prompt,
            )
        )
    return briefs


# -----------------------------------------------------------------------------
# 3. Multi-GPU Scoring Worker CLI Entrypoint
# -----------------------------------------------------------------------------


def _run_score_worker_cli(args: argparse.Namespace) -> int:
    from testforge.flywheel.autoresearch_data import WarmInProcessHerbBackend

    items: list[EvalItem] = []
    with Path(args.in_jsonl).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                items.append(_deserialize_eval_item(json.loads(line)))

    if not items:
        Path(args.out_jsonl).write_text("", encoding="utf-8")
        return 0

    scorer = WarmInProcessHerbBackend(
        base_backbone=str(args.model_ref),
        batch_size=int(args.batch_size),
        eval_max_seq_len=int(args.eval_max_seq_len),
        device="cuda",
    )
    with scorer:
        valid_items, _dropped = _filter_pretok_if_available(items, scorer, int(args.eval_max_seq_len))
        preds = scorer.score(valid_items, model_ref=str(args.model_ref)) if valid_items else {}

    with Path(args.out_jsonl).open("w", encoding="utf-8") as out_fh:
        for item_id, probs in preds.items():
            out_fh.write(json.dumps({"item_id": item_id, "probs": probs}) + "\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Active mining helper & multi-GPU scorer worker")
    parser.add_argument("--score-worker", action="store_true", help="Run single-GPU shard scoring worker")
    parser.add_argument("--model-ref", type=str, default="")
    parser.add_argument("--in-jsonl", type=str, default="")
    parser.add_argument("--out-jsonl", type=str, default="")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-max-seq-len", type=int, default=8192)
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.score_worker:
        return _run_score_worker_cli(args)
    parser.print_help()
    return 0


__all__ = [
    "AREA_PROPOSER_SPECS",
    "ActiveMiningConfig",
    "DEFAULT_AREA_TARGETS",
    "DI03_AREAS",
    "DOMAIN_TOPICS",
    "LONG_CTX_THEMES",
    "ProposerBrief",
    "build_deficit_proposer_briefs",
    "classify_domain_topic",
    "compute_area_deficit_weights",
    "estimate_item_length",
    "is_clean_teacher_label",
    "mine_clean_hard_slices",
    "score_items_fast",
    "teacher_label_metrics",
]


if __name__ == "__main__":
    raise SystemExit(main())
