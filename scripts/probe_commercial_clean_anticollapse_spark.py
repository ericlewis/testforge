#!/usr/bin/env python3
"""Track 3B Paired A/B Anti-Collapse Spark Probe (`#777` / `#784`).

Compares two `commercial_clean` training mixtures from the exact same clean
150M base (`dmis-lab/UltraBERT-150M` or `ericlewis/herb-150m` backbone + fresh
`PortableHybridSetAttentionHead`):
  - Arm A (`narrow_commercial_6shard`): old 6 on-disk `commercial_clean` text
    shards + `negation_noul_v1` (reproducing Cluster G `#681`'s `arcC=0.00`
    narrow-template collapse regime).
  - Arm B (`commercial_clean_broad_qa_twotier`): Two-Tier `0.72 / 0.28` mixture
    pairing `~/bucket/data_packs/commercial_clean_broad_qa_v1/` (`0.72` broad
    Apache-2.0/MIT/CC-BY QA/math/reasoning/tools) with the 6 `commercial_clean`
    specialist/replay shards (`0.28`).

Evaluates Baseline, Arm A, and Arm B identically on:
  1. Mixture pre-screen firewall & anti-collapse gate (`audit_candidate_mixture`)
  2. `fixed-1k.jsonl.gz` (official `decision_index` scorer when `eval/kit` is
     present + `evaluate_di_fixed1k_proxy` fallback): `balanced_skill`,
     `balanced_raw`, `breadth_skill`, `arcC`
  3. `entity_other_v1/eval_sealed.jsonl` (`accuracy`, `nll`, `other_fp_rate`,
     `decisive_pair_rate`)
  4. `negation_noul_pack` (`overall_acc`, `interrog_neg_morph_acc`,
     `state_flip_sensitivity`)

Usage:
  PYTHONPATH=src python3 scripts/probe_commercial_clean_anticollapse_spark.py --mode local-verify
  PYTHONPATH=src /home/ericlewis/herb-venv/bin/python scripts/probe_commercial_clean_anticollapse_spark.py \
      --mode spark-probe --out ~/bucket/research/commercial_clean_anticollapse_spark_20261201.json
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import os
import platform
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from testforge.core.rendering import (  # noqa: E402
    render_option_lean_start,
    render_question_lean_start,
    render_state_lean_start,
)
from testforge.core.types import DecisionQuestion, OptionSpec  # noqa: E402
from testforge.data.master_pack import adapt_row_to_canonical  # noqa: E402
from testforge.eval.eval_firewall import EvalFirewallIndex, audit_training_rows  # noqa: E402
from testforge.eval.pretrain_proxy_suite import (  # noqa: E402
    audit_candidate_mixture,
    evaluate_di_fixed1k_proxy,
    evaluate_entity_other_proxy,
    read_json_with_retry,
    read_text_with_retry,
)
from testforge.flywheel.negation_noul_pack import (  # noqa: E402
    evaluate_negation_noul_suite,
    generate_negation_noul_eval_suite,
    generate_negation_noul_train_pack,
)
from testforge.training.losses import audit_zero_wd_names, is_zero_wd_param, wsd_lr_multiplier  # noqa: E402

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from testforge.modeling.herb_foundation import (
        HERB_SPECIAL_TOKENS,
        HerbFoundationConfig,
        HerbFoundationForDecisions,
        assemble_system_one_ids,
    )
    from testforge.modeling.herb_380m_surgery import normalize_portable_head_state_dict
    from testforge.training.herb_optim import HERB_PRETRAIN_ZERO_WD_PATTERNS

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False

OLD_COMMERCIAL_SHARDS: tuple[tuple[str, str], ...] = (
    ("v34_statemachine_48k", "stage3_ready/v34_statemachine_policy_48k.parquet"),
    ("v35_statemachine_96k", "stage3_ready/v35_statemachine_policy_96k.parquet"),
    ("v36_code_causal_64k", "stage3_ready/v36_code_causal_logic_64k.parquet"),
    ("v36_universal_sm_96k", "stage3_ready/v36_universal_statemachine_96k.parquet"),
    ("v37_arts_know_80k", "stage3_ready/v37_arts_knowledge_prog_80k.parquet"),
    ("entity_other_v1", "data_packs/entity_other_v1/train.jsonl"),
)

_TYPE_TO_ID: dict[str, int] = {"choice": 0, "score": 1, "noul": 2}
_BACKBONE_PREFIXES: tuple[str, ...] = ("backbone.", "ultrabert.", "encoder.", "model.")


def build_arm_mixture_specs(
    broad_qa_shards: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Constructs mixture audit descriptors for Arm A (old 6-shard) and Arm B (+broad_qa_v1)."""
    arm_a_shards = [
        {
            "id": sid,
            "rel_path": rel,
            "weight": 1.0 / (len(OLD_COMMERCIAL_SHARDS) + 1),
            "is_broad_domain": False,
            "protected_replay": "statemachine" in sid,
            "license_tier": "commercial_clean",
        }
        for sid, rel in OLD_COMMERCIAL_SHARDS
    ]
    arm_a_shards.append(
        {
            "id": "negation_noul_v1",
            "rel_path": "stage3_ready/negation_noul_v1.parquet",
            "weight": 1.0 / (len(OLD_COMMERCIAL_SHARDS) + 1),
            "is_broad_domain": False,
            "protected_replay": True,
            "license_tier": "commercial_clean",
        }
    )
    arm_a_mix = {"name": "arm_a_narrow_commercial_6shard", "license_tier": "commercial_clean", "shards": arm_a_shards}

    if broad_qa_shards:
        broad_entries = list(broad_qa_shards)
    else:
        broad_entries = [
            {
                "id": "broad_qa_mmlu_cqa_pubmed_gsm8k_router_hs2",
                "rel_path": "data_packs/commercial_clean_broad_qa_v1/broad_qa_train.parquet",
                "weight": 0.72,
                "is_broad_domain": True,
                "domains": ["knowledge", "science", "math", "commonsense", "biomed", "tools", "hallucination"],
                "license_tier": "commercial_clean",
            }
        ]
    specialist_entries = [
        {**s, "weight": 0.28 * float(s["weight"])}
        for s in arm_a_shards
    ]
    arm_b_mix = {
        "name": "arm_b_commercial_broad_qa_twotier",
        "license_tier": "commercial_clean",
        "shards": broad_entries + specialist_entries,
    }
    return arm_a_mix, arm_b_mix


def _read_tabular_or_jsonl_sample(
    path: Path,
    *,
    max_rows: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Reads up to `max_rows` rows deterministically from `.parquet`, `.jsonl`, or `.jsonl.gz`."""
    rows: list[dict[str, Any]] = []
    low = path.name.lower()
    if low.endswith(".parquet"):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(str(path))
        n_groups = pf.num_row_groups
        rg_order = list(range(n_groups))
        random.Random(seed).shuffle(rg_order)
        for rg in rg_order:
            tbl = pf.read_row_group(rg)
            for rec in tbl.to_pylist():
                rows.append(rec)
            if len(rows) >= max_rows * 2:
                break
    elif low.endswith(".jsonl.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for ln in fh:
                if ln.strip():
                    rows.append(json.loads(ln))
                if len(rows) >= max_rows * 3:
                    break
    elif low.endswith(".jsonl"):
        with path.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if ln.strip():
                    rows.append(json.loads(ln))
                if len(rows) >= max_rows * 3:
                    break
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:max_rows]


def _normalize_raw_row_to_canonical(raw: Mapping[str, Any], *, shard_id: str) -> dict[str, Any] | None:
    """Normalizes heterogeneous `stage_decision_v1` / `entity_other_v1` / canonical rows."""
    if all(k in raw for k in ("state", "question", "options", "gold")) and isinstance(raw.get("options"), list):
        return dict(raw)
    try:
        canon = adapt_row_to_canonical(
            raw,
            shard_id=shard_id,
            pillar="text_core",
            modality="text",
            license_name=str(raw.get("license") or "Apache-2.0"),
            license_tier="commercial_clean",
            schema_adapter="entity_other_v1" if "entity_other" in shard_id else "stage_decision_v1",
        )
        if canon:
            return canon
    except Exception:
        pass
    # Direct fallback for `stage_decision_v1` rows with `questions` + `gold` JSON dicts
    q_raw = raw.get("questions")
    g_raw = raw.get("gold")
    if isinstance(q_raw, str):
        q_raw = json.loads(q_raw)
    if isinstance(g_raw, str):
        g_raw = json.loads(g_raw)
    if not isinstance(q_raw, Mapping) or not isinstance(g_raw, Mapping):
        return None
    for qid, qspec in q_raw.items():
        gspec = g_raw.get(qid)
        if not isinstance(qspec, Mapping) or not isinstance(gspec, Mapping):
            continue
        qtype = str(qspec.get("type") or "choice").lower()
        crit = qspec.get("criteria")
        if qtype == "noul" and not isinstance(crit, Mapping):
            crit = {"true": "The proposition is true or the answer is yes.", "false": "The proposition is false or the answer is no."}
        if isinstance(crit, list):
            opts = [{"id": str(c), "label": str(c), "description": ""} for c in crit]
        elif isinstance(crit, Mapping):
            opts = [{"id": str(k), "label": str(k), "description": "" if v is None else str(v)} for k, v in crit.items()]
        else:
            continue
        if len(opts) < 2:
            continue
        probs = None
        if isinstance(gspec.get("probabilities"), Mapping):
            p_map = gspec["probabilities"]
            vals = [max(0.0, float(p_map.get(o["id"], 0.0))) for o in opts]
            tot = sum(vals)
            if tot > 0:
                probs = [v / tot for v in vals]
        if probs is None and qtype == "noul" and gspec.get("noul") is not None:
            v = float(gspec["noul"])
            probs = [v, 1.0 - v] if opts[0]["id"] == "true" else [1.0 - v, v]
        if probs is None:
            lbl = str(gspec.get("choice") or gspec.get("label") or "")
            idx = next((i for i, o in enumerate(opts) if o["id"] == lbl), None)
            if idx is None:
                continue
            probs = [1.0 if i == idx else 0.0 for i in range(len(opts))]
        return {
            "id": f"{raw.get('id', shard_id)}::{qid}",
            "source": str(raw.get("source") or shard_id),
            "split": str(raw.get("split") or "train"),
            "task_type": qtype,
            "state": raw.get("state"),
            "question": str(qspec.get("instructions") or qid),
            "options": opts,
            "gold": {"probabilities": probs},
            "license": str(raw.get("license") or "Apache-2.0"),
            "license_tier": "commercial_clean",
        }
    return None


def load_paired_arm_datasets(
    bucket_root: Path,
    broad_qa_dir: Path,
    *,
    arm_rows_cap: int = 3200,
    seed: int = 20261201,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Loads Arm A (6-shard narrow commercial) and Arm B (0.72 broad_qa_v1 + 0.28 specialist) rows."""
    per_old = max(32, (arm_rows_cap // (len(OLD_COMMERCIAL_SHARDS) + 1)))
    old_pool: list[dict[str, Any]] = []
    arm_a_source_counts: collections.Counter[str] = collections.Counter()

    for idx, (sid, rel) in enumerate(OLD_COMMERCIAL_SHARDS):
        p = bucket_root / rel
        if not p.exists():
            continue
        raws = _read_tabular_or_jsonl_sample(p, max_rows=per_old * 2, seed=seed + idx)
        added = 0
        for r in raws:
            canon = _normalize_raw_row_to_canonical(r, shard_id=sid)
            if canon is not None:
                old_pool.append(canon)
                arm_a_source_counts[sid] += 1
                added += 1
                if added >= per_old:
                    break

    neg_rows = generate_negation_noul_train_pack(n_families_per_spec=4, seed=seed)
    random.Random(seed + 77).shuffle(neg_rows)
    for r in neg_rows[:per_old]:
        canon = _normalize_raw_row_to_canonical(r, shard_id="negation_noul_v1")
        if canon is not None:
            old_pool.append(canon)
            arm_a_source_counts["negation_noul_v1"] += 1

    # Load broad_qa_v1 shards (parquet or jsonl*)
    if not broad_qa_dir.is_dir():
        raise FileNotFoundError(f"broad_qa_v1 dir not found: {broad_qa_dir}")
    broad_files = sorted(
        [
            p
            for p in broad_qa_dir.iterdir()
            if p.is_file() and (p.name.endswith(".parquet") or p.name.endswith(".jsonl") or p.name.endswith(".jsonl.gz"))
            and "eval" not in p.name.lower()
        ]
    )
    if not broad_files:
        raise FileNotFoundError(f"No train shard files found under {broad_qa_dir}")

    tier1_target = int(round(0.72 * arm_rows_cap))
    tier2_target = arm_rows_cap - tier1_target
    per_broad_file = max(32, (tier1_target // len(broad_files)) + 16)
    broad_pool: list[dict[str, Any]] = []
    broad_source_counts: collections.Counter[str] = collections.Counter()

    for idx, bp in enumerate(broad_files):
        raws = _read_tabular_or_jsonl_sample(bp, max_rows=per_broad_file * 2, seed=seed + 500 + idx)
        added = 0
        for r in raws:
            canon = _normalize_raw_row_to_canonical(r, shard_id=bp.stem)
            if canon is not None:
                broad_pool.append(canon)
                broad_source_counts[str(canon.get("source") or bp.stem)] += 1
                added += 1
                if added >= per_broad_file:
                    break

    rng = random.Random(seed)
    rng.shuffle(old_pool)
    rng.shuffle(broad_pool)

    arm_a_rows = (old_pool * ((arm_rows_cap // max(1, len(old_pool))) + 1))[:arm_rows_cap]
    arm_b_tier1 = broad_pool[:tier1_target]
    arm_b_tier2 = (old_pool * ((tier2_target // max(1, len(old_pool))) + 1))[:tier2_target]
    arm_b_rows = arm_b_tier1 + arm_b_tier2
    rng.shuffle(arm_b_rows)

    stats = {
        "arm_a_rows": len(arm_a_rows),
        "arm_a_sources": dict(sorted(arm_a_source_counts.items())),
        "arm_b_rows": len(arm_b_rows),
        "arm_b_tier1_broad_frac": round(len(arm_b_tier1) / max(1, len(arm_b_rows)), 4),
        "arm_b_tier2_specialist_frac": round(len(arm_b_tier2) / max(1, len(arm_b_rows)), 4),
        "arm_b_broad_sources": dict(sorted(broad_source_counts.items())),
    }
    return arm_a_rows, arm_b_rows, stats


def _encode_canonical_row(
    canon: Mapping[str, Any],
    tokenizer: Any,
    *,
    max_seq_len: int = 1024,
    perm_reverse: bool = False,
) -> dict[str, Any] | None:
    """Encodes a canonical decision row into `lean_start` `[BOS, STATE, SEP, Q, SEP, O...]`."""
    qtype = str(canon.get("task_type") or "choice").lower()
    if qtype not in _TYPE_TO_ID:
        qtype = "choice"
    opts = list(canon.get("options") or [])
    probs = list((canon.get("gold") or {}).get("probabilities") or [])
    if len(opts) < 2 or len(probs) != len(opts):
        return None
    order = list(range(len(opts)))
    if perm_reverse:
        order = list(reversed(order))

    st_str = render_state_lean_start(canon.get("state"))
    dq = DecisionQuestion(
        qid="q",
        kind=qtype,  # type: ignore[arg-type]
        prompt=str(canon.get("question") or ""),
        options=[
            OptionSpec(id=str(o["id"]), label=str(o.get("label", o["id"])), description=str(o.get("description", "")))
            for o in opts
        ],
        target_probs=probs,
    )
    q_str = render_question_lean_start(dq)
    o_strs = [render_option_lean_start(dq.options[i]) for i in order]
    ordered_probs = [float(probs[i]) for i in order]

    s_ids = tokenizer.encode(st_str, add_special_tokens=False)
    q_ids = tokenizer.encode(q_str, add_special_tokens=False)
    o_ids_list = [tokenizer.encode(s, add_special_tokens=False) for s in o_strs]
    if 1 + (1 + len(q_ids)) + sum(1 + len(o) for o in o_ids_list) > max_seq_len:
        return None
    assembled = assemble_system_one_ids(s_ids, q_ids, o_ids_list, max_seq_len=max_seq_len)
    return {
        "input_ids": assembled["input_ids"],
        "q_span": assembled["q_span"],
        "o_spans": assembled["o_spans"],
        "herb_type": _TYPE_TO_ID[qtype],
        "target_probs": ordered_probs,
    }


def _strip_prefix(key: str) -> str:
    out = key
    changed = True
    while changed:
        changed = False
        for pfx in _BACKBONE_PREFIXES:
            if out.startswith(pfx):
                out = out[len(pfx) :]
                changed = True
                break
    return out


def load_clean_150m_base(
    model_ref: str,
    *,
    fallback_ref: str = "ericlewis/herb-150m",
    reset_head: bool = True,
    scalar_mix_stride: int = 4,
    device: "torch.device",
) -> tuple["HerbFoundationForDecisions", Any, str]:
    """Loads a clean 150M backbone into `HerbFoundationForDecisions` + `AutoTokenizer`."""
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    resolved_ref = model_ref
    try:
        model_dir = Path(snapshot_download(repo_id=model_ref))
    except Exception:
        resolved_ref = fallback_ref
        model_dir = Path(snapshot_download(repo_id=fallback_ref, local_files_only=True))

    raw_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if "rope_theta" not in raw_cfg and isinstance(raw_cfg.get("rope_parameters"), Mapping):
        raw_cfg["rope_theta"] = raw_cfg["rope_parameters"].get("rope_theta", 10000.0)
    clean_cfg = {k: v for k, v in raw_cfg.items() if v is not None}
    cfg = HerbFoundationConfig.from_dict(clean_cfg)
    cfg.scalar_mix_stride = int(scalar_mix_stride)

    model = HerbFoundationForDecisions(cfg)
    single_st = model_dir / "model.safetensors"
    if single_st.is_file():
        raw_sd = load_file(str(single_st), device="cpu")
    else:
        raw_sd = torch.load(str(model_dir / "pytorch_model.bin"), map_location="cpu", weights_only=True)
    bb_sd = {}
    for k, v in raw_sd.items():
        nk = _strip_prefix(k)
        if nk == "embed_tokens.weight" or nk == "norm.weight" or nk.startswith("layers."):
            nk = nk.replace(".attn_norm.", ".input_layernorm.").replace(".mlp_norm.", ".post_attention_layernorm.")
            bb_sd[nk] = v
    model.backbone.load_state_dict(bb_sd, strict=True)

    jh_path = model_dir / "joint_head.safetensors"
    if not reset_head and jh_path.is_file():
        head_sd = normalize_portable_head_state_dict({k: v.float() for k, v in load_file(str(jh_path), device="cpu").items()})
        model.head.load_state_dict(head_sd, strict=True)

    model.backbone.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    model.head.to(device=device, dtype=torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    return model, tokenizer, resolved_ref


def _build_llrd_param_groups(
    model: "HerbFoundationForDecisions",
    *,
    lr_backbone: float,
    lr_head: float,
    backbone_trainable: bool,
    layer_decay: float = 0.95,
    weight_decay: float = 0.05,
) -> list[dict[str, Any]]:
    """Builds zero-WD-audited LLRD AdamW param groups."""
    num_layers = len(model.backbone.layers)
    buckets: dict[tuple[float, float], dict[str, Any]] = {}

    def _add(name: str, param: "nn.Parameter", lr: float, wd: float) -> None:
        eff_wd = 0.0 if is_zero_wd_param(name, ndim=param.ndim, patterns=HERB_PRETRAIN_ZERO_WD_PATTERNS) else float(wd)
        key = (round(lr, 12), round(eff_wd, 12))
        if key not in buckets:
            buckets[key] = {"params": [], "param_names": [], "lr": lr, "weight_decay": eff_wd}
        buckets[key]["params"].append(param)
        buckets[key]["param_names"].append(name)

    for name, p in model.backbone.named_parameters():
        if not backbone_trainable:
            p.requires_grad_(False)
            continue
        p.requires_grad_(True)
        if name.startswith("layers."):
            parts = name.split(".")
            lidx = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else (num_layers - 1)
            lr = lr_backbone * (layer_decay ** (num_layers - 1 - lidx))
        elif "embed_tokens" in name:
            lr = lr_backbone * (layer_decay ** num_layers)
        else:
            lr = lr_backbone
        _add(f"backbone.{name}", p, lr, weight_decay)

    for name, p in model.head.named_parameters():
        p.requires_grad_(True)
        _add(f"head.{name}", p, lr_head, 0.01)

    groups = list(buckets.values())
    violations = audit_zero_wd_names(groups, patterns=HERB_PRETRAIN_ZERO_WD_PATTERNS)
    if violations:
        raise RuntimeError(f"Zero-WD audit failed: {violations}")
    return groups


def _packed_step_loss(
    model: "HerbFoundationForDecisions",
    batch_samples: Sequence[Mapping[str, Any]],
    *,
    device: "torch.device",
    perm_weight: float = 0.25,
) -> "torch.Tensor":
    """Computes unclamped soft-CE + optional 2-order permutation-consistency KL via `forward_packed_decisions`."""
    flat_ids: list[int] = []
    cu = [0]
    q_spans: list[tuple[int, int]] = []
    o_spans_list: list[list[tuple[int, int]]] = []
    q_types: list[int] = []
    max_seq = 0
    for smp in batch_samples:
        ids = smp["input_ids"]
        flat_ids.extend(ids)
        cu.append(len(flat_ids))
        q_spans.append(tuple(smp["q_span"]))
        o_spans_list.append([tuple(sp) for sp in smp["o_spans"]])
        q_types.append(int(smp["herb_type"]))
        max_seq = max(max_seq, len(ids))

    t_ids = torch.tensor(flat_ids, dtype=torch.long, device=device)
    t_cu = torch.tensor(cu, dtype=torch.int32, device=device)
    logits = model.forward_packed_decisions(
        t_ids,
        t_cu,
        max_seq,
        q_spans,
        o_spans_list,
        q_types,
        use_flash_attn=False,
    )
    losses = []
    for b, smp in enumerate(batch_samples):
        k = len(smp["o_spans"])
        row_logits = logits[b, :k].float()
        tgt = torch.tensor(smp["target_probs"], dtype=torch.float32, device=device)
        ce = -(tgt * F.log_softmax(row_logits, dim=-1)).sum()
        losses.append(ce)
    ce_mean = torch.stack(losses).mean()

    if perm_weight <= 0.0:
        return ce_mean

    # Reversed option order consistency (choice/noul only)
    rev_eligible = [i for i, smp in enumerate(batch_samples) if int(smp["herb_type"]) != 1 and len(smp["o_spans"]) >= 2]
    if not rev_eligible:
        return ce_mean
    rev_o_spans = [
        list(reversed(o_spans_list[i])) if i in rev_eligible else o_spans_list[i]
        for i in range(len(batch_samples))
    ]
    rev_logits = model.forward_packed_decisions(
        t_ids,
        t_cu,
        max_seq,
        q_spans,
        rev_o_spans,
        q_types,
        use_flash_attn=False,
    )
    kl_terms = []
    for i in rev_eligible:
        k = len(o_spans_list[i])
        p_fwd = F.softmax(logits[i, :k].float().detach(), dim=-1)
        log_p_rev = F.log_softmax(torch.flip(rev_logits[i, :k].float(), dims=[-1]), dim=-1)
        kl_terms.append(F.kl_div(log_p_rev, p_fwd, reduction="batchmean"))
    return ce_mean + float(perm_weight) * torch.stack(kl_terms).mean()


def train_probe_arm(
    arm_name: str,
    model: "HerbFoundationForDecisions",
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    warmup_steps: int,
    full_steps: int,
    batch_size: int = 4,
    lr_backbone: float = 2.0e-5,
    lr_head: float = 2.0e-4,
    lr_head_warmup: float = 5.0e-4,
    perm_weight: float = 0.25,
    max_seq_len: int = 1024,
    seed: int = 20261201,
    device: "torch.device",
) -> dict[str, Any]:
    """Trains one paired arm (frozen-head warmup -> full-backbone LLRD + WSD) on `lean_start` rows."""
    encoded: list[dict[str, Any]] = []
    for r in rows:
        enc = _encode_canonical_row(r, tokenizer, max_seq_len=max_seq_len)
        if enc is not None:
            encoded.append(enc)
    if not encoded:
        raise RuntimeError(f"[{arm_name}] No encodable rows")

    rng = random.Random(seed)
    amp = device.type == "cuda"
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def _run_stage(stage_name: str, n_steps: int, opt: "torch.optim.Optimizer", base_lrs: list[float]) -> list[float]:
        if n_steps <= 0:
            return []
        model.train()
        losses: list[float] = []
        cursor = 0
        for st in range(n_steps):
            mult = wsd_lr_multiplier(st, n_steps, warmup_frac=0.05, stable_frac=0.75, cooldown_profile="1-sqrt", min_lr_ratio=0.05)
            for grp, blr in zip(opt.param_groups, base_lrs):
                grp["lr"] = blr * mult
            opt.zero_grad(set_to_none=True)
            batch = []
            for _ in range(batch_size):
                if cursor % len(encoded) == 0:
                    rng.shuffle(encoded)
                batch.append(encoded[cursor % len(encoded)])
                cursor += 1
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                loss = _packed_step_loss(model, batch, device=device, perm_weight=perm_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            lv = float(loss.detach().item())
            losses.append(lv)
            if st == 0 or (st + 1) % 80 == 0 or (st + 1) == n_steps:
                print(f"[{arm_name}][{stage_name}] step={st + 1}/{n_steps} loss={lv:.4f}", file=sys.stderr, flush=True)
        return losses

    g_s1 = _build_llrd_param_groups(model, lr_backbone=0.0, lr_head=lr_head_warmup, backbone_trainable=False)
    opt_s1 = torch.optim.AdamW(g_s1, betas=(0.9, 0.98), eps=1e-6)
    s1_losses = _run_stage("head_warmup", warmup_steps, opt_s1, [g["lr"] for g in g_s1])

    g_s2 = _build_llrd_param_groups(model, lr_backbone=lr_backbone, lr_head=lr_head, backbone_trainable=True)
    opt_s2 = torch.optim.AdamW(g_s2, betas=(0.9, 0.98), eps=1e-6)
    s2_losses = _run_stage("full_model", full_steps, opt_s2, [g["lr"] for g in g_s2])

    elapsed = max(1e-6, time.perf_counter() - t0)
    peak_mib = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
    return {
        "arm": arm_name,
        "encoded_rows_pool": len(encoded),
        "warmup_steps": warmup_steps,
        "full_steps": full_steps,
        "elapsed_s": round(elapsed, 2),
        "peak_vram_mib": round(peak_mib, 2),
        "stage1_loss_start": round(s1_losses[0], 4) if s1_losses else None,
        "stage1_loss_end": round(s1_losses[-1], 4) if s1_losses else None,
        "stage2_loss_start": round(s2_losses[0], 4) if s2_losses else None,
        "stage2_loss_end": round(s2_losses[-1], 4) if s2_losses else None,
    }


def evaluate_model_on_anticollapse_suite(
    model: "HerbFoundationForDecisions",
    tokenizer: Any,
    *,
    di_rows: Sequence[Mapping[str, Any]],
    entity_cases: Sequence[Mapping[str, Any]],
    negation_rows: Sequence[Mapping[str, Any]],
    kit_dir: Path | None = None,
    max_seq_len: int = 4096,
    device: "torch.device",
) -> dict[str, Any]:
    """Evaluates a model identically across `fixed-1k`, `entity_other_v1`, and `negation_noul`."""
    model.eval()
    amp = device.type == "cuda"

    def _score_question(state_obj: Any, q_text: str, opt_pairs: list[tuple[str, str]], qtype: str) -> tuple[str, dict[str, float]]:
        st_str = render_state_lean_start(state_obj)
        dq = DecisionQuestion(
            qid="q",
            kind=qtype,  # type: ignore[arg-type]
            prompt=q_text,
            options=[OptionSpec(id=k, label=k, description=v) for k, v in opt_pairs],
            target_probs=[],
        )
        q_str = render_question_lean_start(dq)
        o_strs = [render_option_lean_start(o) for o in dq.options]
        s_ids = tokenizer.encode(st_str, add_special_tokens=False)
        q_ids = tokenizer.encode(q_str, add_special_tokens=False)
        o_ids = [tokenizer.encode(s, add_special_tokens=False) for s in o_strs]
        if 1 + (1 + len(q_ids)) + sum(1 + len(o) for o in o_ids) > max_seq_len:
            k = len(opt_pairs)
            uni = {opt_k: 1.0 / max(1, k) for opt_k, _ in opt_pairs}
            return opt_pairs[0][0], uni
        asm = assemble_system_one_ids(s_ids, q_ids, o_ids, max_seq_len=max_seq_len)
        t_ids = torch.tensor(asm["input_ids"], dtype=torch.long, device=device)
        t_cu = torch.tensor([0, len(asm["input_ids"])], dtype=torch.int32, device=device)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model.forward_packed_decisions(
                t_ids,
                t_cu,
                len(asm["input_ids"]),
                [tuple(asm["q_span"])],
                [[tuple(sp) for sp in asm["o_spans"]]],
                [_TYPE_TO_ID.get(qtype, 0)],
                use_flash_attn=False,
            )[0]
            probs = F.softmax(logits.float(), dim=-1).cpu().tolist()
        pmap = {k: float(p) for (k, _), p in zip(opt_pairs, probs)}
        return max(pmap, key=pmap.get), pmap

    # 1. di_fixed1k
    di_preds: dict[str, dict[str, Any]] = {}
    for row_idx, row in enumerate(di_rows):
        if row_idx > 0 and row_idx % 250 == 0:
            print(f"[eval] di_fixed1k {row_idx}/{len(di_rows)}", file=sys.stderr, flush=True)
        rid = str((row.get("_evaluation") or {}).get("run_id") or row.get("id"))
        ans = {}
        for qid, qspec in (row.get("questions") or {}).items():
            qt = str(qspec.get("type") or "choice").lower()
            crit = qspec.get("criteria")
            if qt == "noul":
                base_noul = {
                    "true": "The proposition is true or the answer is yes.",
                    "false": "The proposition is false or the answer is no.",
                }
                if isinstance(crit, Mapping):
                    base_noul.update({str(k): ("" if v is None else str(v)) for k, v in crit.items()})
                opt_pairs = [("true", base_noul["true"]), ("false", base_noul["false"])]
            elif isinstance(crit, list):
                opt_pairs = [(str(c), "") for c in crit]
            elif isinstance(crit, Mapping):
                opt_pairs = [(str(k), "" if v is None else str(v)) for k, v in crit.items()]
            else:
                continue
            if not opt_pairs:
                continue
            ch, pmap = _score_question(row.get("state"), str(qspec.get("instructions") or qid), opt_pairs, qt)
            entry: dict[str, Any] = {"type": qt, "choice": ch, "probabilities": pmap}
            if qt == "noul":
                entry["noul"] = float(pmap.get("true", 0.5))
            elif qt == "score":
                try:
                    entry["score"] = int(ch)
                except (TypeError, ValueError):
                    entry["score"] = 0
            ans[qid] = entry
        di_preds[rid] = {"answers": ans}

    di_res = evaluate_di_fixed1k_proxy(di_preds, di_rows)
    if kit_dir is not None and kit_dir.is_dir():
        try:
            if str(kit_dir) not in sys.path:
                sys.path.insert(0, str(kit_dir))
            from decision_index import editions
            from decision_index.pipeline import score_run

            with tempfile.TemporaryDirectory() as tmpd:
                tmp_p = Path(tmpd)
                res_jl = tmp_p / "results.jsonl"
                with res_jl.open("w", encoding="utf-8") as wf:
                    for row in di_rows:
                        rid = str((row.get("_evaluation") or {}).get("run_id") or row.get("id"))
                        wf.write(
                            json.dumps(
                                {
                                    "run_id": rid,
                                    "status": "ok",
                                    "http_wall_ms": 0.0,
                                    "total_wall_ms": 0.0,
                                    "response": di_preds[rid],
                                }
                            )
                            + "\n"
                        )

                class _Sample:
                    edition = editions.get("0.3")

                    def rows(self, apply_exclusions: bool = False):
                        return iter(di_rows)

                scored_dir = tmp_p / "scored"
                scored_dir.mkdir()
                score_run(_Sample(), res_jl, "probe", scored_dir)
                idx = json.loads((scored_dir / "index.json").read_text(encoding="utf-8"))
                bms = idx.get("benchmarks", {})
                di_res["official_di_fixed1k"] = {
                    "balanced_skill": round(float(idx["scores"]["balanced_skill"]), 2),
                    "balanced_raw": round(float(idx["scores"]["balanced_raw"]), 2),
                    "breadth_skill": round(float(idx["scores"]["breadth_skill"]), 2),
                    "arcC": round(float(bms.get("27", {}).get("skill", 0.0)) * 100.0, 2),
                    "sgd": round(float(bms.get("10", {}).get("skill", 0.0)) * 100.0, 2),
                    "sb": round(float(bms.get("34", {}).get("skill", 0.0)) * 100.0, 2),
                }
        except Exception as exc:
            di_res["official_score_error"] = str(exc)

    # 2. entity_other_v1
    ent_preds: dict[str, dict[str, Any]] = {}
    for c in entity_cases:
        crit = c.get("criteria") or {o: o for o in c["options"]}
        opt_pairs = [(str(k), str(v)) for k, v in crit.items()]
        ch, pmap = _score_question(c.get("state"), str(c.get("instructions") or ""), opt_pairs, "choice")
        ent_preds[str(c["id"])] = {"choice": ch, "probabilities": pmap}
    ent_res = evaluate_entity_other_proxy(entity_cases, ent_preds)

    # 3. negation_noul
    neg_preds: list[dict[str, Any]] = []
    for r in negation_rows:
        qd = json.loads(r["questions"])["q"] if isinstance(r["questions"], str) else r["questions"]["q"]
        crit = qd.get("criteria") or {"true": "Yes", "false": "No"}
        opt_pairs = [(str(k), str(v)) for k, v in crit.items()]
        ch, pmap = _score_question(r["state"], str(qd.get("instructions") or ""), opt_pairs, "noul")
        neg_preds.append({"type": "noul", "value": ch == "true", "probabilities": pmap})
    neg_res = evaluate_negation_noul_suite(negation_rows, lambda _reqs: neg_preds)

    return {
        "di_fixed1k": di_res,
        "entity_other": ent_res,
        "negation": {
            "overall_acc": neg_res["overall_accuracy"],
            "interrog_neg_morph_acc": neg_res["by_frame"].get("interrog_neg_morph", {}).get("accuracy", 0.0),
            "state_flip_sensitivity": neg_res.get("state_flip_sensitivity", 0.0),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 3B Paired A/B Commercial-Clean Anti-Collapse Spark Probe")
    parser.add_argument("--mode", choices=["local-verify", "spark-probe"], default="local-verify")
    parser.add_argument("--bucket-root", type=Path, default=Path.home() / "bucket")
    parser.add_argument("--broad-qa-dir", type=Path, default=Path.home() / "bucket/data_packs/commercial_clean_broad_qa_v1")
    parser.add_argument("--base-model", default="dmis-lab/UltraBERT-150M")
    parser.add_argument("--fallback-base", default="ericlewis/herb-150m")
    parser.add_argument("--reset-head", action="store_true", default=True)
    parser.add_argument("--warmup-steps", type=int, default=80)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--arm-rows-cap", type=int, default=3200)
    parser.add_argument("--fixed1k-limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.monotonic()
    arm_a_mix, arm_b_mix = build_arm_mixture_specs()
    audit_a = audit_candidate_mixture(arm_a_mix)
    audit_b = audit_candidate_mixture(arm_b_mix)

    if args.mode == "local-verify":
        report = {
            "schema_version": "commercial_clean_anticollapse_v1",
            "mode": "local-verify",
            "host": platform.node(),
            "elapsed_seconds": round(time.monotonic() - t0, 3),
            "mixture_audits": {"arm_a": audit_a, "arm_b": audit_b},
            "expected_gate": {"arm_a_rejected": not audit_a["passed"], "arm_b_passed": audit_b["passed"]},
        }
        print(json.dumps(report, indent=2))
        return

    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for --mode spark-probe")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arm_a_rows, arm_b_rows, data_stats = load_paired_arm_datasets(
        args.bucket_root, args.broad_qa_dir, arm_rows_cap=args.arm_rows_cap, seed=args.seed
    )

    # Fail-closed firewall audit on sampled rows if eval_firewall_v1.json exists
    fw_path = args.bucket_root / "eval_harness" / "eval_firewall_v1.json"
    fw_audits: dict[str, Any] = {}
    if fw_path.exists():
        fw_idx = EvalFirewallIndex.load(fw_path)
        fw_audits["arm_a"] = audit_training_rows(arm_a_rows[:500], fw_idx, required_license_tier="commercial_clean")
        fw_audits["arm_b"] = audit_training_rows(arm_b_rows[:500], fw_idx, required_license_tier="commercial_clean")

    # Load eval suites
    fx_path = args.bucket_root / "eval_harness" / "eval" / "fixed-1k.jsonl.gz"
    with gzip.open(fx_path, "rt", encoding="utf-8") as fh:
        di_rows = [json.loads(ln) for ln in fh if ln.strip()]
    if args.fixed1k_limit < len(di_rows):
        from testforge.eval.representative_subset import build_representative_subset

        di_rows, _ = build_representative_subset(di_rows, target_n=args.fixed1k_limit, method="stratified", seed=args.seed)

    ent_path = args.bucket_root / "data_packs" / "entity_other_v1" / "eval_sealed.jsonl"
    entity_cases = []
    for ln in read_text_with_retry(ent_path).splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        q_obj = json.loads(r["questions"])["q"] if isinstance(r["questions"], str) else r["questions"]["q"]
        g_obj = json.loads(r["gold"])["q"] if isinstance(r["gold"], str) else r["gold"]["q"]
        crit = q_obj.get("criteria") or {}
        gold_lbl = g_obj.get("choice") or ("true" if float(g_obj.get("noul", 0.0)) >= 0.5 else "false")
        entity_cases.append(
            {
                "id": str(r["id"]),
                "pair_id": str(r.get("family_id") or ""),
                "options": tuple(crit.keys()),
                "criteria": crit,
                "gold_label": str(gold_lbl),
                "state": r.get("state"),
                "instructions": q_obj.get("instructions", ""),
            }
        )
    negation_rows = generate_negation_noul_eval_suite(n_families_per_spec=1, seed=args.seed)
    kit_dir = args.bucket_root / "eval_harness" / "eval" / "kit"

    # Baseline (Step 0)
    m_base, tok, resolved_ref = load_clean_150m_base(
        args.base_model, fallback_ref=args.fallback_base, reset_head=args.reset_head, device=dev
    )
    eval_base = evaluate_model_on_anticollapse_suite(
        m_base, tok, di_rows=di_rows, entity_cases=entity_cases, negation_rows=negation_rows, kit_dir=kit_dir, device=dev
    )
    del m_base
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Arm A
    m_a, _, _ = load_clean_150m_base(
        resolved_ref, fallback_ref=args.fallback_base, reset_head=args.reset_head, device=dev
    )
    train_a = train_probe_arm(
        "arm_a_narrow_commercial_6shard",
        m_a,
        tok,
        arm_a_rows,
        warmup_steps=args.warmup_steps,
        full_steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
        device=dev,
    )
    eval_a = evaluate_model_on_anticollapse_suite(
        m_a, tok, di_rows=di_rows, entity_cases=entity_cases, negation_rows=negation_rows, kit_dir=kit_dir, device=dev
    )
    del m_a
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Arm B
    m_b, _, _ = load_clean_150m_base(
        resolved_ref, fallback_ref=args.fallback_base, reset_head=args.reset_head, device=dev
    )
    train_b = train_probe_arm(
        "arm_b_commercial_broad_qa_twotier",
        m_b,
        tok,
        arm_b_rows,
        warmup_steps=args.warmup_steps,
        full_steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
        device=dev,
    )
    eval_b = evaluate_model_on_anticollapse_suite(
        m_b, tok, di_rows=di_rows, entity_cases=entity_cases, negation_rows=negation_rows, kit_dir=kit_dir, device=dev
    )
    del m_b

    def _di_key(ev: Mapping[str, Any], key: str) -> float:
        off = ev["di_fixed1k"].get("official_di_fixed1k")
        return float((off if off else ev["di_fixed1k"]).get(key, 0.0))

    delta_summary = {
        "di_balanced_skill_delta": round(_di_key(eval_b, "balanced_skill") - _di_key(eval_a, "balanced_skill"), 2),
        "di_balanced_raw_delta": round(_di_key(eval_b, "balanced_raw") - _di_key(eval_a, "balanced_raw"), 2),
        "di_breadth_skill_delta": round(_di_key(eval_b, "breadth_skill") - _di_key(eval_a, "breadth_skill"), 2),
        "di_arcC_delta": round(_di_key(eval_b, "arcC") - _di_key(eval_a, "arcC"), 2),
        "arm_b_arcC_positive": _di_key(eval_b, "arcC") > 0.0,
        "arm_b_beats_arm_a_di": _di_key(eval_b, "balanced_skill") > _di_key(eval_a, "balanced_skill"),
    }

    report = {
        "schema_version": "commercial_clean_anticollapse_v1",
        "mode": "spark-probe",
        "host": platform.node(),
        "arch": platform.machine(),
        "base_model_resolved": resolved_ref,
        "reset_head": bool(args.reset_head),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "mixture_audits": {"arm_a": audit_a, "arm_b": audit_b},
        "firewall_audits": fw_audits,
        "dataset_stats": data_stats,
        "baseline_step0": eval_base,
        "arm_a": {"train": train_a, "eval": eval_a},
        "arm_b": {"train": train_b, "eval": eval_b},
        "paired_delta_b_minus_a": delta_summary,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_name(f".{args.out.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
