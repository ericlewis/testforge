"""From-Scratch System One Dataset Mixture, Firewall Resolver, and Native `lean_start` Packer.

Implements Division 4's reproducible data curation and sequence-packing pipeline:
  1. Config validation for `configs/from_scratch_mixture_v1.json` (3 stages,
     `commercial_clean` vs `all` tracks, Gate 2A `alpha=0.40`, `#343` protected floors,
     and Cluster G `#681/#682/#685` two-tier anti-dilution quotas).
  2. Zero-leakage shard resolution against `typed_decisions_master_v1/manifest.json`
     and `eval_firewall_v1.json` (explicitly blocking `eval_only` shards and
     `vela3_gold_gated_32k_cluster_e.parquet`).
  3. Native `lean_start` `[STATE]/[Q]/[O]` tokenization (`vocab_size=49152` unchanged)
     + Prefix-Tree sequence construction (`build_prefix_tree_sequence`) +
     `4k`/`8k`/`16k`/`32k` multi-request `doc_id` / `cu_seqlens` bin-packing +
     `LPTTokenBalancedStepBatches` DDP rank balancing.
  4. Sequence-length histogram (`<=4k`, `4k-8k`, `8k-16k`, `16k-32k`) and
     reproducible throughput benchmarks on real `~/bucket/` sample rows.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from testforge.core.rendering import (
    render_option_lean_start,
    render_question_lean_start,
    render_state_lean_start,
)
from testforge.core.types import DecisionQuestion, OptionSpec
from testforge.data.firewall import SixGramFirewall
from testforge.data.master_pack import (
    CANONICAL_FIELDS,
    DEFAULT_MANIFEST_PATH,
    PROTECTED_REPLAY_FLOORS,
    adapt_row_to_canonical,
)
from testforge.data.sampling import DEFAULT_TASK_CAPS, estimate_row_tokens
from testforge.eval.eval_firewall import (
    EvalFirewallIndex,
    audit_training_rows,
    check_source_path_and_split,
    classify_license_tier,
)
from testforge.flywheel.negation_noul_pack import generate_negation_noul_train_pack
from testforge.modeling.sequence import (
    BLOCK_PAD,
    PackedTreeSequence,
    build_prefix_tree_sequence,
)
from testforge.training.packing import LPTTokenBalancedStepBatches

DEFAULT_MIXTURE_CONFIG_PATH = Path("configs/from_scratch_mixture_v1.json")
REQUIRED_PRIMITIVES: tuple[str, ...] = ("noul", "choice", "score", "span", "router", "box")
REQUIRED_SEQ_LENGTHS: tuple[int, ...] = (4096, 8192, 16384, 32768)
HISTOGRAM_BUCKETS: tuple[str, ...] = ("<=4k", "4k-8k", "8k-16k", "16k-32k", ">32k")

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


class FastDeterministicTokenizer:
    """Dependency-free deterministic tokenizer aligned to Herb's `vocab_size=49152` contract."""

    def __init__(
        self,
        *,
        vocab_size: int = 49152,
        pad_token_id: int = 0,
        bos_token_id: int = 0,
        sep_token_id: int = 15,
        mask_token_id: int = 16,
    ):
        if vocab_size < 1024:
            raise ValueError(f"vocab_size must be >= 1024, got {vocab_size}")
        self.vocab_size = int(vocab_size)
        self.pad_token_id = int(pad_token_id)
        self.bos_token_id = int(bos_token_id)
        self.sep_token_id = int(sep_token_id)
        self.mask_token_id = int(mask_token_id)
        self._reserved_max = max(self.pad_token_id, self.bos_token_id, self.sep_token_id, self.mask_token_id)
        self._cache: dict[str, int] = {}

    def _tok_id(self, tok: str) -> int:
        cached = self._cache.get(tok)
        if cached is not None:
            return cached
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
        base = self._reserved_max + 1
        tid = base + (int.from_bytes(digest, "little") % (self.vocab_size - base))
        if len(self._cache) < 65536:
            self._cache[tok] = tid
        return tid

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        ids = [self._tok_id(m.group(0)) for m in _TOKEN_RE.finditer(text)]
        if add_special_tokens:
            return [self.bos_token_id, *ids, self.sep_token_id]
        return ids


@dataclass
class PackedMultiRequestSlot:
    """Contiguous multi-request Prefix-Tree slot ready for FlashAttention-2 varlen or FlexAttention."""

    input_ids: np.ndarray      # [L_slot] int64
    logical_pos: np.ndarray    # [L_slot] int64
    block_kind: np.ndarray     # [L_slot] int8
    qix: np.ndarray            # [L_slot] int32
    oix: np.ndarray            # [L_slot] int32
    doc_id: np.ndarray         # [L_slot] int32 (-1 for PAD)
    cu_seqlens: np.ndarray     # [num_requests + 1] int32
    unpadded_len: int
    padded_len: int
    num_requests: int


def load_from_scratch_mixture_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load `configs/from_scratch_mixture_v1.json` from disk."""
    path = Path(config_path or DEFAULT_MIXTURE_CONFIG_PATH)
    return json.loads(path.read_text(encoding="utf-8"))


def _check_sum_to_one(weights: Mapping[str, Any], label: str, errors: list[str]) -> None:
    if not isinstance(weights, Mapping) or not weights:
        errors.append(f"{label} must be a non-empty mapping.")
        return
    vals = [float(v) for v in weights.values()]
    if any(v < 0.0 for v in vals):
        errors.append(f"{label} contains negative weight(s).")
    total = sum(vals)
    if abs(total - 1.0) > 1e-6:
        errors.append(f"{label} weights sum to {total:.6f}, expected 1.0.")


def validate_from_scratch_mixture_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Validate schema, weights, `#343` replay floors, seq regimes, and firewall rules."""
    errors: list[str] = []

    if cfg.get("schema_version") != "from_scratch_mixture_v1":
        errors.append(f"Unexpected schema_version: {cfg.get('schema_version')!r}")

    vc = cfg.get("vocab_contract") or {}
    if int(vc.get("vocab_size", 0)) != 49152:
        errors.append(f"vocab_contract.vocab_size must be 49152, got {vc.get('vocab_size')!r}")
    if vc.get("add_control_tokens", True) is not False:
        errors.append("vocab_contract.add_control_tokens must be false (#679 invariant).")
    if vc.get("render_format") != "lean_start":
        errors.append(f"vocab_contract.render_format must be 'lean_start', got {vc.get('render_format')!r}")
    if not vc.get("options_never_truncated", False):
        errors.append("vocab_contract.options_never_truncated must be true.")

    tracks = cfg.get("tracks") or {}
    for tname in ("commercial_clean", "all"):
        if tname not in tracks:
            errors.append(f"Missing required track {tname!r}.")

    fw = cfg.get("firewall") or {}
    blocklist = [str(x).lower() for x in (fw.get("explicit_blocklist_paths") or ())]
    if not any("vela3_gold_gated_32k_cluster_e.parquet" in p for p in blocklist):
        errors.append("firewall.explicit_blocklist_paths must explicitly block vela3_gold_gated_32k_cluster_e.parquet.")
    if "eval_only" not in (fw.get("explicit_blocklist_roles") or ()):
        errors.append("firewall.explicit_blocklist_roles must block 'eval_only'.")
    if float(fw.get("zero_eval_collision_tolerance", 1.0)) != 0.0:
        errors.append("firewall.zero_eval_collision_tolerance must be 0.0.")
    if fw.get("row_level_firewall_filter_required_for_kd") is not True:
        errors.append("firewall.row_level_firewall_filter_required_for_kd must be true (#697 audit guard).")

    g2a = cfg.get("gate2a_sampling") or {}
    if abs(float(g2a.get("sampling_alpha", -1.0)) - 0.40) > 1e-9:
        errors.append(f"gate2a_sampling.sampling_alpha must be 0.40, got {g2a.get('sampling_alpha')!r}")
    caps = g2a.get("per_task_caps") or {}
    for k, expected_cap in DEFAULT_TASK_CAPS.items():
        if int(caps.get(k, -1)) != expected_cap:
            errors.append(f"gate2a_sampling.per_task_caps[{k!r}]={caps.get(k)!r}, expected {expected_cap}.")
    floors = g2a.get("protected_replay_floors") or {}
    for k, min_floor in PROTECTED_REPLAY_FLOORS.items():
        if float(floors.get(k, 0.0)) < min_floor - 1e-9:
            errors.append(f"protected_replay_floors[{k!r}]={floors.get(k)!r} below minimum {min_floor}.")

    stages = cfg.get("stages") or {}
    for stage_name in ("stage1_pretrain", "stage2_midtrain", "stage3_posttrain"):
        st = stages.get(stage_name)
        if not isinstance(st, Mapping):
            errors.append(f"Missing stage {stage_name!r}.")
            continue
        tw = st.get("track_weights") or {}
        for tname in ("commercial_clean", "all"):
            _check_sum_to_one(tw.get(tname) or {}, f"{stage_name}.track_weights.{tname}", errors)
        _check_sum_to_one(
            st.get("target_seq_length_histogram") or {},
            f"{stage_name}.target_seq_length_histogram",
            errors,
        )

    st2 = stages.get("stage2_midtrain") or {}
    seq2 = st2.get("sequence_regime") or {}
    if tuple(int(x) for x in (seq2.get("seq_lens") or ())) != REQUIRED_SEQ_LENGTHS:
        errors.append(f"stage2_midtrain.sequence_regime.seq_lens must be {list(REQUIRED_SEQ_LENGTHS)}.")
    phases = seq2.get("curriculum_phases") or []
    phase_fracs = {str(p.get("name")): float(p.get("token_frac", 0.0)) for p in phases if isinstance(p, Mapping)}
    _check_sum_to_one(phase_fracs, "stage2_midtrain.curriculum_phases.token_frac", errors)

    st3 = stages.get("stage3_posttrain") or {}
    p_weights = st3.get("primitive_weights") or {}
    for prim in REQUIRED_PRIMITIVES:
        if float(p_weights.get(prim, 0.0)) <= 0.0:
            errors.append(f"stage3_posttrain.primitive_weights[{prim!r}] must be > 0.")
    _check_sum_to_one(p_weights, "stage3_posttrain.primitive_weights", errors)

    two_tier = st3.get("two_tier_hierarchical_law") or {}
    broad_wt = float(two_tier.get("broad_multi_domain_core_weight", 0.0))
    spec_wt = float(two_tier.get("specialist_and_protected_replay_weight", 0.0))
    if abs((broad_wt + spec_wt) - 1.0) > 1e-6 or broad_wt < 0.70:
        errors.append("stage3_posttrain.two_tier_hierarchical_law must assign >=0.70 broad core and sum to 1.0.")

    return {"valid": len(errors) == 0, "errors": errors}


def is_path_explicitly_blocked(path_or_rel: str | Path, cfg: Mapping[str, Any], *, split: str | None = None) -> tuple[bool, str]:
    """Return `(blocked, reason)` combining config blocklist and `eval_firewall.check_source_path_and_split`."""
    raw = str(path_or_rel).strip()
    low = raw.lower()
    fw = cfg.get("firewall") or {}
    for pat in fw.get("explicit_blocklist_paths") or ():
        pat_l = str(pat).lower()
        if pat_l and pat_l in low:
            return True, f"explicit_blocklist:{pat}"
    ok, reason = check_source_path_and_split(raw, split=split)
    if not ok:
        return True, reason
    return False, "ok"


def _collect_stage_target_shard_ids(
    cfg: Mapping[str, Any],
    stage: str,
    license_tier: Literal["commercial_clean", "all"],
) -> set[str]:
    """Gather explicit shard IDs configured for `(stage, license_tier)`."""
    st = (cfg.get("stages") or {}).get(stage) or {}
    ids: set[str] = set()
    container = st.get("buckets") if stage == "stage3_posttrain" else st.get("sources")
    if not isinstance(container, Mapping):
        return ids
    for spec in container.values():
        if not isinstance(spec, Mapping):
            continue
        for key in ("shard_ids", "commercial_clean_shards", "commercial_clean_sources"):
            for item in spec.get(key) or ():
                if not str(item).startswith(("procedural://", "Cloudflare/", "allenai/", "Rowan/", "facebook/", "google/")):
                    ids.add(str(item))
        if license_tier == "all":
            for key in ("all_track_shards", "all_track_extra_shards", "all_track_extra_shard_ids"):
                for item in spec.get(key) or ():
                    ids.add(str(item))
    return ids


def resolve_stage_shards(
    cfg: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    stage: str,
    license_tier: Literal["commercial_clean", "all"] = "commercial_clean",
    require_stage_listed: bool = False,
) -> dict[str, Any]:
    """Resolve firewall-cleared shards for a stage + license track from `typed_decisions_master_v1`."""
    if license_tier not in ("commercial_clean", "all"):
        raise ValueError(f"Unsupported license_tier: {license_tier!r}")
    if stage not in ("stage1_pretrain", "stage2_midtrain", "stage3_posttrain"):
        raise ValueError(f"Unsupported stage: {stage!r}")

    stage_ids = _collect_stage_target_shard_ids(cfg, stage, license_tier)
    cleared: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    protected_buckets: dict[str, int] = {}

    for shard in manifest.get("shards", ()):
        sid = str(shard.get("id", ""))
        role = str(shard.get("role", "train")).lower()
        rel_path = str(shard.get("rel_path", ""))
        split = str(shard.get("split", "train" if role == "train" else "eval"))

        if role != "train":
            excluded.append({"id": sid, "reason": f"role={role}"})
            continue

        blocked, reason = is_path_explicitly_blocked(rel_path, cfg, split=split)
        if blocked:
            excluded.append({"id": sid, "reason": reason})
            continue

        tier = str(shard.get("license_tier", "")).lower()
        classified = classify_license_tier(shard.get("license"))
        if tier == "blocked" or classified == "blocked":
            excluded.append({"id": sid, "reason": f"blocked_license:{tier}/{classified}"})
            continue
        if license_tier == "commercial_clean" and (tier != "commercial_clean" or classified != "commercial_clean"):
            excluded.append({"id": sid, "reason": f"research_kd_excluded:{tier}"})
            continue

        if require_stage_listed and stage_ids and sid not in stage_ids:
            continue

        entry = dict(shard)
        entry["selected_for_stage"] = (sid in stage_ids)
        cleared.append(entry)
        if shard.get("protected_replay"):
            bname = str(shard.get("protected_replay_bucket") or "general_protected")
            protected_buckets[bname] = protected_buckets.get(bname, 0) + int(shard.get("num_rows", 0))

    return {
        "stage": stage,
        "license_tier": license_tier,
        "cleared_shards": cleared,
        "cleared_count": len(cleared),
        "selected_for_stage_count": sum(1 for s in cleared if s["selected_for_stage"]),
        "total_rows": sum(int(s.get("num_rows", 0)) for s in cleared),
        "total_bytes": sum(int(s.get("size_bytes", 0)) for s in cleared),
        "protected_replay_rows": protected_buckets,
        "excluded": excluded,
    }


def verify_rows_against_firewall(
    rows: Sequence[Mapping[str, Any]],
    *,
    firewall_index: EvalFirewallIndex | None = None,
    six_gram_fw: SixGramFirewall | None = None,
    license_tier: Literal["commercial_clean", "all"] = "commercial_clean",
) -> dict[str, Any]:
    """Verify candidate training rows have 0.00% eval_firewall_v1 and 6-gram collisions."""
    idx = firewall_index or EvalFirewallIndex()
    req_tier: Literal["commercial_clean", "research_kd"] = (
        "commercial_clean" if license_tier == "commercial_clean" else "research_kd"
    )
    fw_report = audit_training_rows(rows, idx, required_license_tier=req_tier)

    six_gram_hits = 0
    if six_gram_fw is not None:
        for row in rows:
            contaminated, _ = six_gram_fw.check_contaminated(dict(row), dedup_train=False)
            if contaminated:
                six_gram_hits += 1

    total_violations = int(fw_report["total_violations"]) + six_gram_hits
    return {
        "verdict": "GO" if total_violations == 0 else "NO-GO",
        "rows_checked": len(rows),
        "eval_firewall_violations": int(fw_report["total_violations"]),
        "six_gram_collisions": six_gram_hits,
        "total_violations": total_violations,
        "details": fw_report,
    }


def _row_has_zero_mass_or_incomplete_gold(row: Mapping[str, Any]) -> bool:
    """Return True if a row carries zero-mass probabilities or `score_complete=False`."""
    raw_gold = row.get("gold")
    if isinstance(raw_gold, str) and raw_gold.strip().startswith("{"):
        try:
            raw_gold = json.loads(raw_gold)
        except Exception:
            raw_gold = None
    if not isinstance(raw_gold, Mapping):
        return False
    # Check both canonical (`gold: {...}`) and raw Tern (`gold: {qid: {...}}`)
    candidates: list[Mapping[str, Any]] = [raw_gold]
    for v in raw_gold.values():
        if isinstance(v, Mapping):
            candidates.append(v)
    for g in candidates:
        if g.get("score_complete") is False or g.get("quarantined") is True:
            return True
        probs = g.get("probabilities")
        if isinstance(probs, Mapping) and probs:
            total = 0.0
            for pv in probs.values():
                if pv is None or isinstance(pv, bool):
                    return True
                fv = float(pv)
                if fv < 0.0:
                    return True
                total += fv
            if total <= 1e-12:
                return True
    return False


def filter_admitted_rows_with_firewall(
    rows: Sequence[Mapping[str, Any]],
    *,
    firewall_index: EvalFirewallIndex | None = None,
    six_gram_fw: SixGramFirewall | None = None,
    license_tier: Literal["commercial_clean", "all"] = "commercial_clean",
    cfg: Mapping[str, Any] | None = None,
    dedup_train_exact: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter rows one-by-one through eval_firewall_v1, SixGramFirewall, and zero-mass quarantine.

    Enforces #697's row-level guard for `research_kd` shards (dropping genuine eval collisions
    such as `w9_hs:wikihow~8146` before training while guaranteeing 0.00% leaked rows).
    """
    idx = firewall_index or EvalFirewallIndex()
    req_tier: Literal["commercial_clean", "research_kd"] = (
        "commercial_clean" if license_tier == "commercial_clean" else "research_kd"
    )
    admitted: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    stats: dict[str, int] = {
        "rows_seen": len(rows),
        "rows_admitted": 0,
        "dropped_blocked_path": 0,
        "dropped_zero_mass": 0,
        "dropped_eval_firewall": 0,
        "dropped_six_gram": 0,
        "dropped_exact_dup": 0,
    }

    for row in rows:
        src = row.get("source_path") or row.get("source_repo") or row.get("source")
        sp = row.get("split")
        if cfg is not None and src is not None:
            blocked, _ = is_path_explicitly_blocked(str(src), cfg, split=str(sp) if sp is not None else None)
            if blocked:
                stats["dropped_blocked_path"] += 1
                continue

        if _row_has_zero_mass_or_incomplete_gold(row):
            stats["dropped_zero_mass"] += 1
            continue

        fw_res = audit_training_rows([row], idx, required_license_tier=req_tier)
        if int(fw_res["total_violations"]) > 0:
            stats["dropped_eval_firewall"] += 1
            continue

        if six_gram_fw is not None:
            leaked, _ = six_gram_fw.check_contaminated(dict(row), dedup_train=False)
            if leaked:
                stats["dropped_six_gram"] += 1
                continue

        if dedup_train_exact:
            state_txt = str(row.get("state") or "")
            q_txt = str(row.get("question") or row.get("questions") or "")
            row_h = hashlib.blake2b(f"{state_txt}||{q_txt}".encode("utf-8"), digest_size=16).hexdigest()
            if row_h in seen_hashes:
                stats["dropped_exact_dup"] += 1
                continue
            seen_hashes.add(row_h)

        admitted.append(dict(row))
        stats["rows_admitted"] += 1

    return admitted, stats


def _normalize_options_from_canonical(canon: Mapping[str, Any]) -> list[OptionSpec]:
    raw_opts = canon.get("options")
    task_type = str(canon.get("task_type") or "choice").lower()
    opts: list[OptionSpec] = []

    if isinstance(raw_opts, Mapping):
        for oid, val in raw_opts.items():
            if isinstance(val, Mapping):
                lbl = str(val.get("label") or oid)
                desc = str(val.get("description") or val.get("text") or lbl)
            else:
                lbl = str(oid)
                desc = str(val)
            opts.append(OptionSpec(id=str(oid), label=lbl, description=desc))
    elif isinstance(raw_opts, Sequence) and not isinstance(raw_opts, (str, bytes)):
        for i, item in enumerate(raw_opts):
            if isinstance(item, Mapping):
                oid = str(item.get("id") or item.get("option_id") or f"opt_{i}")
                lbl = str(item.get("label") or oid)
                desc = str(item.get("description") or lbl)
            else:
                oid = f"opt_{i}"
                lbl = str(item)
                desc = str(item)
            opts.append(OptionSpec(id=oid, label=lbl, description=desc))

    if len(opts) >= 2:
        return opts

    if task_type == "noul":
        return [
            OptionSpec(id="false", label="false", description="The proposition is false or the answer is no."),
            OptionSpec(id="true", label="true", description="The proposition is true or the answer is yes."),
        ]
    if task_type in ("span", "box"):
        return [
            OptionSpec(id="absent", label="absent", description=f"No {task_type} target present in state."),
            OptionSpec(id="present", label="present", description=f"Target {task_type} grounded in state."),
        ]
    if task_type == "score":
        return [OptionSpec(id=f"s{i}", label=str(i), description=f"Score level {i}") for i in range(4)]
    if opts:
        return opts + [OptionSpec(id="abstain", label="abstain", description="Insufficient evidence in state.")]
    return [
        OptionSpec(id="opt_0", label="negative", description="Condition not satisfied."),
        OptionSpec(id="opt_1", label="positive", description="Condition satisfied."),
    ]


def canonical_row_to_lean_start_parts(row: Mapping[str, Any]) -> tuple[str, str, list[str], str]:
    """Convert any raw or canonical bucket row into `(state_str, q_str, opt_strs, task_type)`."""
    canon = dict(row) if all(k in row for k in CANONICAL_FIELDS) else adapt_row_to_canonical(row)
    task_type = str(canon.get("task_type") or "choice").lower()
    prim = task_type if task_type in ("noul", "choice", "score") else "choice"

    opts = _normalize_options_from_canonical(canon)
    q = DecisionQuestion(
        qid=str(canon.get("id") or "q0"),
        kind=prim,  # type: ignore[arg-type]
        prompt=str(canon.get("question") or f"[{task_type}] Evaluate state"),
        options=opts,
        target_probs=[1.0 / len(opts)] * len(opts),
    )
    state_str = render_state_lean_start(canon.get("state"))
    q_str = render_question_lean_start(q)
    opt_strs = [render_option_lean_start(o) for o in opts]
    return state_str, q_str, opt_strs, task_type


def pack_row_to_lean_start_tree(
    row: Mapping[str, Any],
    tokenizer: Any,
    *,
    max_seq_len: int = 4096,
    pad_token_id: int = 0,
    pad_multiple: int = 1,
    bos_token_id: int | None = 0,
    sep_token_id: int | None = 15,
    doc_id_value: int = 0,
    head_frac: float = 0.65,
) -> PackedTreeSequence:
    """Tokenize one row into a native `lean_start` `[STATE]/[Q]/[O]` `PackedTreeSequence`."""
    state_str, q_str, opt_strs, _ = canonical_row_to_lean_start_parts(row)
    state_ids = tokenizer.encode(state_str, add_special_tokens=False)
    if bos_token_id is not None:
        state_ids = [int(bos_token_id), *state_ids]
    q_ids = tokenizer.encode(q_str, add_special_tokens=False)
    o_ids = [tokenizer.encode(o_str, add_special_tokens=False) for o_str in opt_strs]
    return build_prefix_tree_sequence(
        state_ids=state_ids,
        question_ids_list=[q_ids],
        option_ids_nested=[o_ids],
        max_seq_len=int(max_seq_len),
        pad_token_id=int(pad_token_id),
        pad_multiple=int(pad_multiple),
        bos_token_id=None,
        sep_token_id=sep_token_id,
        doc_id_value=int(doc_id_value),
        head_frac=float(head_frac),
        layout="state_first",
    )


def pack_multi_request_bins(
    sequences: Sequence[PackedTreeSequence],
    *,
    max_seq_len: int = 4096,
    pad_token_id: int = 0,
    pad_multiple: int = 128,
) -> list[PackedMultiRequestSlot]:
    """Best-Fit Decreasing bin-packing of `PackedTreeSequence` items into `4k/8k/16k/32k` slots.

    Each packed request keeps its own `doc_id` (`0, 1, ...`) and independent `logical_pos`
    starting at `0`, enabling `doc_id`-isolated Prefix-Tree attention + FlashAttention-2
    `cu_seqlens` varlen execution with zero cross-request leakage.
    """
    if not sequences:
        return []
    cap = int(max_seq_len)
    indexed = sorted(enumerate(sequences), key=lambda p: p[1].unpadded_len, reverse=True)

    bins: list[list[PackedTreeSequence]] = []
    bin_rem: list[int] = []

    for _, seq in indexed:
        u_len = int(seq.unpadded_len)
        if u_len > cap:
            raise ValueError(f"Sequence unpadded_len={u_len} exceeds max_seq_len={cap}")
        best_idx = -1
        best_after = cap + 1
        for bi, rem in enumerate(bin_rem):
            if u_len <= rem and (rem - u_len) < best_after:
                best_after = rem - u_len
                best_idx = bi
                if best_after == 0:
                    break
        if best_idx >= 0:
            bins[best_idx].append(seq)
            bin_rem[best_idx] -= u_len
        else:
            bins.append([seq])
            bin_rem.append(cap - u_len)

    slots: list[PackedMultiRequestSlot] = []
    mult = max(1, int(pad_multiple))
    for group in bins:
        unpadded = sum(int(s.unpadded_len) for s in group)
        pad_len = (mult - (unpadded % mult)) % mult if mult > 1 else 0
        if unpadded + pad_len > cap:
            pad_len = cap - unpadded
        total_len = unpadded + pad_len

        in_ids = np.full(total_len, int(pad_token_id), dtype=np.int64)
        lpos = np.zeros(total_len, dtype=np.int64)
        bkind = np.full(total_len, BLOCK_PAD, dtype=np.int8)
        qix = np.full(total_len, -1, dtype=np.int32)
        oix = np.full(total_len, -1, dtype=np.int32)
        doc_id = np.full(total_len, -1, dtype=np.int32)
        cu_seqlens = np.zeros(len(group) + 1, dtype=np.int32)

        cursor = 0
        for d_idx, seq in enumerate(group):
            n = int(seq.unpadded_len)
            in_ids[cursor : cursor + n] = seq.input_ids[:n]
            lpos[cursor : cursor + n] = seq.logical_pos[:n]
            bkind[cursor : cursor + n] = seq.block_kind[:n]
            qix[cursor : cursor + n] = seq.qix[:n]
            oix[cursor : cursor + n] = seq.oix[:n]
            doc_id[cursor : cursor + n] = d_idx
            cursor += n
            cu_seqlens[d_idx + 1] = cursor

        slots.append(
            PackedMultiRequestSlot(
                input_ids=in_ids,
                logical_pos=lpos,
                block_kind=bkind,
                qix=qix,
                oix=oix,
                doc_id=doc_id,
                cu_seqlens=cu_seqlens,
                unpadded_len=unpadded,
                padded_len=total_len,
                num_requests=len(group),
            )
        )
    return slots


def compute_seq_length_histogram(
    unpadded_lengths: Sequence[int],
    padded_lengths: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute `<=4k`, `4k-8k`, `8k-16k`, `16k-32k`, `>32k` histogram & packing efficiency."""
    counts = {b: 0 for b in HISTOGRAM_BUCKETS}
    for raw_l in unpadded_lengths:
        L = int(raw_l)
        if L <= 4096:
            counts["<=4k"] += 1
        elif L <= 8192:
            counts["4k-8k"] += 1
        elif L <= 16384:
            counts["8k-16k"] += 1
        elif L <= 32768:
            counts["16k-32k"] += 1
        else:
            counts[">32k"] += 1

    n = max(1, len(unpadded_lengths))
    fracs = {b: round(counts[b] / n, 6) for b in HISTOGRAM_BUCKETS}
    arr = np.asarray(unpadded_lengths, dtype=np.int64) if unpadded_lengths else np.zeros(1, dtype=np.int64)
    total_unpadded = int(sum(int(x) for x in unpadded_lengths))
    total_padded = int(sum(int(x) for x in padded_lengths)) if padded_lengths is not None else total_unpadded
    efficiency = (total_unpadded / max(1, total_padded)) * 100.0 if unpadded_lengths else 0.0

    return {
        "count": len(unpadded_lengths),
        "counts": counts,
        "fractions": fracs,
        "mean_tokens": round(float(arr.mean()), 2) if unpadded_lengths else 0.0,
        "p50_tokens": round(float(np.percentile(arr, 50)), 2) if unpadded_lengths else 0.0,
        "p95_tokens": round(float(np.percentile(arr, 95)), 2) if unpadded_lengths else 0.0,
        "max_tokens": int(arr.max()) if unpadded_lengths else 0,
        "total_unpadded_tokens": total_unpadded,
        "total_padded_tokens": total_padded,
        "packing_efficiency_pct": round(efficiency, 3),
    }


def _make_synthetic_primitive_rows(n_per_type: int = 24, seed: int = 20261201) -> list[dict[str, Any]]:
    """Build deterministic canonical rows for `score`, `span`, `router`, and `box` primitives."""
    import random

    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    # Mix short, 4k-8k, 8k-16k, and 16k-32k contexts to exercise all histogram buckets
    long_pads = [
        " ".join(f"log_entry_{k}=ok" for k in range(30)),
        " ".join(f"trace_event_{k}=verified" for k in range(1500)),
        " ".join(f"state_frame_{k}=active_transition" for k in range(3200)),
        " ".join(f"ledger_block_{k}=committed_hash_{k}" for k in range(6500)),
    ]

    for i in range(n_per_type):
        pad_txt = long_pads[i % len(long_pads)]
        rows.append(
            {
                "id": f"synth_score_{i:04d}",
                "pillar": "text_core",
                "modality": "text",
                "task_type": "score",
                "state": {"ticket": f"SC-{i}", "summary": f"Latency tier check {i}", "trace": pad_txt},
                "question": "Rate service degradation severity on the 0-3 ordinal scale.",
                "options": {"0": "None", "1": "Minor", "2": "Moderate", "3": "Critical"},
                "gold": {"0": 0.0, "1": 1.0, "2": 0.0, "3": 0.0},
                "media_refs": {},
                "license": "synthetic-internal",
                "license_tier": "commercial_clean",
                "source": "from_scratch_mix_synth",
                "split": "train",
            }
        )
        rows.append(
            {
                "id": f"synth_span_{i:04d}",
                "pillar": "structured_routing",
                "modality": "text",
                "task_type": "span",
                "state": f"Audit record #{i}: invoice REF-{1000+i} was settled cleanly. {pad_txt}",
                "question": "Extract verbatim evidence span supporting settlement.",
                "options": {"absent": "No evidence span.", "present": "Verbatim evidence span present."},
                "gold": {"spans": [{"start": 17, "end": 49, "label": "evidence"}]},
                "media_refs": {},
                "license": "MIT",
                "license_tier": "commercial_clean",
                "source": "clairic_verbatim_span_v1",
                "split": "train",
            }
        )
        rows.append(
            {
                "id": f"synth_router_{i:04d}",
                "pillar": "structured_routing",
                "modality": "text",
                "task_type": "router",
                "state": f"User query #{i}: check whether tool invocation or PII redaction is required.",
                "question": "Classify routing signal for incoming turn.",
                "options": {"tool_need": "Invoke tool.", "pii": "Redact PII.", "domain": "General domain."},
                "gold": {"choice": rng.choice(["tool_need", "pii", "domain"])},
                "media_refs": {},
                "license": "Apache-2.0",
                "license_tier": "commercial_clean",
                "source": "router_signal_suite_clear",
                "split": "train",
            }
        )
        rows.append(
            {
                "id": f"synth_box_{i:04d}",
                "pillar": "multimodal",
                "modality": "box",
                "task_type": "box",
                "state": {"scene": f"multi_image_pair_{i}", "caption": "Locate the sealed tamper sticker on the parcel."},
                "question": "Is the target bounding region visible in the inspected frame?",
                "options": {"absent": "Target object absent.", "present": "Target object localized."},
                "gold": {"box": [0.12, 0.20, 0.48, 0.65]},
                "media_refs": {"image_path": f"synthetic://box/frame_{i}.png"},
                "license": "synthetic-internal",
                "license_tier": "commercial_clean",
                "source": "multi_image_box_train_v1",
                "split": "train",
            }
        )
    return rows


def load_real_bucket_sample_rows(
    bucket_root: Path | None = None,
    *,
    max_entity_rows: int = 400,
    n_negation_families: int = 8,
    n_primitive_synth: int = 24,
    seed: int = 20261201,
) -> list[dict[str, Any]]:
    """Load real firewall-cleared `~/bucket/` JSONL rows plus multi-primitive canonical samples."""
    root = (bucket_root or Path(DEFAULT_MANIFEST_PATH).expanduser().parents[2]).expanduser()
    rows: list[dict[str, Any]] = []

    entity_path = root / "data_packs" / "entity_other_v1" / "train.jsonl"
    if entity_path.is_file():
        with entity_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                raw = json.loads(line)
                canon = adapt_row_to_canonical(
                    raw,
                    schema_adapter="entity_other_v1",
                    source_meta={"pillar": "text_core", "modality": "text", "license": "synthetic-internal"},
                )
                rows.append(canon)
                if len(rows) >= max_entity_rows:
                    break

    neg_rows = generate_negation_noul_train_pack(n_families_per_spec=n_negation_families, seed=seed)
    for raw in neg_rows[:max_entity_rows]:
        rows.append(
            adapt_row_to_canonical(
                raw,
                schema_adapter="stage_decision_v1",
                source_meta={"pillar": "text_core", "modality": "text", "license": "synthetic-internal"},
            )
        )

    rows.extend(_make_synthetic_primitive_rows(n_per_type=n_primitive_synth, seed=seed))
    return rows


def benchmark_packing_pipeline(
    rows: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any | None = None,
    max_seq_len: int = 32768,
    pad_multiple: int = 128,
    max_tokens_per_band: int = 32768,
    max_rows_per_band: int = 32,
    world_size: int = 8,
    bands_per_rank: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark end-to-end `lean_start` packing + BFD multi-request packing + LPT DDP balance."""
    tok = tokenizer or FastDeterministicTokenizer(vocab_size=49152)
    t0 = time.perf_counter()

    tree_seqs: list[PackedTreeSequence] = []
    est_tokens: list[int] = []
    for i, row in enumerate(rows):
        est_tokens.append(estimate_row_tokens(row))
        tree_seqs.append(
            pack_row_to_lean_start_tree(
                row,
                tok,
                max_seq_len=max_seq_len,
                pad_multiple=1,
                doc_id_value=i,
            )
        )

    slots = pack_multi_request_bins(
        tree_seqs,
        max_seq_len=max_seq_len,
        pad_multiple=pad_multiple,
    )

    slot_unpadded = [s.unpadded_len for s in slots]
    slot_padded = [s.padded_len for s in slots]
    req_unpadded = [s.unpadded_len for s in tree_seqs]

    # Run LPT DDP rank assignment across packed slots (when enough slots exist)
    ddp_stats: dict[str, float] = {}
    if len(slot_padded) >= world_size * bands_per_rank:
        sampler0 = LPTTokenBalancedStepBatches(
            lengths=slot_padded,
            max_tokens_per_band=max(max_tokens_per_band, max(slot_padded)),
            max_seq_len=max_seq_len,
            max_rows_per_band=max_rows_per_band,
            world_size=world_size,
            rank=0,
            bands_per_rank=bands_per_rank,
            seed=seed,
            pad_align=pad_multiple,
        )
        ddp_stats = dict(sampler0.last_balance_stats)

    elapsed = max(1e-6, time.perf_counter() - t0)
    total_unpadded = sum(req_unpadded)
    digest = hashlib.sha256()
    for s in slots:
        digest.update(s.input_ids.tobytes())

    return {
        "rows_processed": len(rows),
        "packed_slots": len(slots),
        "mean_requests_per_slot": round(len(rows) / max(1, len(slots)), 3),
        "elapsed_s": round(elapsed, 4),
        "rows_per_sec": round(len(rows) / elapsed, 1),
        "tokens_per_sec": round(total_unpadded / elapsed, 1),
        "mean_est_tokens": round(float(np.mean(est_tokens)) if est_tokens else 0.0, 2),
        "request_histogram": compute_seq_length_histogram(req_unpadded),
        "slot_histogram": compute_seq_length_histogram(slot_unpadded, slot_padded),
        "ddp_lpt_stats": ddp_stats,
        "reproducibility_sha256": digest.hexdigest(),
    }
