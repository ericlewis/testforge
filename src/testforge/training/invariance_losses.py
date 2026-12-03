"""Strictly proper calibration, offline `o4 -> o1` distillation, multi-view invariance,
and counterfactual anti-collapse losses for Herb failure-family training (`#1295`).

All functions operate on canonical choice-ID-aligned distributions so shuffled option
menus align 1:1 with both the base view and offline `orders=4` (`p_o4`) teacher targets.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from testforge.training.losses import exact_differentiable_rps, stable_forward_kl_from_log_probs

INVARIANT_VIEW_PREFIXES: tuple[str, ...] = (
    "base",
    "choice_shuffle",
    "shuffle",
    "paraphrase",
    "uuid",
    "metadata",
    "noise",
)


def is_counterfactual_view(view_type: str) -> bool:
    vt = str(view_type or "").strip().lower()
    return "counterfactual" in vt or vt.startswith("cf_") or vt == "cf"


def is_base_view(view_type: str) -> bool:
    vt = str(view_type or "").strip().lower()
    return vt in ("base", "original", "canonical")


def normalize_view_category(view_type: str) -> str:
    vt = str(view_type or "").strip().lower()
    if is_counterfactual_view(vt):
        return "counterfactual"
    if is_base_view(vt):
        return "base"
    if "shuffle" in vt or "perm" in vt or "order" in vt:
        return "choice_shuffle"
    if "uuid" in vt or "trace" in vt or "meta" in vt or "noise" in vt:
        return "uuid_noise"
    if "para" in vt or "reword" in vt:
        return "paraphrase"
    return vt or "other"


@dataclass(frozen=True)
class FamilyView:
    """Single view inside a `family_id`-grouped failure family (`#1299` schema)."""

    family_id: str
    slice_name: str
    split: str
    kind: str  # "choice" | "noul" | "score"
    view_type: str
    state: Any
    question: str
    options: dict[str, str]  # mapping: slot_key -> option text (sorted by HerbForDecisions on choice)
    gold_id: str  # canonical choice_id (invariant across shuffles; flips on counterfactual)
    slot_to_choice_id: dict[str, str] | None = None  # slot_key -> canonical choice_id
    gold_slot: str | None = None
    view_id: str = ""
    p_o4: dict[str, float] | None = None  # optional offline orders=4 teacher probs keyed by choice_id

    @property
    def ordered_slot_keys(self) -> list[str]:
        """Exact slot key order: ``[false, true]`` on noul, insertion order preserved on ``score``, ``sorted`` on ``choice``."""
        keys = list(self.options.keys())
        if self.kind == "noul" and set(k.lower() for k in keys) == {"false", "true"}:
            low_to_k = {k.lower(): k for k in keys}
            return [low_to_k["false"], low_to_k["true"]]
        if self.kind == "score":
            return keys
        return sorted(keys, key=str)

    @property
    def ordered_options(self) -> dict[str, str]:
        return {k: self.options[k] for k in self.ordered_slot_keys}

    @property
    def option_ids(self) -> list[str]:
        """Canonical choice IDs aligned 1:1 with `ordered_slot_keys`."""
        s2c = self.slot_to_choice_id or {}
        return [str(s2c.get(k, k)) for k in self.ordered_slot_keys]


@dataclass(frozen=True)
class FailureFamily:
    """Grouped failure family with invariant views and optional counterfactual flip view(s)."""

    family_id: str
    slice_name: str
    split: str
    kind: str
    canonical_option_ids: tuple[str, ...]
    base_view: FamilyView
    invariant_views: tuple[FamilyView, ...]  # includes base_view first, then shuffles/paraphrase/uuid
    counterfactual_views: tuple[FamilyView, ...]
    p_o4: dict[str, float] | None = None


def _extract_options_dict(raw: Mapping[str, Any], kind: str) -> dict[str, str]:
    opts = raw.get("options")
    if opts is None and isinstance(raw.get("options_json"), str) and raw["options_json"].strip():
        opts = json.loads(raw["options_json"])
    if opts is None:
        opts = raw.get("criteria") or raw.get("choices")
    if isinstance(opts, Mapping):
        return {str(k): str(v) for k, v in opts.items()}
    if isinstance(opts, (list, tuple)) and opts:
        # Support [{"id": "...", "text": "..."}] or plain strings
        out: dict[str, str] = {}
        for idx, item in enumerate(opts):
            if isinstance(item, Mapping):
                cid = str(item.get("id") or item.get("choice_id") or item.get("key") or f"opt_{idx}")
                txt = str(item.get("text") or item.get("label") or item.get("value") or "")
                out[cid] = txt
            else:
                out[f"opt_{idx}"] = str(item)
        return out
    if kind == "noul":
        return {"false": "false", "true": "true"}
    raise ValueError(f"Row missing valid options/criteria: keys={sorted(raw.keys())}")


def _extract_p_o4(raw: Mapping[str, Any]) -> dict[str, float] | None:
    p = raw.get("p_o4")
    if p is None:
        p = raw.get("teacher_probs_o4") or raw.get("o4_probs") or raw.get("p_teacher")
    if isinstance(p, str) and p.strip():
        p = json.loads(p)
    if isinstance(p, Mapping) and p:
        return {str(k): float(v) for k, v in p.items()}
    return None


def _extract_slot_to_choice_id(
    raw: Mapping[str, Any], options: Mapping[str, str]
) -> dict[str, str]:
    s2c_raw = raw.get("slot_to_choice_id") or raw.get("choice_id_map")
    if isinstance(s2c_raw, str) and s2c_raw.strip():
        s2c_raw = json.loads(s2c_raw)
    if isinstance(s2c_raw, Mapping) and s2c_raw:
        out = {str(k): str(v) for k, v in s2c_raw.items()}
        for k in options:
            if str(k) not in out:
                raise ValueError(f"slot_to_choice_id missing slot key {k!r}: {sorted(out.keys())}")
        return out
    return {str(k): str(k) for k in options}


def _extract_gold_id(
    raw: Mapping[str, Any],
    options: Mapping[str, str],
    slot_to_choice_id: Mapping[str, str],
    kind: str,
) -> tuple[str, str]:
    valid_choice_ids = set(slot_to_choice_id.values())
    choice_to_slot = {v: k for k, v in slot_to_choice_id.items()}

    gid = raw.get("gold_id")
    if gid is None:
        gid = raw.get("gold_choice_id")
    gold_slot_raw = raw.get("gold_slot")
    if gid is None and gold_slot_raw is not None and str(gold_slot_raw) in slot_to_choice_id:
        gid = slot_to_choice_id[str(gold_slot_raw)]
    if gid is None:
        gid = raw.get("gold_key") or raw.get("gold")
    if gid is None and kind == "noul" and "label" in raw:
        val = raw["label"]
        if isinstance(val, bool):
            gid = "true" if val else "false"
        elif isinstance(val, (int, float)):
            gid = "true" if int(val) == 1 else "false"
        else:
            gid = str(val).strip().lower()
    if gid is None and "gold_idx" in raw:
        idx = int(raw["gold_idx"])
        keys = sorted(options.keys(), key=str) if kind not in ("noul", "score") else list(options.keys())
        if 0 <= idx < len(keys):
            gid = slot_to_choice_id[keys[idx]]
    if gid is None:
        raise ValueError(f"Row missing gold_id/gold_slot/gold_key/gold_idx: family_id={raw.get('family_id')!r}")

    gid_s = str(gid)
    if gid_s in valid_choice_ids:
        gslot = str(gold_slot_raw) if (gold_slot_raw is not None and str(gold_slot_raw) in options) else choice_to_slot[gid_s]
        return gid_s, gslot
    if gid_s in slot_to_choice_id:
        return slot_to_choice_id[gid_s], gid_s
    low_map = {c.lower(): c for c in valid_choice_ids}
    if gid_s.lower() in low_map:
        canon = low_map[gid_s.lower()]
        return canon, choice_to_slot[canon]
    raise ValueError(f"gold_id={gid_s!r} not in choice IDs {sorted(valid_choice_ids)} or slots {sorted(options.keys())}")


def parse_family_view(raw: Mapping[str, Any], *, default_family_id: str | None = None) -> FamilyView:
    """Parses one flat view record into a canonical `FamilyView` (supports `#1299` `slot_to_choice_id`)."""
    fid = str(raw.get("family_id") or default_family_id or "").strip()
    if not fid:
        raise ValueError("Every failure-family record must define a non-empty `family_id`.")
    kind = str(raw.get("kind") or raw.get("question_type") or "choice").strip().lower()
    if kind in ("verify", "bool", "binary"):
        kind = "noul"
    options = _extract_options_dict(raw, kind)
    slot_to_choice_id = _extract_slot_to_choice_id(raw, options)
    gold_id, gold_slot = _extract_gold_id(raw, options, slot_to_choice_id, kind)
    state = raw.get("state")
    if isinstance(state, str) and state.strip().startswith("{"):
        try:
            state = json.loads(state)
        except json.JSONDecodeError:
            pass
    if state is None:
        state = {}
    vt = str(raw.get("view_type") or "base").strip().lower()
    vid = str(raw.get("view_id") or vt).strip().lower()
    return FamilyView(
        family_id=fid,
        slice_name=str(raw.get("slice") or raw.get("slice_name") or raw.get("benchmark") or "unknown").strip(),
        split=str(raw.get("split") or "train").strip().lower(),
        kind=kind,
        view_type=vt,
        state=state,
        question=str(raw.get("question") or raw.get("instructions") or "").strip(),
        options=options,
        gold_id=gold_id,
        slot_to_choice_id=slot_to_choice_id,
        gold_slot=gold_slot,
        view_id=vid,
        p_o4=_extract_p_o4(raw),
    )


def group_rows_into_families(
    rows: Sequence[Mapping[str, Any]],
    *,
    allowed_splits: Sequence[str] | None = None,
    forbidden_family_prefixes: Sequence[str] = ("gate_", "sealed_"),
) -> list[FailureFamily]:
    """Groups flat view rows OR nested family tuples into `FailureFamily` objects.

    Fail-closed guards:
      - Rejects any `family_id` starting with `forbidden_family_prefixes` (e.g. sealed `gate_*`).
      - Verifies every invariant view shares the exact same choice-ID set as `base_view`.
    """
    allowed = {s.strip().lower() for s in allowed_splits} if allowed_splits is not None else None
    grouped: dict[str, list[FamilyView]] = {}
    family_p_o4: dict[str, dict[str, float]] = {}

    for raw in rows:
        if "views" in raw and isinstance(raw["views"], Sequence) and not isinstance(raw["views"], (str, bytes)):
            fid = str(raw.get("family_id") or "").strip()
            top_p = _extract_p_o4(raw)
            if fid and top_p:
                family_p_o4[fid] = top_p
            for vraw in raw["views"]:
                merged = dict(raw)
                merged.pop("views", None)
                merged.update(vraw)
                fv = parse_family_view(merged, default_family_id=fid)
                if allowed is not None and fv.split not in allowed:
                    continue
                grouped.setdefault(fv.family_id, []).append(fv)
        else:
            fv = parse_family_view(raw)
            if allowed is not None and fv.split not in allowed:
                continue
            grouped.setdefault(fv.family_id, []).append(fv)

    families: list[FailureFamily] = []
    for fid in sorted(grouped.keys()):
        low_fid = fid.lower()
        if any(low_fid.startswith(pref.lower()) for pref in forbidden_family_prefixes):
            raise ValueError(
                f"Fail-closed firewall violation: forbidden sealed family_id={fid!r} found in training/val rows!"
            )
        views = grouped[fid]
        base_candidates = [v for v in views if is_base_view(v.view_type)]
        base_v = base_candidates[0] if base_candidates else views[0]
        canonical_ids = tuple(base_v.option_ids)
        canonical_set = set(canonical_ids)

        inv_views: list[FamilyView] = [base_v]
        cf_views: list[FamilyView] = []
        p_o4 = base_v.p_o4 or family_p_o4.get(fid)

        for v in views:
            if v is base_v:
                continue
            if is_counterfactual_view(v.view_type):
                cf_views.append(v)
            else:
                if set(v.option_ids) != canonical_set:
                    raise ValueError(
                        f"Family {fid!r} invariant view {v.view_type!r} choice IDs {v.option_ids} "
                        f"do not match base choice IDs {list(canonical_ids)}"
                    )
                if p_o4 is None and v.p_o4 is not None:
                    p_o4 = v.p_o4
                inv_views.append(v)

        families.append(
            FailureFamily(
                family_id=fid,
                slice_name=base_v.slice_name,
                split=base_v.split,
                kind=base_v.kind,
                canonical_option_ids=canonical_ids,
                base_view=base_v,
                invariant_views=tuple(inv_views),
                counterfactual_views=tuple(cf_views),
                p_o4=p_o4,
            )
        )
    return families


def assert_disjoint_family_splits(
    train_families: Sequence[FailureFamily],
    val_families: Sequence[FailureFamily],
) -> None:
    """Fail-closed check that train and val share ZERO `family_id`s."""
    train_ids = {f.family_id for f in train_families}
    val_ids = {f.family_id for f in val_families}
    overlap = sorted(train_ids & val_ids)
    if overlap:
        raise ValueError(f"family_id leakage between train and val ({len(overlap)} shared): {overlap[:5]}")


def align_logits_by_choice_ids(
    logits_view: torch.Tensor,
    view_option_ids: Sequence[str],
    canonical_option_ids: Sequence[str],
) -> torch.Tensor:
    """Re-indexes `[K]` logits from `view_option_ids` order into `canonical_option_ids` order."""
    if logits_view.dim() != 1 or int(logits_view.shape[0]) != len(view_option_ids):
        raise ValueError(
            f"Expected 1D logits of length {len(view_option_ids)}, got shape {tuple(logits_view.shape)}"
        )
    pos_by_id = {str(cid): idx for idx, cid in enumerate(view_option_ids)}
    if len(pos_by_id) != len(view_option_ids):
        raise ValueError(f"Duplicate choice IDs in view_option_ids: {list(view_option_ids)}")
    gather_idx: list[int] = []
    for cid in canonical_option_ids:
        key = str(cid)
        if key not in pos_by_id:
            raise ValueError(
                f"Choice ID {key!r} missing from view_option_ids={list(view_option_ids)}"
            )
        gather_idx.append(pos_by_id[key])
    idx_t = torch.tensor(gather_idx, dtype=torch.long, device=logits_view.device)
    return logits_view.index_select(0, idx_t)


def align_prob_dict_to_tensor(
    prob_map: Mapping[str, float],
    canonical_option_ids: Sequence[str],
    *,
    device: torch.device,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Converts a choice-ID probability dict into a normalized `[K]` float32 tensor."""
    vals: list[float] = []
    for cid in canonical_option_ids:
        key = str(cid)
        if key not in prob_map:
            low_map = {str(k).lower(): float(v) for k, v in prob_map.items()}
            if key.lower() in low_map:
                vals.append(max(eps, low_map[key.lower()]))
            else:
                raise ValueError(f"Teacher p_o4 missing choice ID {key!r}; has {sorted(prob_map.keys())}")
        else:
            vals.append(max(eps, float(prob_map[key])))
    t = torch.tensor(vals, dtype=torch.float32, device=device)
    return t / t.sum().clamp_min(eps)


def brier_score_from_probs(probs: torch.Tensor, gold_idx: int) -> torch.Tensor:
    """Strictly proper multiclass Brier score `sum_k (p_k - y_k)^2` in `[0, 2]`."""
    p = probs.float()
    y = torch.zeros_like(p)
    y[int(gold_idx)] = 1.0
    return (p - y).pow(2).sum()


def compute_calibration_loss(
    aligned_logits_views: Sequence[torch.Tensor],
    gold_idx: int,
    *,
    mode: str = "nll_brier",
    nll_weight: float = 1.0,
    brier_weight: float = 1.0,
    is_score: bool = False,
    w_rps: float = 0.0,
    rlcd_worst_weight: float = 0.5,
    rlcd_adv_weight: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Computes strictly proper calibration loss across a family's invariant views.

    Modes:
      - `nll_brier`: mean across views of `nll_weight * NLL + brier_weight * Brier (+ w_rps * RPS on score)`.
      - `rlcd_brier`: RLCD-style group-relative Brier calibration — adds worst-view Brier
        emphasis and group-relative advantage weighting so the hardest permutation / noise
        view gets stronger calibrated correction while preserving `p* = y` optimality.
    """
    if not aligned_logits_views:
        raise ValueError("aligned_logits_views must be non-empty")
    stacked = torch.stack([lv.float() for lv in aligned_logits_views], dim=0)  # [M, K]
    probs = F.softmax(stacked, dim=-1)
    log_probs = F.log_softmax(stacked, dim=-1)

    targets = torch.full((stacked.shape[0],), int(gold_idx), dtype=torch.long, device=stacked.device)
    per_view_nll = F.nll_loss(log_probs, targets, reduction="none")  # [M]
    y_oh = torch.zeros_like(probs)
    y_oh[:, int(gold_idx)] = 1.0
    per_view_brier = (probs - y_oh).pow(2).sum(dim=-1)  # [M]
    if is_score and float(w_rps) > 0.0 and stacked.shape[1] >= 2:
        q_num = torch.full((stacked.shape[0],), int(stacked.shape[1]), dtype=torch.long, device=stacked.device)
        per_view_rps = exact_differentiable_rps(probs, y_oh, q_num)  # [M]
    else:
        per_view_rps = per_view_brier.new_zeros(per_view_brier.shape)

    mean_nll = per_view_nll.mean()
    mean_brier = per_view_brier.mean()
    mean_rps = per_view_rps.mean()
    base_loss = (
        float(nll_weight) * mean_nll
        + float(brier_weight) * mean_brier
        + (float(w_rps) * mean_rps if is_score else 0.0)
    )

    if mode == "rlcd_brier" and stacked.shape[0] > 1:
        # Group-relative Brier reward: views with WORSE Brier (negative advantage) receive higher weight
        rewards = 1.0 - per_view_brier.detach()
        r_std = rewards.std(unbiased=False).clamp_min(1e-4)
        # Difficulty weight in [0.5, 2.0] centered at 1.0, strictly detached (proper scoring preserved!)
        diff_w = (1.0 - float(rlcd_adv_weight) * ((rewards - rewards.mean()) / r_std)).clamp(0.5, 2.0)
        diff_w = diff_w / diff_w.mean().clamp_min(1e-6)
        weighted_brier = (diff_w * per_view_brier).mean()
        worst_brier = per_view_brier.max()
        loss = (
            float(nll_weight) * (diff_w * per_view_nll).mean()
            + float(brier_weight) * weighted_brier
            + float(rlcd_worst_weight) * worst_brier
            + (float(w_rps) * (diff_w * per_view_rps).mean() if (is_score and float(w_rps) > 0.0) else 0.0)
        )
    elif mode in ("nll_brier", "rlcd_brier"):
        loss = base_loss
    else:
        raise ValueError(f"Unknown calibration mode={mode!r}; expected 'nll_brier' or 'rlcd_brier'")

    return {
        "loss": loss,
        "nll": mean_nll.detach(),
        "brier": mean_brier.detach(),
        "rps": mean_rps.detach(),
    }


def compute_o4_distill_loss(
    aligned_logits_views: Sequence[torch.Tensor],
    p_o4_canonical: torch.Tensor,
    *,
    tau: float = 1.0,
) -> torch.Tensor:
    """Offline `o4 -> o1` ID-aligned KL distillation `tau^2 * KL(p_o4_tau || p_o1_tau)` across views."""
    if not aligned_logits_views:
        raise ValueError("aligned_logits_views must be non-empty")
    t = float(tau)
    if t <= 0.0:
        raise ValueError(f"tau must be > 0, got {tau}")
    stacked = torch.stack([lv.float() for lv in aligned_logits_views], dim=0)  # [M, K]
    log_p_s = F.log_softmax(stacked / t, dim=-1)

    p_t = p_o4_canonical.float().clamp_min(1e-7)
    p_t = p_t / p_t.sum().clamp_min(1e-7)
    log_p_t = F.log_softmax(p_t.log() / t, dim=-1).unsqueeze(0).expand_as(log_p_s)
    opt_mask = torch.ones_like(log_p_s, dtype=torch.bool)
    kl_per_view = stable_forward_kl_from_log_probs(log_p_t, log_p_s, opt_mask)
    return (t * t) * kl_per_view.mean()


def compute_multiview_invariance_loss(
    aligned_logits_views: Sequence[torch.Tensor],
    *,
    metric: str = "js",
) -> dict[str, torch.Tensor]:
    """Symmetric multi-view invariance penalty (`js` or `sym_kl`) across canonical-ID-aligned views."""
    if len(aligned_logits_views) < 2:
        z = aligned_logits_views[0].new_zeros((), dtype=torch.float32) if aligned_logits_views else torch.tensor(0.0)
        return {"loss": z, "max_tv": z, "max_js": z}

    stacked = torch.stack([lv.float() for lv in aligned_logits_views], dim=0)  # [M, K]
    probs = F.softmax(stacked, dim=-1)
    log_probs = F.log_softmax(stacked, dim=-1)
    opt_mask = torch.ones_like(log_probs, dtype=torch.bool)

    # Generalized Jensen-Shannon Divergence: mean_m KL(p_m || mean_probs)
    m_prob = probs.mean(dim=0, keepdim=True).clamp_min(1e-7)
    log_m = m_prob.log().expand_as(log_probs)
    js_per_view = stable_forward_kl_from_log_probs(log_probs, log_m, opt_mask)
    js_loss = js_per_view.mean()

    if metric == "js":
        inv_loss = js_loss
    elif metric == "sym_kl":
        # Mean pairwise symmetric KL relative to view 0 (base)
        base_lp = log_probs[0:1].expand_as(log_probs[1:])
        other_lp = log_probs[1:]
        m_sub = torch.ones_like(other_lp, dtype=torch.bool)
        kl_fwd = stable_forward_kl_from_log_probs(base_lp, other_lp, m_sub)
        kl_rev = stable_forward_kl_from_log_probs(other_lp, base_lp, m_sub)
        inv_loss = 0.5 * (kl_fwd + kl_rev).mean()
    else:
        raise ValueError(f"Unknown invariance metric={metric!r}; expected 'js' or 'sym_kl'")

    with torch.no_grad():
        # Max pairwise TV and JS vs base view for diagnostics
        p0 = probs[0:1]
        tvs = 0.5 * (probs[1:] - p0).abs().sum(dim=-1)
        max_tv = tvs.max()
        max_js = js_per_view.max()

    return {"loss": inv_loss, "max_tv": max_tv, "max_js": max_js}


def compute_counterfactual_loss(
    base_logits_canonical: torch.Tensor,
    cf_logits_canonical: torch.Tensor,
    *,
    base_gold_idx: int,
    cf_gold_idx: int,
    flip_margin: float = 0.35,
    min_tv_shift: float = 0.40,
    nll_weight: float = 1.0,
    brier_weight: float = 1.0,
    margin_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Counterfactual anti-collapse loss: proper scoring on `cf_gold` + decisive flip margin + TV shift."""
    p_base = F.softmax(base_logits_canonical.float(), dim=-1)
    p_cf = F.softmax(cf_logits_canonical.float(), dim=-1)
    lp_cf = F.log_softmax(cf_logits_canonical.float(), dim=-1)

    cf_nll = -lp_cf[int(cf_gold_idx)]
    cf_brier = brier_score_from_probs(p_cf, int(cf_gold_idx))

    if int(cf_gold_idx) != int(base_gold_idx):
        # Push counterfactual probability decisively onto new gold and away from old gold
        cf_gap = p_cf[int(cf_gold_idx)] - p_cf[int(base_gold_idx)]
        base_gap = p_base[int(base_gold_idx)] - p_base[int(cf_gold_idx)]
        tv_shift = 0.5 * (p_cf - p_base).abs().sum()
        margin_loss = (
            F.relu(float(flip_margin) - cf_gap)
            + 0.5 * F.relu(float(flip_margin) - base_gap)
            + 0.5 * F.relu(float(min_tv_shift) - tv_shift)
        )
    else:
        margin_loss = cf_nll.new_zeros(())

    total = float(nll_weight) * cf_nll + float(brier_weight) * cf_brier + float(margin_weight) * margin_loss
    with torch.no_grad():
        flipped = float(
            int(p_base.argmax().item()) == int(base_gold_idx)
            and int(p_cf.argmax().item()) == int(cf_gold_idx)
            and int(base_gold_idx) != int(cf_gold_idx)
        )
    return {
        "loss": total,
        "cf_nll": cf_nll.detach(),
        "cf_brier": cf_brier.detach(),
        "margin_loss": margin_loss.detach(),
        "flipped_decisively": cf_nll.new_tensor(flipped),
    }


def compute_family_total_loss(
    aligned_invariant_logits: Sequence[torch.Tensor],
    base_gold_idx: int,
    *,
    p_o4_canonical: torch.Tensor | None = None,
    counterfactual_logits: Sequence[tuple[torch.Tensor, int]] = (),
    ref_base_logits: torch.Tensor | None = None,
    calibration_mode: str = "nll_brier",
    w_cal: float = 1.0,
    w_brier: float = 1.0,
    is_score: bool = False,
    w_rps: float = 0.0,
    w_o4_kl: float = 1.0,
    o4_tau: float = 1.0,
    w_inv: float = 1.0,
    inv_metric: str = "js",
    w_cf: float = 1.0,
    cf_flip_margin: float = 0.35,
    cf_min_tv: float = 0.40,
    w_ref_kl: float = 0.15,
) -> dict[str, torch.Tensor]:
    """Unified Phase-3 family loss combining calibration + `o4->o1` KL + invariance + counterfactual + ref anchor."""
    cal = compute_calibration_loss(
        aligned_invariant_logits,
        base_gold_idx,
        mode=calibration_mode,
        nll_weight=1.0,
        brier_weight=w_brier,
        is_score=is_score,
        w_rps=w_rps,
    )
    inv = compute_multiview_invariance_loss(aligned_invariant_logits, metric=inv_metric)

    z = cal["loss"].new_zeros(())
    o4_kl = (
        compute_o4_distill_loss(aligned_invariant_logits, p_o4_canonical, tau=o4_tau)
        if (p_o4_canonical is not None and float(w_o4_kl) > 0.0)
        else z
    )

    cf_loss = z
    cf_flip_rate = z
    if counterfactual_logits and float(w_cf) > 0.0:
        cf_terms = [
            compute_counterfactual_loss(
                aligned_invariant_logits[0],
                cf_l,
                base_gold_idx=base_gold_idx,
                cf_gold_idx=cf_g,
                flip_margin=cf_flip_margin,
                min_tv_shift=cf_min_tv,
                brier_weight=w_brier,
            )
            for cf_l, cf_g in counterfactual_logits
        ]
        cf_loss = torch.stack([t["loss"] for t in cf_terms]).mean()
        cf_flip_rate = torch.stack([t["flipped_decisively"] for t in cf_terms]).mean()

    ref_kl = z
    if ref_base_logits is not None and float(w_ref_kl) > 0.0:
        lp_ref = F.log_softmax(ref_base_logits.detach().float(), dim=-1).unsqueeze(0)
        lp_cur = F.log_softmax(aligned_invariant_logits[0].float(), dim=-1).unsqueeze(0)
        ref_kl = stable_forward_kl_from_log_probs(lp_ref, lp_cur, torch.ones_like(lp_cur, dtype=torch.bool)).mean()

    total = (
        float(w_cal) * cal["loss"]
        + float(w_o4_kl) * o4_kl
        + float(w_inv) * inv["loss"]
        + float(w_cf) * cf_loss
        + float(w_ref_kl) * ref_kl
    )
    return {
        "loss": total,
        "cal": cal["loss"].detach(),
        "nll": cal["nll"],
        "brier": cal["brier"],
        "rps": cal["rps"],
        "o4_kl": o4_kl.detach(),
        "inv": inv["loss"].detach(),
        "max_tv": inv["max_tv"],
        "max_js": inv["max_js"],
        "cf": cf_loss.detach(),
        "cf_flip_rate": cf_flip_rate.detach(),
        "ref_kl": ref_kl.detach(),
    }


def compute_ece(probs_list: Sequence[torch.Tensor], gold_indices: Sequence[int], n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over predicted max-confidence probabilities."""
    if not probs_list:
        return 0.0
    confs = []
    accs = []
    for p, g in zip(probs_list, gold_indices):
        pf = p.detach().float().cpu()
        pred = int(pf.argmax().item())
        confs.append(float(pf[pred].item()))
        accs.append(1.0 if pred == int(g) else 0.0)
    n = len(confs)
    ece = 0.0
    for b in range(n_bins):
        lo = b / float(n_bins)
        hi = (b + 1) / float(n_bins)
        idxs = [i for i, c in enumerate(confs) if (c >= lo if b == 0 else c > lo) and c <= hi]
        if not idxs:
            continue
        avg_c = sum(confs[i] for i in idxs) / len(idxs)
        avg_a = sum(accs[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / float(n)) * abs(avg_a - avg_c)
    return float(ece)


def verify_failure_pack_firewall_go(pack_dir: Path, *, allow_missing: bool = False) -> dict[str, Any]:
    """Fail-closed check that `eval_firewall_receipt.json` is GO with 0 violations."""
    root = Path(pack_dir).expanduser().resolve()
    receipt_p = root / "eval_firewall_receipt.json"
    if not receipt_p.is_file():
        if allow_missing:
            return {"verdict": "SKIPPED", "total_violations": 0}
        raise FileNotFoundError(f"Missing required eval_firewall_receipt.json in {root}")
    rec = json.loads(receipt_p.read_text(encoding="utf-8"))
    verdict = str(rec.get("verdict") or "").upper()
    viols = int(rec.get("total_violations", -1))
    if verdict != "GO" or viols != 0:
        raise ValueError(
            f"Fail-closed firewall gate failed for {receipt_p}: verdict={verdict!r}, violations={viols}"
        )
    return rec


@dataclass
class _SpanQuestion:
    question_type: int
    question_span: tuple[int, int]
    option_spans: tuple[tuple[int, int], ...]


@dataclass
class _SpanRecord:
    questions: tuple[_SpanQuestion, ...]


# Herb -> Clef question type mapping (Herb: 0=choice, 1=score, 2=noul; Clef: 0=noul, 1=choice, 2=score)
_HERB_TO_CLEF: dict[int, int] = {0: 1, 1: 2, 2: 0}


def build_decision_tokens_and_spans(
    herb_model: Any,
    tokenizer: Any,
    state: Any,
    question: str,
    options: Mapping[str, Any],
    *,
    kind: str = "choice",
    max_seq_len: int = 1536,
) -> tuple[list[int], tuple[int, int], list[tuple[int, int]], list[str], int]:
    """Builds exact `HerbForDecisions` `lean_start` token sequence and `(q_span, opt_spans)` without multimodal deps."""
    opt_keys = list(options.keys())
    opt_pairs = [(k, options[k]) for k in opt_keys]
    raw_state_ids = herb_model._tokenize_state(state, tokenizer=tokenizer)
    q_ids, o_ids = herb_model._tokenize_question_and_options(question, opt_pairs, tokenizer=tokenizer)
    input_ids, q_span, o_spans, *_ = herb_model._assemble_sequence(
        raw_state_ids,
        q_ids,
        o_ids,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        on_overflow="truncate",
        warn_on_truncate=False,
    )
    herb_type = 0 if kind == "choice" else (1 if kind == "score" else 2)
    return input_ids, q_span, list(o_spans), opt_keys, herb_type


def score_decision_from_backbone_out(
    decision_head: Any,
    backbone_out: Any,
    q_span: tuple[int, int],
    o_spans: Sequence[tuple[int, int]],
    herb_type: int,
) -> torch.Tensor:
    """Scores `[K]` decision logits from backbone hidden states via `PortableHybridSetAttentionHead`."""
    all_hs = backbone_out.hidden_states
    device = all_hs[-1].device
    qt_t = torch.tensor([herb_type], dtype=torch.long, device=device)
    if getattr(decision_head, "scalar_mix", None) is not None:
        mixed = decision_head.scalar_mix(all_hs, q_types=qt_t)
    else:
        mixed = all_hs[-1]
    clef_type = _HERB_TO_CLEF[herb_type]
    rec = _SpanRecord(
        questions=(
            _SpanQuestion(
                question_type=clef_type,
                question_span=q_span,
                option_spans=tuple(o_spans),
            ),
        )
    )
    logits = decision_head.score_from_spans(mixed, [rec])  # [1, K]
    return logits[0]
