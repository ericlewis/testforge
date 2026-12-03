#!/usr/bin/env python3
"""Phase 3 One-Pass (`o1`) Failure-Family Invariance + Offline `o4 -> o1` Distillation + Calibration Trainer (`#1295`/`#1300`).

Supports BOTH `Herb-150M` (`v1.1.4`) and `Herb-380M` (`v3`) across all three typed modes
(`choice`, `noul`, `score`) and all 5 preregistered ablation arms (`#1300` Item 4):
  - `arm0_ce_only`:             Pure CE direct-supervision control (NO teacher, NO invariance)
  - `arm0_ce_brier_05`:         T-Tech direct-supervision control (`CE + 0.5 * Brier`, NO teacher)
  - `arm1_consistency_no_teacher`: `CE + 0.5 * Brier` + ID-aligned multi-view JS invariance + CF flip margin (NO teacher)
  - `arm2_o4_distill_nll_brier`: `CE + 0.5 * Brier` + offline `o4 -> o1` ID-aligned KL + invariance + CF flip margin
  - `arm3_o4_distill_rlcd_brier`: RLCD group-relative Brier + offline `o4 -> o1` KL + invariance + CF flip margin

Hard Safety & Scientific Invariants:
  1. **Invariance isolation:** Multi-view invariance (`JS`/`sym_kl`) and base `p_o4` distillation are
     applied STRICTLY to same-label invariant sibling views (`base`, `choice_shuffle`, `paraphrase`,
     `uuid_noise`) — NEVER to different-label `counterfactual` views!
  2. **Exact `#1299` slot-to-choice-ID alignment:** Re-indexes `HerbForDecisions` sorted-slot logits
     via `slot_to_choice_id` into canonical `choice_id` order before computing `o4` KL or invariance.
  3. **Fail-closed firewall & split hygiene:** Asserts `eval_firewall_receipt.json` is `GO` (`0` viols),
     rejects any sealed `gate_*` / `sealed_*` `family_id`, and asserts `0` `family_id` overlap between
     train and val.
  4. **Zero-WD safety audit:** Every optimizer parameter group passes `audit_zero_wd_names == []`.
  5. **Zero serving latency overhead:** `--train-mode lora` supports `--merge-lora-on-export` into a
     standard HF `HerbForDecisions` checkpoint plus optional WiSE-FT blends (`--wiseft-alphas`).

NOTE (`#1300`): Do NOT run live training until Diagnostics 1 & 2 report back. Use `--smoke-synthetic`
or unit tests for offline CPU verification.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_DISABLE_NATIVE_JIT"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from testforge.training.invariance_losses import (  # noqa: E402
    FailureFamily,
    FamilyView,
    align_logits_by_choice_ids,
    align_prob_dict_to_tensor,
    assert_disjoint_family_splits,
    brier_score_from_probs,
    build_decision_tokens_and_spans,
    compute_ece,
    compute_family_total_loss,
    group_rows_into_families,
    normalize_view_category,
    score_decision_from_backbone_out,
    verify_failure_pack_firewall_go,
)
from testforge.training.losses import (  # noqa: E402
    audit_zero_wd_names,
    is_zero_wd_param,
    wsd_lr_multiplier,
)


@dataclasses.dataclass(frozen=True)
class AblationArmConfig:
    name: str
    calibration_mode: str  # "nll_brier" | "rlcd_brier"
    w_cal: float
    w_brier: float
    w_o4_kl: float
    w_inv: float
    w_cf: float
    w_ref_kl: float
    inv_metric: str = "js"
    o4_tau: float = 1.0
    cf_flip_margin: float = 0.35
    cf_min_tv: float = 0.40


ABLATION_ARMS: dict[str, AblationArmConfig] = {
    "arm0_ce_only": AblationArmConfig(
        name="arm0_ce_only",
        calibration_mode="nll_brier",
        w_cal=1.0,
        w_brier=0.0,
        w_o4_kl=0.0,
        w_inv=0.0,
        w_cf=1.0,
        w_ref_kl=0.15,
    ),
    "arm0_ce_brier_05": AblationArmConfig(
        name="arm0_ce_brier_05",
        calibration_mode="nll_brier",
        w_cal=1.0,
        w_brier=0.5,
        w_o4_kl=0.0,
        w_inv=0.0,
        w_cf=1.0,
        w_ref_kl=0.15,
    ),
    "arm1_consistency_no_teacher": AblationArmConfig(
        name="arm1_consistency_no_teacher",
        calibration_mode="nll_brier",
        w_cal=1.0,
        w_brier=0.5,
        w_o4_kl=0.0,
        w_inv=1.0,
        w_cf=1.0,
        w_ref_kl=0.15,
    ),
    "arm2_o4_distill_nll_brier": AblationArmConfig(
        name="arm2_o4_distill_nll_brier",
        calibration_mode="nll_brier",
        w_cal=1.0,
        w_brier=0.5,
        w_o4_kl=1.0,
        w_inv=1.0,
        w_cf=1.0,
        w_ref_kl=0.15,
    ),
    "arm3_o4_distill_rlcd_brier": AblationArmConfig(
        name="arm3_o4_distill_rlcd_brier",
        calibration_mode="rlcd_brier",
        w_cal=1.0,
        w_brier=0.5,
        w_o4_kl=1.0,
        w_inv=1.0,
        w_cf=1.0,
        w_ref_kl=0.15,
    ),
}


class DecisionLoRALinear(nn.Module):
    """Mergeable zero-init LoRA wrapper for `HerbForDecisions` attention & MLP projections."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(max(1, self.rank))
        in_f, out_f = int(base.in_features), int(base.out_features)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.rank, in_f), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, self.rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(dtype=out.dtype)

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        """Folds `scaling * lora_B @ lora_A` into a plain `nn.Linear` (0ms serving overhead)."""
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        merged.weight.copy_((self.base.weight.float() + delta).to(dtype=self.base.weight.dtype))
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


_LORA_TARGET_LEAF_NAMES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def attach_decision_lora(
    backbone: nn.Module,
    *,
    rank: int = 16,
    alpha: float = 16.0,
    target_names: Sequence[str] = _LORA_TARGET_LEAF_NAMES,
) -> list[DecisionLoRALinear]:
    """Wraps matching `nn.Linear` submodules inside `backbone` with zero-init `DecisionLoRALinear`."""
    wrapped: list[DecisionLoRALinear] = []
    targets = set(target_names)
    for _parent_name, parent in list(backbone.named_modules()):
        for child_name, child in list(parent.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                mod = DecisionLoRALinear(child, rank=rank, alpha=alpha)
                setattr(parent, child_name, mod)
                wrapped.append(mod)
    return wrapped


def merge_decision_lora_inplace(backbone: nn.Module) -> int:
    """Replaces every `DecisionLoRALinear` inside `backbone` with its merged `nn.Linear`."""
    merged_count = 0
    for _parent_name, parent in list(backbone.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, DecisionLoRALinear):
                setattr(parent, child_name, child.merged_linear())
                merged_count += 1
    return merged_count


def extract_decision_lora_state_dict(backbone: nn.Module) -> dict[str, torch.Tensor]:
    """Exports flat BF16 LoRA adapter weights (`*.lora_A`, `*.lora_B`)."""
    out: dict[str, torch.Tensor] = {}
    for name, p in backbone.named_parameters():
        if name.endswith(".lora_A") or name.endswith(".lora_B"):
            out[name] = p.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
    return out


def build_invariance_param_groups(
    model: nn.Module,
    *,
    train_mode: str = "lora",
    train_head: bool = True,
    unfreeze_top_k: int = 6,
    lr_backbone: float = 2.0e-5,
    lr_lora: float = 1.0e-4,
    lr_head: float = 1.0e-4,
    weight_decay: float = 0.01,
) -> tuple[list[dict[str, Any]], list[torch.nn.Parameter]]:
    """Builds zero-WD-audited AdamW param groups for `lora`, `topk`, or `full` adaptation."""
    for p in model.parameters():
        p.requires_grad_(False)

    buckets: dict[tuple[str, float, float], tuple[list[torch.nn.Parameter], list[str]]] = {}

    def _add(group_name: str, lr: float, wd: float, pname: str, param: torch.nn.Parameter) -> None:
        param.requires_grad_(True)
        key = (group_name, lr, wd)
        if key not in buckets:
            buckets[key] = ([], [])
        buckets[key][0].append(param)
        buckets[key][1].append(pname)

    backbone = getattr(model, "backbone", getattr(model, "model", None))
    num_layers = len(getattr(backbone, "layers", ())) if backbone is not None else 0
    top_start = max(0, num_layers - int(unfreeze_top_k))

    for name, p in model.named_parameters():
        is_head = name.startswith("head.") or name.startswith("decision_head.")
        is_lora = name.endswith(".lora_A") or name.endswith(".lora_B")
        no_wd = is_zero_wd_param(name, ndim=p.ndim)
        wd = 0.0 if no_wd else float(weight_decay)

        if is_head and train_head:
            _add("head_nodecay" if no_wd else "head_decay", float(lr_head), wd, name, p)
        elif train_mode == "lora" and is_lora:
            _add("lora_nodecay" if no_wd else "lora_decay", float(lr_lora), wd, name, p)
        elif train_mode == "topk" and not is_head:
            # Check if parameter belongs to top-K backbone layer or final norm
            in_top = False
            for li in range(top_start, num_layers):
                if f".layers.{li}." in name or name.startswith(f"layers.{li}."):
                    in_top = True
                    break
            if in_top or "final_norm" in name or "norm" in name.split(".")[-2:-1]:
                _add("topk_nodecay" if no_wd else "topk_decay", float(lr_backbone), wd, name, p)
        elif train_mode == "full" and not is_head:
            _add("backbone_nodecay" if no_wd else "backbone_decay", float(lr_backbone), wd, name, p)

    groups: list[dict[str, Any]] = []
    all_params: list[torch.nn.Parameter] = []
    for (gname, lr, wd), (plist, nlist) in buckets.items():
        groups.append(
            {
                "name": gname,
                "params": plist,
                "param_names": nlist,
                "lr": lr,
                "base_lr": lr,
                "weight_decay": wd,
            }
        )
        all_params.extend(plist)

    violations = audit_zero_wd_names(groups)
    if violations:
        raise AssertionError(f"Zero-WD audit failed on: {violations}")
    if not all_params:
        raise ValueError(f"No trainable parameters selected for train_mode={train_mode!r}, train_head={train_head}")
    return groups, all_params


def load_failure_families_from_dir(
    pack_dir: Path,
    *,
    train_file: str = "train.jsonl",
    val_file: str = "val.jsonl",
    allow_missing_firewall: bool = False,
) -> tuple[list[FailureFamily], list[FailureFamily], dict[str, Any]]:
    """Loads fail-closed firewall-verified `train` and `val` `FailureFamily` splits."""
    fw = verify_failure_pack_firewall_go(pack_dir, allow_missing=allow_missing_firewall)
    root = Path(pack_dir).expanduser().resolve()

    def _read_rows(path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        if path.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq

            return pq.read_table(str(path)).to_pylist()
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    rows.append(json.loads(s))
        return rows

    train_rows = _read_rows(root / train_file)
    val_rows = _read_rows(root / val_file)
    if not train_rows:
        # Fallback: glob *.jsonl / *.parquet and split by row["split"]
        all_rows: list[dict[str, Any]] = []
        for fp in sorted(root.glob("*.jsonl")) + sorted(root.glob("*.parquet")):
            if any(tok in fp.name.lower() for tok in ("receipt", "manifest", "stats", "gate", "sealed")):
                continue
            all_rows.extend(_read_rows(fp))
        train_families = group_rows_into_families(all_rows, allowed_splits=("train",))
        val_families = group_rows_into_families(all_rows, allowed_splits=("val", "validation"))
    else:
        train_families = group_rows_into_families(train_rows, allowed_splits=("train",))
        val_families = group_rows_into_families(val_rows, allowed_splits=("val", "validation"))

    assert_disjoint_family_splits(train_families, val_families)
    if not train_families:
        raise ValueError(f"Loaded 0 train families from {root}")
    return train_families, val_families, fw


def forward_herb_view_logits(
    model: Any,
    tokenizer: Any,
    view: FamilyView,
    *,
    device: torch.device,
    max_seq_len: int = 2048,
) -> torch.Tensor:
    """Differentiable 1-pass (`orders=1`) forward pass matching `HerbForDecisions` sorted-slot order."""
    ordered_opts = view.ordered_options
    input_ids, q_span, o_spans, _slot_keys, herb_type = build_decision_tokens_and_spans(
        model,
        tokenizer,
        view.state,
        view.question,
        ordered_opts,
        kind=view.kind,
        max_seq_len=max_seq_len,
    )
    ids_t = torch.tensor([input_ids], dtype=torch.long, device=device)
    backbone = model.backbone if hasattr(model, "backbone") else model.model
    bb_out = backbone(input_ids=ids_t, output_hidden_states=True)
    head = model.head if hasattr(model, "head") else model.decision_head
    return score_decision_from_backbone_out(head, bb_out, q_span, o_spans, herb_type)


@torch.no_grad()
def evaluate_families(
    families: Sequence[FailureFamily],
    forward_fn: Any,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Computes per-category invariance, `o1`-vs-`o4` gap, counterfactual sensitivity, Brier & ECE."""
    if not families:
        return {"n_families": 0}

    base_correct = 0
    o4_tvs: list[float] = []
    briers: list[float] = []
    all_probs: list[torch.Tensor] = []
    all_golds: list[int] = []

    cat_flips: dict[str, list[float]] = {"choice_shuffle": [], "uuid_noise": [], "paraphrase": []}
    cat_tvs: dict[str, list[float]] = {"choice_shuffle": [], "uuid_noise": [], "paraphrase": []}
    cf_flips: list[float] = []
    cf_accs: list[float] = []

    for fam in families:
        canon_ids = fam.canonical_option_ids
        gold_idx = canon_ids.index(fam.base_view.gold_id)

        raw_base = forward_fn(fam.base_view)
        base_logits = align_logits_by_choice_ids(raw_base, fam.base_view.option_ids, canon_ids)
        p_base = F.softmax(base_logits.float(), dim=-1)
        base_pred = int(p_base.argmax().item())
        if base_pred == gold_idx:
            base_correct += 1
        briers.append(float(brier_score_from_probs(p_base, gold_idx).item()))
        all_probs.append(p_base.cpu())
        all_golds.append(gold_idx)

        if fam.p_o4 is not None:
            p_t = align_prob_dict_to_tensor(fam.p_o4, canon_ids, device=p_base.device)
            o4_tvs.append(float((0.5 * (p_base - p_t).abs().sum()).item()))

        for v in fam.invariant_views[1:]:
            raw_v = forward_fn(v)
            v_logits = align_logits_by_choice_ids(raw_v, v.option_ids, canon_ids)
            p_v = F.softmax(v_logits.float(), dim=-1)
            briers.append(float(brier_score_from_probs(p_v, gold_idx).item()))
            all_probs.append(p_v.cpu())
            all_golds.append(gold_idx)
            cat = normalize_view_category(v.view_type)
            if cat in cat_flips:
                cat_flips[cat].append(1.0 if int(p_v.argmax().item()) != base_pred else 0.0)
                cat_tvs[cat].append(float((0.5 * (p_v - p_base).abs().sum()).item()))

        for cf in fam.counterfactual_views:
            cf_canon = tuple(cf.option_ids) if set(cf.option_ids) != set(canon_ids) else canon_ids
            raw_cf = forward_fn(cf)
            cf_logits = align_logits_by_choice_ids(raw_cf, cf.option_ids, cf_canon)
            p_cf = F.softmax(cf_logits.float(), dim=-1)
            cf_gold_idx = cf_canon.index(cf.gold_id)
            cf_pred = int(p_cf.argmax().item())
            cf_accs.append(1.0 if cf_pred == cf_gold_idx else 0.0)
            if cf.gold_id != fam.base_view.gold_id:
                cf_flips.append(1.0 if (cf_pred == cf_gold_idx and cf_canon[cf_pred] != canon_ids[base_pred]) else 0.0)

    def _mean(xs: Sequence[float]) -> float | None:
        return round(sum(xs) / float(len(xs)), 4) if xs else None

    return {
        "n_families": len(families),
        "base_acc": round(base_correct / float(len(families)), 4),
        "o1_vs_o4_mean_tv": _mean(o4_tvs),
        "order_flip_rate": _mean(cat_flips["choice_shuffle"]),
        "order_mean_tv": _mean(cat_tvs["choice_shuffle"]),
        "uuid_flip_rate": _mean(cat_flips["uuid_noise"]),
        "uuid_mean_tv": _mean(cat_tvs["uuid_noise"]),
        "paraphrase_flip_rate": _mean(cat_flips["paraphrase"]),
        "paraphrase_mean_tv": _mean(cat_tvs["paraphrase"]),
        "counterfactual_acc": _mean(cf_accs),
        "counterfactual_flip_rate": _mean(cf_flips),
        "brier": _mean(briers),
        "ece": round(compute_ece(all_probs, all_golds), 4),
    }


def run_synthetic_smoke(arm_name: str = "arm2_o4_distill_nll_brier", steps: int = 6) -> dict[str, Any]:
    """Offline CPU smoke verification proving every loss term, LoRA merge, and zero-WD audit."""
    arm = ABLATION_ARMS[arm_name]
    torch.manual_seed(42)

    class _ToyLayer(nn.Module):
        def __init__(self, d: int = 24) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(d, d, bias=False)
            self.self_attn.v_proj = nn.Linear(d, d, bias=False)
            self.self_attn.o_proj = nn.Linear(d, d, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(d, d * 2, bias=False)
            self.mlp.up_proj = nn.Linear(d, d * 2, bias=False)
            self.mlp.down_proj = nn.Linear(d * 2, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.self_attn.o_proj(self.self_attn.q_proj(x) + self.self_attn.v_proj(x))
            m = self.mlp.down_proj(F.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h))
            return x + 0.1 * (h + m)

    class _ToyHerb(nn.Module):
        def __init__(self, vocab: int = 64, d: int = 24) -> None:
            super().__init__()
            self.backbone = nn.Module()
            self.backbone.emb = nn.Embedding(vocab, d)
            self.backbone.layers = nn.ModuleList([_ToyLayer(d)])
            self.head = nn.Linear(d * 2, 1)

        def score_view(self, view: FamilyView) -> torch.Tensor:
            def _vec(text: str) -> torch.Tensor:
                toks = [1 + (ord(ch) % 60) for ch in text[:32]] or [1]
                x = self.backbone.emb(torch.tensor(toks, dtype=torch.long))
                for layer in self.backbone.layers:
                    x = layer(x)
                return x.mean(dim=0)

            q_v = _vec(f"{view.state} {view.question}")
            scores = []
            for sk in view.ordered_slot_keys:
                o_v = _vec(f"{sk}: {view.options[sk]}")
                scores.append(self.head(torch.cat([q_v, o_v], dim=-1)).squeeze(-1))
            return torch.stack(scores, dim=0)

    raw_rows = [
        {
            "family_id": "train_smoke_001",
            "slice": "router",
            "split": "train",
            "kind": "choice",
            "view_type": "base",
            "state": {"invoice_paid": True},
            "question": "Select billing status",
            "options": {"A": "Paid", "B": "Overdue", "C": "Cancelled"},
            "slot_to_choice_id": {"A": "c0", "B": "c1", "C": "c2"},
            "gold_id": "c0",
            "gold_slot": "A",
            "p_o4": {"c0": 0.90, "c1": 0.06, "c2": 0.04},
        },
        {
            "family_id": "train_smoke_001",
            "slice": "router",
            "split": "train",
            "kind": "choice",
            "view_type": "choice_shuffle",
            "view_id": "shuffle_1",
            "state": {"invoice_paid": True},
            "question": "Select billing status",
            "options": {"A": "Overdue", "B": "Cancelled", "C": "Paid"},
            "slot_to_choice_id": {"A": "c1", "B": "c2", "C": "c0"},
            "gold_id": "c0",
            "gold_slot": "C",
        },
        {
            "family_id": "train_smoke_001",
            "slice": "router",
            "split": "train",
            "kind": "choice",
            "view_type": "uuid_noise",
            "state": {"invoice_paid": True, "trace_id": "9f86d081-884c-7d65-9a2f"},
            "question": "Select billing status",
            "options": {"A": "Paid", "B": "Overdue", "C": "Cancelled"},
            "slot_to_choice_id": {"A": "c0", "B": "c1", "C": "c2"},
            "gold_id": "c0",
            "gold_slot": "A",
        },
        {
            "family_id": "train_smoke_001",
            "slice": "router",
            "split": "train",
            "kind": "choice",
            "view_type": "counterfactual",
            "state": {"invoice_paid": False, "days_late": 45},
            "question": "Select billing status",
            "options": {"A": "Paid", "B": "Overdue", "C": "Cancelled"},
            "slot_to_choice_id": {"A": "c0", "B": "c1", "C": "c2"},
            "gold_id": "c1",
            "gold_slot": "B",
        },
    ]
    families = group_rows_into_families(raw_rows, allowed_splits=("train",))
    model = _ToyHerb()
    with torch.no_grad():
        ref_base = model.score_view(families[0].base_view).detach().clone()

    attach_decision_lora(model.backbone, rank=4, alpha=4.0)
    pgs, all_ps = build_invariance_param_groups(model, train_mode="lora", train_head=True, lr_lora=5e-3, lr_head=5e-3)
    opt = torch.optim.AdamW(pgs)
    losses: list[float] = []
    fam = families[0]
    canon = fam.canonical_option_ids
    g_base = canon.index(fam.base_view.gold_id)
    p_o4_t = align_prob_dict_to_tensor(fam.p_o4, canon, device=torch.device("cpu")) if fam.p_o4 else None

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        inv_logits = [align_logits_by_choice_ids(model.score_view(v), v.option_ids, canon) for v in fam.invariant_views]
        cf_logits = [
            (align_logits_by_choice_ids(model.score_view(cf), cf.option_ids, canon), canon.index(cf.gold_id))
            for cf in fam.counterfactual_views
        ]
        ld = compute_family_total_loss(
            inv_logits,
            g_base,
            p_o4_canonical=p_o4_t,
            counterfactual_logits=cf_logits,
            ref_base_logits=ref_base,
            calibration_mode=arm.calibration_mode,
            w_cal=arm.w_cal,
            w_brier=arm.w_brier,
            w_o4_kl=arm.w_o4_kl,
            o4_tau=arm.o4_tau,
            w_inv=arm.w_inv,
            inv_metric=arm.inv_metric,
            w_cf=arm.w_cf,
            cf_flip_margin=arm.cf_flip_margin,
            cf_min_tv=arm.cf_min_tv,
            w_ref_kl=arm.w_ref_kl,
        )
        ld["loss"].backward()
        torch.nn.utils.clip_grad_norm_(all_ps, 1.0)
        opt.step()
        losses.append(float(ld["loss"].item()))

    with torch.no_grad():
        pre_merge = model.score_view(fam.base_view).clone()
    n_merged = merge_decision_lora_inplace(model.backbone)
    with torch.no_grad():
        post_merge = model.score_view(fam.base_view).clone()
    merge_diff = float((pre_merge - post_merge).abs().max().item())
    eval_m = evaluate_families(families, model.score_view, device=torch.device("cpu"))
    return {
        "arm": arm_name,
        "loss_start": round(losses[0], 4),
        "loss_end": round(losses[-1], 4),
        "loss_decreased": losses[-1] < losses[0],
        "n_merged_lora": n_merged,
        "lora_merge_max_abs_diff": merge_diff,
        "eval": eval_m,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Phase 3 Herb Failure-Family Invariance + o4->o1 Distill + Calibration Trainer")
    ap.add_argument("--smoke-synthetic", action="store_true", help="Run fast offline CPU smoke test and exit")
    ap.add_argument("--model-path", type=Path, default=None, help="Local HF dir for Herb-150M v1.1.4 or Herb-380M v3")
    ap.add_argument("--pack-dir", type=Path, default=None, help="Firewall-cleared failure_family_pack_v1 dir")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--ablation-arm", choices=tuple(ABLATION_ARMS.keys()), default="arm0_ce_brier_05")
    ap.add_argument("--train-mode", choices=("lora", "topk", "full"), default="lora")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--unfreeze-top-k", type=int, default=6)
    ap.add_argument("--train-head", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--merge-lora-on-export", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--lr-lora", type=float, default=8.0e-5)
    ap.add_argument("--lr-backbone", type=float, default=1.5e-5)
    ap.add_argument("--lr-head", type=float, default=8.0e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--w-brier", type=float, default=None, help="Optional override of arm w_brier")
    ap.add_argument("--w-o4-kl", type=float, default=None, help="Optional override of arm w_o4_kl")
    ap.add_argument("--w-inv", type=float, default=None, help="Optional override of arm w_inv")
    ap.add_argument("--w-cf", type=float, default=None, help="Optional override of arm w_cf")
    ap.add_argument("--w-ref-kl", type=float, default=None, help="Optional override of arm w_ref_kl")
    ap.add_argument("--o4-tau", type=float, default=None)
    ap.add_argument("--inv-metric", choices=("js", "sym_kl"), default=None)
    ap.add_argument("--wiseft-alphas", type=str, default="", help="Optional comma-separated WiSE-FT alphas (e.g. 0.5,0.7)")
    ap.add_argument("--seed", type=int, default=20261207)
    return ap


def repack_herb_export_dir(export_dir: Path, base_dir: Path) -> bool:
    """Convert `PreTrainedModel.save_pretrained()` output into a canonical `HerbForDecisions` / Candle bundle.

    Splits monolithic `model.safetensors` (`backbone.*` + `head.*`/`joint_head.*`) back into
    `model.safetensors` + `joint_head.safetensors`, ensures scalar `rank_gate` `()` `float32`,
    and copies missing Herb sidecar files (`decision_config.json`, `joint_head_config.json`, etc.).
    """
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    base_bb_path = (base_dir / "model.safetensors").resolve()
    base_jh_path = (base_dir / "joint_head.safetensors").resolve()
    out_bb_path = export_dir / "model.safetensors"
    if not (base_bb_path.is_file() and base_jh_path.is_file() and out_bb_path.is_file()):
        return False

    static_sidecars = {
        "decision_config.json",
        "decision.json",
        "joint_head_config.json",
        "unsloth_decision_config.json",
    }
    for item in base_dir.iterdir():
        if not (item.is_file() or item.is_symlink()):
            continue
        if item.name in ("SHA256SUMS", "model.safetensors", "joint_head.safetensors"):
            continue
        dst = export_dir / item.name
        if not dst.exists() or item.suffix in (".py", ".jinja") or item.name in static_sidecars:
            shutil.copy2(item.resolve(), dst)

    with safe_open(str(base_bb_path), framework="pt") as f:
        base_bb_dtypes = {k: f.get_tensor(k).dtype for k in f.keys()}
    with safe_open(str(base_jh_path), framework="pt") as f:
        base_jh_dtypes = {k: f.get_tensor(k).dtype for k in f.keys()}

    raw_sd = load_file(str(out_bb_path))
    if (export_dir / "joint_head.safetensors").is_file() and set(raw_sd.keys()) == set(base_bb_dtypes.keys()):
        return False

    bb_sd: dict[str, torch.Tensor] = {}
    jh_sd: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k.startswith("backbone."):
            nk = k[len("backbone.") :]
        elif k.startswith("model."):
            nk = k[len("model.") :]
        elif k.startswith("joint_head."):
            nk = k[len("joint_head.") :]
        elif k.startswith("head."):
            nk = k[len("head.") :]
        else:
            nk = k
        if nk in base_bb_dtypes:
            bb_sd[nk] = v.to(dtype=base_bb_dtypes[nk]).contiguous()
        elif nk in base_jh_dtypes:
            if nk == "rank_gate":
                jh_sd[nk] = v.reshape(()).to(dtype=torch.float32).contiguous()
            else:
                jh_sd[nk] = v.to(dtype=base_jh_dtypes[nk]).contiguous()

    missing_bb = sorted(set(base_bb_dtypes) - set(bb_sd))
    missing_jh = sorted(set(base_jh_dtypes) - set(jh_sd))
    if missing_bb or missing_jh:
        raise RuntimeError(
            f"Canonical Herb bundle repack mismatch in {export_dir}: "
            f"missing_bb={missing_bb[:5]} missing_jh={missing_jh[:5]}"
        )

    save_file(bb_sd, str(out_bb_path))
    save_file(jh_sd, str(export_dir / "joint_head.safetensors"))
    return True


def _resolve_base_snapshot_dir(model_ref: Path) -> Path | None:
    """Resolve local snapshot directory for `repack_herb_export_dir` (direct path or local HF cache)."""
    p = model_ref.expanduser()
    if (p / "joint_head.safetensors").exists():
        return p
    try:
        from huggingface_hub import snapshot_download

        snap = Path(snapshot_download(str(model_ref), local_files_only=True))
        if (snap / "joint_head.safetensors").exists():
            return snap
    except Exception:
        pass
    return None


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.smoke_synthetic:
        res = run_synthetic_smoke(arm_name=args.ablation_arm)
        print(json.dumps(res, indent=2), flush=True)
        if not res["loss_decreased"] or res["lora_merge_max_abs_diff"] > 1e-4:
            return 1
        return 0

    if args.model_path is None or args.pack_dir is None or args.out_dir is None:
        raise SystemExit("--model-path, --pack-dir, and --out-dir are required unless --smoke-synthetic is set")

    from safetensors.torch import save_file
    from transformers import AutoModelForMultipleChoice, AutoTokenizer
    from testforge.eval.di_herb_engine import apply_spark_triton_guard

    t0 = time.time()
    apply_spark_triton_guard()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    arm = ABLATION_ARMS[args.ablation_arm]
    w_brier = arm.w_brier if args.w_brier is None else float(args.w_brier)
    w_o4_kl = arm.w_o4_kl if args.w_o4_kl is None else float(args.w_o4_kl)
    w_inv = arm.w_inv if args.w_inv is None else float(args.w_inv)
    w_cf = arm.w_cf if args.w_cf is None else float(args.w_cf)
    w_ref_kl = arm.w_ref_kl if args.w_ref_kl is None else float(args.w_ref_kl)
    o4_tau = arm.o4_tau if args.o4_tau is None else float(args.o4_tau)
    inv_metric = arm.inv_metric if args.inv_metric is None else str(args.inv_metric)

    train_fams, val_fams, fw_rec = load_failure_families_from_dir(args.pack_dir)
    print(
        f"[invariance-o4] arm={arm.name} mode={args.train_mode} train_families={len(train_fams)} "
        f"val_families={len(val_fams)} fw_viols={fw_rec.get('total_violations', 0)}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path))
    model = AutoModelForMultipleChoice.from_pretrained(
        str(args.model_path), trust_remote_code=True, attn_implementation="sdpa"
    ).to(device)
    model.eval()

    # Cache frozen reference logits on train base views (prevents DI 0.3 / ex418 drift!)
    ref_base_cache: dict[str, torch.Tensor] = {}
    if w_ref_kl > 0.0:
        with torch.no_grad():
            for fam in train_fams:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    raw_r = forward_herb_view_logits(
                        model, tokenizer, fam.base_view, device=device, max_seq_len=args.max_seq_len
                    )
                al_r = align_logits_by_choice_ids(raw_r, fam.base_view.option_ids, fam.canonical_option_ids)
                ref_base_cache[fam.family_id] = al_r.detach().float().cpu()

    def _eval_fn(v: FamilyView) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            return forward_herb_view_logits(model, tokenizer, v, device=device, max_seq_len=args.max_seq_len)

    val_before = evaluate_families(val_fams, _eval_fn, device=device)
    print(f"[invariance-o4] Before val={val_before}", flush=True)

    # Snapshot base CPU state_dict for optional WiSE-FT blends
    wise_alphas = [float(x.strip()) for x in args.wiseft_alphas.split(",") if x.strip()]
    base_sd_cpu = (
        {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if wise_alphas else None
    )

    backbone = model.backbone if hasattr(model, "backbone") else model.model
    if args.train_mode == "lora":
        wrapped = attach_decision_lora(backbone, rank=args.lora_rank, alpha=args.lora_alpha)
        print(f"[invariance-o4] Attached {len(wrapped)} DecisionLoRALinear layers (r={args.lora_rank})", flush=True)

    pgs, all_params = build_invariance_param_groups(
        model,
        train_mode=args.train_mode,
        train_head=args.train_head,
        unfreeze_top_k=args.unfreeze_top_k,
        lr_backbone=args.lr_backbone,
        lr_lora=args.lr_lora,
        lr_head=args.lr_head,
        weight_decay=args.weight_decay,
    )
    opt = torch.optim.AdamW(pgs)
    print(f"[invariance-o4] Trainable params={sum(p.numel() for p in all_params):,}", flush=True)

    ema: dict[str, float] = {}
    history: list[dict[str, Any]] = []
    model.train()

    for step in range(1, int(args.steps) + 1):
        mult = wsd_lr_multiplier(step - 1, int(args.steps), warmup_frac=0.06, stable_frac=0.64, cooldown_profile="cosine", min_lr_ratio=0.10)
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * mult
        opt.zero_grad(set_to_none=True)

        for _ in range(int(args.grad_accum)):
            fam = train_fams[rng.randrange(len(train_fams))]
            canon = fam.canonical_option_ids
            g_base = canon.index(fam.base_view.gold_id)
            p_o4_t = (
                align_prob_dict_to_tensor(fam.p_o4, canon, device=device)
                if (fam.p_o4 is not None and w_o4_kl > 0.0)
                else None
            )
            ref_b = ref_base_cache[fam.family_id].to(device=device) if fam.family_id in ref_base_cache else None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                inv_logits = [
                    align_logits_by_choice_ids(
                        forward_herb_view_logits(model, tokenizer, v, device=device, max_seq_len=args.max_seq_len),
                        v.option_ids,
                        canon,
                    )
                    for v in fam.invariant_views
                ]
                cf_logits = [
                    (
                        align_logits_by_choice_ids(
                            forward_herb_view_logits(model, tokenizer, cf, device=device, max_seq_len=args.max_seq_len),
                            cf.option_ids,
                            canon,
                        ),
                        canon.index(cf.gold_id),
                    )
                    for cf in fam.counterfactual_views
                    if set(cf.option_ids) == set(canon)
                ]
                ld = compute_family_total_loss(
                    inv_logits,
                    g_base,
                    p_o4_canonical=p_o4_t,
                    counterfactual_logits=cf_logits,
                    ref_base_logits=ref_b,
                    calibration_mode=arm.calibration_mode,
                    w_cal=arm.w_cal,
                    w_brier=w_brier,
                    is_score=(str(fam.kind).lower() == "score"),
                    w_rps=(0.5 if str(fam.kind).lower() == "score" else 0.0),
                    w_o4_kl=w_o4_kl,
                    o4_tau=o4_tau,
                    w_inv=w_inv,
                    inv_metric=inv_metric,
                    w_cf=w_cf,
                    cf_flip_margin=arm.cf_flip_margin,
                    cf_min_tv=arm.cf_min_tv,
                    w_ref_kl=w_ref_kl,
                )
            (ld["loss"] / float(args.grad_accum)).backward()
            for k in ("loss", "nll", "brier", "o4_kl", "inv", "cf", "ref_kl"):
                val_f = float(ld[k].item())
                ema[k] = 0.9 * ema.get(k, val_f) + 0.1 * val_f

        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()

        if step % int(args.eval_every) == 0 or step == int(args.steps):
            model.eval()
            val_m = evaluate_families(val_fams, _eval_fn, device=device)
            model.train()
            rec = {"step": step, "elapsed_s": round(time.time() - t0, 1), "losses": {k: round(v, 4) for k, v in sorted(ema.items())}, "val": val_m}
            history.append(rec)
            print(f"[invariance-o4] step {step}/{args.steps} losses={rec['losses']} val={val_m}", flush=True)

    model.eval()
    val_after = evaluate_families(val_fams, _eval_fn, device=device)

    # Export adapter and/or merged drop-in HF HerbForDecisions directory
    if args.train_mode == "lora":
        lora_sd = extract_decision_lora_state_dict(backbone)
        save_file(lora_sd, str(args.out_dir / "invariance_lora.safetensors"))
        if args.merge_lora_on_export:
            n_m = merge_decision_lora_inplace(backbone)
            print(f"[invariance-o4] Merged {n_m} LoRA layers into base backbone for 0ms serving export", flush=True)

    base_snap_dir = _resolve_base_snapshot_dir(args.model_path)

    export_dir = args.out_dir / "hf_export"
    export_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(export_dir))
    tokenizer.save_pretrained(str(export_dir))
    if base_snap_dir is not None and repack_herb_export_dir(export_dir, base_snap_dir):
        print(f"[invariance-o4] Repacked canonical Herb bundle -> {export_dir}", flush=True)

    # Optional WiSE-FT blends against base_sd_cpu
    wise_exports: dict[str, str] = {}
    if base_sd_cpu is not None:
        tuned_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        for alpha in wise_alphas:
            tag = f"wise_a{int(round(alpha * 100)):02d}"
            w_dir = args.out_dir / tag
            w_dir.mkdir(parents=True, exist_ok=True)
            blended = {}
            for k, tv in tuned_sd.items():
                if k in base_sd_cpu and tuple(base_sd_cpu[k].shape) == tuple(tv.shape) and tv.is_floating_point():
                    blended[k] = ((1.0 - alpha) * base_sd_cpu[k].float() + alpha * tv.float()).to(dtype=tv.dtype)
                else:
                    blended[k] = tv
            model.load_state_dict(blended, strict=False)
            model.save_pretrained(str(w_dir))
            tokenizer.save_pretrained(str(w_dir))
            if base_snap_dir is not None and repack_herb_export_dir(w_dir, base_snap_dir):
                print(f"[invariance-o4] Repacked canonical WiSE-FT bundle -> {w_dir}", flush=True)
            wise_exports[tag] = str(w_dir)

    report = {
        "schema_version": "herb_invariance_o4_distill_report_v1",
        "ablation_arm": arm.name,
        "train_mode": args.train_mode,
        "model_path": str(args.model_path),
        "pack_dir": str(args.pack_dir),
        "weights": {
            "w_cal": arm.w_cal,
            "w_brier": w_brier,
            "w_o4_kl": w_o4_kl,
            "o4_tau": o4_tau,
            "w_inv": w_inv,
            "inv_metric": inv_metric,
            "w_cf": w_cf,
            "w_ref_kl": w_ref_kl,
        },
        "val_before": val_before,
        "val_after": val_after,
        "export_dir": str(export_dir),
        "wiseft_exports": wise_exports,
        "history": history,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (args.out_dir / "invariance_o4_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[invariance-o4] DONE in {report['elapsed_s']}s -> {export_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
