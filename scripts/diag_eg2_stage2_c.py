#!/usr/bin/env python3
"""Stage 2.0c ($0/hr Spark Arm 2E Readout Ablation on Dense 20-Pos x 4-Length Grid).

Freezes Arm 4 (``full_unified_32k``) and Arm 2 (``full_unified``) trunks and evaluates
6 readout architectures over a dense, firewall-clean 20-position x >=3-example x 4-length
(``2K / 8K / 16K / 32K`` EG2 tokens) needle retrieval grid:
  1. ``all_layer_scalar_mix`` (stride-2 layers [1,3,5,...,23])
  2. ``global_layers_only`` (4 full-attention layers [5,11,17,23])
  3. ``final_layer_only`` (layer 23 only)
  4. ``learned_global_local_gating`` (dynamic sigmoid gate over global vs local streams)
  5. ``query_conditioned_layer_selection`` (question-conditioned softmax attention over layers)
  6. ``query_sandwich`` (``[Q]+[state]+[Q]`` input format, scored with scalar_mix & global_only)

Evaluates both Zero-Shot (existing head weights where structurally compatible) and
Frozen-Trunk Head-Only Probe (trained cleanly on disjoint multi-length training items),
plus per-length latency delta (``median_ms``) across 2K, 8K, 16K, and 32K.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from testforge.core.types import KIND_TO_TYPE_ID  # noqa: E402
from testforge.modeling.heads import HybridSetAttentionHead  # noqa: E402
from testforge.modeling.herb_embeddinggemma2 import (  # noqa: E402
    DEFAULT_EG2_MODEL_ID,
    load_eg2_checkpoint,
    move_model_inputs,
    ordered_option_pairs,
    prepare_eg2_decision_batch,
)
from testforge.modeling.portable_hybrid_sab_head import LayerScalarMix, RMSNormFP32  # noqa: E402
from testforge.training.losses import typed_proper_scoring_loss  # noqa: E402

GLOBAL_FULL_ATTN_LAYERS: tuple[int, ...] = (5, 11, 17, 23)
STRIDE2_LAYERS: tuple[int, ...] = (1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23)
LOCAL_STRIDE2_LAYERS: tuple[int, ...] = (1, 3, 7, 9, 13, 15, 19, 21)

_EVAL_FILLER = (
    "Regional telemetry ledger heartbeat verified checksum nominal throughput across cluster partitions with clean audit log. "
)
_TRAIN_FILLER = (
    "Freight container manifest checkpoint synced customs clearance seal integrity nominal telemetry route report. "
)


def _make_filler(n_units: int, *, split: str = "eval") -> str:
    sent = _EVAL_FILLER if split == "eval" else _TRAIN_FILLER
    prefix = "rec" if split == "eval" else "tr"
    return " ".join(f"[{prefix}-{i:04d}] {sent}" for i in range(max(1, int(n_units))))


def build_dense_needle_grid(
    processor: Any,
    *,
    lengths: Sequence[int] = (2048, 8192, 16384, 32768),
    num_positions: int = 20,
    examples_per_pos: int = 3,
    split: str = "eval",
    seed: int = 20261203,
) -> list[dict[str, Any]]:
    """Generate firewall-clean dense positional needle dataset across choice/noul/score."""
    rng = random.Random(seed)
    # Calibrate filler unit density against target processor tokenizer
    probe = _make_filler(40, split=split)
    probe_toks = len(processor(text=[probe], padding=False)["input_ids"][0])
    toks_per_unit = max(4.0, float(probe_toks) / 40.0)

    # Pre-generate long filler unit arrays and splice needle cleanly by exact unit index
    if split == "eval":
        positions = [round(0.02 + i * (0.95 / max(1, num_positions - 1)), 4) for i in range(num_positions)]
    else:
        positions = [round(0.05 + i * (0.90 / max(1, num_positions - 1)), 4) for i in range(num_positions)]

    hubs = [
        ("hub_alpha", "Alpha Gateway"),
        ("hub_beta", "Beta Relay"),
        ("hub_gamma", "Gamma Vault"),
        ("hub_delta", "Delta Core"),
    ]
    tiers = ["Tier 1 Minimal", "Tier 2 Standard", "Tier 3 Elevated", "Tier 4 Critical"]
    lanes = [
        ("rail_north", "Northern Rail"),
        ("rail_south", "Southern Rail"),
        ("sea_west", "Western Maritime"),
        ("air_east", "Eastern Airlift"),
    ]
    grades = ["Grade A Clear", "Grade B Review", "Grade C Hold", "Grade D Escalate"]

    items: list[dict[str, Any]] = []
    idx_counter = 0
    for target_len in lengths:
        # Target ~95% of budget so SentencePiece jitter never hits truncation
        usable_toks = max(128, int(int(target_len) * 0.94) - 140)
        n_units = max(4, int(round(usable_toks / toks_per_unit)))
        sent = _EVAL_FILLER if split == "eval" else _TRAIN_FILLER
        prefix = "rec" if split == "eval" else "tr"
        unit_strs = [f"[{prefix}-{u:04d}] {sent}" for u in range(n_units)]

        for p_idx, frac in enumerate(positions):
            insert_u = max(0, min(n_units, int(round(frac * n_units))))
            left_txt = " ".join(unit_strs[:insert_u])
            right_txt = " ".join(unit_strs[insert_u:])
            for ex_i in range(examples_per_pos):
                idx_counter += 1
                kind = ("choice", "noul", "score")[ex_i % 3]
                if split == "eval":
                    rec_id = f"REC-{idx_counter:05d}"
                    h_key, h_lbl = hubs[rng.randrange(len(hubs))]
                    passed = rng.random() < 0.5
                    t_idx = rng.randrange(len(tiers))
                    t_lbl = tiers[t_idx]
                    pass_phrase = "passed compliance inspection with zero waivers" if passed else "failed compliance inspection pending corrective audit"
                    needle = (
                        f"AUDIT RECORD [{rec_id}]: Compliance entry {rec_id} routed through {h_lbl} "
                        f"has {pass_phrase}; assigned severity tier is {t_lbl}."
                    )
                    if kind == "choice":
                        q = f"Which clearinghouse hub processed record {rec_id}?"
                        opts = dict(sorted(hubs))
                        gkey = h_key
                    elif kind == "noul":
                        q = f"Did compliance inspection for record {rec_id} pass with zero waivers?"
                        opts = {"false": "No / False", "true": "Yes / True"}
                        gkey = "true" if passed else "false"
                    else:
                        q = f"What audit severity tier was assigned to record {rec_id}?"
                        opts = {t: t for t in tiers}
                        gkey = t_lbl
                else:
                    rec_id = f"MFST-{idx_counter:05d}"
                    l_key, l_lbl = lanes[rng.randrange(len(lanes))]
                    cleared = rng.random() < 0.5
                    g_idx = rng.randrange(len(grades))
                    g_lbl = grades[g_idx]
                    clr_phrase = "cleared customs hold completely" if cleared else "remained under customs hold"
                    needle = (
                        f"FREIGHT MANIFEST [{rec_id}]: Manifest {rec_id} on dispatch lane {l_lbl} "
                        f"{clr_phrase}; priority grade assigned is {g_lbl}."
                    )
                    if kind == "choice":
                        q = f"Which dispatch lane handled freight manifest {rec_id}?"
                        opts = dict(sorted(lanes))
                        gkey = l_key
                    elif kind == "noul":
                        q = f"Has freight manifest {rec_id} cleared customs hold completely?"
                        opts = {"false": "No / False", "true": "Yes / True"}
                        gkey = "true" if cleared else "false"
                    else:
                        q = f"Rate the priority grade assigned to freight manifest {rec_id}."
                        opts = {g: g for g in grades}
                        gkey = g_lbl

                state = "\n\n".join([p for p in (left_txt, needle, right_txt) if p])
                pairs = ordered_option_pairs(opts, kind)
                opt_keys = [k for k, _ in pairs]
                target = [1.0 if k == gkey else 0.0 for k in opt_keys]
                items.append(
                    {
                        "id": f"{split}_{target_len}_{p_idx:02d}_{ex_i}",
                        "split": split,
                        "target_len": int(target_len),
                        "pos_idx": p_idx,
                        "pos_frac": float(frac),
                        "pos_bucket": "start" if frac < 0.25 else ("end" if frac > 0.75 else "middle"),
                        "state": state,
                        "question": q,
                        "options": dict(pairs),
                        "opt_keys": opt_keys,
                        "kind": kind,
                        "gold_key": gkey,
                        "target": target,
                    }
                )
    return items


def format_query_sandwich_item(item: Mapping[str, Any]) -> dict[str, Any]:
    """Build ``[Q]+[state]+[Q]`` sandwich copy keeping identical suffix readout spans."""
    pairs = ordered_option_pairs(item["options"], item["kind"])
    opt_lines = "\n".join(f"- {k}: {v or k}" for k, v in pairs)
    q_front = f"Question: {item['question']}\nOptions:\n{opt_lines}"
    new_item = dict(item)
    new_item["state"] = f"{q_front}\n\n{item['state']}"
    return new_item


@torch.inference_mode()
def extract_suffix_layer_cache(
    model: Any,
    processor: Any,
    items: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    sandwich: bool = False,
    extract_dtype: torch.dtype | None = None,
    storage_dtype: torch.dtype = torch.bfloat16,
) -> list[dict[str, Any]]:
    """Run frozen backbone ONCE per item and slice all hooked layers over Question+Options suffix."""
    model.eval()
    layers = model.backbone.language_model.layers
    n_layers = len(layers)
    cache: list[dict[str, Any]] = []
    ac_dtype = extract_dtype if extract_dtype is not None else (torch.bfloat16 if device.type == "cuda" else torch.float32)
    use_autocast = device.type == "cuda" and ac_dtype in (torch.bfloat16, torch.float16)

    t_ext = time.time()
    for idx_it, it in enumerate(items, start=1):
        req = format_query_sandwich_item(it) if sandwich else it
        max_len = max(512, int(req["target_len"]) + 256)
        batch = prepare_eg2_decision_batch(processor, [req], max_seq_len=max_len)
        dev_in = move_model_inputs(batch["model_inputs"], device)
        q_sp = batch["question_spans"][0]
        o_sps = batch["option_spans"][0]
        suf_start = min([q_sp[0]] + [s for s, _ in o_sps])
        suf_end = max([q_sp[1]] + [e for _, e in o_sps])

        captured: dict[int, torch.Tensor] = {}
        handles = []
        for li in range(n_layers):
            def _mk(idx: int):
                def _hk(_mod, _inp, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    captured[idx] = hs[:, suf_start:suf_end, :].detach()
                return _hk
            handles.append(layers[li].register_forward_hook(_mk(li)))

        try:
            with torch.autocast(device_type=device.type, dtype=ac_dtype, enabled=use_autocast):
                _ = model.backbone(**dev_in, output_hidden_states=False, return_dict=True)
        finally:
            for h in handles:
                h.remove()

        # Stack [N_layers, L_suf, H] on CPU in requested storage_dtype (default bfloat16, ~1.4 MB/item)
        stacked = torch.stack([captured[li][0] for li in range(n_layers)], dim=0).cpu().to(storage_dtype)
        q_rel = (int(q_sp[0] - suf_start), int(q_sp[1] - suf_start))
        o_rel = [(int(s - suf_start), int(e - suf_start)) for s, e in o_sps]
        cache.append(
            {
                "id": it["id"],
                "target_len": int(it["target_len"]),
                "actual_tokens": int(dev_in["input_ids"].shape[1]),
                "pos_idx": int(it["pos_idx"]),
                "pos_frac": float(it["pos_frac"]),
                "pos_bucket": it["pos_bucket"],
                "kind": it["kind"],
                "q_type": int(KIND_TO_TYPE_ID.get(it["kind"], 0)),
                "opt_keys": list(it["opt_keys"]),
                "gold_key": it["gold_key"],
                "target": list(it["target"]),
                "layers_hs": stacked,
                "q_span": q_rel,
                "o_spans": o_rel,
            }
        )
        if len(items) >= 40 and (idx_it % 48 == 0 or idx_it == len(items)):
            print(f"  [extract {'sand' if sandwich else 'norm'}] {idx_it}/{len(items)} ({time.time() - t_ext:.1f}s)", flush=True)
    return cache


class ReadoutProbeWrapper(nn.Module):
    """Unified FP32 readout wrapper supporting all 6 Stage 2.0c layer-routing strategies."""

    def __init__(
        self,
        arch_name: str,
        *,
        hidden_size: int = 512,
        num_layers: int = 24,
        base_head: HybridSetAttentionHead | None = None,
    ) -> None:
        super().__init__()
        self.arch_name = arch_name
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        # Keep only layers present (tiny configs may have 6 layers vs 24 in production)
        self.stride2_idx = [i for i in range(1, self.num_layers, 2)]
        if (self.num_layers - 1) not in self.stride2_idx:
            self.stride2_idx.append(self.num_layers - 1)
        self.global_idx = [i for i in GLOBAL_FULL_ATTN_LAYERS if i < self.num_layers]
        if not self.global_idx:
            self.global_idx = [self.num_layers - 1]
        self.local_idx = [i for i in self.stride2_idx if i not in set(self.global_idx)]
        if not self.local_idx:
            self.local_idx = [0]

        if base_head is not None:
            head_copy = copy.deepcopy(base_head).float()
        else:
            head_copy = HybridSetAttentionHead(
                hidden_size=self.hidden_size,
                num_layers=self.num_layers,
                width=384,
                sab_heads=6,
                sab_ffn=768,
                scalar_mix_stride=2,
            ).float()
        self.base_head = head_copy

        if arch_name in ("all_layer_scalar_mix", "query_sandwich"):
            self.mode = "scalar_mix"
        elif arch_name in ("global_layers_only", "query_sandwich_global_only"):
            self.mode = "global_only"
            self.global_mix = LayerScalarMix(self.num_layers, self.hidden_size, layer_indices=self.global_idx).float()
            self._init_mix_from_base(self.global_mix, self.global_idx)
        elif arch_name == "final_layer_only":
            self.mode = "final_only"
            self.final_norm = RMSNormFP32(self.hidden_size).float()
            self.final_gamma = nn.Parameter(torch.ones(1, dtype=torch.float32))
            if self.base_head.scalar_mix is not None and (self.num_layers - 1) in self.base_head.scalar_mix.selected_indices:
                pos = self.base_head.scalar_mix.selected_indices.index(self.num_layers - 1)
                self.final_norm.load_state_dict(self.base_head.scalar_mix.norms[pos].state_dict())
                with torch.no_grad():
                    self.final_gamma.copy_(self.base_head.scalar_mix.gamma.view(-1)[:1])
        elif arch_name == "learned_global_local_gating":
            self.mode = "gl_gate"
            self.global_mix = LayerScalarMix(self.num_layers, self.hidden_size, layer_indices=self.global_idx).float()
            self.local_mix = LayerScalarMix(self.num_layers, self.hidden_size, layer_indices=self.local_idx).float()
            self._init_mix_from_base(self.global_mix, self.global_idx)
            self._init_mix_from_base(self.local_mix, self.local_idx)
            self.gate_mlp = nn.Sequential(
                nn.Linear(self.hidden_size * 4, self.hidden_size // 2),
                nn.GELU(),
                nn.Linear(self.hidden_size // 2, 1),
            ).float()
        elif arch_name == "query_conditioned_layer_selection":
            self.mode = "q_layer_attn"
            n_sel = len(self.stride2_idx)
            self.sel_norms = nn.ModuleList([RMSNormFP32(self.hidden_size).float() for _ in range(n_sel)])
            self.sel_gamma = nn.Parameter(torch.ones(1, dtype=torch.float32))
            base_logits = torch.linspace(-2.5, 2.5, n_sel, dtype=torch.float32)
            if self.base_head.scalar_mix is not None:
                sm = self.base_head.scalar_mix
                for i, li in enumerate(self.stride2_idx):
                    if li in sm.selected_indices:
                        j = sm.selected_indices.index(li)
                        self.sel_norms[i].load_state_dict(sm.norms[j].state_dict())
                        base_logits[i] = sm.layer_logits.detach().view(-1)[j]
                with torch.no_grad():
                    self.sel_gamma.copy_(sm.gamma.view(-1)[:1])
            self.base_layer_logits = nn.Parameter(base_logits)
            self.query_router = nn.Linear(self.hidden_size, n_sel, bias=True).float()
            nn.init.zeros_(self.query_router.weight)
            nn.init.zeros_(self.query_router.bias)
        else:
            raise ValueError(f"Unknown readout arch_name={arch_name!r}")

    def _init_mix_from_base(self, dst_mix: LayerScalarMix, target_indices: Sequence[int]) -> None:
        sm = self.base_head.scalar_mix
        if sm is None:
            return
        with torch.no_grad():
            dst_mix.gamma.copy_(sm.gamma.view(-1)[:1])
            for i, li in enumerate(target_indices):
                if li in sm.selected_indices:
                    j = sm.selected_indices.index(li)
                    dst_mix.norms[i].load_state_dict(sm.norms[j].state_dict())
                    dst_mix.layer_logits.view(-1)[i].copy_(sm.layer_logits.view(-1)[j])

    def forward_cached_item(self, item: Mapping[str, Any], device: torch.device) -> tuple[torch.Tensor, dict[str, float]]:
        """Score one cached suffix item returning `(logits[K], diagnostics_dict)`."""
        hs_all = item["layers_hs"].to(device=device, dtype=torch.float32)  # [N_layers, L_suf, H]
        layer_map = {li: hs_all[li].unsqueeze(0) for li in range(int(hs_all.shape[0]))}
        q_sp = item["q_span"]
        o_sps = item["o_spans"]
        qt = torch.tensor([item["q_type"]], dtype=torch.long, device=device)
        diag: dict[str, float] = {}

        if self.mode == "scalar_mix":
            if self.base_head.scalar_mix is not None:
                mixed = self.base_head.scalar_mix(layer_map, q_types=qt if self.base_head.per_type_scalar_mix else None)[0]
            else:
                mixed = hs_all[-1]
        elif self.mode == "global_only":
            mixed = self.global_mix(layer_map)[0]
        elif self.mode == "final_only":
            mixed = self.final_norm(hs_all[-1]) * self.final_gamma
        elif self.mode == "gl_gate":
            hg = self.global_mix(layer_map)[0]
            hl = self.local_mix(layer_map)[0]
            qs, qe = max(0, q_sp[0]), max(q_sp[0] + 1, q_sp[1])
            qg = hg[qs:qe].mean(dim=0, keepdim=True).expand_as(hg)
            ql = hl[qs:qe].mean(dim=0, keepdim=True).expand_as(hl)
            gate = torch.sigmoid(self.gate_mlp(torch.cat([hg, hl, qg, ql], dim=-1)))
            mixed = gate * hg + (1.0 - gate) * hl
            diag["gate_global_mean"] = float(gate.mean().detach().item())
        elif self.mode == "q_layer_attn":
            final_normed = self.sel_norms[-1](hs_all[self.stride2_idx[-1]])
            q_vec = self.base_head.span_pool.pool_spans(final_normed, [q_sp], role="question")[0]
            logits_l = self.base_layer_logits + self.query_router(q_vec)
            weights = F.softmax(logits_l, dim=0)
            mixed = sum(weights[i] * self.sel_norms[i](hs_all[li]) for i, li in enumerate(self.stride2_idx)) * self.sel_gamma
            gset = set(self.global_idx)
            diag["global_weight_sum"] = float(sum(weights[i].detach().item() for i, li in enumerate(self.stride2_idx) if li in gset))
        else:
            raise RuntimeError(self.mode)

        qv = self.base_head.span_pool.pool_spans(mixed, [q_sp], role="question")  # [1, H]
        ov = self.base_head.span_pool.pool_spans(mixed, o_sps, role="option").unsqueeze(0)  # [1, K, H]
        k = len(o_sps)
        omask = torch.ones((1, k), dtype=torch.bool, device=device)
        qnum = torch.tensor([k], dtype=torch.long, device=device)
        logits = self.base_head.score_pooled(qv, ov, omask, qt, qnum)[0]
        return logits, diag


def wilson_ci_95(hits: int, n: int, z: float = 1.959963984540054) -> list[float]:
    """Exact 95% Wilson binomial confidence interval ``[lo, hi]``."""
    if n <= 0:
        return [0.0, 1.0]
    p = float(hits) / float(n)
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


@torch.inference_mode()
def evaluate_readout_cache(
    probe: ReadoutProbeWrapper,
    eval_cache: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
) -> dict[str, Any]:
    probe.eval()
    by_len_pos: dict[int, dict[int, list[int]]] = {}
    by_len_bucket: dict[int, dict[str, list[int]]] = {}
    by_len_kind: dict[int, dict[str, list[int]]] = {}
    by_len_all: dict[int, list[int]] = {}
    by_len_diag: dict[int, dict[str, list[float]]] = {}
    actual_lens: dict[int, list[int]] = {}

    for it in eval_cache:
        logits, diag = probe.forward_cached_item(it, device)
        probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()
        pred_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
        gold_idx = int(it["target"].index(max(it["target"])))
        ok = int(pred_idx == gold_idx)
        tl = int(it["target_len"])
        by_len_all.setdefault(tl, []).append(ok)
        by_len_pos.setdefault(tl, {}).setdefault(int(it["pos_idx"]), []).append(ok)
        by_len_bucket.setdefault(tl, {}).setdefault(str(it["pos_bucket"]), []).append(ok)
        by_len_kind.setdefault(tl, {}).setdefault(str(it["kind"]), []).append(ok)
        actual_lens.setdefault(tl, []).append(int(it["actual_tokens"]))
        for dk, dv in diag.items():
            by_len_diag.setdefault(tl, {}).setdefault(dk, []).append(dv)

    summary_by_len: dict[str, Any] = {}
    for tl in sorted(by_len_all.keys()):
        hits_tl = sum(by_len_all[tl])
        n_tl = len(by_len_all[tl])
        pos_curve = [round(sum(by_len_pos[tl][p]) / len(by_len_pos[tl][p]), 4) for p in sorted(by_len_pos[tl].keys())]
        summary_by_len[str(tl)] = {
            "hits": hits_tl,
            "n": n_tl,
            "mean_actual_tokens": round(sum(actual_lens[tl]) / len(actual_lens[tl]), 1),
            "acc": round(hits_tl / n_tl, 4),
            "acc_ci95": wilson_ci_95(hits_tl, n_tl),
            "by_bucket": {bk: round(sum(vs) / len(vs), 4) for bk, vs in by_len_bucket[tl].items()},
            "by_bucket_ci95": {bk: wilson_ci_95(sum(vs), len(vs)) for bk, vs in by_len_bucket[tl].items()},
            "by_kind": {kd: round(sum(vs) / len(vs), 4) for kd, vs in by_len_kind[tl].items()},
            "pos_curve_20": pos_curve,
            "routing_stats": {dk: round(sum(vs) / len(vs), 4) for dk, vs in by_len_diag.get(tl, {}).items()},
        }
    all_hits = [h for vs in by_len_all.values() for h in vs]
    total_hits = sum(all_hits)
    total_n = len(all_hits)
    return {
        "overall_hits": total_hits,
        "overall_n": total_n,
        "overall_acc": round(total_hits / max(1, total_n), 4),
        "overall_acc_ci95": wilson_ci_95(total_hits, total_n),
        "by_length": summary_by_len,
    }


def train_readout_probe(
    probe: ReadoutProbeWrapper,
    train_cache: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    steps: int = 160,
    batch_size: int = 8,
    lr: float = 5e-4,
    seed: int = 20261203,
) -> float:
    """Lightweight head-only probe optimization on disjoint cached training sequences."""
    probe.to(device).train()
    opt = torch.optim.AdamW([p for p in probe.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    n = len(train_cache)
    last_loss = 0.0
    for _step in range(steps):
        opt.zero_grad(set_to_none=True)
        batch_losses: list[torch.Tensor] = []
        for _ in range(min(batch_size, n)):
            it = train_cache[rng.randrange(n)]
            logits, _ = probe.forward_cached_item(it, device)
            k = len(it["target"])
            tgt = torch.tensor(it["target"], dtype=torch.float32, device=device).unsqueeze(0)
            qt = torch.tensor([it["q_type"]], dtype=torch.long, device=device)
            om = torch.ones((1, k), dtype=torch.bool, device=device)
            qn = torch.tensor([k], dtype=torch.long, device=device)
            loss, _ = typed_proper_scoring_loss(logits.unsqueeze(0), tgt, om, qt, qn, w_rps=0.5, w_brier=0.5)
            batch_losses.append(loss)
        tot = torch.stack(batch_losses).mean()
        tot.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        opt.step()
        last_loss = float(tot.detach().item())
    return round(last_loss, 4)


@torch.inference_mode()
def benchmark_readout_latencies(
    model: Any,
    processor: Any,
    probes: Mapping[str, ReadoutProbeWrapper],
    *,
    device: torch.device,
    seq_lengths: Sequence[int] = (2048, 8192, 16384, 32768),
    reps: int = 3,
) -> dict[str, Any]:
    """Measure end-to-end frozen-trunk + readout latency delta across sequence lengths."""
    model.eval()
    n_layers = len(model.backbone.language_model.layers)
    out: dict[str, Any] = {}
    for sl in seq_lengths:
        sample = build_dense_needle_grid(processor, lengths=[sl], num_positions=1, examples_per_pos=1, split="eval", seed=99)[0]
        batch_norm = prepare_eg2_decision_batch(processor, [sample], max_seq_len=sl)
        batch_sand = prepare_eg2_decision_batch(processor, [format_query_sandwich_item(sample)], max_seq_len=sl)

        def _time_bb(b):
            dev_in = move_model_inputs(b["model_inputs"], device)
            captured = {}
            handles = []
            for li in range(n_layers):
                def _mk(idx):
                    def _hk(_m, _i, o):
                        captured[idx] = o[0] if isinstance(o, tuple) else o
                    return _hk
                handles.append(model.backbone.language_model.layers[li].register_forward_hook(_mk(li)))
            ts = []
            try:
                for r in range(reps + 1):
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        _ = model.backbone(**dev_in, output_hidden_states=False, return_dict=True)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    if r > 0:
                        ts.append((time.perf_counter() - t0) * 1000.0)
            finally:
                for h in handles:
                    h.remove()
            return round(float(statistics.median(ts)), 2), int(dev_in["input_ids"].shape[1])

        bb_ms, tok_n = _time_bb(batch_norm)
        sw_ms, tok_s = _time_bb(batch_sand)

        # Measure tiny head forward delta on cached slice
        cache_item = extract_suffix_layer_cache(model, processor, [sample], device=device, sandwich=False)[0]
        head_ms: dict[str, float] = {}
        for pname, pr in probes.items():
            pr.to(device).eval()
            ht = []
            for r in range(11):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                _, _ = pr.forward_cached_item(cache_item, device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                if r > 0:
                    ht.append((time.perf_counter() - t0) * 1000.0)
            head_ms[pname] = round(float(statistics.median(ht)), 3)

        out[str(sl)] = {
            "norm_tokens": tok_n,
            "sandwich_tokens": tok_s,
            "backbone_norm_ms": bb_ms,
            "backbone_sandwich_ms": sw_ms,
            "sandwich_overhead_ms": round(sw_ms - bb_ms, 2),
            "head_ms": head_ms,
        }
    return out


def run_2c_for_trunk(
    arm_name: str,
    model: Any,
    processor: Any,
    eval_items: Sequence[Mapping[str, Any]],
    train_items: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    probe_steps: int = 160,
    bench_lengths: Sequence[int] = (2048, 8192, 16384, 32768),
) -> dict[str, Any]:
    t0 = time.time()
    n_layers = int(model.config.num_hidden_layers)
    h_dim = int(model.config.text_hidden_size)

    print(f"[2.0c:{arm_name}] Extracting normal eval={len(eval_items)} + train={len(train_items)}...", flush=True)
    eval_norm = extract_suffix_layer_cache(model, processor, eval_items, device=device, sandwich=False)
    train_norm = extract_suffix_layer_cache(model, processor, train_items, device=device, sandwich=False)

    print(f"[2.0c:{arm_name}] Extracting query_sandwich eval={len(eval_items)} + train={len(train_items)}...", flush=True)
    eval_sand = extract_suffix_layer_cache(model, processor, eval_items, device=device, sandwich=True)
    train_sand = extract_suffix_layer_cache(model, processor, train_items, device=device, sandwich=True)

    # Also record checkpoint's existing scalar_mix weights for transparency
    learned_mix_weights = {}
    if model.head.scalar_mix is not None:
        sm = model.head.scalar_mix
        w = F.softmax(sm.layer_logits.detach().float().cpu().view(-1), dim=-1).tolist()
        learned_mix_weights = {str(li): round(float(wv), 4) for li, wv in zip(sm.selected_indices, w)}

    readout_specs = [
        ("1_all_layer_scalar_mix", "all_layer_scalar_mix", False, True),
        ("2_global_layers_only", "global_layers_only", False, True),
        ("3_final_layer_only", "final_layer_only", False, True),
        ("4_learned_global_local_gating", "learned_global_local_gating", False, False),
        ("5_query_conditioned_layer_selection", "query_conditioned_layer_selection", False, False),
        ("6_query_sandwich", "all_layer_scalar_mix", True, True),
        ("6b_query_sandwich_global_only", "global_layers_only", True, True),
        ("6c_query_sandwich_final_only", "final_layer_only", True, True),
    ]

    results: dict[str, Any] = {}
    probes_for_lat: dict[str, ReadoutProbeWrapper] = {}
    for rname, arch_arg, is_sand, has_zs in readout_specs:
        ev_c = eval_sand if is_sand else eval_norm
        tr_c = train_sand if is_sand else train_norm

        probe_zs = ReadoutProbeWrapper(arch_arg, hidden_size=h_dim, num_layers=n_layers, base_head=model.head).to(device)
        entry: dict[str, Any] = {"arch": arch_arg, "prompt_format": "query_sandwich" if is_sand else "normal"}
        if has_zs:
            entry["zero_shot"] = evaluate_readout_cache(probe_zs, ev_c, device=device)

        probe_ft = copy.deepcopy(probe_zs)
        tr_loss = train_readout_probe(probe_ft, tr_c, device=device, steps=probe_steps)
        entry["head_probe_loss"] = tr_loss
        entry["head_probe"] = evaluate_readout_cache(probe_ft, ev_c, device=device)
        results[rname] = entry
        if not is_sand:
            probes_for_lat[rname] = probe_ft
        print(
            f"[2.0c:{arm_name}] {rname}: zs={entry.get('zero_shot', {}).get('overall_acc')} "
            f"probe={entry['head_probe']['overall_acc']} (CI95={entry['head_probe']['overall_acc_ci95']}) by_len="
            + str({k: v["acc"] for k, v in entry["head_probe"]["by_length"].items()}),
            flush=True,
        )

    lat = benchmark_readout_latencies(model, processor, probes_for_lat, device=device, seq_lengths=bench_lengths)

    # Strictly orthogonal decomposition: Factor A (layer selection on fixed normal prompt) vs Factor B (prompt sandwich paired delta)
    factor_a = {}
    for rn in (
        "1_all_layer_scalar_mix",
        "2_global_layers_only",
        "3_final_layer_only",
        "4_learned_global_local_gating",
        "5_query_conditioned_layer_selection",
    ):
        hp = results[rn]["head_probe"]
        factor_a[rn] = {
            "overall_acc": hp["overall_acc"],
            "overall_acc_ci95": hp["overall_acc_ci95"],
            "by_length_acc": {k: {"acc": v["acc"], "ci95": v["acc_ci95"]} for k, v in hp["by_length"].items()},
        }

    factor_b_pairs = [
        ("all_layer_scalar_mix", "1_all_layer_scalar_mix", "6_query_sandwich"),
        ("global_layers_only", "2_global_layers_only", "6b_query_sandwich_global_only"),
        ("final_layer_only", "3_final_layer_only", "6c_query_sandwich_final_only"),
    ]
    factor_b = {}
    for arch_label, norm_key, sand_key in factor_b_pairs:
        hn = results[norm_key]["head_probe"]
        hs = results[sand_key]["head_probe"]
        delta_by_len = {}
        for tl in hn["by_length"]:
            if tl in hs["by_length"]:
                delta_by_len[tl] = {
                    "normal_acc": hn["by_length"][tl]["acc"],
                    "sandwich_acc": hs["by_length"][tl]["acc"],
                    "delta_pp": round(100.0 * (hs["by_length"][tl]["acc"] - hn["by_length"][tl]["acc"]), 2),
                }
        factor_b[arch_label] = {
            "normal_overall": hn["overall_acc"],
            "normal_ci95": hn["overall_acc_ci95"],
            "sandwich_overall": hs["overall_acc"],
            "sandwich_ci95": hs["overall_acc_ci95"],
            "overall_delta_pp": round(100.0 * (hs["overall_acc"] - hn["overall_acc"]), 2),
            "by_length": delta_by_len,
        }

    return {
        "arm": arm_name,
        "elapsed_sec": round(time.time() - t0, 2),
        "checkpoint_scalar_mix_weights": learned_mix_weights,
        "orthogonal_factors": {
            "factor_a_layer_selection_normal_prompt": factor_a,
            "factor_b_prompt_format_sandwich_2x2": factor_b,
        },
        "readouts": results,
        "latency_ms": lat,
    }


def _run_synthetic_smoke() -> dict[str, Any]:
    from train_embeddinggemma2_omni import _SyntheticMultimodalProcessor, _build_tiny_eg2_config
    from testforge.modeling.herb_embeddinggemma2 import HerbEmbeddingGemma2, HerbEmbeddingGemma2Config

    torch.manual_seed(11)
    hf_cfg = _build_tiny_eg2_config()
    bb = __import__("transformers.models.embedding_gemma2.modeling_embedding_gemma2", fromlist=["EmbeddingGemma2Model"]).EmbeddingGemma2Model(hf_cfg)
    proc = _SyntheticMultimodalProcessor(hf_cfg)
    cfg = HerbEmbeddingGemma2Config.from_backbone_config(hf_cfg, head_width=32, sab_heads=2, sab_ffn=64, box_head_dim=32, scalar_mix_stride=2)
    m = HerbEmbeddingGemma2(bb, cfg)
    ev = build_dense_needle_grid(proc, lengths=(128, 256), num_positions=4, examples_per_pos=3, split="eval", seed=1)
    tr = build_dense_needle_grid(proc, lengths=(128, 256), num_positions=2, examples_per_pos=3, split="train", seed=2)
    res = run_2c_for_trunk("tiny_smoke", m, proc, ev, tr, device=torch.device("cpu"), probe_steps=8, bench_lengths=(128, 256))
    return {"n_eval": len(ev), "n_train": len(tr), "readouts": list(res["readouts"].keys())}


def _format_markdown(res: Mapping[str, Any]) -> str:
    lines = ["# EG2 Stage 2.0c Frozen Readout Ablation Report (Dense 20-Pos x 2K-32K Grid)\n"]
    for arm_name, blk in res.get("arms", {}).items():
        lines.append(f"## Frozen Trunk: `{arm_name}` (`{blk['elapsed_sec']}s`)")
        lines.append(f"- Checkpoint `LayerScalarMix` weights: `{blk['checkpoint_scalar_mix_weights']}`\n")
        lines.append("### Factor A: Layer Selection / Routing (Fixed Normal Prompt Format)")
        lines.append("| Readout | Zero-Shot All | Probe All [95% Wilson CI] | 2K (S/M/E) | 8K (S/M/E) | 16K (S/M/E) | 32K (S/M/E) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for rname, rval in blk["readouts"].items():
            if rval.get("prompt_format") == "query_sandwich":
                continue
            zs = rval.get("zero_shot", {}).get("overall_acc", "-")
            pr = rval["head_probe"]
            ci = pr.get("overall_acc_ci95", [0.0, 1.0])
            cols = []
            for tl in ("2048", "8192", "16384", "32768"):
                lb = pr["by_length"].get(tl)
                if not lb:
                    cols.append("-")
                else:
                    bk = lb["by_bucket"]
                    lci = lb.get("acc_ci95", [0.0, 1.0])
                    cols.append(f"{lb['acc']:.3f} [{lci[0]:.2f},{lci[1]:.2f}] ({bk.get('start',0):.2f}/{bk.get('middle',0):.2f}/{bk.get('end',0):.2f})")
            lines.append(f"| `{rname}` | {zs} | **{pr['overall_acc']:.4f}** [{ci[0]:.3f},{ci[1]:.3f}] | " + " | ".join(cols) + " |")
        fb = blk.get("orthogonal_factors", {}).get("factor_b_prompt_format_sandwich_2x2", {})
        if fb:
            lines.append("\n### Factor B: Orthogonal Query-Sandwich (`[Q]+[state]+[Q]`) Paired Effect")
            lines.append("| Base Layer Readout | Normal Overall [CI95] | Sandwich Overall [CI95] | Delta (pp) | 2K / 8K / 16K / 32K Delta (pp) |")
            lines.append("| :--- | :---: | :---: | :---: | :---: |")
            for arch_lbl, fv in fb.items():
                dl = " / ".join(f"{fv['by_length'][tl]['delta_pp']:+.1f}" for tl in ("2048", "8192", "16384", "32768") if tl in fv["by_length"])
                nci = fv["normal_ci95"]
                sci = fv["sandwich_ci95"]
                lines.append(
                    f"| `{arch_lbl}` | {fv['normal_overall']:.4f} [{nci[0]:.3f},{nci[1]:.3f}] | "
                    f"{fv['sandwich_overall']:.4f} [{sci[0]:.3f},{sci[1]:.3f}] | **{fv['overall_delta_pp']:+.2f}pp** | {dl} |"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Stage 2.0c EG2 Dense 20-Pos x 2K-32K Readout Ablation ($0/hr)")
    p.add_argument("--smoke-synthetic", action="store_true")
    p.add_argument("--bucket-root", type=Path, default=Path("~/bucket/research/embeddinggemma2_omni_v1").expanduser())
    p.add_argument("--arms", type=str, default="full_unified_32k,full_unified")
    p.add_argument("--out-dir", type=Path, default=Path("~/bucket/research/embeddinggemma2_omni_v2_diag").expanduser())
    p.add_argument("--fallback-backbone", type=str, default=DEFAULT_EG2_MODEL_ID)
    p.add_argument("--lengths", type=str, default="2048,8192,16384,32768")
    p.add_argument("--num-eval-positions", type=int, default=20)
    p.add_argument("--examples-per-pos", type=int, default=3)
    p.add_argument("--num-train-positions", type=int, default=8)
    p.add_argument("--probe-steps", type=int, default=160)
    p.add_argument("--seed", type=int, default=20261203)
    args = p.parse_args(argv)

    if args.smoke_synthetic:
        print(json.dumps(_run_synthetic_smoke(), indent=2))
        return 0

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    arm_list = [x.strip() for x in args.arms.split(",") if x.strip()]

    eval_items = None
    train_items = None
    out: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "grid_spec": {
            "lengths": lengths,
            "num_eval_positions": int(args.num_eval_positions),
            "examples_per_pos": int(args.examples_per_pos),
            "num_train_positions": int(args.num_train_positions),
            "probe_steps": int(args.probe_steps),
        },
        "arms": {},
    }

    for arm_name in arm_list:
        ckpt_dir = Path(args.bucket_root).expanduser() / arm_name / "checkpoint"
        model, proc = load_eg2_checkpoint(ckpt_dir, fallback_backbone_path=args.fallback_backbone, dtype=torch.bfloat16, device=dev)
        if eval_items is None:
            eval_items = build_dense_needle_grid(
                proc,
                lengths=lengths,
                num_positions=int(args.num_eval_positions),
                examples_per_pos=int(args.examples_per_pos),
                split="eval",
                seed=int(args.seed),
            )
            train_items = build_dense_needle_grid(
                proc,
                lengths=lengths,
                num_positions=int(args.num_train_positions),
                examples_per_pos=3,
                split="train",
                seed=int(args.seed) + 77,
            )
        out["arms"][arm_name] = run_2c_for_trunk(
            arm_name,
            model,
            proc,
            eval_items,
            train_items,
            device=dev,
            probe_steps=int(args.probe_steps),
            bench_lengths=lengths,
        )
        (out_dir / f"stage2_c_{arm_name}.json").write_text(json.dumps(out["arms"][arm_name], indent=2) + "\n", encoding="utf-8")
        (out_dir / "stage2_c_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        (out_dir / "stage2_c_summary.md").write_text(_format_markdown(out), encoding="utf-8")
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    (out_dir / "stage2_c_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (out_dir / "stage2_c_summary.md").write_text(_format_markdown(out), encoding="utf-8")
    print(f"[stage2_c] DONE -> {out_dir / 'stage2_c_results.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
