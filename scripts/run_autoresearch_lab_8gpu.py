#!/usr/bin/env python3
"""8-GPU Autoresearch Experiment Runner (LwF + Layer-Freeze + TIES-DSBM + rep-8k).

Designed for controlled multi-round ML research on 8x RTX PRO 6000 GPUs:
  - Builds a complete 140,178-row SixGramFirewall (Suite 0.3 + split + rep-8k).
  - Streams a clean, stratified 32,000-row replay buffer from Stage-2 Parquet.
  - Round 1: 8-arm mechanistic ablation (control vs LwF vs Polyak vs layer-freeze
    vs switch_dual_t vs fresh_distilled mix) + TIES-DSBM merges -> rep-8k screen ->
    Full Official DI 0.3 (suite-0.3) + sealed test audit + benchmark delta diagnosis.
  - Round 2+: Reads full-suite deltas, targets weak/dropping areas with parallel
    `gpt-6.2-sol` synthesis (`Suite 0.3` firewalled -> `JevSliceAnswerer` -> Herb KL
    filter), sweeps tuned LwF/DSBM configs, screens on `rep-8k`, audits on full `suite-0.3`.
  - Round 3+: Supports `--extra-donor-dirs` cross-round TIES-DSBM / WiSE stacking.
"""

from __future__ import annotations

import argparse
import collections
import gc
import gzip
import json
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# Load ~/.config/testforge/secrets.env without logging values
_SEC_PATH = Path("~/.config/testforge/secrets.env").expanduser()
if _SEC_PATH.is_file():
    for _line in _SEC_PATH.read_text(encoding="utf-8").splitlines():
        if "=" in _line and not _line.strip().startswith("#"):
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip("\"'"))

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from testforge.data.firewall import SixGramFirewall
from testforge.eval.representative_subset import stage_proxy_eval_dir
from testforge.flywheel.active_mining import (
    ActiveMiningConfig,
    _json_safe_row,
    build_deficit_proposer_briefs,
    classify_domain_topic,
    is_clean_teacher_label,
    mine_clean_hard_slices,
)
from testforge.flywheel.autoresearch_data import (
    DataSlice,
    EvalItem,
    EvalSplit,
    JevFailureTriager,
    JevSliceAnswerer,
    JsonDiskCache,
    OpenAIRealtimeResponsesProposer,
    WarmInProcessHerbBackend,
    _parse_row_to_eval_items,
    build_eval_firewall,
    build_family_stratified_split,
    evaluate_predictions,
    load_eval_items,
    paired_family_bootstrap,
    rank_and_filter_slices_with_herb,
    to_slice_candidates,
)
from testforge.training.dsbm_tournament import dsbm_merge, passes_full_di03_gate
from testforge.training.lwf_lab import LwFTrainConfig, ties_dsbm_merge, train_lwf_arm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_autoresearch_8gpu import _export_eval_items_jsonl  # noqa: E402
from run_autoresearch_daemon_8gpu import (  # noqa: E402
    _atomic_replace_dir,
    _atomic_write_json,
    _parse_di03_index,
    _run_di03_eval_clean,
)


def _round1_arm_specs(seed: int) -> list[dict[str, Any]]:
    return [
        {
            "name": "arm0_control_v2",
            "include_fresh": False,
            "cfg": LwFTrainConfig(
                max_steps=140, batch_size=16, grad_accum=1, max_seq_len=1024,
                encoder_lr=5.0e-6, head_lr=3.5e-5, llrd=0.72, slice_upsample_ratio=0.30,
                distill_mode="temp_kl", alpha_kd=0.78, tau=1.6, beta_lwf=0.0,
                freeze_below_layer=None, ema_mode="edm2", seed=seed + 101,
            ).to_dict(),
        },
        {
            "name": "arm1_lwf35_bs64",
            "include_fresh": False,
            "cfg": LwFTrainConfig(
                max_steps=250, batch_size=16, grad_accum=4, max_seq_len=1024,
                encoder_lr=5.0e-6, head_lr=3.5e-5, llrd=0.72, slice_upsample_ratio=0.30,
                distill_mode="temp_kl", alpha_kd=0.78, tau=1.6, beta_lwf=0.35, tau_lwf=2.0,
                freeze_below_layer=None, ema_mode="edm2", seed=seed + 102,
            ).to_dict(),
        },
        {
            "name": "arm2_lwf60_bs64",
            "include_fresh": False,
            "cfg": LwFTrainConfig(
                max_steps=300, batch_size=16, grad_accum=4, max_seq_len=1024,
                encoder_lr=6.0e-6, head_lr=4.0e-5, llrd=0.72, slice_upsample_ratio=0.32,
                distill_mode="temp_kl", alpha_kd=0.78, tau=1.6, beta_lwf=0.60, tau_lwf=2.0,
                freeze_below_layer=None, ema_mode="edm2", seed=seed + 103,
            ).to_dict(),
        },
        {
            "name": "arm3_lwf50_lowlr_s400",
            "include_fresh": False,
            "cfg": LwFTrainConfig(
                max_steps=400, batch_size=16, grad_accum=4, max_seq_len=1024,
                encoder_lr=3.5e-6, head_lr=2.5e-5, llrd=0.75, slice_upsample_ratio=0.28,
                distill_mode="temp_kl", alpha_kd=0.78, tau=1.6, beta_lwf=0.50, tau_lwf=2.0,
                freeze_below_layer=None, ema_mode="edm2", seed=seed + 104,
            ).to_dict(),
        },
        {
            "name": "arm4_lwf40_freeze16",
            "include_fresh": False,
            "cfg": LwFTrainConfig(
                max_steps=300, batch_size=16, grad_accum=4, max_seq_len=1024,
                encoder_lr=8.0e-6, head_lr=4.5e-5, llrd=0.80, slice_upsample_ratio=0.30,
                distill_mode="temp_kl", alpha_kd=0.78, tau=1.6, beta_lwf=0.40, tau_lwf=2.0,
                freeze_below_layer=16, ema_mode="polyak", polyak_decay=0.992, seed=seed + 105,
            ).to_dict(),
        },
        {
            "name": "arm5_lwf45_switchdualt_2k",
            "include_fresh": False,
            "cfg": LwFTrainConfig(
                max_steps=250, batch_size=8, grad_accum=8, max_seq_len=2048,
                encoder_lr=5.0e-6, head_lr=3.5e-5, llrd=0.72, slice_upsample_ratio=0.30,
                distill_mode="switch_dual_t", alpha_kd=0.70, tau=2.0, beta_lwf=0.45, tau_lwf=2.0,
                freeze_below_layer=None, ema_mode="polyak", polyak_decay=0.992, seed=seed + 106,
            ).to_dict(),
        },
        {
            "name": "arm6_lwf45_polyak",
            "include_fresh": False,
            "cfg": LwFTrainConfig(
                max_steps=300, batch_size=16, grad_accum=4, max_seq_len=1024,
                encoder_lr=5.0e-6, head_lr=3.5e-5, llrd=0.72, slice_upsample_ratio=0.30,
                distill_mode="temp_kl", alpha_kd=0.78, tau=1.6, beta_lwf=0.45, tau_lwf=2.0,
                freeze_below_layer=None, ema_mode="polyak", polyak_decay=0.992, seed=seed + 107,
            ).to_dict(),
        },
        {
            "name": "arm7_lwf45_freshmix_switch",
            "include_fresh": True,
            "cfg": LwFTrainConfig(
                max_steps=350, batch_size=16, grad_accum=4, max_seq_len=1024,
                encoder_lr=4.5e-6, head_lr=3.2e-5, llrd=0.74, slice_upsample_ratio=0.32,
                distill_mode="switch_dual_t", alpha_kd=0.70, tau=2.0, beta_lwf=0.45, tau_lwf=2.0,
                freeze_below_layer=None, ema_mode="polyak", polyak_decay=0.992, seed=seed + 108,
            ).to_dict(),
        },
    ]


def _round2_arm_specs(
    seed: int,
    *,
    win_distill: str = "switch_dual_t",
    win_ema: str = "polyak",
    use_fresh: bool = True,
) -> list[dict[str, Any]]:
    a_kd = 0.70 if win_distill == "switch_dual_t" else 0.78
    tau = 2.0 if win_distill == "switch_dual_t" else 1.6
    return [
        {
            "name": "r2_pure_lwf10_s240_all",
            "subset": "all",
            "include_fresh": use_fresh,
            "cfg": LwFTrainConfig(
                max_steps=240, batch_size=16, grad_accum=4, max_seq_len=1536,
                encoder_lr=4.5e-6, head_lr=3.0e-5, llrd=0.74, slice_upsample_ratio=0.22,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=1.0, tau_lwf=2.0,
                replay_kd_weight=0.0, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 201,
            ).to_dict(),
        },
        {
            "name": "r2_pure_lwf20_s280_all",
            "subset": "all",
            "include_fresh": use_fresh,
            "cfg": LwFTrainConfig(
                max_steps=280, batch_size=16, grad_accum=4, max_seq_len=1536,
                encoder_lr=4.0e-6, head_lr=2.6e-5, llrd=0.76, slice_upsample_ratio=0.22,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=2.0, tau_lwf=2.0,
                replay_kd_weight=0.0, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 202,
            ).to_dict(),
        },
        {
            "name": "r2_pure_lwf15_freeze14_s260",
            "subset": "all",
            "include_fresh": use_fresh,
            "cfg": LwFTrainConfig(
                max_steps=260, batch_size=16, grad_accum=4, max_seq_len=1536,
                encoder_lr=5.0e-6, head_lr=3.4e-5, llrd=0.78, slice_upsample_ratio=0.22,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=1.5, tau_lwf=2.0,
                replay_kd_weight=0.0, freeze_below_layer=14, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 203,
            ).to_dict(),
        },
        {
            "name": "r2_pure_lwf15_longctx_2048",
            "subset": "all",
            "include_fresh": use_fresh,
            "cfg": LwFTrainConfig(
                max_steps=220, batch_size=8, grad_accum=8, max_seq_len=2048,
                encoder_lr=4.2e-6, head_lr=2.8e-5, llrd=0.74, slice_upsample_ratio=0.22,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=1.5, tau_lwf=2.0,
                replay_kd_weight=0.0, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 204,
            ).to_dict(),
        },
        {
            "name": "r2_pure_lwf15_know_arts",
            "subset": "arts_know",
            "include_fresh": use_fresh,
            "cfg": LwFTrainConfig(
                max_steps=240, batch_size=16, grad_accum=4, max_seq_len=1280,
                encoder_lr=4.2e-6, head_lr=2.8e-5, llrd=0.74, slice_upsample_ratio=0.24,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=1.5, tau_lwf=2.0,
                replay_kd_weight=0.0, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 205,
            ).to_dict(),
        },
        {
            "name": "r2_pure_lwf15_lang_nli",
            "subset": "lang_nli",
            "include_fresh": use_fresh,
            "cfg": LwFTrainConfig(
                max_steps=240, batch_size=16, grad_accum=4, max_seq_len=1280,
                encoder_lr=4.2e-6, head_lr=2.8e-5, llrd=0.74, slice_upsample_ratio=0.24,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=1.5, tau_lwf=2.0,
                replay_kd_weight=0.0, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 206,
            ).to_dict(),
        },
        {
            "name": "r2_soft_rep20_lwf15_freeze16",
            "subset": "all",
            "include_fresh": False,
            "cfg": LwFTrainConfig(
                max_steps=240, batch_size=16, grad_accum=4, max_seq_len=1536,
                encoder_lr=4.5e-6, head_lr=3.0e-5, llrd=0.76, slice_upsample_ratio=0.20,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=1.5, tau_lwf=2.0,
                replay_kd_weight=0.20, freeze_below_layer=16, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 207,
            ).to_dict(),
        },
        {
            "name": "r2_ctrl_rep100_freeze16_nofresh",
            "subset": "all",
            "include_fresh": False,
            "cfg": LwFTrainConfig(
                max_steps=220, batch_size=16, grad_accum=4, max_seq_len=1536,
                encoder_lr=4.5e-6, head_lr=3.0e-5, llrd=0.76, slice_upsample_ratio=0.18,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=0.60, tau_lwf=2.0,
                replay_kd_weight=1.0, freeze_below_layer=16, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 208,
            ).to_dict(),
        },
    ]


def _round3_arm_specs(
    seed: int,
    *,
    win_distill: str = "switch_dual_t",
    win_ema: str = "polyak",
    use_fresh: bool = True,
) -> list[dict[str, Any]]:
    """Round 3 focuses on 2048-ctx + upper-layer freeze (>=16) + strong Pure-LwF (beta 1.5..3.5)."""
    a_kd = 0.70 if win_distill == "switch_dual_t" else 0.78
    tau = 2.0 if win_distill == "switch_dual_t" else 1.6
    return [
        {
            "name": "r3_p2048_f16_lwf20_all",
            "subset": "all",
            "include_fresh": use_fresh,
            "cfg": LwFTrainConfig(
                max_steps=240, batch_size=8, grad_accum=8, max_seq_len=2048,
                encoder_lr=4.5e-6, head_lr=3.0e-5, llrd=0.76, slice_upsample_ratio=0.20,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=2.0, tau_lwf=2.0,
                replay_kd_weight=0.0, freeze_below_layer=16, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 301,
            ).to_dict(),
        },
        {
            "name": "r3_p2048_f16_lwf30_nofresh",
            "subset": "all",
            "include_fresh": False,
            "cfg": LwFTrainConfig(
                max_steps=260, batch_size=8, grad_accum=8, max_seq_len=2048,
                encoder_lr=4.8e-6, head_lr=3.2e-5, llrd=0.76, slice_upsample_ratio=0.22,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=3.0, tau_lwf=2.0,
                replay_kd_weight=0.0, freeze_below_layer=16, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 302,
            ).to_dict(),
        },
        {
            "name": "r3_p2048_f18_lwf18_all",
            "subset": "all",
            "include_fresh": use_fresh,
            "cfg": LwFTrainConfig(
                max_steps=260, batch_size=8, grad_accum=8, max_seq_len=2048,
                encoder_lr=5.2e-6, head_lr=3.4e-5, llrd=0.78, slice_upsample_ratio=0.22,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=1.8, tau_lwf=2.0,
                replay_kd_weight=0.0, freeze_below_layer=18, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 303,
            ).to_dict(),
        },
        {
            "name": "r3_p2048_f14_lwf25_lang",
            "subset": "lang_nli",
            "include_fresh": use_fresh,
            "cfg": LwFTrainConfig(
                max_steps=240, batch_size=8, grad_accum=8, max_seq_len=2048,
                encoder_lr=4.2e-6, head_lr=2.8e-5, llrd=0.76, slice_upsample_ratio=0.22,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=2.5, tau_lwf=2.0,
                replay_kd_weight=0.0, freeze_below_layer=14, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 304,
            ).to_dict(),
        },
        {
            "name": "r3_p2048_f16_lwf25_know",
            "subset": "arts_know",
            "include_fresh": use_fresh,
            "cfg": LwFTrainConfig(
                max_steps=240, batch_size=8, grad_accum=8, max_seq_len=2048,
                encoder_lr=4.4e-6, head_lr=2.8e-5, llrd=0.76, slice_upsample_ratio=0.22,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=2.5, tau_lwf=2.0,
                replay_kd_weight=0.0, freeze_below_layer=16, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 305,
            ).to_dict(),
        },
        {
            "name": "r3_p2048_f16_lwf35_tight",
            "subset": "all",
            "include_fresh": use_fresh,
            "cfg": LwFTrainConfig(
                max_steps=300, batch_size=8, grad_accum=8, max_seq_len=2048,
                encoder_lr=3.8e-6, head_lr=2.4e-5, llrd=0.76, slice_upsample_ratio=0.20,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=3.5, tau_lwf=2.0,
                replay_kd_weight=0.0, freeze_below_layer=16, ema_mode=win_ema, polyak_decay=0.994, seed=seed + 306,
            ).to_dict(),
        },
        {
            "name": "r3_p2048_f16_jev_only",
            "subset": "jev_only",
            "include_fresh": False,
            "cfg": LwFTrainConfig(
                max_steps=220, batch_size=8, grad_accum=8, max_seq_len=2048,
                encoder_lr=4.2e-6, head_lr=2.8e-5, llrd=0.76, slice_upsample_ratio=0.22,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=2.0, tau_lwf=2.0,
                replay_kd_weight=0.0, freeze_below_layer=16, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 307,
            ).to_dict(),
        },
        {
            "name": "r3_p2048_unfrozen_lwf25",
            "subset": "all",
            "include_fresh": use_fresh,
            "cfg": LwFTrainConfig(
                max_steps=240, batch_size=8, grad_accum=8, max_seq_len=2048,
                encoder_lr=3.8e-6, head_lr=2.6e-5, llrd=0.74, slice_upsample_ratio=0.20,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=2.5, tau_lwf=2.0,
                replay_kd_weight=0.0, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 308,
            ).to_dict(),
        },
    ]


def _round4_arm_specs(
    seed: int,
    *,
    win_distill: str = "switch_dual_t",
    win_ema: str = "polyak",
    use_fresh: bool = True,
) -> list[dict[str, Any]]:
    """Round 4: native `flat` masks + `flex_attention` + 4k..32k context + Pure Trust-Region LwF."""
    a_kd = 0.70 if win_distill == "switch_dual_t" else 0.78
    tau = 2.0 if win_distill == "switch_dual_t" else 1.6
    return [
        {
            "name": "r4_flat_4k_lwf15_all",
            "subset": "all",
            "include_fresh": use_fresh,
            "cfg": LwFTrainConfig(
                max_steps=220, batch_size=16, grad_accum=4, max_seq_len=4096, max_tokens_per_batch=16384,
                gradient_checkpointing=False, encoder_lr=4.5e-6, head_lr=3.0e-5, llrd=0.74, slice_upsample_ratio=0.22,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=1.5, tau_lwf=2.0,
                replay_kd_weight=0.0, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 401,
            ).to_dict(),
        },
        {
            "name": "r4_flat_8k_lwf15_all",
            "subset": "all",
            "include_fresh": use_fresh,
            "cfg": LwFTrainConfig(
                max_steps=220, batch_size=12, grad_accum=4, max_seq_len=8192, max_tokens_per_batch=16384,
                gradient_checkpointing=False, encoder_lr=4.5e-6, head_lr=3.0e-5, llrd=0.74, slice_upsample_ratio=0.22,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=1.5, tau_lwf=2.0,
                replay_kd_weight=0.0, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 402,
            ).to_dict(),
        },
        {
            "name": "r4_flat_16k_lwf15_all",
            "subset": "all",
            "include_fresh": use_fresh,
            "cfg": LwFTrainConfig(
                max_steps=220, batch_size=12, grad_accum=4, max_seq_len=16384, max_tokens_per_batch=24576,
                gradient_checkpointing=False, encoder_lr=4.2e-6, head_lr=2.8e-5, llrd=0.74, slice_upsample_ratio=0.22,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=1.5, tau_lwf=2.0,
                replay_kd_weight=0.0, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 403,
            ).to_dict(),
        },
        {
            "name": "r4_flat_32k_lwf15_all",
            "subset": "all",
            "include_fresh": use_fresh,
            "cfg": LwFTrainConfig(
                max_steps=220, batch_size=12, grad_accum=4, max_seq_len=32768, max_tokens_per_batch=32768,
                gradient_checkpointing=False, encoder_lr=4.2e-6, head_lr=2.8e-5, llrd=0.74, slice_upsample_ratio=0.22,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=1.5, tau_lwf=2.0,
                replay_kd_weight=0.0, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 404,
            ).to_dict(),
        },
        {
            "name": "r4_flat_16k_f12_lwf20",
            "subset": "all",
            "include_fresh": use_fresh,
            "cfg": LwFTrainConfig(
                max_steps=240, batch_size=12, grad_accum=4, max_seq_len=16384, max_tokens_per_batch=24576,
                gradient_checkpointing=False, encoder_lr=4.5e-6, head_lr=3.0e-5, llrd=0.76, slice_upsample_ratio=0.22,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=2.0, tau_lwf=2.0,
                replay_kd_weight=0.0, freeze_below_layer=12, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 405,
            ).to_dict(),
        },
        {
            "name": "r4_flat_16k_f16_lwf20",
            "subset": "all",
            "include_fresh": use_fresh,
            "cfg": LwFTrainConfig(
                max_steps=240, batch_size=12, grad_accum=4, max_seq_len=16384, max_tokens_per_batch=24576,
                gradient_checkpointing=False, encoder_lr=4.8e-6, head_lr=3.2e-5, llrd=0.76, slice_upsample_ratio=0.22,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=2.0, tau_lwf=2.0,
                replay_kd_weight=0.0, freeze_below_layer=16, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 406,
            ).to_dict(),
        },
        {
            "name": "r4_flat_32k_softrep15_lwf20",
            "subset": "all",
            "include_fresh": use_fresh,
            "cfg": LwFTrainConfig(
                max_steps=220, batch_size=12, grad_accum=4, max_seq_len=32768, max_tokens_per_batch=32768,
                gradient_checkpointing=False, encoder_lr=4.0e-6, head_lr=2.6e-5, llrd=0.74, slice_upsample_ratio=0.22,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=2.0, tau_lwf=2.0,
                replay_kd_weight=0.15, ema_mode=win_ema, polyak_decay=0.992, seed=seed + 407,
            ).to_dict(),
        },
        {
            "name": "r4_flat_16k_lowlr_lwf25",
            "subset": "all",
            "include_fresh": use_fresh,
            "cfg": LwFTrainConfig(
                max_steps=260, batch_size=12, grad_accum=4, max_seq_len=16384, max_tokens_per_batch=24576,
                gradient_checkpointing=False, encoder_lr=3.2e-6, head_lr=2.2e-5, llrd=0.76, slice_upsample_ratio=0.20,
                distill_mode=win_distill, alpha_kd=a_kd, tau=tau, beta_lwf=2.5, tau_lwf=2.0,
                replay_kd_weight=0.0, ema_mode=win_ema, polyak_decay=0.993, seed=seed + 408,
            ).to_dict(),
        },
    ]


def _build_full_di03_firewall(
    split: EvalSplit,
    suite_dir: Path,
    eval_dir: Path,
    kit_dir: Path,
    extra_paths: list[Path],
) -> tuple[SixGramFirewall, int]:
    t0 = time.perf_counter()
    if str(kit_dir) not in sys.path:
        sys.path.insert(0, str(kit_dir))
    from decision_index.suite.io import Suite

    fw = build_eval_firewall(split)
    extra = 0
    seen_ids: set[str] = set()
    suite = Suite(suite_dir, "0.3")
    for r in suite.rows(apply_exclusions=True):
        rid = str((r.get("_evaluation") or {}).get("run_id") or r.get("id") or "")
        if rid and rid in seen_ids:
            continue
        if rid:
            seen_ids.add(rid)
        st = r.get("state")
        if st is not None:
            s = st if isinstance(st, str) else json.dumps(st, ensure_ascii=False, sort_keys=True)
            fw.add_protected(s)
            extra += 1

    for p in [eval_dir / "fixed-1k.jsonl.gz", *extra_paths]:
        if not p.is_file():
            continue
        opener = gzip.open if p.name.endswith(".gz") else open
        with opener(p, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                obj = json.loads(line)
                st = obj.get("state")
                if st is not None:
                    s = st if isinstance(st, str) else json.dumps(st, ensure_ascii=False, sort_keys=True)
                    fw.add_protected(s)
                    extra += 1
    print(f"[lab] Full DI 0.3 SixGramFirewall indexed +{extra:,} states in {time.perf_counter() - t0:.1f}s", flush=True)
    return fw, extra


POSITIVE_OPT3_FAMILIES: frozenset[str] = frozenset(
    {
        "opt3_stem_10way",
        "opt3_music_chords",
        "opt3_color_pref",
        "opt3_rhyme_meter",
        "opt3_gpt62_habermas",
        "opt3_gpt62_bright",
        "opt3_gpt62_gpqa",
        "opt3_gpt62_musr",
        "opt3_gpt62_newyorker",
        "opt3_gpt62_nli4ct",
        "opt3_gpt62_humicroedit",
    }
)


EXCLUDED_EVAL_SOURCE_NAMES: frozenset[str] = frozenset(
    {
        "isarcasm",
        "isarcasm/intended",
        "cfcolor",
        "contractnli",
        "contract-nli/contractnli_a/seg",
        "contract-nli/contractnli_b/full",
        "acos_real",
        "nli4ct_semeval2024",
    }
)

PROTECTED_LONGCTX_FAMILIES: frozenset[str] = frozenset(
    {
        "wave6a_longctx_api",
        "v46_legal_contract_nli",
        "v46_retrieval_evidence_routing",
        "w57_synth_long_policy",
        "v44_fin_legal",
        "w57_sarcasm",
        "sarcasm_binary",
        "sarcasm_pair",
        "v41_sarcasm_irony",
        "opt3_color_pref",
        "perceptual_color_v37",
        "v43_arts_color",
        "wave8_acos_v8",
        "v41_clinical_nli4ct",
        "v40_humor_editorial",
        "v44_arts_poetry_criticism",
        "v46_science_stem_hard",
        "v41_causal_cladder",
        "v47_tools_api_code_intent",
        "apibank_train_s2",
        "toolret_train",
    }
)


def _build_stratified_clean_replay(
    src_parquet: Path,
    out_parquet: Path,
    firewall: SixGramFirewall,
    *,
    target_rows: int = 40000,
    max_per_source: int = 1400,
    max_chars: int = 140000,
    longctx_min_chars: int = 5000,
    longctx_reserve: int = 6000,
    extra_src_parquets: tuple[Path, ...] = (),
    seed: int = 42,
) -> Path:
    if out_parquet.is_file():
        return out_parquet
    t0 = time.perf_counter()
    src_paths = [p for p in [src_parquet, *extra_src_parquets] if p.is_file()]
    rng = random.Random(seed)
    source_counts: collections.Counter[str] = collections.Counter()
    longctx_rows: list[dict[str, Any]] = []
    general_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    scanned = 0
    dropped_fw = 0
    dropped_noisy = 0

    for p_path in src_paths:
        pf = pq.ParquetFile(str(p_path))
        available = set(pf.schema_arrow.names)
        cols = [
            c
            for c in ["id", "source_family", "source", "workflow", "state", "questions", "gold", "teacher_probs", "teacher_logits"]
            if c in available
        ]
        rg_indices = list(range(pf.num_row_groups))
        rng.shuffle(rg_indices)
        for rg_idx in rg_indices:
            if len(longctx_rows) >= longctx_reserve and len(longctx_rows) + len(general_rows) >= target_rows:
                break
            rows = pf.read_row_group(rg_idx, columns=cols).to_pylist()
            rng.shuffle(rows)
            for r in rows:
                scanned += 1
                fam = str(r.get("source_family") or "").strip().lower()
                src_raw = str(r.get("source") or r.get("workflow") or "unknown").strip()
                if fam in EXCLUDED_EVAL_SOURCE_NAMES or src_raw.lower() in EXCLUDED_EVAL_SOURCE_NAMES:
                    continue
                rid = str(r.get("id") or "")
                if rid and rid in seen_ids:
                    continue
                st = r.get("state")
                st_s = st if isinstance(st, str) else json.dumps(st, ensure_ascii=False, sort_keys=True)
                st_len = len(st_s)
                if st_len > max_chars:
                    continue
                is_long = st_len >= longctx_min_chars
                need_long = len(longctx_rows) < longctx_reserve
                need_gen = len(longctx_rows) + len(general_rows) < target_rows
                if not ((is_long and need_long) or need_gen):
                    continue
                src_cap = max_per_source if fam in PROTECTED_LONGCTX_FAMILIES else max(250, max_per_source // 2)
                if not is_long and source_counts[src_raw] >= src_cap:
                    continue
                leaked, _reason = firewall.check_contaminated(st_s, dedup_train=False)
                if leaked:
                    dropped_fw += 1
                    continue
                parsed_r, _q = _parse_row_to_eval_items(r, row_idx=scanned, source_name=src_raw)
                if not parsed_r:
                    dropped_noisy += 1
                    continue
                probs = parsed_r[0].gold_probs
                ok, _why = is_clean_teacher_label(probs, min_confidence=0.68, max_entropy=0.90, max_entropy_ratio=0.92)
                if not ok:
                    dropped_noisy += 1
                    continue
                if rid:
                    seen_ids.add(rid)
                source_counts[src_raw] += 1
                if is_long and need_long:
                    longctx_rows.append(r)
                elif need_gen:
                    general_rows.append(r)
                if len(longctx_rows) >= longctx_reserve and len(longctx_rows) + len(general_rows) >= target_rows:
                    break

    keep_gen = max(0, target_rows - len(longctx_rows))
    kept_rows = longctx_rows + general_rows[:keep_gen]
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(kept_rows), str(out_parquet), compression="zstd")
    print(
        f"[lab] built stratified clean replay {out_parquet} ({len(kept_rows):,} rows, "
        f"longctx={len(longctx_rows):,}, sources={len(source_counts)}, scanned={scanned:,}, "
        f"fw_drop={dropped_fw:,}, noisy_drop={dropped_noisy:,}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return out_parquet


def _mine_clean_longctx_rows(
    src_parquets: tuple[Path, ...],
    firewall: SixGramFirewall,
    scorer: WarmInProcessHerbBackend,
    parent_ref: str,
    *,
    max_rows: int = 360,
    min_chars: int = 5000,
    max_chars: int = 140000,
    seed: int = 0,
) -> list[DataSlice]:
    """Mines clean firewalled long-context rows (5k-140k chars, up to 32k tok) scored with parent Herb."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    cands: list[tuple[dict[str, Any], EvalItem]] = []
    seen_ids: set[str] = set()
    for p_path in src_parquets:
        if not p_path.is_file():
            continue
        pf = pq.ParquetFile(str(p_path))
        available = set(pf.schema_arrow.names)
        cols = [
            c
            for c in ["id", "source_family", "source", "workflow", "state", "questions", "gold", "teacher_probs", "teacher_logits"]
            if c in available
        ]
        rg_indices = list(range(pf.num_row_groups))
        rng.shuffle(rg_indices)
        for rg_idx in rg_indices:
            if len(cands) >= max_rows * 4:
                break
            rows = pf.read_row_group(rg_idx, columns=cols).to_pylist()
            rng.shuffle(rows)
            for idx, r in enumerate(rows):
                fam = str(r.get("source_family") or "").strip().lower()
                src = str(r.get("source") or r.get("workflow") or "longctx").strip()
                if fam in EXCLUDED_EVAL_SOURCE_NAMES or src.lower() in EXCLUDED_EVAL_SOURCE_NAMES:
                    continue
                rid = str(r.get("id") or "")
                if rid and rid in seen_ids:
                    continue
                st = r.get("state")
                st_s = st if isinstance(st, str) else json.dumps(st, ensure_ascii=False, sort_keys=True)
                if len(st_s) < min_chars or len(st_s) > max_chars:
                    continue
                leaked, _ = firewall.check_contaminated(st_s, dedup_train=False)
                if leaked:
                    continue
                parsed, _ = _parse_row_to_eval_items(r, row_idx=idx, source_name=src, topic_override=classify_domain_topic(src))
                if not parsed:
                    continue
                ok, _ = is_clean_teacher_label(parsed[0].gold_probs, min_confidence=0.68, max_entropy=0.90, max_entropy_ratio=0.92)
                if not ok:
                    continue
                if rid:
                    seen_ids.add(rid)
                cands.append((_json_safe_row(r), parsed[0]))
                if len(cands) >= max_rows * 4:
                    break

    if not cands:
        return []
    import math as _math

    scored: list[tuple[float, dict[str, Any]]] = []
    # Score 1 item at a time to avoid dense O(L^2) eval mask memory across mixed 32k items
    for cr, it in cands:
        try:
            pred = scorer.score([it], model_ref=parent_ref)[it.item_id]
        except Exception:
            continue
        kl = sum(
            g * _math.log(max(1e-8, g) / max(1e-8, p))
            for g, p in zip(it.gold_probs, pred)
            if g > 1e-8
        )
        if 0.08 <= kl <= 2.50:
            scored.append((kl, cr))

    scored.sort(key=lambda x: -x[0])
    picked = [r for _kl, r in scored[:max_rows]]
    mean_kl = sum(kl for kl, _ in scored[:max_rows]) / max(1, len(picked))
    print(
        f"[lab] mined {len(picked)}/{len(cands)} clean long-ctx (5k-140k ch) rows "
        f"(mean_kl={mean_kl:.3f}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    if not picked:
        return []
    return [
        DataSlice(
            slice_id="firewalled_longctx_mined",
            name="longctx_mined",
            topic="general",
            rationale="Firewalled long-context (5k-140k char) high-KL examples for up-to-32k attention transfer.",
            rows=picked,
            stats={"mean_kl": round(mean_kl, 4)},
        )
    ]


def _load_clean_fresh_rows(
    fresh_pq: Path,
    firewall: SixGramFirewall,
    *,
    max_rows: int = 1500,
    max_per_source: int = 250,
    seed: int = 0,
) -> list[dict[str, Any]]:
    if not fresh_pq.is_file():
        return []
    pf = pq.ParquetFile(str(fresh_pq))
    available = set(pf.schema_arrow.names)
    cols = [
        c
        for c in ["id", "source_family", "source", "workflow", "state", "questions", "gold", "teacher_probs", "teacher_logits"]
        if c in available
    ]
    if not {"state", "questions", "gold"}.issubset(cols):
        return []
    rng = random.Random(seed)
    source_counts: collections.Counter[str] = collections.Counter()
    out: list[dict[str, Any]] = []
    for rb in pf.iter_batches(batch_size=2048, columns=cols):
        rows = rb.to_pylist()
        rng.shuffle(rows)
        for idx, r in enumerate(rows):
            fam = str(r.get("source_family") or "").strip()
            if fam and fam not in POSITIVE_OPT3_FAMILIES:
                continue
            src = str(fam or r.get("source") or r.get("workflow") or "fresh")
            if fam.lower() in EXCLUDED_EVAL_SOURCE_NAMES or src.lower() in EXCLUDED_EVAL_SOURCE_NAMES:
                continue
            if source_counts[src] >= max_per_source:
                continue
            st = r.get("state")
            st_s = st if isinstance(st, str) else json.dumps(st, ensure_ascii=False, sort_keys=True)
            if len(st_s) > 120000:
                continue
            leaked, _ = firewall.check_contaminated(st_s, dedup_train=False)
            if leaked:
                continue
            parsed, _ = _parse_row_to_eval_items(r, row_idx=idx, source_name=src, topic_override=classify_domain_topic(src))
            if not parsed:
                continue
            ok, _ = is_clean_teacher_label(parsed[0].gold_probs, min_confidence=0.72, max_entropy=0.75, max_entropy_ratio=0.88)
            if not ok:
                continue
            cr = _json_safe_row(r)
            cr["id"] = str(r.get("id") or f"fresh_{idx}_{len(out)}")
            if not cr.get("source_family"):
                cr["source_family"] = src
            if not cr.get("source"):
                cr["source"] = src
            if not cr.get("workflow"):
                cr["workflow"] = classify_domain_topic(src)
            out.append(cr)
            source_counts[src] += 1
            if len(out) >= max_rows:
                return out
    return out


def _propose_targeted_jev_slices(
    *,
    wave_idx: int,
    synth_rounds: int,
    proposer_model: str,
    proposer_workers: int,
    area_scores: dict[str, float] | None,
    triage_brief: str,
    strategy_guidance: str,
    firewall: SixGramFirewall,
    scorer: WarmInProcessHerbBackend,
    parent_ref: str,
    cache: JsonDiskCache,
) -> list[DataSlice]:
    jev_slices: list[DataSlice] = []
    service_tier = "ultrafast" if "sol" in proposer_model else None
    reasoning_effort = "low" if "sol" in proposer_model else "none"

    with JevSliceAnswerer(model="jev-latest", cache=cache, enable_quality_gate=True) as answerer:
        for r_idx in range(int(synth_rounds)):
            briefs = build_deficit_proposer_briefs(
                area_scores=area_scores,
                triage_brief=triage_brief,
                strategy_guidance=strategy_guidance,
                max_workers=int(proposer_workers),
                wave_idx=wave_idx,
                round_idx=r_idx,
                episodes_per_slice=10,
            )

            def _run_one(b: Any) -> dict[str, Any] | None:
                try:
                    prop = OpenAIRealtimeResponsesProposer(
                        model=proposer_model,
                        service_tier=service_tier,
                        reasoning_effort=reasoning_effort,
                        text_verbosity="low",
                        store=False,
                        use_delta_turns=False,
                        max_output_tokens=7500,
                        cache=cache,
                    )
                    with prop:
                        return prop.propose(b.prompt, call_idx=wave_idx * 1000 + r_idx * 100 + b.worker_idx, max_actions=1)
                except Exception:
                    return None

            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=int(proposer_workers)) as pool:
                outs = list(pool.map(_run_one, briefs))
            actions = [a for res in outs if res is not None for a in list(res.get("actions") or [])[:1]]
            cands, _ = to_slice_candidates(actions, jev_slices, f"lab_w{wave_idx}_r{r_idx}")
            with ThreadPoolExecutor(max_workers=min(len(cands), 8) or 1) as cpool:
                jres = list(cpool.map(lambda c: answerer.answer_candidate(c, firewall), cands))
            valid = [ds for ds, _st in jres if ds is not None]
            try:
                kept, pf = rank_and_filter_slices_with_herb(valid, scorer, parent_ref, min_mean_kl=0.02, min_row_kl=0.01)
            except ValueError:
                kept, pf = [], {"mean_kl": 0.0}
            jev_slices.extend(kept)
            print(
                f"[lab w{wave_idx}] synth r{r_idx}: +{sum(len(s.rows) for s in kept)} Jev rows "
                f"(mean_kl={pf.get('mean_kl', 0.0):.3f}) in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
    return jev_slices


def _run_worker_arm(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    arm_idx = int(args.worker_arm)
    round_dir = Path(args.round_dir)
    payload = json.loads((round_dir / "round_payload.json").read_text(encoding="utf-8"))
    spec = payload["arms"][arm_idx]
    arm_dir = round_dir / f"arm_{arm_idx}_{spec['name']}"
    ckpt_dir = arm_dir / "ckpt"
    arm_dir.mkdir(parents=True, exist_ok=True)

    cfg = LwFTrainConfig(**spec["cfg"])
    subset = str(spec.get("subset", "all"))
    base_rows = list(payload["domain_rows"].get(subset) or payload["base_target_rows"])
    target_rows = list(base_rows)
    if spec.get("include_fresh"):
        target_rows.extend(payload.get("fresh_rows") or [])
    if len(target_rows) < 20:
        target_rows = list(payload["base_target_rows"])

    replay_tbl = pq.read_table(payload["replay_parquet"])
    replay_rows = replay_tbl.to_pylist()

    train_stats = train_lwf_arm(
        payload["parent_ckpt"],
        target_rows,
        replay_rows,
        cfg,
        ckpt_dir,
        attn_implementation="auto",
    )

    check_items, _ = load_eval_items(round_dir / "check_split.jsonl", seed=0)
    scorer = WarmInProcessHerbBackend(
        base_backbone=str(ckpt_dir), batch_size=8, eval_max_seq_len=32768, attention_mode="flat", seed=cfg.seed
    )
    with scorer:
        preds = scorer.score(check_items, model_ref=str(ckpt_dir))
        met = evaluate_predictions(check_items, preds)

    res = {
        "arm_idx": arm_idx,
        "name": spec["name"],
        "spec": spec,
        "ckpt_dir": str(ckpt_dir),
        "train_stats": train_stats,
        "check_overall": met["overall"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (arm_dir / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    ov = met["overall"]
    print(
        f"[lab-arm {arm_idx} {spec['name']:26s}] tgt={train_stats['target_pretok']}(x{train_stats['target_mult']}) "
        f"attn={train_stats.get('batch_attn_mode','?')}/{train_stats.get('attn_impl','?')} "
        f"maxL={train_stats.get('max_train_seq_len_seen',0)} "
        f"kd={train_stats['mean_kd_loss']:.4f} lwf={train_stats['mean_lwf_loss']:.4f} | "
        f"check acc={ov['accuracy']:.4f} nll={ov['soft_nll']:.4f} ece={ov['ece']:.4f} ({res['elapsed_s']:.1f}s)",
        flush=True,
    )


def _compute_benchmark_deltas(base_idx_path: Path, new_idx_path: Path) -> dict[str, Any]:
    b_obj = json.loads(base_idx_path.read_text(encoding="utf-8"))
    n_obj = json.loads(new_idx_path.read_text(encoding="utf-8"))
    b_bm = b_obj.get("benchmarks") or {}
    n_bm = n_obj.get("benchmarks") or {}
    deltas: list[dict[str, Any]] = []
    for cid, bv in b_bm.items():
        if not isinstance(bv, dict) or not bv.get("in_index"):
            continue
        nv = n_bm.get(cid) or {}
        d_sk = round(float(nv.get("skill", 0.0)) - float(bv.get("skill", 0.0)), 4)
        deltas.append(
            {
                "catalog_id": cid,
                "base_skill": round(float(bv.get("skill", 0.0)), 4),
                "new_skill": round(float(nv.get("skill", 0.0)), 4),
                "delta_skill": d_sk,
            }
        )
    deltas.sort(key=lambda x: x["delta_skill"])
    return {
        "top_drops": deltas[:12],
        "top_gains": deltas[-12:][::-1],
    }


def _run_round_coordinator(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    round_num = int(args.round)
    work_root = Path(args.work_root)
    persist_dir = Path(args.persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)
    persist_round_dir = persist_dir / f"round_{round_num}"
    persist_round_dir.mkdir(parents=True, exist_ok=True)
    scratch_root = Path(args.scratch_round_root) if getattr(args, "scratch_round_root", "") else persist_dir
    round_dir = scratch_root / f"round_{round_num}"
    round_dir.mkdir(parents=True, exist_ok=True)

    repo_root = Path(args.repo_root)
    base_model = Path(args.base_model)
    parent_ckpt = Path(args.parent_ckpt) if args.parent_ckpt else base_model
    eval_dir = Path(args.eval_dir)
    suite_dir = Path(args.suite_dir)
    kit_dir = Path(args.kit_dir)
    stage2_pq = Path(args.stage2_pq)
    replay_src_pq = Path(args.replay_src_pq) if getattr(args, "replay_src_pq", "") else stage2_pq
    if not replay_src_pq.is_file():
        replay_src_pq = stage2_pq
    rep8k_gz = Path(args.rep8k_jsonl)
    fresh_pq = Path(args.fresh_pq) if args.fresh_pq else Path("/root/herb_tree_v12/opt3_fresh_distilled.parquet")

    rep8k_eval_dir = stage_proxy_eval_dir(eval_dir, rep8k_gz, persist_dir / "staged_rep8k_eval")
    use_longctx_replay = bool(getattr(args, "longctx_replay", False) or round_num >= 4)
    mix_opt3_pq = Path("/root/herb_tree_v12/mix_opt3_1_16k.parquet")
    if use_longctx_replay:
        replay_name = "replay_longctx_48000.parquet"
    elif "combined" in str(replay_src_pq):
        replay_name = "replay_combined_40000.parquet"
    else:
        replay_name = "replay_32000.parquet"
    replay_32k = persist_dir / replay_name
    cache = JsonDiskCache(persist_dir / "jev_openai_cache")

    # 1. Fixed stratified val split + FULL 140,178-row SixGramFirewall
    cal_dir = repo_root / "data_packs/karpo_master_v20"
    pack_specs = [
        (cal_dir / "v11_val_balanced.parquet", 1200),
        (cal_dir / "nli_144_confirmation.parquet", 144),
        (cal_dir / "when2call_pref_val.parquet", 600),
        (repo_root / "data_packs/negation_noul_v1/eval_sealed.jsonl", 320),
        (repo_root / "data_packs/evidence_conflict_v1/train.jsonl", 800),
    ]
    all_eval: list[EvalItem] = []
    for p, cap in pack_specs:
        its, _ = load_eval_items(p, max_items=cap, seed=0)
        all_eval.extend(its)
    split = build_family_stratified_split(all_eval, read_frac=0.40, check_frac=0.30, seed=0)
    if not args.merge_only:
        firewall, _ = _build_full_di03_firewall(split, suite_dir, eval_dir, kit_dir, [rep8k_gz])
        _build_stratified_clean_replay(
            replay_src_pq,
            replay_32k,
            firewall,
            target_rows=(48000 if use_longctx_replay else (40000 if "combined" in str(replay_src_pq) else 32000)),
            max_per_source=(1200 if use_longctx_replay else (1400 if "combined" in str(replay_src_pq) else 1800)),
            max_chars=(140000 if use_longctx_replay else 14000),
            longctx_min_chars=5000,
            longctx_reserve=(6000 if use_longctx_replay else 0),
            extra_src_parquets=((mix_opt3_pq,) if use_longctx_replay else ()),
            seed=42,
        )

    # 2. Load or evaluate baselines on rep-8k and full suite-0.3
    base_dir = persist_dir / "baselines"
    base_dir.mkdir(parents=True, exist_ok=True)
    rep8k_base_json = base_dir / "rep8k_baseline.json"
    if not rep8k_base_json.is_file():
        rep8k_base = _run_di03_eval_clean(
            base_model, "herb150m_rep8k_base", round_dir / "base_rep8k", rep8k_base_json,
            mode="fixed1k", eval_dir=rep8k_eval_dir, suite_dir=suite_dir, kit_dir=kit_dir, gpus=8,
        )
    else:
        rep8k_base = _parse_di03_index(rep8k_base_json, "herb150m_rep8k_base", "fixed1k")

    full_base_json = base_dir / "full_baseline.json"
    if not full_base_json.is_file():
        prior_full = Path("/workspace/herb150m_autoresearch_v2/baselines/full_baseline.json")
        if prior_full.is_file():
            shutil.copy2(prior_full, full_base_json)
    if full_base_json.is_file():
        full_base = _parse_di03_index(full_base_json, "herb150m_full_base", "full")
    else:
        full_base = _run_di03_eval_clean(
            base_model, "herb150m_full_base", round_dir / "base_full", full_base_json,
            mode="full", eval_dir=eval_dir, suite_dir=suite_dir, kit_dir=kit_dir, gpus=8,
        )

    best_full_ckpt = persist_dir / "best_full_checkpoint"
    if not best_full_ckpt.is_dir():
        _atomic_replace_dir(base_model, best_full_ckpt)

    # 3. Active clean mining + Jev triage & targeted synthesis + clean fresh distilled rows
    mine_stats: dict[str, Any] = {}
    mined_slices: list[DataSlice] = []
    jev_slices: list[DataSlice] = []
    fresh_rows: list[dict[str, Any]] = []
    base_check_met: dict[str, Any] = {"overall": {"soft_nll": 0.0}}
    if not args.merge_only:
        scorer = WarmInProcessHerbBackend(
            base_backbone=str(parent_ckpt), batch_size=8, eval_max_seq_len=32768, attention_mode="flat", seed=args.seed
        )
        with scorer:
            read_preds = scorer.score(split.read, model_ref=str(parent_ckpt))
            base_check_met = evaluate_predictions(split.check, scorer.score(split.check, model_ref=str(parent_ckpt)))
            mined_slices, mine_stats = mine_clean_hard_slices(
                stage2_pq=stage2_pq,
                firewall=firewall,
                scorer=scorer,
                model_ref=str(parent_ckpt),
                wave_idx=round_num,
                seed=args.seed + round_num * 37,
                recent_row_ids=set(),
                config=ActiveMiningConfig(candidate_pool_size=6000, top_k_rows=600, max_per_source=35),
                area_scores=full_base["areas"],
                num_gpus=8,
            )
            print(
                f"[lab R{round_num}] mined {mine_stats['selected_rows']} clean rows "
                f"(kl={mine_stats['mean_selected_kl']:.3f}, domains={mine_stats['domain_counts']}) in {mine_stats['elapsed_s']:.1f}s",
                flush=True,
            )
            if use_longctx_replay:
                longctx_slices = _mine_clean_longctx_rows(
                    (mix_opt3_pq, replay_src_pq),
                    firewall,
                    scorer,
                    str(parent_ckpt),
                    max_rows=360,
                    min_chars=5000,
                    max_chars=140000,
                    seed=args.seed + round_num * 53,
                )
                mined_slices = longctx_slices + mined_slices
            with JevFailureTriager(model="jev-latest", cache=cache, max_concurrency=8, top_k=48) as triager:
                tri = triager.triage_misses(split.read, read_preds, top_k=48)

            extra_guidance = str(args.strategy_guidance or "").strip()
            if round_num == 1:
                acc_path = Path("/workspace/herb150m_autoresearch_v2/accepted_jev_slices.jsonl")
                if acc_path.is_file():
                    seen_j: set[str] = set()
                    j_rows: list[dict[str, Any]] = []
                    for line in acc_path.read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        obj = json.loads(line)
                        for r in obj.get("rows") or []:
                            st = r.get("state")
                            st_s = st if isinstance(st, str) else json.dumps(st, ensure_ascii=False, sort_keys=True)
                            leaked, _ = firewall.check_contaminated(st_s, dedup_train=False)
                            if leaked:
                                continue
                            rid = str(r.get("id") or "")
                            if rid and rid in seen_j:
                                continue
                            if rid:
                                seen_j.add(rid)
                            j_rows.append(r)
                            if len(j_rows) >= 600:
                                break
                        if len(j_rows) >= 600:
                            break
                    if j_rows:
                        jev_slices.append(
                            DataSlice(
                                slice_id="firewalled_accepted_jev_v2",
                                name="accepted_jev",
                                topic="general",
                                rationale="Validated Jev synthetic long-context slices verified against full 140k firewall.",
                                rows=j_rows,
                                stats={"source": "accepted_jev"},
                            )
                        )
            else:
                jev_slices = _propose_targeted_jev_slices(
                    wave_idx=round_num,
                    synth_rounds=int(args.synth_rounds),
                    proposer_model=args.proposer_model,
                    proposer_workers=int(args.proposer_workers),
                    area_scores=full_base["areas"],
                    triage_brief=tri.get("brief", ""),
                    strategy_guidance=extra_guidance,
                    firewall=firewall,
                    scorer=scorer,
                    parent_ref=str(parent_ckpt),
                    cache=cache,
                )

        del scorer
        gc.collect()
        torch.cuda.empty_cache()

        fresh_rows = _load_clean_fresh_rows(fresh_pq, firewall, max_rows=int(args.fresh_max_rows), seed=args.seed + round_num)
        print(f"[lab R{round_num}] firewalled fresh_distilled rows={len(fresh_rows)} | jev_rows={sum(len(s.rows) for s in jev_slices)}", flush=True)

    # Assemble domain-tagged target pools & write payload only when training arms
    if not args.merge_only:
        all_target_slices = jev_slices + mined_slices
        base_target_rows = [r for s in all_target_slices for r in s.rows]
        domain_rows: dict[str, list[dict[str, Any]]] = {
            "all": base_target_rows,
            "jev_only": [r for s in jev_slices for r in s.rows] or base_target_rows,
            "arts_know": [r for s in all_target_slices if s.topic in ("arts_know", "general") for r in s.rows] or base_target_rows,
            "lang_nli": [r for s in all_target_slices if s.topic in ("lang_nli", "general") for r in s.rows] or base_target_rows,
            "tools_retr": [r for s in all_target_slices if s.topic in ("tools_retr", "general") for r in s.rows] or base_target_rows,
        }
        if round_num == 1:
            arm_specs = _round1_arm_specs(args.seed)
        elif round_num == 2:
            arm_specs = _round2_arm_specs(
                args.seed,
                win_distill=args.win_distill,
                win_ema=args.win_ema,
                use_fresh=(not args.no_fresh),
            )
        elif round_num == 3:
            arm_specs = _round3_arm_specs(
                args.seed,
                win_distill=args.win_distill,
                win_ema=args.win_ema,
                use_fresh=(not args.no_fresh),
            )
        else:
            arm_specs = _round4_arm_specs(
                args.seed,
                win_distill=args.win_distill,
                win_ema=args.win_ema,
                use_fresh=(not args.no_fresh),
            )
        _export_eval_items_jsonl(split.check, round_dir / "check_split.jsonl")
        (round_dir / "round_payload.json").write_text(
            json.dumps(
                {
                    "round": round_num,
                    "parent_ckpt": str(parent_ckpt),
                    "replay_parquet": str(replay_32k),
                    "arms": arm_specs,
                    "base_target_rows": base_target_rows,
                    "domain_rows": domain_rows,
                    "fresh_rows": fresh_rows,
                }
            ),
            encoding="utf-8",
        )
    else:
        arm_specs = []

    # 4. Launch 8 concurrent GPU worker arms (unless skipped for pure merge round)
    arm_results: list[dict[str, Any]] = []
    if not args.merge_only:
        t_arms = time.perf_counter()

        def _launch(arm_idx: int) -> dict[str, Any] | None:
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": str(arm_idx),
                "PYTHONPATH": f"{repo_root / 'src'}:{Path(__file__).resolve().parent}",
                "TOKENIZERS_PARALLELISM": "false",
            }
            cmd = [sys.executable, str(Path(__file__).resolve()), "--worker-arm", str(arm_idx), "--round-dir", str(round_dir)]
            proc = subprocess.run(cmd, env=env, check=False)
            rp = round_dir / f"arm_{arm_idx}_{arm_specs[arm_idx]['name']}/result.json"
            return json.loads(rp.read_text(encoding="utf-8")) if (proc.returncode == 0 and rp.is_file()) else None

        with ThreadPoolExecutor(max_workers=len(arm_specs)) as pool:
            arm_results = [r for r in pool.map(_launch, range(len(arm_specs))) if r is not None]
        print(f"[lab R{round_num}] {len(arm_results)}/{len(arm_specs)} arms finished in {time.perf_counter() - t_arms:.1f}s", flush=True)

    # 5. Screen ALL raw arms on `rep-8k` FIRST so donor selection uses rep-8k instead of tiny check split
    base_nll = float(base_check_met["overall"]["soft_nll"])
    for r in arm_results:
        r["check_gain"] = round(base_nll - float(r["check_overall"]["soft_nll"]), 6)

    def _screen_candidate(c: dict[str, Any]) -> dict[str, Any]:
        r_dir = round_dir / f"rep8k_{c['name']}"
        r_json = r_dir / "index.json"
        r_sum = _run_di03_eval_clean(
            Path(c["ckpt_dir"]), f"R{round_num}_{c['name']}", r_dir, r_json,
            mode="fixed1k", eval_dir=rep8k_eval_dir, suite_dir=suite_dir, kit_dir=kit_dir, gpus=8,
        )
        delta_rep8k = round(float(r_sum["balanced_skill"]) - float(rep8k_base["balanced_skill"]), 3)
        print(
            f"[lab R{round_num}] rep-8k {c['name']:30s}: skill={r_sum['balanced_skill']:.2f} "
            f"({delta_rep8k:+.3f} vs base {rep8k_base['balanced_skill']:.2f}) areas={r_sum['areas']}",
            flush=True,
        )
        return {**c, "rep8k": r_sum, "delta_vs_base_rep8k": delta_rep8k}

    raw_screen_inputs = [
        {"name": r["name"], "kind": "raw_arm", "ckpt_dir": r["ckpt_dir"], "check_gain": r["check_gain"]}
        for r in sorted(arm_results, key=lambda r: -r["check_gain"])
    ]
    raw_rep8k_results = [_screen_candidate(c) for c in raw_screen_inputs]
    rep8k_ranked_raw = sorted(
        raw_rep8k_results,
        key=lambda x: (float(x["rep8k"]["balanced_skill"]), float(x["rep8k"]["balanced_raw"])),
        reverse=True,
    )

    # 6. Build DSBM & TIES-DSBM merges from top `rep-8k`-ranked raw arms (+ extra_donor_dirs), then screen merges
    merges: list[dict[str, Any]] = []
    donor_pool: list[Path] = [Path(r["ckpt_dir"]) for r in rep8k_ranked_raw[:4]]
    for d in args.extra_donor_dirs:
        dp = Path(d)
        if dp.is_dir() and dp not in donor_pool:
            donor_pool.append(dp)

    if args.merge_only and len(donor_pool) >= 2:
        d0, d1 = donor_pool[0], donor_pool[1]
        m1 = round_dir / "dsbm_r1r4_65_35_s12/ckpt"
        ties_dsbm_merge(parent_ckpt, [(d0, 0.65), (d1, 0.35)], split_layer=12, lo_alpha=0.0, trim_density=1.0, sign_consensus=False, out_dir=m1)
        merges.append({"name": "dsbm_r1r4_65_35_s12", "kind": "dsbm", "ckpt_dir": str(m1)})

        m2 = round_dir / "dsbm_r1r4_50_50_s12/ckpt"
        ties_dsbm_merge(parent_ckpt, [(d0, 0.50), (d1, 0.50)], split_layer=12, lo_alpha=0.0, trim_density=1.0, sign_consensus=False, out_dir=m2)
        merges.append({"name": "dsbm_r1r4_50_50_s12", "kind": "dsbm", "ckpt_dir": str(m2)})

        m3 = round_dir / "ties_r1r4_60_40_s12_d80/ckpt"
        ties_dsbm_merge(parent_ckpt, [(d0, 0.60), (d1, 0.40)], split_layer=12, lo_alpha=0.0, trim_density=0.80, sign_consensus=True, head_anchor_weight=0.10, out_dir=m3)
        merges.append({"name": "ties_r1r4_60_40_s12_d80", "kind": "ties_dsbm", "ckpt_dir": str(m3)})

        if len(donor_pool) >= 4:
            d2, d3 = donor_pool[2], donor_pool[3]
            m4 = round_dir / "ties_r1_r4raw_s12_anc55/ckpt"
            ties_dsbm_merge(parent_ckpt, [(d0, 0.55), (d2, 0.14), (d3, 0.11)], split_layer=12, lo_alpha=0.0, trim_density=0.80, sign_consensus=True, head_anchor_weight=0.35, out_dir=m4)
            merges.append({"name": "ties_r1_r4raw_s12_anc55", "kind": "ties_dsbm", "ckpt_dir": str(m4)})
    elif len(donor_pool) >= 2:
        d0, d1 = donor_pool[0], donor_pool[1]
        m_a = round_dir / "dsbm_top2_s12_lo0_anc65/ckpt"
        dsbm_merge(parent_ckpt, [(d0, 0.20), (d1, 0.15)], split_layer=12, lo_alpha=0.0, out_dir=m_a)
        merges.append({"name": "dsbm_top2_s12_lo0_anc65", "kind": "dsbm", "ckpt_dir": str(m_a)})

        if len(donor_pool) >= 3:
            d2 = donor_pool[2]
            m_b = round_dir / "ties_dsbm_top3_s12_anc60/ckpt"
            ties_dsbm_merge(parent_ckpt, [(d0, 0.15), (d1, 0.13), (d2, 0.12)], split_layer=12, lo_alpha=0.0, trim_density=0.80, sign_consensus=True, head_anchor_weight=0.70, out_dir=m_b)
            merges.append({"name": "ties_dsbm_top3_s12_anc60", "kind": "ties_dsbm", "ckpt_dir": str(m_b)})

            m_b_strong = round_dir / "ties_dsbm_top3_s10_anc35/ckpt"
            ties_dsbm_merge(parent_ckpt, [(d0, 0.25), (d1, 0.22), (d2, 0.18)], split_layer=10, lo_alpha=0.0, trim_density=0.80, sign_consensus=True, head_anchor_weight=0.50, out_dir=m_b_strong)
            merges.append({"name": "ties_dsbm_top3_s10_anc35", "kind": "ties_dsbm", "ckpt_dir": str(m_b_strong)})

            m_b2 = round_dir / "ties_dsbm_top3_s14_anc50_d70/ckpt"
            ties_dsbm_merge(parent_ckpt, [(d0, 0.20), (d1, 0.16), (d2, 0.14)], split_layer=14, lo_alpha=0.0, trim_density=0.70, sign_consensus=True, head_anchor_weight=0.65, out_dir=m_b2)
            merges.append({"name": "ties_dsbm_top3_s14_anc50_d70", "kind": "ties_dsbm", "ckpt_dir": str(m_b2)})

            m_c = round_dir / "ties_dsbm_top3_s16_anc65/ckpt"
            ties_dsbm_merge(parent_ckpt, [(d0, 0.13), (d1, 0.11), (d2, 0.11)], split_layer=16, lo_alpha=0.0, trim_density=0.85, sign_consensus=True, head_anchor_weight=0.75, out_dir=m_c)
            merges.append({"name": "ties_dsbm_top3_s16_anc65", "kind": "ties_dsbm", "ckpt_dir": str(m_c)})

        if len(donor_pool) >= 4:
            d2, d3 = donor_pool[2], donor_pool[3]
            m_d = round_dir / "ties_dsbm_top4_s14_anc70/ckpt"
            ties_dsbm_merge(parent_ckpt, [(d0, 0.10), (d1, 0.08), (d2, 0.07), (d3, 0.05)], split_layer=14, lo_alpha=0.0, trim_density=0.80, sign_consensus=True, head_anchor_weight=0.75, out_dir=m_d)
            merges.append({"name": "ties_dsbm_top4_s14_anc70", "kind": "ties_dsbm", "ckpt_dir": str(m_d)})

        if len(args.extra_donor_dirs) >= 2:
            ex_d = [Path(d) for d in args.extra_donor_dirs if Path(d).is_dir()]
            if len(ex_d) >= 2:
                w_each = round(0.42 / len(ex_d), 4)
                m_e = round_dir / "ties_dsbm_xround_anc58/ckpt"
                ties_dsbm_merge(parent_ckpt, [(p, w_each) for p in ex_d], split_layer=12, lo_alpha=0.0, trim_density=0.80, sign_consensus=True, head_anchor_weight=0.70, out_dir=m_e)
                merges.append({"name": "ties_dsbm_xround_anc58", "kind": "ties_dsbm", "ckpt_dir": str(m_e)})

                mix_d = list(dict.fromkeys([*donor_pool[:2], *ex_d[:2]]))
                w_s16 = round(0.36 / len(mix_d), 4)
                m_f = round_dir / "ties_dsbm_xround_s16_anc64/ckpt"
                ties_dsbm_merge(parent_ckpt, [(p, w_s16) for p in mix_d], split_layer=16, lo_alpha=0.0, trim_density=0.80, sign_consensus=True, head_anchor_weight=0.75, out_dir=m_f)
                merges.append({"name": "ties_dsbm_xround_s16_anc64", "kind": "ties_dsbm", "ckpt_dir": str(m_f)})

                w_s16t = round(0.28 / len(mix_d), 4)
                m_g = round_dir / "ties_dsbm_xround_s16_anc72/ckpt"
                ties_dsbm_merge(parent_ckpt, [(p, w_s16t) for p in mix_d], split_layer=16, lo_alpha=0.0, trim_density=0.85, sign_consensus=True, head_anchor_weight=0.82, out_dir=m_g)
                merges.append({"name": "ties_dsbm_xround_s16_anc72", "kind": "ties_dsbm", "ckpt_dir": str(m_g)})

    merge_rep8k_results = [_screen_candidate(c) for c in merges]
    rep8k_results = raw_rep8k_results + merge_rep8k_results

    # 7. Full Official DI 0.3 (`suite-0.3`) + sealed `test` audit on top `rep-8k` winner
    best_screen = max(rep8k_results, key=lambda x: (float(x["rep8k"]["balanced_skill"]), float(x["rep8k"]["balanced_raw"])))
    full_dir = round_dir / f"full_{best_screen['name']}"
    full_json = round_dir / "winner_full_suite.json"
    full_sum = _run_di03_eval_clean(
        Path(best_screen["ckpt_dir"]), f"R{round_num}_FULL_{best_screen['name']}", full_dir, full_json,
        mode="full", eval_dir=eval_dir, suite_dir=suite_dir, kit_dir=kit_dir, gpus=8,
    )
    bm_deltas = _compute_benchmark_deltas(full_base_json, full_json)

    # Sealed test eval
    t_scorer = WarmInProcessHerbBackend(base_backbone=str(base_model), batch_size=8, eval_max_seq_len=32768, attention_mode="flat", seed=0)
    with t_scorer:
        base_t_preds = t_scorer.score(split.test, model_ref=str(base_model))
        new_t_preds = t_scorer.score(split.test, model_ref=best_screen["ckpt_dir"])
    del t_scorer
    gc.collect()
    torch.cuda.empty_cache()

    new_t_met = evaluate_predictions(split.test, new_t_preds)
    boot_nll = paired_family_bootstrap(split.test, base_t_preds, new_t_preds, metric="soft_nll", n_boot=1000, seed=0)

    # Check best_full update
    cur_best_json = persist_dir / "best_full_suite.json"
    cur_best = _parse_di03_index(cur_best_json, "cur_best", "full") if cur_best_json.is_file() else full_base
    passed_full, full_gain, full_area_deltas, full_msg = passes_full_di03_gate(
        full_sum, cur_best, min_skill_gain=0.01, max_area_drop=0.004, max_neg_area_sum=0.008
    )
    if passed_full:
        _atomic_replace_dir(Path(best_screen["ckpt_dir"]), best_full_ckpt)
        shutil.copy2(full_json, cur_best_json)

    # Persist lightweight summaries + top-2 rep-8k raw donors onto persist_round_dir
    if full_json.is_file() and persist_round_dir != round_dir:
        shutil.copy2(full_json, persist_round_dir / "winner_full_suite.json")
    top_donor_dir = persist_round_dir / "top_donors"
    top_donor_dir.mkdir(parents=True, exist_ok=True)
    for dr in rep8k_ranked_raw[:2]:
        src_ckpt = Path(dr["ckpt_dir"])
        if src_ckpt.is_dir():
            _atomic_replace_dir(src_ckpt, top_donor_dir / dr["name"])

    summary = {
        "round": round_num,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "parent_ckpt": str(parent_ckpt),
        "mine_stats": {k: v for k, v in mine_stats.items() if k != "kept_ids"},
        "fresh_rows_count": len(fresh_rows),
        "jev_rows_count": sum(len(s.rows) for s in jev_slices),
        "rep8k_baseline": rep8k_base,
        "full_baseline": full_base,
        "arm_results": [{k: v for k, v in r.items() if k != "spec"} for r in arm_results],
        "rep8k_screen": [{k: v for k, v in r.items() if k != "ckpt_dir"} for r in rep8k_results],
        "best_screen_name": best_screen["name"],
        "best_screen_ckpt": best_screen["ckpt_dir"],
        "full_audit": full_sum,
        "benchmark_deltas_vs_base": bm_deltas,
        "sealed_test_overall": new_t_met["overall"],
        "sealed_test_boot_nll": boot_nll,
        "promoted_new_best_full": passed_full,
        "full_gate_msg": full_msg,
    }
    _atomic_write_json(round_dir / "summary.json", summary)
    if persist_round_dir != round_dir:
        _atomic_write_json(persist_round_dir / "summary.json", summary)
    print(
        f"[lab R{round_num}] COMPLETE in {summary['elapsed_s']:.1f}s | winner={best_screen['name']} | "
        f"rep8k={best_screen['rep8k']['balanced_skill']:.2f} | full={full_sum['balanced_skill']:.2f} "
        f"(vs base {full_base['balanced_skill']:.2f}) | gate={full_msg} | test_boot={boot_nll['gain']:+.5f} (p={boot_nll['p_improved']:.3f})",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="8-GPU Autoresearch Controlled Lab")
    parser.add_argument("--worker-arm", type=int, default=None)
    parser.add_argument("--round-dir", type=str, default="")
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--work-root", type=str, default="/dev/shm/autoresearch_8gpu_v2")
    parser.add_argument("--persist-dir", type=str, default="/workspace/herb150m_autoresearch_goal")
    parser.add_argument("--scratch-round-root", type=str, default="/dev/shm/herb150m_goal_runs")
    parser.add_argument("--repo-root", type=str, default="/dev/shm/autoresearch_8gpu_v2/repo")
    parser.add_argument("--base-model", type=str, default="/dev/shm/autoresearch_8gpu_v2/models/herb-150m")
    parser.add_argument("--parent-ckpt", type=str, default="")
    parser.add_argument("--eval-dir", type=str, default="/dev/shm/autoresearch_8gpu_v2/eval")
    parser.add_argument("--rep8k-jsonl", type=str, default="/workspace/herb150m_rep_eval/rep-8k.jsonl.gz")
    parser.add_argument("--suite-dir", type=str, default="/dev/shm/suite-0.3")
    parser.add_argument("--kit-dir", type=str, default="/dev/shm/autoresearch_8gpu_v2/eval/kit")
    parser.add_argument("--stage2-pq", type=str, default="/dev/shm/autoresearch_8gpu_v2/data/v20_stage2_260k_karpo_kd.parquet")
    parser.add_argument(
        "--replay-src-pq",
        type=str,
        default="/root/.cache/huggingface/hub/datasets--ericlewis--herb-decisions-combined-v1/snapshots/3a6e6369391a0eadd68259f3fc76f3c43705bba4/data/train.parquet",
    )
    parser.add_argument("--fresh-pq", type=str, default="/root/herb_tree_v12/opt3_fresh_distilled.parquet")
    parser.add_argument("--fresh-max-rows", type=int, default=1500)
    parser.add_argument("--synth-rounds", type=int, default=4)
    parser.add_argument("--proposer-model", type=str, default="gpt-6.2-sol")
    parser.add_argument("--proposer-workers", type=int, default=12)
    parser.add_argument("--win-distill", type=str, default="switch_dual_t")
    parser.add_argument("--win-ema", type=str, default="polyak")
    parser.add_argument("--no-fresh", action="store_true")
    parser.add_argument("--longctx-replay", action="store_true")
    parser.add_argument("--strategy-guidance", type=str, default="")
    parser.add_argument("--extra-donor-dirs", nargs="*", default=[])
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.worker_arm is not None:
        _run_worker_arm(args)
    else:
        _run_round_coordinator(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
