#!/usr/bin/env python3
"""Offline Qwen4-35B-A3B 50K KD Trainer & fixed-1k Parity Gate for `herb-150m`.

Trains a `herb-150m` student from `ericlewis/herb-150m` (`v1.1.4`: `43.03` Official /
`42.61` `fixed-1k` DI 0.3) strictly offline using `~/bucket/kd_packs/qwen4_35b_a3b_50k/`
Parquet rows (`noul`/`choice`/`score`, `1tok_logprob` + `brief_cot` soft/hard targets
with W-Clip protection and zero `cot_trace` input leakage) plus optional High-K
(`<=120+`-way) and `16K` protected replay Parquet rows via `train_lwf_arm`.

Post-training pipeline:
  1. WiSE-FT linear checkpoints across `--wise-alphas` (`0.25,0.40,0.60`)
  2. Post-hoc `LogCardinalityTemperatureCalibrator` fit (`fit_bundle_calibrator_on_val`)
  3. Matched `fixed-1k` parity gate strictly vs `herb-150m` prod baseline (`42.61` DI)
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from testforge.training.lwf_lab import LwFTrainConfig, fit_bundle_calibrator_on_val, train_lwf_arm  # noqa: E402
from testforge.training.qwen4_kd_recipe import (  # noqa: E402
    DEFAULT_QWEN4_50K_DIR,
    HERB150M_PROD_BASELINES,
    estimate_single_gpu_vast_cost,
    load_qwen4_kd_parquet_rows,
    validate_qwen4_50k_recipe,
)

DEFAULT_RECIPE_PATH = _REPO_ROOT / "configs" / "recipes" / "qwen4_50k_kd_wave1.yaml"


def build_wise_ft_blend(base_dir: Path, donor_dir: Path, out_dir: Path, alpha: float) -> Path:
    """FP64 linear task-vector blend: `(1 - alpha) * base + alpha * donor` across backbone and head."""
    import torch
    from safetensors.torch import load_file, save_file

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(base_dir.iterdir()):
        if p.is_file() and p.name not in ("model.safetensors", "joint_head.safetensors", "SHA256SUMS"):
            shutil.copy2(p, out_dir / p.name)
    for fname in ("model.safetensors", "joint_head.safetensors"):
        b_p, d_p = base_dir / fname, donor_dir / fname
        if not b_p.is_file() or not d_p.is_file():
            continue
        b_sd = load_file(str(b_p), device="cpu")
        d_sd = load_file(str(d_p), device="cpu")
        merged = {}
        for k, bv in b_sd.items():
            dv = d_sd.get(k)
            if dv is not None and bv.is_floating_point() and bv.shape == dv.shape:
                merged[k] = ((1.0 - float(alpha)) * bv.to(torch.float64) + float(alpha) * dv.to(torch.float64)).to(
                    dtype=bv.dtype
                ).contiguous()
            else:
                merged[k] = bv.contiguous()
        save_file(merged, str(out_dir / fname))
    return out_dir


def run_fixed1k_parity_gate(
    model_dir: Path,
    *,
    out_dir: Path,
    eval_dir: Path,
    kit_dir: Path,
    baseline_fixed1k_di: float = HERB150M_PROD_BASELINES["fixed1k_di03_o1"],
    gpus: int = 1,
    attn_impl: str = "auto",
) -> dict[str, Any]:
    """Run matched `fixed-1k` `HerbEngine` screen (`incomplete_screen_not_official_di`) & check parity vs 42.61."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "testforge.eval.native_di03_8gpu",
        "--mode",
        "fixed1k",
        "--model-dir",
        str(model_dir),
        "--name",
        model_dir.name,
        "--out-dir",
        str(out_dir),
        "--eval-dir",
        str(eval_dir),
        "--kit-dir",
        str(kit_dir),
        "--gpus",
        str(int(gpus)),
        "--attn-implementation",
        str(attn_impl),
        "--max-seq-len",
        "32768",
        "--orders",
        "1",
        "--no-wandb",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-20:])
        raise RuntimeError(f"fixed-1k parity gate failed (rc={proc.returncode}):\n{tail}")

    scores_candidates = sorted(out_dir.glob("*scores*.json")) + sorted(out_dir.glob("summary.json"))
    measured_di: float | None = None
    for cand in scores_candidates:
        doc = json.loads(cand.read_text(encoding="utf-8"))
        val = doc.get("decision_index") or (doc.get("scores") or {}).get("balanced_skill")
        if val is not None:
            measured_di = float(val)
            break

    return {
        "panel_scope": "incomplete_screen_not_official_di",
        "model_dir": str(model_dir),
        "out_dir": str(out_dir),
        "baseline_fixed1k_di": float(baseline_fixed1k_di),
        "measured_fixed1k_di": measured_di,
        "passes_non_regression": bool(measured_di is not None and measured_di >= float(baseline_fixed1k_di)),
    }


def _copy_herb_companion_files(base_dir: Path, dst_dir: Path) -> None:
    companion_names = (
        "modeling_herb.py",
        "modeling_ultrabert.py",
        "configuration_ultrabert.py",
        "hybrid_sab_head.py",
        "cosine_head.py",
        "encoder_decision.py",
        "lean_sequence.py",
        "decision.json",
        "decision_template.jinja",
        "unsloth_decision_config.json",
        "LICENSE",
    )
    for fn in companion_names:
        sp = base_dir / fn
        dp = dst_dir / fn
        if sp.is_file() and not dp.is_file():
            shutil.copy2(sp, dp)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recipe", type=Path, default=DEFAULT_RECIPE_PATH, help="Recipe YAML to validate against.")
    p.add_argument("--base-dir", type=Path, default=Path("~/bucket/ablation_20261129/herb150m_v114_campaign_r2/release_v114_staged"))
    p.add_argument("--kd-parquet", type=Path, action="append", default=[], help="Qwen4 KD Parquet file(s)/dir (defaults to ~/bucket/kd_packs/qwen4_35b_a3b_50k).")
    p.add_argument("--high-k-replay-parquet", type=Path, action="append", default=[], help="Optional >26-way / 120-way High-K + 16K replay Parquet path(s).")
    p.add_argument("--replay-parquet", type=Path, default=Path("~/bucket/ablation_20261129/herb150m_v114_campaign_r2/goal_artifacts/replay_combined_40000.parquet"))
    p.add_argument("--val-parquet", type=Path, default=Path("~/bucket/eval_cal/v11_val_balanced.parquet"))
    p.add_argument("--eval-dir", type=Path, default=Path("~/bucket/eval_harness/eval"))
    p.add_argument("--kit-dir", type=Path, default=Path("~/bucket/eval_harness/kit"))
    p.add_argument("--out-dir", type=Path, default=Path("/dev/shm/runs/herb150m_qwen4_50k_kd"))
    p.add_argument("--max-steps", type=int, default=2400)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-seq-len", type=int, default=16384)
    p.add_argument("--max-tokens-per-batch", type=int, default=16384)
    p.add_argument("--encoder-lr", type=float, default=1.0e-5)
    p.add_argument("--head-lr", type=float, default=4.0e-5)
    p.add_argument("--llrd", type=float, default=0.85)
    p.add_argument("--freeze-below-layer", type=int, default=4)
    p.add_argument("--distill-mode", default="temp_kl", choices=("temp_kl", "switch_dual_t", "wclip_kd", "blend_50_50"))
    p.add_argument("--alpha-kd", type=float, default=0.75)
    p.add_argument("--tau", type=float, default=1.6)
    p.add_argument("--beta-lwf", type=float, default=0.50)
    p.add_argument("--tau-lwf", type=float, default=2.0)
    p.add_argument("--replay-rows", type=int, default=16000)
    p.add_argument("--high-k-replay-rows", type=int, default=8000)
    p.add_argument("--disagreement-policy", default="wclip", choices=("wclip", "keep_all", "require_agree", "gold_fallback"))
    p.add_argument("--min-valid-mass", type=float, default=0.95)
    p.add_argument("--wise-alphas", default="0.25,0.40,0.60,1.0")
    p.add_argument("--attn-implementation", default="auto", choices=("auto", "sdpa", "flash_attention_2", "flex_attention"))
    p.add_argument("--gpu-tier", default="rtx_5090_1x")
    p.add_argument("--run-fixed1k-gate", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--plan-only", "--dry-run", dest="plan_only", action="store_true", help="Validate recipe, audit available KD Parquets, and print Vast single-GPU estimate at $0.")
    p.add_argument("--seed", type=int, default=20261204)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    recipe_obj = yaml.safe_load(args.recipe.read_text(encoding="utf-8"))
    violations = validate_qwen4_50k_recipe(recipe_obj)
    if violations:
        raise ValueError(f"Recipe validation failed for {args.recipe}: {violations}")

    kd_patterns = args.kd_parquet if args.kd_parquet else [DEFAULT_QWEN4_50K_DIR]
    kd_audit: dict[str, Any] | None = None
    if args.kd_parquet:
        _, kd_audit = load_qwen4_kd_parquet_rows(
            kd_patterns,
            modality="text",
            disagreement_policy=args.disagreement_policy,
            min_valid_mass=args.min_valid_mass,
        )

    hk_audit: dict[str, Any] | None = None
    if args.high_k_replay_parquet:
        _, hk_audit = load_qwen4_kd_parquet_rows(
            args.high_k_replay_parquet,
            modality="text",
            disagreement_policy="wclip",
            min_valid_mass=0.0,
            max_rows=args.high_k_replay_rows,
            seed=args.seed,
        )

    cfg = LwFTrainConfig(
        max_steps=int(args.max_steps),
        batch_size=int(args.batch_size),
        grad_accum=int(args.grad_accum),
        max_seq_len=int(args.max_seq_len),
        max_tokens_per_batch=int(args.max_tokens_per_batch),
        encoder_lr=float(args.encoder_lr),
        head_lr=float(args.head_lr),
        llrd=float(args.llrd),
        freeze_below_layer=int(args.freeze_below_layer),
        distill_mode=str(args.distill_mode),
        alpha_kd=float(args.alpha_kd),
        tau=float(args.tau),
        beta_lwf=float(args.beta_lwf),
        tau_lwf=float(args.tau_lwf),
        replay_kd_weight=0.50,
        ema_mode="edm2",
        gradient_checkpointing=True,
        anchor_kl_on_all=False,
        seed=int(args.seed),
    )

    if args.plan_only:
        plan = {
            "plan_only": True,
            "recipe": str(args.recipe),
            "recipe_violations": violations,
            "prod_baselines": HERB150M_PROD_BASELINES,
            "lwf_train_config": cfg.to_dict(),
            "disagreement_policy": args.disagreement_policy,
            "min_valid_mass": float(args.min_valid_mass),
            "wise_alphas": [float(x) for x in args.wise_alphas.split(",") if x.strip()],
            "qwen4_text_audit": kd_audit,
            "high_k_replay_audit": hk_audit,
            "vast_single_gpu_estimate": estimate_single_gpu_vast_cost(
                herb150m_steps=int(args.max_steps),
                gpu_tier=str(args.gpu_tier),
            )["herb_150m_run"],
        }
        print(json.dumps(plan, indent=2))
        return 0

    import pyarrow.parquet as pq

    target_rows, kd_audit_live = load_qwen4_kd_parquet_rows(
        kd_patterns,
        modality="text",
        disagreement_policy=args.disagreement_policy,
        min_valid_mass=args.min_valid_mass,
    )
    if args.high_k_replay_parquet:
        hk_rows, _ = load_qwen4_kd_parquet_rows(
            args.high_k_replay_parquet,
            modality="text",
            disagreement_policy="wclip",
            min_valid_mass=0.0,
            max_rows=args.high_k_replay_rows,
            seed=args.seed,
        )
        target_rows.extend(hk_rows)

    rep_path = args.replay_parquet.expanduser()
    rep_all = pq.read_table(str(rep_path)).to_pylist()
    rep_idxs = list(range(len(rep_all)))
    random.Random(int(args.seed)).shuffle(rep_idxs)
    replay_rows = [rep_all[i] for i in rep_idxs[: int(args.replay_rows)]]

    base_dir = args.base_dir.expanduser()
    out_dir = args.out_dir.expanduser()
    raw_donor_dir = out_dir / "donor_raw"
    train_meta = train_lwf_arm(
        base_dir,
        target_rows,
        replay_rows,
        cfg,
        raw_donor_dir,
        attn_implementation=args.attn_implementation,
    )
    _copy_herb_companion_files(base_dir, raw_donor_dir)

    candidates: list[dict[str, Any]] = []
    val_p = args.val_parquet.expanduser()
    for alpha_str in args.wise_alphas.split(","):
        if not alpha_str.strip():
            continue
        alpha = float(alpha_str.strip())
        c_dir = raw_donor_dir if abs(alpha - 1.0) <= 1e-6 else build_wise_ft_blend(
            base_dir, raw_donor_dir, out_dir / f"wise_a{int(round(alpha * 100)):03d}", alpha
        )
        cal_res = fit_bundle_calibrator_on_val(c_dir, val_p) if val_p.is_file() else {"skipped": "val_parquet_missing"}
        gate_res = (
            run_fixed1k_parity_gate(
                c_dir,
                out_dir=out_dir / f"eval_fixed1k_a{int(round(alpha * 100)):03d}",
                eval_dir=args.eval_dir.expanduser(),
                kit_dir=args.kit_dir.expanduser(),
                baseline_fixed1k_di=HERB150M_PROD_BASELINES["fixed1k_di03_o1"],
                gpus=1,
                attn_impl=args.attn_implementation,
            )
            if args.run_fixed1k_gate
            else {"skipped": True}
        )
        candidates.append({"alpha": alpha, "ckpt_dir": str(c_dir), "calibration": cal_res, "fixed1k_gate": gate_res})

    summary = {
        "recipe": str(args.recipe),
        "prod_baselines": HERB150M_PROD_BASELINES,
        "kd_audit": kd_audit_live,
        "train_meta": train_meta,
        "candidates": candidates,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
