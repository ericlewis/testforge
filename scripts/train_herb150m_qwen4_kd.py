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
    DEFAULT_HOLDOUT_MANIFEST_PATHS,
    DEFAULT_QWEN4_50K_DIR,
    HERB150M_PROD_BASELINES,
    add_holdout_firewall_args,
    aggregate_exclusion_audits,
    build_mandatory_holdout_probe_from_args,
    build_preflight_audit_report,
    estimate_single_gpu_vast_cost,
    extract_registry_digests,
    has_explicit_holdout_override,
    load_qwen4_kd_parquet_rows,
    load_replay_parquet_rows,
    resolve_configured_holdout_specs,
    resolve_parquet_files,
    validate_qwen4_50k_recipe,
)

DEFAULT_RECIPE_PATH = _REPO_ROOT / "configs" / "recipes" / "qwen4_50k_kd_wave1.yaml"
DEFAULT_REPLAY_PARQUET = Path("~/bucket/ablation_20261129/herb150m_v114_campaign_r2/goal_artifacts/replay_combined_40000.parquet")


def _extract_balanced_skill(doc: Mapping[str, Any]) -> float | None:
    """Extract `balanced_skill` / `decision_index` using explicit `is not None` checks so `0.0` is preserved."""
    scores_block = doc.get("scores") if isinstance(doc.get("scores"), Mapping) else {}
    for cand in (
        doc.get("balanced_skill"),
        doc.get("decision_index"),
        scores_block.get("balanced_skill"),
        scores_block.get("decision_index"),
    ):
        if cand is not None and not isinstance(cand, bool):
            return float(cand)
    return None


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

    cand_paths: list[Path] = []
    seen_paths: set[Path] = set()
    for p in list(sorted(out_dir.glob("summary.json"))) + list(sorted(out_dir.glob("*scores*.json"))) + list(
        sorted(out_dir.glob("**/scores.json"))
    ):
        rp = p.resolve()
        if rp not in seen_paths:
            seen_paths.add(rp)
            cand_paths.append(p)

    measured_di: float | None = None
    metric_source: str | None = None
    for cand in cand_paths:
        doc = json.loads(cand.read_text(encoding="utf-8"))
        val = _extract_balanced_skill(doc)
        if val is not None:
            measured_di = float(val)
            metric_source = str(cand)
            break

    if measured_di is None:
        raise RuntimeError(
            f"fixed-1k evaluator produced no balanced_skill/decision_index metric in {out_dir} "
            f"(checked {[str(p) for p in cand_paths]})"
        )

    return {
        "panel_scope": "incomplete_screen_not_official_di",
        "model_dir": str(model_dir),
        "out_dir": str(out_dir),
        "metric_source": metric_source,
        "baseline_fixed1k_di": float(baseline_fixed1k_di),
        "measured_fixed1k_di": measured_di,
        "passes_non_regression": bool(measured_di >= float(baseline_fixed1k_di)),
    }


def _validate_calibration_parquet(val_p: Path) -> int:
    import pyarrow.parquet as pq

    if not val_p.is_file():
        raise FileNotFoundError(f"Fail-closed: calibration validation parquet missing: {val_p}")
    pf = pq.ParquetFile(str(val_p))
    n_rows = int(pf.metadata.num_rows) if pf.metadata is not None else pq.read_table(str(val_p)).num_rows
    if n_rows <= 0:
        raise ValueError(f"Fail-closed: calibration validation parquet is empty (0 rows): {val_p}")
    return n_rows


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
    p.add_argument("--replay-parquet", type=Path, default=None, help="Baseline replay Parquet path (defaults to ~/bucket/.../replay_combined_40000.parquet during live runs).")
    p.add_argument("--val-parquet", type=Path, default=Path("~/bucket/eval_cal/v11_val_balanced.parquet"))
    p.add_argument("--eval-dir", type=Path, default=Path("~/bucket/eval_harness/eval"))
    p.add_argument("--kit-dir", type=Path, default=Path("~/bucket/eval_harness/kit"))
    add_holdout_firewall_args(
        p,
        default_cert_manifests=(DEFAULT_HOLDOUT_MANIFEST_PATHS["cert_suite_v2_needle_32k"],),
    )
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
    p.add_argument("--calibration", action=argparse.BooleanOptionalAction, default=True, help="Fit LogCardinalityTemperatureCalibrator on --val-parquet (fail-closed unless --no-calibration diagnostic override).")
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

    if args.plan_only and not args.preflight_audit:
        specs = resolve_configured_holdout_specs(args)
        if has_explicit_holdout_override(args):
            fw_probe, fw_registries = build_mandatory_holdout_probe_from_args(args)
        else:
            fw_probe = None
            fw_registries = {
                "status": "plan_only_default_holdouts_skipped_use_preflight_audit",
                "configured_paths": {k: str(v) for k, v in specs.items()},
            }

        kd_audit: dict[str, Any] | None = None
        if args.kd_parquet:
            _, kd_audit = load_qwen4_kd_parquet_rows(
                kd_patterns,
                modality="text",
                disagreement_policy=args.disagreement_policy,
                min_valid_mass=args.min_valid_mass,
                blocked_eval_index=fw_probe,
                blocked_ids=args.blocked_id,
                blocked_hashes=args.blocked_hash,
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
                blocked_eval_index=fw_probe,
                blocked_ids=args.blocked_id,
                blocked_hashes=args.blocked_hash,
            )

        rep_audit_plan: dict[str, Any] | None = None
        if args.replay_parquet is not None and int(args.replay_rows) > 0:
            _, rep_audit_plan = load_replay_parquet_rows(
                [args.replay_parquet.expanduser()],
                max_rows=int(args.replay_rows),
                seed=int(args.seed),
                blocked_eval_index=fw_probe,
                blocked_ids=args.blocked_id,
                blocked_hashes=args.blocked_hash,
            )

        plan = {
            "plan_only": True,
            "recipe": str(args.recipe),
            "recipe_violations": violations,
            "prod_baselines": HERB150M_PROD_BASELINES,
            "lwf_train_config": cfg.to_dict(),
            "disagreement_policy": args.disagreement_policy,
            "min_valid_mass": float(args.min_valid_mass),
            "wise_alphas": [float(x) for x in args.wise_alphas.split(",") if x.strip()],
            "firewall_registries": fw_registries,
            "qwen4_text_audit": kd_audit,
            "high_k_replay_audit": hk_audit,
            "replay_audit": rep_audit_plan,
            "exclusion_audit": aggregate_exclusion_audits(
                {"kd": kd_audit, "high_k_replay": hk_audit, "replay": rep_audit_plan}
            ),
            "vast_single_gpu_estimate": estimate_single_gpu_vast_cost(
                herb150m_steps=int(args.max_steps),
                gpu_tier=str(args.gpu_tier),
            )["herb_150m_run"],
        }
        print(json.dumps(plan, indent=2))
        return 0

    if args.preflight_audit:
        fw_probe, fw_registries = build_mandatory_holdout_probe_from_args(args)
        unprotected = bool(args.allow_unprotected_no_firewall)
        val_p = args.val_parquet.expanduser()
        gate_failures: list[str] = []
        input_files: list[str] = []

        kd_audit_pf: dict[str, Any] | None = None
        if resolve_parquet_files(kd_patterns):
            t_rows, kd_audit_pf = load_qwen4_kd_parquet_rows(
                kd_patterns,
                modality="text",
                disagreement_policy=args.disagreement_policy,
                min_valid_mass=args.min_valid_mass,
                blocked_eval_index=fw_probe,
                blocked_ids=args.blocked_id,
                blocked_hashes=args.blocked_hash,
            )
            input_files.extend(kd_audit_pf["files"])
        elif not unprotected:
            raise FileNotFoundError(f"No Parquet files matched KD patterns: {[str(x) for x in kd_patterns]}")
        else:
            t_rows = []
            gate_failures.append("missing_kd_parquet_files")

        hk_audit_pf: dict[str, Any] | None = None
        if args.high_k_replay_parquet:
            if resolve_parquet_files(args.high_k_replay_parquet):
                hk_rows, hk_audit_pf = load_qwen4_kd_parquet_rows(
                    args.high_k_replay_parquet,
                    modality="text",
                    disagreement_policy="wclip",
                    min_valid_mass=0.0,
                    max_rows=args.high_k_replay_rows,
                    seed=args.seed,
                    blocked_eval_index=fw_probe,
                    blocked_ids=args.blocked_id,
                    blocked_hashes=args.blocked_hash,
                )
                t_rows.extend(hk_rows)
                input_files.extend(hk_audit_pf["files"])
            elif not unprotected:
                raise FileNotFoundError(f"No High-K replay Parquet files matched: {args.high_k_replay_parquet}")

        if not t_rows and "missing_kd_parquet_files" not in gate_failures:
            gate_failures.append("zero_kd_rows_survived_exclusion")

        rep_audit_pf: dict[str, Any] | None = None
        if int(args.replay_rows) > 0:
            rep_p_pf = (args.replay_parquet or DEFAULT_REPLAY_PARQUET).expanduser()
            if resolve_parquet_files([rep_p_pf]):
                rep_rows_pf, rep_audit_pf = load_replay_parquet_rows(
                    [rep_p_pf],
                    max_rows=int(args.replay_rows),
                    seed=int(args.seed),
                    blocked_eval_index=fw_probe,
                    blocked_ids=args.blocked_id,
                    blocked_hashes=args.blocked_hash,
                )
                input_files.extend(rep_audit_pf["files"])
                if not rep_rows_pf:
                    gate_failures.append("zero_replay_rows_survived_exclusion")
            elif not unprotected:
                raise FileNotFoundError(f"Missing replay Parquet file: {rep_p_pf}")

        if val_p.is_file():
            input_files.append(str(val_p))

        report = build_preflight_audit_report(
            entry_point="scripts/train_herb150m_qwen4_kd.py",
            input_files=input_files,
            firewall_registries=fw_registries,
            stream_audits={"kd": kd_audit_pf, "high_k_replay": hk_audit_pf, "replay": rep_audit_pf},
            allow_unprotected_no_firewall=unprotected,
            gate_failure_reasons=gate_failures,
            extra={"recipe": str(args.recipe), "recipe_violations": violations},
        )
        print(json.dumps(report, indent=2))
        return 0 if report["gate_pass"] else 2

    fw_probe, fw_registries = build_mandatory_holdout_probe_from_args(args)
    val_p = args.val_parquet.expanduser()
    if args.calibration:
        _validate_calibration_parquet(val_p)

    target_rows, kd_audit_live = load_qwen4_kd_parquet_rows(
        kd_patterns,
        modality="text",
        disagreement_policy=args.disagreement_policy,
        min_valid_mass=args.min_valid_mass,
        blocked_eval_index=fw_probe,
        blocked_ids=args.blocked_id,
        blocked_hashes=args.blocked_hash,
    )
    hk_audit_live: dict[str, Any] | None = None
    if args.high_k_replay_parquet:
        hk_rows, hk_audit_live = load_qwen4_kd_parquet_rows(
            args.high_k_replay_parquet,
            modality="text",
            disagreement_policy="wclip",
            min_valid_mass=0.0,
            max_rows=args.high_k_replay_rows,
            seed=args.seed,
            blocked_eval_index=fw_probe,
            blocked_ids=args.blocked_id,
            blocked_hashes=args.blocked_hash,
        )
        target_rows.extend(hk_rows)
    if not target_rows:
        raise ValueError("Fail-closed: 0 target rows survived KD and exclusion filters.")

    replay_rows: list[dict[str, Any]] = []
    replay_audit_live: dict[str, Any] | None = None
    if int(args.replay_rows) > 0:
        rep_p_live = (args.replay_parquet or DEFAULT_REPLAY_PARQUET).expanduser()
        replay_rows, replay_audit_live = load_replay_parquet_rows(
            [rep_p_live],
            max_rows=int(args.replay_rows),
            seed=int(args.seed),
            blocked_eval_index=fw_probe,
            blocked_ids=args.blocked_id,
            blocked_hashes=args.blocked_hash,
        )
        if not replay_rows:
            raise ValueError("Fail-closed: 0 replay rows survived row-level exclusion filters.")

    exclusion_audit = aggregate_exclusion_audits(
        {"kd": kd_audit_live, "high_k_replay": hk_audit_live, "replay": replay_audit_live}
    )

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
    for alpha_str in args.wise_alphas.split(","):
        if not alpha_str.strip():
            continue
        alpha = float(alpha_str.strip())
        c_dir = raw_donor_dir if abs(alpha - 1.0) <= 1e-6 else build_wise_ft_blend(
            base_dir, raw_donor_dir, out_dir / f"wise_a{int(round(alpha * 100)):03d}", alpha
        )
        if args.calibration:
            cal_res = fit_bundle_calibrator_on_val(c_dir, val_p)
            if (
                not isinstance(cal_res, Mapping)
                or cal_res.get("skipped")
                or ("n_eval" in cal_res and int(cal_res["n_eval"]) <= 0)
            ):
                raise RuntimeError(
                    f"Fail-closed: calibration did not evaluate any validation examples ({cal_res!r}) on {val_p}"
                )
        else:
            cal_res = {"skipped": "disabled_by_diagnostic_flag"}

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

    if args.run_fixed1k_gate:
        survivors = [c for c in candidates if c["fixed1k_gate"].get("passes_non_regression") is True]
        best_survivor = (
            max(survivors, key=lambda c: float(c["fixed1k_gate"]["measured_fixed1k_di"]))
            if survivors
            else None
        )
        gate_passed = len(survivors) > 0
        failure_reason = None if gate_passed else "zero_candidates_passed_fixed1k_parity_gate"
    else:
        survivors = []
        best_survivor = None
        gate_passed = True
        failure_reason = None

    summary = {
        "recipe": str(args.recipe),
        "prod_baselines": HERB150M_PROD_BASELINES,
        "registry_digests": extract_registry_digests(fw_registries)[0],
        "firewall_registries": fw_registries,
        "kd_audit": kd_audit_live,
        "high_k_replay_audit": hk_audit_live,
        "replay_audit": replay_audit_live,
        "exclusion_audit": exclusion_audit,
        "train_meta": train_meta,
        "candidates": candidates,
        "promoted_survivors": [
            {
                "alpha": s["alpha"],
                "ckpt_dir": s["ckpt_dir"],
                "measured_fixed1k_di": s["fixed1k_gate"]["measured_fixed1k_di"],
            }
            for s in survivors
        ],
        "num_survivors": len(survivors),
        "best_survivor": (
            {
                "alpha": best_survivor["alpha"],
                "ckpt_dir": best_survivor["ckpt_dir"],
                "measured_fixed1k_di": best_survivor["fixed1k_gate"]["measured_fixed1k_di"],
            }
            if best_survivor is not None
            else None
        ),
        "gate_passed": gate_passed,
        "failure_reason": failure_reason,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if args.run_fixed1k_gate and not gate_passed:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
