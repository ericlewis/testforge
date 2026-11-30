#!/usr/bin/env python3
"""Herb-150M v1.1.4 4-Stage Research & Release-Staging Campaign (Stages 2 -> 1 -> 3 -> 4).

Stage 2: Multi-Lineage TIES-DSBM + val_balanced Calibration Tournament (zero training)
Stage 1: Order-Invariance Self-Distillation (o4 -> o1 + perm_consistency_kl_loss, 32k flat flex_attention)
Stage 3: Surgical 32k Pure-LwF Specialists for 0.00-Skill Floor Benchmarks (#9, #30, #43, #45)
Stage 4: Full v1.1.4 Release Gates, o2_m2 Audit, and Local FP8/INT8 Quant Staging (no Hub push)
"""

from __future__ import annotations

import argparse
import collections
import gc
import gzip
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

# Load ~/.config/testforge/secrets.env silently without ever printing values
_SEC_PATH = Path("~/.config/testforge/secrets.env").expanduser()
if _SEC_PATH.is_file():
    for _line in _SEC_PATH.read_text(encoding="utf-8").splitlines():
        if "=" in _line and not _line.strip().startswith("#"):
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip("\"'"))

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from testforge.eval.representative_subset import stage_proxy_eval_dir
from testforge.flywheel.active_mining import _json_safe_row, is_clean_teacher_label
from testforge.flywheel.autoresearch_data import (
    EvalItem,
    EvalSplit,
    _parse_row_to_eval_items,
    build_family_stratified_split,
    load_eval_items,
)
from testforge.training.lwf_lab import (
    LwFTrainConfig,
    average_permuted_choice_predictions,
    fit_bundle_calibrator_on_val,
    pack_length_bucketed_batches,
    resolve_collate_attention_mode,
    ties_dsbm_merge,
    train_lwf_arm,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_autoresearch_daemon_8gpu import (  # noqa: E402
    _atomic_replace_dir,
    _atomic_write_json,
    _parse_di03_index,
)
from run_autoresearch_lab_8gpu import (  # noqa: E402
    EXCLUDED_EVAL_SOURCE_NAMES,
    _build_full_di03_firewall,
    _compute_benchmark_deltas,
)


V113_REF_AREAS: dict[str, float] = {
    "knowledge": 0.1414,
    "language": 0.4544,
    "retrieval": 0.6554,
    "tools": 0.6167,
    "arts": 0.3165,
}
V113_REF_O1 = 42.96

TARGET_BENCHMARK_CIDS: tuple[str, ...] = ("9", "30", "40", "43", "45")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_sha256sums(bdir: Path) -> None:
    sums_path = bdir / "SHA256SUMS"
    if sums_path.exists():
        sums_path.unlink()
    lines = []
    for p in sorted(bdir.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS":
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{h}  {p.name}")
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run(["sha256sum", "-c", "SHA256SUMS", "--quiet"], cwd=str(bdir), check=True)


def materialize_hf_bundle(ckpt_dir: Path, dst_dir: Path, template_dir: Path) -> Path:
    """Builds a self-contained AutoModelForMultipleChoice + TypedDecisionModel bundle from weights."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(template_dir, dst_dir)
    for fname in ("model.safetensors", "joint_head.safetensors", "joint_head_config.json", "decision_config.json"):
        src = Path(ckpt_dir) / fname
        if src.is_file():
            shutil.copy2(src, dst_dir / fname)
    dc_path = dst_dir / "decision_config.json"
    if dc_path.is_file():
        dc = json.loads(dc_path.read_text(encoding="utf-8"))
        dc["backbone_id"] = "ericlewis/herb-150m"
        dc_path.write_text(json.dumps(dc, indent=2) + "\n", encoding="utf-8")
    _write_sha256sums(dst_dir)
    return dst_dir


def _extract_benchmarks_map(idx_path: Path, cids: Sequence[str] = TARGET_BENCHMARK_CIDS) -> dict[str, dict[str, float]]:
    if not idx_path.is_file():
        return {}
    obj = json.loads(idx_path.read_text(encoding="utf-8"))
    bm = obj.get("benchmarks") or {}
    out: dict[str, dict[str, float]] = {}
    for cid in cids:
        v = bm.get(str(cid))
        if isinstance(v, dict):
            out[str(cid)] = {
                "skill": round(float(v.get("skill", 0.0) or 0.0), 4),
                "raw": round(float(v.get("raw", 0.0) or 0.0), 4),
            }
    return out


def _run_di03_eval(
    model_dir: Path,
    name: str,
    run_dir: Path,
    out_json: Path,
    *,
    mode: str = "fixed1k",
    eval_dir: Path,
    suite_dir: Path,
    kit_dir: Path,
    gpus: int = 8,
    orders: int = 1,
    orders_margin: float = 0.0,
    attn_impl: str = "sdpa",
) -> dict[str, Any]:
    """Runs 8-GPU DI 0.3 eval with exact comparability + None-latency sanitization."""
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "testforge.eval.native_di03_8gpu",
        "--mode",
        mode,
        "--model-dir",
        str(model_dir),
        "--name",
        name,
        "--out-dir",
        str(run_dir),
        "--eval-dir",
        str(eval_dir),
        "--kit-dir",
        str(kit_dir),
        "--gpus",
        str(gpus),
        "--attn-implementation",
        attn_impl,
        "--max-seq-len",
        "32768",
        "--orders",
        str(orders),
        "--no-wandb",
    ]
    if orders_margin > 0.0:
        cmd.extend(["--orders-margin", str(orders_margin)])
    if mode == "full":
        cmd.extend(["--suite-dir", str(suite_dir)])

    t0 = time.perf_counter()
    raw_path = run_dir / ("results.jsonl.gz" if mode == "full" else "results.jsonl")
    log_path = run_dir / "native_di03.log"
    if not raw_path.is_file():
        print(
            f"[8gpu] DI 0.3 {mode} ({attn_impl}, orders={orders}, m={orders_margin}) {name}: {model_dir}",
            flush=True,
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        log_path.write_text(combined, encoding="utf-8")
        if not raw_path.is_file():
            tail = "\n".join(combined.strip().splitlines()[-20:])
            raise FileNotFoundError(f"DI 0.3 {mode} failed (rc={proc.returncode}):\n{tail}")

    san_path = run_dir / ("results_sanitized.jsonl.gz" if mode == "full" else "results_sanitized.jsonl")
    in_open = (lambda p: gzip.open(p, "rt", encoding="utf-8")) if mode == "full" else (lambda p: p.open("r", encoding="utf-8"))
    out_open = (lambda p: gzip.open(p, "wt", encoding="utf-8", compresslevel=3)) if mode == "full" else (lambda p: p.open("w", encoding="utf-8"))
    with in_open(raw_path) as fin, out_open(san_path) as fout:
        for line in fin:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("http_wall_ms") is None:
                obj.pop("http_wall_ms", None)
            if obj.get("total_wall_ms") is None:
                cw = obj.get("chunk_wall_ms")
                cr = max(1, int(obj.get("chunk_rows") or 1))
                obj["total_wall_ms"] = round(float(cw) / cr, 3) if cw is not None else 0.0
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")

    if str(kit_dir) not in sys.path:
        sys.path.insert(0, str(kit_dir))
    from decision_index import editions
    from decision_index.pipeline import score_run
    from decision_index.suite.io import Suite

    if mode == "fixed1k":
        with gzip.open(eval_dir / "fixed-1k.jsonl.gz", "rt", encoding="utf-8") as fh:
            fixed_rows = [json.loads(line) for line in fh if line.strip()]

        class _Sample:
            edition = editions.get("0.3")

            def rows(self, apply_exclusions: bool = False):
                return iter(fixed_rows)

        sample_obj: Any = _Sample()
    else:
        sample_obj = Suite(suite_dir, "0.3")

    scored_dir = run_dir / "scored"
    scored_dir.mkdir(parents=True, exist_ok=True)
    score_run(sample_obj, san_path, name, scored_dir)
    idx_path = scored_dir / "index.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(idx_path, out_json)

    # Free bulky per-row jsonl after scoring so /dev/shm stays light
    for p in (raw_path, san_path):
        if p.is_file():
            p.unlink()

    summary = _parse_di03_index(idx_path, name, mode, elapsed_s=time.perf_counter() - t0)
    summary["target_benchmarks"] = _extract_benchmarks_map(idx_path)
    summary["index_path"] = str(out_json)
    print(
        f"[8gpu] DI 0.3 {mode:7s} {name:28s}: skill={summary['balanced_skill']:.2f} "
        f"raw={summary['balanced_raw']:.2f} areas={summary['areas']} ({summary['elapsed_s']:.1f}s)",
        flush=True,
    )
    return summary


def eval_release_gates(
    ckpt_dir: Path,
    template_dir: Path,
    val_pq: Path,
    eval_sealed_path: Path,
    scratch_dir: Path,
    *,
    run_stability_probe: bool = True,
) -> dict[str, Any]:
    """Runs val_balanced, eval_sealed, Invoice #418, Ticket, pipeline check, and 20x6 choice stability."""
    import itertools
    from testforge.flywheel.negation_noul_pack import read_pack_jsonl
    from transformers import AutoModelForMultipleChoice, pipeline
    from sweep_wise_push43 import build_val_requests, eval_bundle

    bundle_view = scratch_dir / "_gate_bundle"
    materialize_hf_bundle(ckpt_dir, bundle_view, template_dir)

    eval_rows = read_pack_jsonl(str(eval_sealed_path))
    val_reqs, val_meta = build_val_requests(val_pq)

    res = eval_bundle(bundle_view, eval_rows, val_reqs, val_meta)

    model = AutoModelForMultipleChoice.from_pretrained(
        str(bundle_view), trust_remote_code=True, dtype=torch.bfloat16
    ).to("cuda:0").eval()
    with torch.inference_mode():
        tkt = model.predict(
            "Customer writes: Production Redis cluster is throwing OOM errors on eu-west-1 since 09:14 UTC and our users cannot log in. Please confirm you are investigating and send an ETA.",
            {
                "queue": {
                    "type": "choice",
                    "instructions": "Which support queue?",
                    "options": {"billing": "Billing", "infra": "Infrastructure", "sales": "Sales"},
                },
                "needs_reply": {"type": "noul", "instructions": "Does this ticket need a reply?"},
                "urgency": {
                    "type": "score",
                    "instructions": "How urgent is this issue (0=low, 2=critical)?",
                    "levels": {"0": "Low", "1": "Medium", "2": "Critical"},
                },
            },
        )["answers"]

        stability: dict[str, Any] = {}
        if run_stability_probe:
            # 20 multi-option choice prompts (>=3 options) across 6 permutations matching 20x6 check
            tbl = pq.read_table(str(val_pq))
            choice_prompts: list[tuple[Any, str, dict[str, Any]]] = []
            for st_raw, qs_raw in zip(tbl["state"].to_pylist(), tbl["questions"].to_pylist()):
                qmap = json.loads(qs_raw)
                for qk, qv in qmap.items():
                    if str(qv.get("type", "")).lower() == "choice":
                        opts = qv.get("options", qv.get("criteria"))
                        if isinstance(opts, dict) and len(opts) >= 3:
                            choice_prompts.append((st_raw, qv["instructions"], opts))
                            break
                if len(choice_prompts) >= 20:
                    break

            flips = 0
            max_prob_diff = 0.0
            mean_l1_list: list[float] = []
            for st_raw, instr, opts in choice_prompts:
                keys = list(opts.keys())
                base_perms = list(itertools.islice(itertools.permutations(range(len(keys))), 6))
                if len(keys) == 2:
                    base_perms = [(0, 1), (1, 0)]
                pass_winners: list[str] = []
                pass_probs: list[dict[str, float]] = []
                for perm in base_perms:
                    perm_opts = {keys[j]: opts[keys[j]] for j in perm}
                    ans = model.predict(
                        st_raw,
                        {"q": {"type": "choice", "instructions": instr, "options": perm_opts}},
                    )["answers"]["q"]
                    pass_winners.append(str(ans["choice"]))
                    pass_probs.append({k: float(ans["probabilities"][k]) for k in keys})
                if len(set(pass_winners)) > 1:
                    flips += 1
                p0 = pass_probs[0]
                for pr in pass_probs[1:]:
                    max_prob_diff = max(max_prob_diff, max(abs(pr[k] - p0[k]) for k in keys))
                    mean_l1_list.append(sum(abs(pr[k] - p0[k]) for k in keys))
            stability = {
                "n_prompts": len(choice_prompts),
                "orders_1_flips": flips,
                "max_abs_prob_diff": round(max_prob_diff, 6),
                "mean_l1": round(sum(mean_l1_list) / max(1, len(mean_l1_list)), 6),
            }
    del model
    torch.cuda.empty_cache()

    pipe = pipeline("decision", model=str(bundle_view), trust_remote_code=True, device=0, dtype=torch.bfloat16)
    pout = pipe(
        {
            "state": "Invoice #418 ($240.00) was paid on 2026-11-26 via ACH.",
            "questions": {"unpaid": {"type": "noul", "instructions": "Is the invoice unpaid?"}},
        }
    )
    del pipe
    torch.cuda.empty_cache()
    shutil.rmtree(bundle_view, ignore_errors=True)

    vb = res["val_balanced"]["overall"]
    ticket_ok = tkt["queue"]["choice"] == "infra" and bool(tkt["needs_reply"]["noul"] >= 0.5)
    gate_ok = (
        vb["accuracy"] >= 0.859
        and res["eval_sealed_acc"] >= 0.990625
        and res["anchor_paid_unpaid_interrog"] == 1.0
        and (not res["ex418_unpaid"])
        and res["ex418_method"] == "ach"
        and ticket_ok
        and bool(pout)
    )
    return {
        "gate_ok": bool(gate_ok),
        "val_acc": round(float(vb["accuracy"]), 6),
        "val_soft_nll": round(float(vb["soft_nll"]), 6),
        "val_brier": round(float(vb["brier"]), 6),
        "val_ece": round(float(vb["ece"]), 6),
        "eval_sealed_acc": round(float(res["eval_sealed_acc"]), 6),
        "eval_sealed_brier": round(float(res["eval_sealed_brier"]), 6),
        "anchor_paid_unpaid_interrog": res["anchor_paid_unpaid_interrog"],
        "ex418": {"unpaid": res["ex418_unpaid"], "p_true": round(res["ex418_p_true"], 6), "method": res["ex418_method"]},
        "ticket": {
            "queue": tkt["queue"]["choice"],
            "needs_reply": bool(tkt["needs_reply"]["noul"] >= 0.5),
            "urgency": tkt["urgency"]["score"],
        },
        "pipeline_ok": bool(pout),
        "stability_20x6": stability,
    }


def _passes_area_floor(areas: Mapping[str, float]) -> tuple[bool, list[str]]:
    bad: list[str] = []
    for k, ref_v in V113_REF_AREAS.items():
        floor = 0.3150 if k == "arts" else (ref_v - 0.0020)
        val = float(areas.get(k, 0.0))
        if val < floor:
            bad.append(f"{k}={val:.4f}<{floor:.4f}")
    return len(bad) == 0, bad


def _is_better_champion(cand_full: Mapping[str, Any], cand_gates: Mapping[str, Any], champ: Mapping[str, Any]) -> tuple[bool, str]:
    ok_areas, bad_areas = _passes_area_floor(cand_full["areas"])
    if not ok_areas:
        return False, f"area_regression:{','.join(bad_areas)}"
    if not cand_gates.get("gate_ok"):
        return False, "release_gate_failed"
    c_sk = float(cand_full["balanced_skill"])
    b_sk = float(champ["full_di03"]["balanced_skill"])
    c_raw = float(cand_full["balanced_raw"])
    b_raw = float(champ["full_di03"]["balanced_raw"])
    c_nll = float(cand_gates["val_soft_nll"])
    b_nll = float(champ["gates"]["val_soft_nll"])
    if c_sk > b_sk:
        return True, f"strict_o1_gain({b_sk:.2f}->{c_sk:.2f})"
    if c_sk == b_sk and c_raw > b_raw and c_nll < b_nll:
        return True, f"tie_o1_better_raw_and_nll(raw:{b_raw:.2f}->{c_raw:.2f},nll:{b_nll:.5f}->{c_nll:.5f})"
    return False, f"not_better(o1={c_sk:.2f} vs {b_sk:.2f}, raw={c_raw:.2f} vs {b_raw:.2f}, nll={c_nll:.5f} vs {b_nll:.5f})"


def _load_or_init_champion(ctx: dict[str, Any]) -> dict[str, Any]:
    champ_json = ctx["persist_dir"] / "champion_state.json"
    champ_dir = Path("/workspace/herb150m_autoresearch_goal/best_v114_checkpoint")
    if champ_json.is_file() and (champ_dir / "model.safetensors").is_file():
        return json.loads(champ_json.read_text(encoding="utf-8"))

    seed_ckpt = Path("/workspace/herb150m_autoresearch_goal/best_balanced_r5_checkpoint")
    materialize_hf_bundle(seed_ckpt, champ_dir, ctx["template_dir"])
    rep8k = _run_di03_eval(
        champ_dir, "init_champ_r5_rep8k", ctx["scratch_dir"] / "init_rep8k",
        ctx["persist_dir"] / "init_champ_rep8k.json",
        mode="fixed1k", eval_dir=ctx["rep8k_eval_dir"], suite_dir=ctx["suite_dir"], kit_dir=ctx["kit_dir"],
    )
    full = _run_di03_eval(
        champ_dir, "init_champ_r5_full", ctx["scratch_dir"] / "init_full",
        ctx["persist_dir"] / "init_champ_full.json",
        mode="full", eval_dir=ctx["eval_dir"], suite_dir=ctx["suite_dir"], kit_dir=ctx["kit_dir"],
    )
    gates = eval_release_gates(champ_dir, ctx["template_dir"], ctx["val_pq"], ctx["eval_sealed"], ctx["scratch_dir"])
    state = {
        "stage": "init_goal_r5",
        "name": "dsbm_r1r4_50_50_s12",
        "ckpt_dir": str(champ_dir),
        "updated_utc": _utc_now(),
        "rep8k": rep8k,
        "full_di03": full,
        "gates": gates,
    }
    _atomic_write_json(champ_json, state)
    return state


def _promote_champion(
    ctx: dict[str, Any],
    *,
    stage_label: str,
    name: str,
    cand_dir: Path,
    rep8k_res: dict[str, Any],
    full_res: dict[str, Any],
    gates_res: dict[str, Any],
) -> dict[str, Any]:
    champ_dir = Path("/workspace/herb150m_autoresearch_goal/best_v114_checkpoint")
    stage_copy = ctx["scratch_dir"] / f"_promote_{name}"
    materialize_hf_bundle(cand_dir, stage_copy, ctx["template_dir"])
    _atomic_replace_dir(stage_copy, champ_dir)
    shutil.rmtree(stage_copy, ignore_errors=True)
    state = {
        "stage": stage_label,
        "name": name,
        "ckpt_dir": str(champ_dir),
        "updated_utc": _utc_now(),
        "rep8k": rep8k_res,
        "full_di03": full_res,
        "gates": gates_res,
    }
    _atomic_write_json(ctx["persist_dir"] / "champion_state.json", state)
    print(
        f"[PROMOTED {stage_label}] new champion={name} | full_o1={full_res['balanced_skill']:.2f} "
        f"raw={full_res['balanced_raw']:.2f} nll={gates_res['val_soft_nll']:.5f}",
        flush=True,
    )
    return state


# =============================================================================
# STAGE 2: Multi-Lineage TIES-DSBM + val_balanced Calibration Tournament
# =============================================================================

def run_stage_2(ctx: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    champ = _load_or_init_champion(ctx)
    sdir = ctx["scratch_dir"] / "stage2_merges"
    sdir.mkdir(parents=True, exist_ok=True)
    print("\n================ STAGE 2: MULTI-LINEAGE TIES-DSBM TOURNAMENT ================", flush=True)

    lineages = {
        "goal_r5": Path("/workspace/herb150m_autoresearch_goal/best_balanced_r5_checkpoint"),
        "goal_r1": Path("/workspace/herb150m_autoresearch_goal/best_full_checkpoint"),
        "v1.1.3": Path("/root/herb_tree_v12/release_v113"),
        "v1.1.1": Path("/root/.cache/huggingface/hub/models--ericlewis--herb-150m/snapshots/5c31cfa8a665247cbcce05eec990663ca1d01a78"),
        "r1_v112_a35": Path("/root/herb_tree_v12/bundle_v12_r1_v112_a35"),
        "r3_step1259": Path("/root/herb_tree_v12/bundle_v12_push43_r3_step1259"),
        "opt3_1_winner": Path("/root/herb_tree_v12/bundle_v12_opt3_1_winner"),
    }

    lineage_rep8k: dict[str, Any] = {}
    for lname, lpath in lineages.items():
        if not (lpath / "model.safetensors").is_file():
            continue
        lineage_rep8k[lname] = _run_di03_eval(
            lpath, f"s2_base_{lname}", sdir / f"rep8k_{lname}", ctx["persist_dir"] / f"s2_base_{lname}_rep8k.json",
            mode="fixed1k", eval_dir=ctx["rep8k_eval_dir"], suite_dir=ctx["suite_dir"], kit_dir=ctx["kit_dir"],
        )

    # Full DI 0.3 reference check on v1.1.1 (sdpa/32k/o1)
    v111_full = _run_di03_eval(
        lineages["v1.1.1"], "s2_v111_full_o1", sdir / "full_v111", ctx["persist_dir"] / "s2_v111_full_o1.json",
        mode="full", eval_dir=ctx["eval_dir"], suite_dir=ctx["suite_dir"], kit_dir=ctx["kit_dir"],
    )

    g5 = lineages["goal_r5"]
    g1 = lineages["goal_r1"]
    v111 = lineages["v1.1.1"]
    r1a35 = lineages["r1_v112_a35"]
    r3s = lineages["r3_step1259"]
    opt31 = lineages["opt3_1_winner"]

    merge_specs = [
        ("m_g5_v111_w35_s0", g5, [(v111, 0.35)], 0, 0.0, 1.0, False, None),
        ("m_g5_v111_w50_s0", g5, [(v111, 0.50)], 0, 0.0, 1.0, False, None),
        ("m_g5_v111_w35_s10", g5, [(v111, 0.35)], 10, 0.0, 0.80, True, 0.65),
        ("m_g5_v111_w45_s12", g5, [(v111, 0.45)], 12, 0.0, 0.80, True, 0.55),
        ("m_g5_v111_w45_s8_lo15", g5, [(v111, 0.45)], 8, 0.15, 0.85, True, 0.55),
        ("m_g5_v111_w35_s14", g5, [(v111, 0.35)], 14, 0.0, 0.75, True, 0.65),
        ("m_g5_v111_r1a35_s12", g5, [(v111, 0.30), (r1a35, 0.20)], 12, 0.0, 0.80, True, 0.55),
        ("m_g5_v111_r3s_s12", g5, [(v111, 0.30), (r3s, 0.25)], 12, 0.0, 0.80, True, 0.55),
        ("m_g5_v111_opt31_s12", g5, [(v111, 0.35), (opt31, 0.15)], 12, 0.0, 0.75, True, 0.60),
        ("m_g5_g1_v111_s10", g5, [(v111, 0.35), (g1, 0.20)], 10, 0.0, 0.80, True, 0.55),
        # Reverse direction: anchor v1.1.1 importing goal_r5 arts/head gains
        ("m_v111_g5_w55_s12", v111, [(g5, 0.55)], 12, 0.25, 0.80, True, 0.45),
        ("m_v111_g5_w65_s8", v111, [(g5, 0.65)], 8, 0.35, 0.85, True, 0.35),
        ("m_v111_g5_w65_s0", v111, [(g5, 0.65)], 0, 0.0, 1.0, False, None),
        ("m_v111_g5_r3s_s10", v111, [(g5, 0.45), (r3s, 0.25)], 10, 0.20, 0.80, True, 0.40),
    ]

    merge_results: list[dict[str, Any]] = []
    for name, anc, dons, sp, lo_a, td, sc, haw in merge_specs:
        mdir = sdir / f"ckpt_{name}"
        ties_dsbm_merge(
            anc,
            dons,
            split_layer=sp,
            lo_alpha=lo_a,
            trim_density=td,
            sign_consensus=sc,
            head_anchor_weight=haw,
            out_dir=mdir,
        )
        rep = _run_di03_eval(
            mdir, f"s2_{name}", sdir / f"rep8k_{name}", sdir / f"rep8k_{name}.json",
            mode="fixed1k", eval_dir=ctx["rep8k_eval_dir"], suite_dir=ctx["suite_dir"], kit_dir=ctx["kit_dir"],
        )
        arts_ok = float(rep["areas"].get("arts", 0.0)) >= float(lineage_rep8k["goal_r5"]["areas"].get("arts", 0.333)) - 0.003
        merge_results.append({"name": name, "ckpt_dir": str(mdir), "rep8k": rep, "arts_ok": arts_ok})

    # Also test calibrated goal_r5 itself alongside top balanced merges
    ranked = sorted(
        merge_results,
        key=lambda x: (x["arts_ok"], float(x["rep8k"]["balanced_skill"]), float(x["rep8k"]["balanced_raw"])),
        reverse=True,
    )
    top3 = ranked[:3]
    full_audits: list[dict[str, Any]] = []
    for cand in top3:
        cdir = Path(cand["ckpt_dir"])
        cal_res = fit_bundle_calibrator_on_val(cdir, ctx["val_pq"])
        full = _run_di03_eval(
            cdir, f"s2_full_{cand['name']}", sdir / f"full_{cand['name']}",
            ctx["persist_dir"] / f"s2_full_{cand['name']}.json",
            mode="full", eval_dir=ctx["eval_dir"], suite_dir=ctx["suite_dir"], kit_dir=ctx["kit_dir"],
        )
        gates = eval_release_gates(cdir, ctx["template_dir"], ctx["val_pq"], ctx["eval_sealed"], sdir)
        deltas = _compute_benchmark_deltas(ctx["v113_full_index"], Path(full["index_path"]))
        full_audits.append({
            "name": cand["name"],
            "rep8k": cand["rep8k"],
            "cal_fit": cal_res,
            "full_di03": full,
            "gates": gates,
            "deltas_vs_v113": deltas,
        })
        better, reason = _is_better_champion(full, gates, champ)
        print(f"[Stage 2 Full] {cand['name']}: o1={full['balanced_skill']:.2f} raw={full['balanced_raw']:.2f} promote={better} ({reason})", flush=True)
        if better:
            champ = _promote_champion(
                ctx, stage_label="stage_2", name=cand["name"], cand_dir=cdir,
                rep8k_res=cand["rep8k"], full_res=full, gates_res=gates,
            )

    summary = {
        "stage": 2,
        "updated_utc": _utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "lineage_rep8k": lineage_rep8k,
        "v111_full_o1": v111_full,
        "merge_rep8k": [{"name": m["name"], "arts_ok": m["arts_ok"], "rep8k": m["rep8k"]} for m in ranked],
        "full_audits": full_audits,
        "champion_after": {"name": champ["name"], "o1": champ["full_di03"]["balanced_skill"], "raw": champ["full_di03"]["balanced_raw"]},
    }
    _atomic_write_json(ctx["persist_dir"] / "stage2_summary.json", summary)
    shutil.rmtree(sdir, ignore_errors=True)
    return summary


# =============================================================================
# STAGE 1: Order-Invariance Self-Distillation (o4 -> o1 + perm_consistency)
# =============================================================================

def _s1_o4_score_worker(args: argparse.Namespace) -> None:
    """GPU worker: scores shard of clean choice rows across <=4 permutations to compute o4 soft targets."""
    import torch
    from transformers import AutoTokenizer
    from testforge.calibration.calibrator import LogCardinalityTemperatureCalibrator
    from testforge.eval.native_di03_8gpu import _option_orders
    from testforge.modeling.decision_model import TypedDecisionModel, _has_flex_attn
    from testforge.modeling.sequence import build_prefix_tree_sequence
    from testforge.training.train_from_scratch import (
        TokenizedTreeItem,
        collate_tree_batch,
        parse_tern_parquet_row,
        resolve_prepend_bos,
        resolve_sep_token_id,
    )

    shard_in = Path(args.s1_score_in)
    shard_out = Path(args.s1_score_out)
    ckpt_dir = Path(args.s1_ckpt)
    rows = pq.read_table(str(shard_in)).to_pylist()
    if not rows:
        pq.write_table(pa.Table.from_pylist([]), str(shard_out))
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    attn_impl = "flex_attention" if (device.type == "cuda" and _has_flex_attn()) else "sdpa"
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir), trust_remote_code=True, local_files_only=True)
    model = TypedDecisionModel.from_hf_pretrained(
        str(ckpt_dir), trust_remote_code=True, attn_implementation=attn_impl
    ).to(device).eval()

    dc = model.decision_config
    render_format = str(getattr(dc, "render_format", "lean_start") or "lean_start")
    layout = str(getattr(dc, "layout", "state_first") or "state_first")
    cal_a = list(getattr(dc, "cal_a", [0.0, 0.0, 0.0]) or [0.0, 0.0, 0.0])
    cal_b = list(getattr(dc, "cal_b", [0.0, 0.0, 0.0]) or [0.0, 0.0, 0.0])
    cal = LogCardinalityTemperatureCalibrator(a=cal_a, b=cal_b) if any(abs(x) > 1e-9 for x in (*cal_a, *cal_b)) else None

    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    sep_id = resolve_sep_token_id(tok, model.backbone_spec.model_type)
    bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.cls_token_id
    need_bos = resolve_prepend_bos(model.backbone_spec.model_type, render_format)
    win = model.backbone_spec.local_window_radius
    allow_s2q = bool(getattr(dc, "allow_state_to_single_q", False))
    batch_attn_mode = resolve_collate_attention_mode(str(getattr(dc, "sequence", "sequential")))
    actual_attn_impl = str(getattr(getattr(model.backbone, "config", None), "_attn_implementation", attn_impl))
    skip_dense = batch_attn_mode == "flat" and actual_attn_impl in ("flash_attention_2", "flex_attention")

    max_seq_len = 32768
    sep_unit = 1 if sep_id is not None else 0
    bos_unit = 1 if (need_bos and bos_id is not None) else 0

    # Prepare one entry per choice question, plus all permutations
    q_records: list[dict[str, Any]] = []
    perm_items: list[tuple[TokenizedTreeItem, tuple[int, int, list[int]]]] = []

    for r_idx, row in enumerate(rows):
        parsed, _q = parse_tern_parquet_row(row, render_format=render_format)
        if not parsed:
            continue
        state_text = parsed[0]["state_text"]
        raw_s_ids = tok.encode(state_text, add_special_tokens=False)
        for ex in parsed:
            dq = ex["question"]
            if dq.kind != "choice" or len(dq.options) < 2:
                continue
            from testforge.core.rendering import (
                render_option_compact,
                render_option_lean_start,
                render_option_plain,
                render_question_compact,
                render_question_lean_start,
                render_question_plain,
            )
            if render_format == "lean_start":
                q_str = render_question_lean_start(dq)
                opt_strs = [render_option_lean_start(o) for o in dq.options]
            elif render_format == "plain":
                q_str = render_question_plain(dq)
                opt_strs = [render_option_plain(o, "choice", oi) for oi, o in enumerate(dq.options)]
            else:
                q_str = render_question_compact(dq)
                opt_strs = [render_option_compact(o, "choice", oi) for oi, o in enumerate(dq.options)]
            q_ids = tok.encode(q_str, add_special_tokens=False)
            o_ids = [tok.encode(s, add_special_tokens=False) for s in opt_strs]
            k = len(o_ids)
            qo_len = len(q_ids) + sum(len(o) for o in o_ids) + sep_unit * (1 + k)
            if qo_len + bos_unit >= max_seq_len:
                continue

            q_rec_idx = len(q_records)
            perms = _option_orders(k, 4)
            q_records.append({
                "row": row,
                "qid": str(dq.qid),
                "opt_ids": [str(opt.id) for opt in dq.options],
                "gold_probs": list(dq.target_probs),
                "n_perms": len(perms),
                "perm_logits": [None] * len(perms),
                "perms": perms,
            })
            if layout == "state_first":
                s_in = ([int(bos_id)] + list(raw_s_ids)) if bos_unit else list(raw_s_ids)
                seq_bos = None
            else:
                s_in = list(raw_s_ids)
                seq_bos = int(bos_id) if bos_unit else None
            for p_idx, perm in enumerate(perms):
                perm_o = [o_ids[j] for j in perm]
                seq = build_prefix_tree_sequence(
                    state_ids=s_in,
                    question_ids_list=[q_ids],
                    option_ids_nested=[perm_o],
                    max_seq_len=max_seq_len,
                    pad_token_id=pad_id,
                    pad_multiple=1,
                    bos_token_id=seq_bos,
                    sep_token_id=sep_id,
                    layout=layout,  # type: ignore[arg-type]
                )
                it = TokenizedTreeItem(
                    seq=seq,
                    q_type=0,
                    target_probs=[1.0 / k] * k,
                    state_truncated=(len(s_in) > (max_seq_len - qo_len - (bos_unit if seq_bos is not None else 0))),
                    source_index=q_rec_idx,
                )
                perm_items.append((it, (q_rec_idx, p_idx, perm)))

    if not perm_items:
        pq.write_table(pa.Table.from_pylist([]), str(shard_out))
        return

    meta_map = {id(it): meta for it, meta in perm_items}
    batches = pack_length_bucketed_batches(
        [(it, False) for it, _ in perm_items],
        max_batch_size=16,
        max_tokens_per_batch=32768,
        seed=0,
    )
    with torch.inference_mode():
        for pair_chunk in batches:
            chunk = [p[0] for p in pair_chunk]
            max_u = max(int(it.seq.unpadded_len) for it in chunk)
            pad_mult = 2048 if (skip_dense and max_u > 8192) else (512 if (skip_dense and max_u > 2048) else 64)
            batch = collate_tree_batch(
                chunk,
                local_window_radius=win,
                pad_token_id=pad_id,
                pad_multiple=pad_mult,
                option_pad_multiple=4,
                allow_state_to_single_q=allow_s2q,
                attention_mode=batch_attn_mode,
                skip_dense_masks=skip_dense,
                device=device,
            )
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model.forward_tree_batch(batch)
            else:
                out = model.forward_tree_batch(batch)
            z_np = out.detach().float().cpu().numpy()
            k_np = batch["q_num_opts"].detach().cpu().numpy()
            for bi, it in enumerate(chunk):
                q_rec_idx, p_idx, _perm = meta_map[id(it)]
                k_i = int(k_np[bi])
                q_records[q_rec_idx]["perm_logits"][p_idx] = z_np[bi, :k_i].tolist()

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Reassemble row-level o4 outputs keyed by str(opt_id)
    by_row_key: dict[tuple[str, str], dict[str, Any]] = {}
    stats = {"scored_q": 0, "o1_correct": 0, "o4_correct": 0, "flips": 0, "order_l1s": []}
    for rec in q_records:
        if any(x is None for x in rec["perm_logits"]):
            continue
        k_i = len(rec["opt_ids"])
        temp = float(cal.temperature(0, k_i)) if cal is not None else 1.0
        avg = average_permuted_choice_predictions(rec["perm_logits"], rec["perms"], temperature=temp)
        gold_top = int(np.argmax(rec["gold_probs"]))
        o1_top = int(np.argmax(avg["o1_probs"]))
        o4_top = int(np.argmax(avg["o4_probs"]))
        stats["scored_q"] += 1
        stats["o1_correct"] += int(o1_top == gold_top)
        stats["o4_correct"] += int(o4_top == gold_top)
        stats["flips"] += int(bool(avg["argmax_flip"]))
        stats["order_l1s"].append(float(avg["order_l1"]))

        row = rec["row"]
        rk = (str(row.get("id") or ""), str(id(row)))
        if rk not in by_row_key:
            out_r = _json_safe_row(row)
            out_r["_tp"] = {}
            out_r["_tl"] = {}
            out_r["_max_l1"] = 0.0
            out_r["_flip"] = False
            out_r["_o1_ok"] = int(o1_top == gold_top)
            out_r["_o4_ok"] = int(o4_top == gold_top)
            by_row_key[rk] = out_r
        entry = by_row_key[rk]
        entry["_tp"][rec["qid"]] = {oid: float(avg["o4_probs"][j]) for j, oid in enumerate(rec["opt_ids"])}
        entry["_tl"][rec["qid"]] = {oid: float(avg["o4_logits"][j]) for j, oid in enumerate(rec["opt_ids"])}
        entry["_max_l1"] = max(float(entry["_max_l1"]), float(avg["order_l1"]))
        entry["_flip"] = bool(entry["_flip"] or avg["argmax_flip"])
        entry["_o1_ok"] = int(min(int(entry["_o1_ok"]), int(o1_top == gold_top)))
        entry["_o4_ok"] = int(min(int(entry["_o4_ok"]), int(o4_top == gold_top)))

    out_rows: list[dict[str, Any]] = []
    for entry in by_row_key.values():
        tp_map = entry.pop("_tp")
        tl_map = entry.pop("_tl")
        kept_qids = set(tp_map.keys())
        q_raw = entry.get("questions")
        g_raw = entry.get("gold")
        q_obj = json.loads(q_raw) if isinstance(q_raw, str) else dict(q_raw or {})
        g_obj = json.loads(g_raw) if isinstance(g_raw, str) else dict(g_raw or {})
        entry["questions"] = json.dumps({k: v for k, v in q_obj.items() if str(k) in kept_qids}, ensure_ascii=False)
        entry["gold"] = json.dumps({k: v for k, v in g_obj.items() if str(k) in kept_qids}, ensure_ascii=False)
        entry["teacher_probs"] = json.dumps(tp_map, ensure_ascii=False)
        entry["teacher_logits"] = json.dumps(tl_map, ensure_ascii=False)
        entry["order_l1"] = float(entry.pop("_max_l1"))
        entry["argmax_flip"] = bool(entry.pop("_flip"))
        entry["o1_correct"] = int(entry.pop("_o1_ok"))
        entry["o4_correct"] = int(entry.pop("_o4_ok"))
        out_rows.append(entry)

    pq.write_table(pa.Table.from_pylist(out_rows), str(shard_out), compression="zstd")
    meta_out = {
        "scored_q": stats["scored_q"],
        "rows_written": len(out_rows),
        "o1_correct": stats["o1_correct"],
        "o4_correct": stats["o4_correct"],
        "flips": stats["flips"],
        "mean_l1": round(sum(stats["order_l1s"]) / max(1, len(stats["order_l1s"])), 6),
    }
    shard_out.with_suffix(".stats.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")


def _s1_arm_specs(seed: int) -> list[dict[str, Any]]:
    return [
        {
            "name": "s1_o4_unstab_pk50_lwf15_16k",
            "target_kind": "unstable",
            "cfg": LwFTrainConfig(
                max_steps=220, batch_size=12, grad_accum=4, max_seq_len=16384, max_tokens_per_batch=24576,
                gradient_checkpointing=False, encoder_lr=4.0e-6, head_lr=2.5e-5, llrd=0.74,
                slice_upsample_ratio=0.30, distill_mode="temp_kl", alpha_kd=1.0, tau=1.5,
                beta_lwf=1.5, tau_lwf=2.0, replay_kd_weight=0.0,
                perm_consistency_weight=0.50, perm_consistency_frac=0.60, perm_consistency_temp=1.0,
                ema_mode="polyak", polyak_decay=0.992, seed=seed + 101,
            ).to_dict(),
        },
        {
            "name": "s1_o4_unstab_pk100_lwf20_16k",
            "target_kind": "unstable",
            "cfg": LwFTrainConfig(
                max_steps=240, batch_size=12, grad_accum=4, max_seq_len=16384, max_tokens_per_batch=24576,
                gradient_checkpointing=False, encoder_lr=4.0e-6, head_lr=2.5e-5, llrd=0.74,
                slice_upsample_ratio=0.30, distill_mode="temp_kl", alpha_kd=1.0, tau=1.5,
                beta_lwf=2.0, tau_lwf=2.0, replay_kd_weight=0.0,
                perm_consistency_weight=1.0, perm_consistency_frac=0.80, perm_consistency_temp=1.0,
                ema_mode="polyak", polyak_decay=0.992, seed=seed + 102,
            ).to_dict(),
        },
        {
            "name": "s1_o4_unstab_pk35_f12_32k",
            "target_kind": "unstable",
            "cfg": LwFTrainConfig(
                max_steps=220, batch_size=12, grad_accum=4, max_seq_len=32768, max_tokens_per_batch=32768,
                gradient_checkpointing=False, encoder_lr=4.2e-6, head_lr=2.8e-5, llrd=0.76,
                slice_upsample_ratio=0.30, distill_mode="temp_kl", alpha_kd=1.0, tau=1.5,
                beta_lwf=1.5, tau_lwf=2.0, replay_kd_weight=0.0, freeze_below_layer=12,
                perm_consistency_weight=0.35, perm_consistency_frac=0.60, perm_consistency_temp=1.0,
                ema_mode="polyak", polyak_decay=0.992, seed=seed + 103,
            ).to_dict(),
        },
        {
            "name": "s1_o4_unstab_pk50_gold20_16k",
            "target_kind": "unstable",
            "cfg": LwFTrainConfig(
                max_steps=220, batch_size=12, grad_accum=4, max_seq_len=16384, max_tokens_per_batch=24576,
                gradient_checkpointing=False, encoder_lr=4.0e-6, head_lr=2.5e-5, llrd=0.74,
                slice_upsample_ratio=0.30, distill_mode="switch_dual_t", alpha_kd=0.80, tau=2.0,
                beta_lwf=1.5, tau_lwf=2.0, replay_kd_weight=0.0,
                perm_consistency_weight=0.50, perm_consistency_frac=0.60, perm_consistency_temp=1.0,
                ema_mode="polyak", polyak_decay=0.992, seed=seed + 104,
            ).to_dict(),
        },
        {
            "name": "s1_o4_all_pk50_lwf15_32k",
            "target_kind": "all",
            "cfg": LwFTrainConfig(
                max_steps=260, batch_size=12, grad_accum=4, max_seq_len=32768, max_tokens_per_batch=32768,
                gradient_checkpointing=False, encoder_lr=3.5e-6, head_lr=2.2e-5, llrd=0.74,
                slice_upsample_ratio=0.35, distill_mode="temp_kl", alpha_kd=1.0, tau=1.5,
                beta_lwf=1.5, tau_lwf=2.0, replay_kd_weight=0.0,
                perm_consistency_weight=0.50, perm_consistency_frac=0.50, perm_consistency_temp=1.0,
                ema_mode="polyak", polyak_decay=0.992, seed=seed + 105,
            ).to_dict(),
        },
        {
            "name": "s1_o4_all_pk0_lwf15_32k",
            "target_kind": "all",
            "cfg": LwFTrainConfig(
                max_steps=260, batch_size=12, grad_accum=4, max_seq_len=32768, max_tokens_per_batch=32768,
                gradient_checkpointing=False, encoder_lr=3.5e-6, head_lr=2.2e-5, llrd=0.74,
                slice_upsample_ratio=0.35, distill_mode="temp_kl", alpha_kd=1.0, tau=1.5,
                beta_lwf=1.5, tau_lwf=2.0, replay_kd_weight=0.0,
                perm_consistency_weight=0.0, perm_consistency_frac=0.0, perm_consistency_temp=1.0,
                ema_mode="polyak", polyak_decay=0.992, seed=seed + 106,
            ).to_dict(),
        },
        {
            "name": "s1_o4_unstab_pk75_f16_16k",
            "target_kind": "unstable",
            "cfg": LwFTrainConfig(
                max_steps=240, batch_size=12, grad_accum=4, max_seq_len=16384, max_tokens_per_batch=24576,
                gradient_checkpointing=False, encoder_lr=5.0e-6, head_lr=3.2e-5, llrd=0.78,
                slice_upsample_ratio=0.30, distill_mode="temp_kl", alpha_kd=1.0, tau=1.5,
                beta_lwf=2.0, tau_lwf=2.0, replay_kd_weight=0.0, freeze_below_layer=16,
                perm_consistency_weight=0.75, perm_consistency_frac=0.75, perm_consistency_temp=1.0,
                ema_mode="polyak", polyak_decay=0.992, seed=seed + 107,
            ).to_dict(),
        },
        {
            "name": "s1_o4_unstab_pk50_lowlr_s320",
            "target_kind": "unstable",
            "cfg": LwFTrainConfig(
                max_steps=320, batch_size=12, grad_accum=4, max_seq_len=16384, max_tokens_per_batch=24576,
                gradient_checkpointing=False, encoder_lr=2.5e-6, head_lr=1.8e-5, llrd=0.76,
                slice_upsample_ratio=0.30, distill_mode="temp_kl", alpha_kd=1.0, tau=1.5,
                beta_lwf=2.0, tau_lwf=2.0, replay_kd_weight=0.0,
                perm_consistency_weight=0.50, perm_consistency_frac=0.60, perm_consistency_temp=1.0,
                ema_mode="polyak", polyak_decay=0.994, seed=seed + 108,
            ).to_dict(),
        },
    ]


def _train_worker_generic(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    arm_idx = int(args.worker_train_arm)
    stage_dir = Path(args.worker_stage_dir)
    payload = json.loads((stage_dir / "payload.json").read_text(encoding="utf-8"))
    spec = payload["arms"][arm_idx]
    arm_dir = stage_dir / f"arm_{arm_idx}_{spec['name']}"
    ckpt_dir = arm_dir / "ckpt"
    arm_dir.mkdir(parents=True, exist_ok=True)

    cfg = LwFTrainConfig(**spec["cfg"])
    t_pq = Path(spec.get("target_parquet") or payload["target_parquets"][spec["target_kind"]])
    r_pq = Path(spec.get("replay_parquet") or payload["replay_parquet"])
    target_rows = pq.read_table(str(t_pq)).to_pylist()
    replay_rows = pq.read_table(str(r_pq)).to_pylist()

    stats = train_lwf_arm(
        payload["parent_ckpt"],
        target_rows,
        replay_rows,
        cfg,
        ckpt_dir,
        attn_implementation="auto",
    )
    if float(cfg.perm_consistency_weight) > 0.0 and int(stats.get("perm_pairs_seen", 0)) <= 0:
        raise RuntimeError(f"Arm {spec['name']} had perm_consistency_weight={cfg.perm_consistency_weight} but perm_pairs_seen=0")

    res = {"arm_idx": arm_idx, "name": spec["name"], "spec": spec, "ckpt_dir": str(ckpt_dir), "train_stats": stats, "elapsed_s": round(time.perf_counter() - t0, 1)}
    (arm_dir / "result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"[arm {arm_idx} {spec['name']:30s}] tgt={stats['target_pretok']}(x{stats['target_mult']}) "
        f"attn={stats['batch_attn_mode']}/{stats['attn_impl']} maxL={stats['max_train_seq_len_seen']} "
        f"kd={stats['mean_kd_loss']:.4f} lwf={stats['mean_lwf_loss']:.4f} perm={stats['mean_perm_loss']:.4f}({stats['perm_pairs_seen']}) ({res['elapsed_s']:.1f}s)",
        flush=True,
    )


def _launch_8gpu_train_arms(stage_dir: Path, arm_specs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    def _run_one(arm_idx: int) -> dict[str, Any] | None:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(arm_idx), "TOKENIZERS_PARALLELISM": "false"}
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-train-arm",
            str(arm_idx),
            "--worker-stage-dir",
            str(stage_dir),
        ]
        proc = subprocess.run(cmd, env=env, check=False)
        rp = stage_dir / f"arm_{arm_idx}_{arm_specs[arm_idx]['name']}/result.json"
        if proc.returncode != 0 or not rp.is_file():
            print(f"[WARN] arm {arm_idx} {arm_specs[arm_idx]['name']} exited rc={proc.returncode}", flush=True)
            return None
        return json.loads(rp.read_text(encoding="utf-8"))

    with ThreadPoolExecutor(max_workers=len(arm_specs)) as pool:
        return [r for r in pool.map(_run_one, range(len(arm_specs))) if r is not None]


def run_stage_1(ctx: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    champ = _load_or_init_champion(ctx)
    parent_ckpt = Path(champ["ckpt_dir"])
    sdir = ctx["scratch_dir"] / "stage1_o4"
    sdir.mkdir(parents=True, exist_ok=True)
    print("\n================ STAGE 1: o4 -> o1 SELF-DISTILLATION + PERM CONSISTENCY ================", flush=True)

    # 1A. Build full DI 0.3 firewall & filter replay_longctx_48000.parquet strictly
    firewall: Any = ctx.get("firewall")
    if firewall is None:
        firewall, _ = _build_full_di03_firewall(ctx["split"], ctx["suite_dir"], ctx["eval_dir"], ctx["kit_dir"], [ctx["rep8k_gz"]])
        ctx["firewall"] = firewall

    src_pq = Path("/workspace/herb150m_autoresearch_goal/replay_longctx_48000.parquet")
    all_rows = pq.read_table(str(src_pq)).to_pylist()
    rng = random.Random(ctx["seed"] + 101)
    rng.shuffle(all_rows)

    clean_choice_rows: list[dict[str, Any]] = []
    clean_replay_rows: list[dict[str, Any]] = []
    for idx, r in enumerate(all_rows):
        fam = str(r.get("source_family") or "").strip().lower()
        src = str(r.get("source") or r.get("workflow") or "unknown").strip().lower()
        if fam in EXCLUDED_EVAL_SOURCE_NAMES or src in EXCLUDED_EVAL_SOURCE_NAMES:
            continue
        st = r.get("state")
        st_s = st if isinstance(st, str) else json.dumps(st, ensure_ascii=False, sort_keys=True)
        leaked, _ = firewall.check_contaminated(st_s, dedup_train=False)
        if leaked:
            continue
        parsed, _ = _parse_row_to_eval_items(r, row_idx=idx, source_name=src)
        if not parsed:
            continue
        if len(clean_replay_rows) < 24000:
            clean_replay_rows.append(_json_safe_row(r))
        # Eligible choice rows for 4-perm scoring
        if any(it.kind == "choice" and len(it.gold_probs) >= 2 for it in parsed) and len(clean_choice_rows) < 32000:
            clean_choice_rows.append(_json_safe_row(r))

    replay_pq = sdir / "replay_anchor.parquet"
    pq.write_table(pa.Table.from_pylist(clean_replay_rows), str(replay_pq), compression="zstd")
    print(f"[Stage 1A] firewalled clean_choice={len(clean_choice_rows):,}, replay_anchor={len(clean_replay_rows):,}", flush=True)

    # Shard across 8 GPUs for o4 self-scoring
    n_gpus = 8
    shards_in: list[Path] = []
    shards_out: list[Path] = []
    chunk_sz = max(1, (len(clean_choice_rows) + n_gpus - 1) // n_gpus)
    for gi in range(n_gpus):
        sub = clean_choice_rows[gi * chunk_sz : (gi + 1) * chunk_sz]
        sp_in = sdir / f"score_in_{gi}.parquet"
        sp_out = sdir / f"score_out_{gi}.parquet"
        pq.write_table(pa.Table.from_pylist(sub), str(sp_in))
        shards_in.append(sp_in)
        shards_out.append(sp_out)

    def _run_score_gpu(gi: int) -> dict[str, Any]:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gi), "TOKENIZERS_PARALLELISM": "false"}
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--s1-score-worker",
            "--s1-score-in", str(shards_in[gi]),
            "--s1-score-out", str(shards_out[gi]),
            "--s1-ckpt", str(parent_ckpt),
        ]
        subprocess.run(cmd, env=env, check=True)
        return json.loads(shards_out[gi].with_suffix(".stats.json").read_text(encoding="utf-8"))

    t_sc0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_gpus) as pool:
        sh_stats = list(pool.map(_run_score_gpu, range(n_gpus)))

    scored_rows: list[dict[str, Any]] = []
    for sp in shards_out:
        if sp.is_file() and pq.ParquetFile(str(sp)).metadata.num_rows > 0:
            scored_rows.extend(pq.read_table(str(sp)).to_pylist())
        sp.unlink(missing_ok=True)
    for sp in shards_in:
        sp.unlink(missing_ok=True)

    tot_q = sum(s["scored_q"] for s in sh_stats)
    o1_acc = sum(s["o1_correct"] for s in sh_stats) / max(1, tot_q)
    o4_acc = sum(s["o4_correct"] for s in sh_stats) / max(1, tot_q)
    flip_frac = sum(s["flips"] for s in sh_stats) / max(1, tot_q)
    mean_l1 = sum(s["mean_l1"] * s["scored_q"] for s in sh_stats) / max(1, tot_q)
    print(
        f"[Stage 1A] o4 scored {tot_q:,} q in {time.perf_counter() - t_sc0:.1f}s | "
        f"o1_acc={o1_acc:.4f} -> o4_acc={o4_acc:.4f} ({o4_acc - o1_acc:+.4f}) | flips={flip_frac:.3%} mean_l1={mean_l1:.4f}",
        flush=True,
    )
    if o4_acc < o1_acc - 0.005:
        raise RuntimeError(f"o4_gold_acc ({o4_acc:.4f}) unexpectedly below o1_gold_acc ({o1_acc:.4f}); aborting Stage 1 to inspect option alignment")

    keep_cols = ["id", "source_family", "source", "workflow", "state", "questions", "gold", "teacher_probs", "teacher_logits"]
    unstable_sorted = sorted(
        [r for r in scored_rows if r.get("argmax_flip") or float(r.get("order_l1", 0.0)) >= 0.08],
        key=lambda r: (bool(r.get("argmax_flip")), float(r.get("order_l1", 0.0))),
        reverse=True,
    )[:12000]
    if len(unstable_sorted) < 2000:
        unstable_sorted = sorted(scored_rows, key=lambda r: float(r.get("order_l1", 0.0)), reverse=True)[:12000]

    all_choice_cap = list(scored_rows)
    rng.shuffle(all_choice_cap)
    all_choice_cap = all_choice_cap[:24000]

    def _strip_cols(rs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{c: r.get(c) for c in keep_cols} for r in rs]

    unstab_pq = sdir / "o4_unstable_choice.parquet"
    all_pq = sdir / "o4_all_choice.parquet"
    pq.write_table(pa.Table.from_pylist(_strip_cols(unstable_sorted)), str(unstab_pq), compression="zstd")
    pq.write_table(pa.Table.from_pylist(_strip_cols(all_choice_cap)), str(all_pq), compression="zstd")

    # 1B. Launch 8 parallel arms
    arms = _s1_arm_specs(ctx["seed"])
    (sdir / "payload.json").write_text(
        json.dumps({
            "parent_ckpt": str(parent_ckpt),
            "replay_parquet": str(replay_pq),
            "target_parquets": {"unstable": str(unstab_pq), "all": str(all_pq)},
            "arms": arms,
        }),
        encoding="utf-8",
    )
    arm_results = _launch_8gpu_train_arms(sdir, arms)

    # 1C. rep-8k screen raw arms + build TIES-DSBM merges + Full DI 0.3 audit
    raw_screened: list[dict[str, Any]] = []
    for r in arm_results:
        rep = _run_di03_eval(
            Path(r["ckpt_dir"]), f"s1_{r['name']}", sdir / f"rep8k_{r['name']}", sdir / f"rep8k_{r['name']}.json",
            mode="fixed1k", eval_dir=ctx["rep8k_eval_dir"], suite_dir=ctx["suite_dir"], kit_dir=ctx["kit_dir"],
        )
        raw_screened.append({**r, "rep8k": rep})

    raw_ranked = sorted(raw_screened, key=lambda x: (float(x["rep8k"]["balanced_skill"]), float(x["rep8k"]["balanced_raw"])), reverse=True)
    merge_cands: list[dict[str, Any]] = []
    if raw_ranked:
        top_dirs = [Path(x["ckpt_dir"]) for x in raw_ranked[:3]]
        d0 = top_dirs[0]
        for w, tag in [(0.50, "d0_w50"), (0.75, "d0_w75")]:
            outm = sdir / f"merge_{tag}"
            ties_dsbm_merge(parent_ckpt, [(d0, w)], split_layer=8, lo_alpha=0.25, trim_density=0.85, sign_consensus=True, out_dir=outm)
            merge_cands.append({"name": tag, "ckpt_dir": str(outm)})
        if len(top_dirs) >= 3:
            d1, d2 = top_dirs[1], top_dirs[2]
            for name, ws, sp, haw in [
                ("s1_ties_top3_s0_anc35", [0.25, 0.22, 0.18], 0, None),
                ("s1_ties_top3_s8_anc35", [0.25, 0.22, 0.18], 8, 0.45),
                ("s1_ties_top3_s12_anc50", [0.20, 0.16, 0.14], 12, 0.55),
                ("s1_ties_top3_s8_anc65", [0.14, 0.11, 0.10], 8, 0.70),
            ]:
                outm = sdir / f"merge_{name}"
                ties_dsbm_merge(
                    parent_ckpt, list(zip(top_dirs, ws)),
                    split_layer=sp, lo_alpha=(0.0 if sp > 0 else 0.0),
                    trim_density=0.80, sign_consensus=True, head_anchor_weight=haw, out_dir=outm,
                )
                merge_cands.append({"name": name, "ckpt_dir": str(outm)})

    merge_screened: list[dict[str, Any]] = []
    for mc in merge_cands:
        rep = _run_di03_eval(
            Path(mc["ckpt_dir"]), f"s1_{mc['name']}", sdir / f"rep8k_{mc['name']}", sdir / f"rep8k_{mc['name']}.json",
            mode="fixed1k", eval_dir=ctx["rep8k_eval_dir"], suite_dir=ctx["suite_dir"], kit_dir=ctx["kit_dir"],
        )
        merge_screened.append({**mc, "rep8k": rep})

    merge_ranked = sorted(merge_screened, key=lambda x: (float(x["rep8k"]["balanced_skill"]), float(x["rep8k"]["balanced_raw"])), reverse=True)
    audit_pool: list[dict[str, Any]] = []
    if raw_ranked:
        audit_pool.append(raw_ranked[0])
    if merge_ranked:
        audit_pool.append(merge_ranked[0])

    full_audits: list[dict[str, Any]] = []
    for cand in audit_pool:
        cdir = Path(cand["ckpt_dir"])
        cal_res = fit_bundle_calibrator_on_val(cdir, ctx["val_pq"])
        full = _run_di03_eval(
            cdir, f"s1_full_{cand['name']}", sdir / f"full_{cand['name']}",
            ctx["persist_dir"] / f"s1_full_{cand['name']}.json",
            mode="full", eval_dir=ctx["eval_dir"], suite_dir=ctx["suite_dir"], kit_dir=ctx["kit_dir"],
        )
        gates = eval_release_gates(cdir, ctx["template_dir"], ctx["val_pq"], ctx["eval_sealed"], sdir)
        deltas = _compute_benchmark_deltas(ctx["v113_full_index"], Path(full["index_path"]))
        full_audits.append({
            "name": cand["name"],
            "rep8k": cand["rep8k"],
            "cal_fit": cal_res,
            "full_di03": full,
            "gates": gates,
            "deltas_vs_v113": deltas,
        })
        better, reason = _is_better_champion(full, gates, champ)
        print(
            f"[Stage 1 Full] {cand['name']}: o1={full['balanced_skill']:.2f} "
            f"flips_20x6={gates['stability_20x6'].get('orders_1_flips')} promote={better} ({reason})",
            flush=True,
        )
        if better:
            champ = _promote_champion(
                ctx, stage_label="stage_1", name=cand["name"], cand_dir=cdir,
                rep8k_res=cand["rep8k"], full_res=full, gates_res=gates,
            )

    summary = {
        "stage": 1,
        "updated_utc": _utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "o4_scoring": {
            "total_choice_q": tot_q,
            "rows_scored": len(scored_rows),
            "unstable_rows": len(unstable_sorted),
            "o1_gold_acc": round(o1_acc, 6),
            "o4_gold_acc": round(o4_acc, 6),
            "argmax_flip_frac": round(flip_frac, 6),
            "mean_order_l1": round(mean_l1, 6),
        },
        "raw_rep8k": [{"name": x["name"], "train_stats": x["train_stats"], "rep8k": x["rep8k"]} for x in raw_ranked],
        "merge_rep8k": [{"name": x["name"], "rep8k": x["rep8k"]} for x in merge_ranked],
        "full_audits": full_audits,
        "champion_after": {"name": champ["name"], "o1": champ["full_di03"]["balanced_skill"], "raw": champ["full_di03"]["balanced_raw"]},
    }
    _atomic_write_json(ctx["persist_dir"] / "stage1_summary.json", summary)
    shutil.rmtree(sdir, ignore_errors=True)
    return summary


# =============================================================================
# STAGE 3: Surgical 32k Pure-LwF Floor-Benchmark Specialists
# =============================================================================

def _extract_firewalled_family_rows(
    src_specs: Sequence[tuple[Path, set[str]]],
    firewall: Any,
    *,
    col_key: str,
    max_rows: int = 8000,
    seed: int = 0,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    collected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    fw_drop = 0
    keep_cols = ["id", "source_family", "source", "workflow", "state", "questions", "gold", "teacher_probs", "teacher_logits"]

    for pq_path, want_vals in src_specs:
        if not pq_path.is_file():
            continue
        pf = pq.ParquetFile(str(pq_path))
        avail = set(pf.schema_arrow.names)
        cols = [c for c in keep_cols if c in avail]
        for rb in pf.iter_batches(batch_size=4096, columns=cols):
            rows = rb.to_pylist()
            for idx, r in enumerate(rows):
                tag = str(r.get(col_key) or r.get("source") or "").strip()
                if tag not in want_vals:
                    continue
                fam_l = str(r.get("source_family") or "").strip().lower()
                src_l = str(r.get("source") or r.get("workflow") or "").strip().lower()
                if fam_l in EXCLUDED_EVAL_SOURCE_NAMES or src_l in EXCLUDED_EVAL_SOURCE_NAMES:
                    continue
                rid = str(r.get("id") or "")
                if rid and rid in seen_ids:
                    continue
                st = r.get("state")
                st_s = st if isinstance(st, str) else json.dumps(st, ensure_ascii=False, sort_keys=True)
                if len(st_s) > 140000:
                    continue
                leaked, _ = firewall.check_contaminated(st_s, dedup_train=False)
                if leaked:
                    fw_drop += 1
                    continue
                parsed, _ = _parse_row_to_eval_items(r, row_idx=idx, source_name=tag)
                if not parsed:
                    continue
                ok, _ = is_clean_teacher_label(parsed[0].gold_probs, min_confidence=0.68, max_entropy=0.90, max_entropy_ratio=0.92)
                if not ok:
                    continue
                if rid:
                    seen_ids.add(rid)
                cr = _json_safe_row(r)
                collected.append({c: cr.get(c) for c in keep_cols})
    rng.shuffle(collected)
    print(f"[Stage 3 data] collected={len(collected):,} (fw_drop={fw_drop}) capped to {min(max_rows, len(collected)):,}", flush=True)
    return collected[:max_rows]


def _s3_arm_specs(seed: int) -> list[dict[str, Any]]:
    return [
        {
            "name": "s3_code_f14_lwf20_16k",
            "target_kind": "code_exec",
            "target_cid": "43",
            "cfg": LwFTrainConfig(
                max_steps=200, batch_size=12, grad_accum=4, max_seq_len=16384, max_tokens_per_batch=24576,
                gradient_checkpointing=False, encoder_lr=4.5e-6, head_lr=3.0e-5, llrd=0.76,
                slice_upsample_ratio=0.28, distill_mode="switch_dual_t", alpha_kd=0.75, tau=1.8,
                beta_lwf=2.0, tau_lwf=2.0, replay_kd_weight=0.0, freeze_below_layer=14,
                perm_consistency_weight=0.25, perm_consistency_frac=0.35, perm_consistency_temp=1.0,
                ema_mode="polyak", polyak_decay=0.992, seed=seed + 301,
            ).to_dict(),
        },
        {
            "name": "s3_code_f16_lwf25_16k",
            "target_kind": "code_exec",
            "target_cid": "43",
            "cfg": LwFTrainConfig(
                max_steps=220, batch_size=12, grad_accum=4, max_seq_len=16384, max_tokens_per_batch=24576,
                gradient_checkpointing=False, encoder_lr=5.2e-6, head_lr=3.4e-5, llrd=0.78,
                slice_upsample_ratio=0.30, distill_mode="switch_dual_t", alpha_kd=0.75, tau=1.8,
                beta_lwf=2.5, tau_lwf=2.0, replay_kd_weight=0.0, freeze_below_layer=16,
                perm_consistency_weight=0.25, perm_consistency_frac=0.35, perm_consistency_temp=1.0,
                ema_mode="polyak", polyak_decay=0.992, seed=seed + 302,
            ).to_dict(),
        },
        {
            "name": "s3_gsm_f14_lwf20_16k",
            "target_kind": "gsm_math",
            "target_cid": "30",
            "cfg": LwFTrainConfig(
                max_steps=200, batch_size=12, grad_accum=4, max_seq_len=16384, max_tokens_per_batch=24576,
                gradient_checkpointing=False, encoder_lr=4.5e-6, head_lr=3.0e-5, llrd=0.76,
                slice_upsample_ratio=0.28, distill_mode="switch_dual_t", alpha_kd=0.75, tau=1.8,
                beta_lwf=2.0, tau_lwf=2.0, replay_kd_weight=0.0, freeze_below_layer=14,
                perm_consistency_weight=0.25, perm_consistency_frac=0.35, perm_consistency_temp=1.0,
                ema_mode="polyak", polyak_decay=0.992, seed=seed + 303,
            ).to_dict(),
        },
        {
            "name": "s3_gsm_f16_lwf25_16k",
            "target_kind": "gsm_math",
            "target_cid": "30",
            "cfg": LwFTrainConfig(
                max_steps=220, batch_size=12, grad_accum=4, max_seq_len=16384, max_tokens_per_batch=24576,
                gradient_checkpointing=False, encoder_lr=5.2e-6, head_lr=3.4e-5, llrd=0.78,
                slice_upsample_ratio=0.30, distill_mode="switch_dual_t", alpha_kd=0.75, tau=1.8,
                beta_lwf=2.5, tau_lwf=2.0, replay_kd_weight=0.0, freeze_below_layer=16,
                perm_consistency_weight=0.25, perm_consistency_frac=0.35, perm_consistency_temp=1.0,
                ema_mode="polyak", polyak_decay=0.992, seed=seed + 304,
            ).to_dict(),
        },
        {
            "name": "s3_home_f14_lwf20_16k",
            "target_kind": "smart_home",
            "target_cid": "9",
            "cfg": LwFTrainConfig(
                max_steps=200, batch_size=12, grad_accum=4, max_seq_len=16384, max_tokens_per_batch=24576,
                gradient_checkpointing=False, encoder_lr=4.5e-6, head_lr=3.0e-5, llrd=0.76,
                slice_upsample_ratio=0.28, distill_mode="switch_dual_t", alpha_kd=0.75, tau=1.8,
                beta_lwf=2.0, tau_lwf=2.0, replay_kd_weight=0.0, freeze_below_layer=14,
                perm_consistency_weight=0.25, perm_consistency_frac=0.35, perm_consistency_temp=1.0,
                ema_mode="polyak", polyak_decay=0.992, seed=seed + 305,
            ).to_dict(),
        },
        {
            "name": "s3_home_f16_lwf25_16k",
            "target_kind": "smart_home",
            "target_cid": "9",
            "cfg": LwFTrainConfig(
                max_steps=220, batch_size=12, grad_accum=4, max_seq_len=16384, max_tokens_per_batch=24576,
                gradient_checkpointing=False, encoder_lr=5.2e-6, head_lr=3.4e-5, llrd=0.78,
                slice_upsample_ratio=0.30, distill_mode="switch_dual_t", alpha_kd=0.75, tau=1.8,
                beta_lwf=2.5, tau_lwf=2.0, replay_kd_weight=0.0, freeze_below_layer=16,
                perm_consistency_weight=0.25, perm_consistency_frac=0.35, perm_consistency_temp=1.0,
                ema_mode="polyak", polyak_decay=0.992, seed=seed + 306,
            ).to_dict(),
        },
        {
            "name": "s3_combo_f14_lwf20_16k",
            "target_kind": "floor_combo",
            "target_cid": "all",
            "cfg": LwFTrainConfig(
                max_steps=240, batch_size=12, grad_accum=4, max_seq_len=16384, max_tokens_per_batch=24576,
                gradient_checkpointing=False, encoder_lr=4.2e-6, head_lr=2.8e-5, llrd=0.76,
                slice_upsample_ratio=0.30, distill_mode="switch_dual_t", alpha_kd=0.75, tau=1.8,
                beta_lwf=2.0, tau_lwf=2.0, replay_kd_weight=0.0, freeze_below_layer=14,
                perm_consistency_weight=0.25, perm_consistency_frac=0.35, perm_consistency_temp=1.0,
                ema_mode="polyak", polyak_decay=0.992, seed=seed + 307,
            ).to_dict(),
        },
        {
            "name": "s3_combo_f12_lwf25_32k",
            "target_kind": "floor_combo",
            "target_cid": "all",
            "cfg": LwFTrainConfig(
                max_steps=240, batch_size=12, grad_accum=4, max_seq_len=32768, max_tokens_per_batch=32768,
                gradient_checkpointing=False, encoder_lr=3.8e-6, head_lr=2.6e-5, llrd=0.76,
                slice_upsample_ratio=0.30, distill_mode="switch_dual_t", alpha_kd=0.75, tau=1.8,
                beta_lwf=2.5, tau_lwf=2.0, replay_kd_weight=0.0, freeze_below_layer=12,
                perm_consistency_weight=0.25, perm_consistency_frac=0.35, perm_consistency_temp=1.0,
                ema_mode="polyak", polyak_decay=0.992, seed=seed + 308,
            ).to_dict(),
        },
    ]


def run_stage_3(ctx: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    champ = _load_or_init_champion(ctx)
    parent_ckpt = Path(champ["ckpt_dir"])
    sdir = ctx["scratch_dir"] / "stage3_spec"
    d_dir = sdir / "data"
    sdir.mkdir(parents=True, exist_ok=True)
    d_dir.mkdir(parents=True, exist_ok=True)
    print("\n================ STAGE 3: SURGICAL 32K FLOOR-BENCHMARK SPECIALISTS ================", flush=True)

    firewall: Any = ctx.get("firewall")
    if firewall is None:
        firewall, _ = _build_full_di03_firewall(ctx["split"], ctx["suite_dir"], ctx["eval_dir"], ctx["kit_dir"], [ctx["rep8k_gz"]])
        ctx["firewall"] = firewall

    fresh_pq = Path("/root/herb_tree_v12/opt3_fresh_distilled.parquet")
    mix_v1 = Path("/root/herb_tree_v12/mix_push43_v1.parquet")
    mix_v2 = Path("/root/herb_tree_v12/mix_push43_v2.parquet")

    code_rows = (
        _extract_firewalled_family_rows([(fresh_pq, {"programmatic_python_exec"})], firewall, col_key="source", max_rows=3500, seed=31)
        + _extract_firewalled_family_rows([(mix_v1, {"w57_code_execution", "wave12_spark_cruxeval", "v42_code_trace_verified"})], firewall, col_key="source_family", max_rows=3500, seed=32)
    )
    gsm_rows = (
        _extract_firewalled_family_rows([(fresh_pq, {"gsm8k_train", "programmatic_word_math"})], firewall, col_key="source", max_rows=3500, seed=33)
        + _extract_firewalled_family_rows([(mix_v2, {"v45_math_logic_aqua_gsm"})], firewall, col_key="source_family", max_rows=3500, seed=34)
    )
    home_rows = (
        _extract_firewalled_family_rows([(mix_v2, {"v40_smart_home_control"})], firewall, col_key="source_family", max_rows=5000, seed=35)
        + _extract_firewalled_family_rows([(mix_v1, {"v42_home_appliance_multistep"})], firewall, col_key="source_family", max_rows=2000, seed=36)
    )
    stem_rows = _extract_firewalled_family_rows(
        [(fresh_pq, {"mmlu_aux_train", "arc_arc-challenge_train", "gpt62_sol_opt3_synth"})],
        firewall, col_key="source", max_rows=2500, seed=37,
    )
    combo_rows = code_rows[:2000] + gsm_rows[:2000] + home_rows[:2000] + stem_rows[:2000]

    replay_src = Path("/workspace/herb150m_autoresearch_goal/replay_longctx_48000.parquet")
    replay_tbl = pq.read_table(str(replay_src)).to_pylist()
    rng = random.Random(ctx["seed"] + 303)
    rng.shuffle(replay_tbl)
    clean_rep: list[dict[str, Any]] = []
    for r in replay_tbl:
        fam_l = str(r.get("source_family") or "").strip().lower()
        if fam_l in EXCLUDED_EVAL_SOURCE_NAMES:
            continue
        clean_rep.append(_json_safe_row(r))
        if len(clean_rep) >= 24000:
            break

    pq_map = {
        "code_exec": d_dir / "spec_code_exec.parquet",
        "gsm_math": d_dir / "spec_gsm_math.parquet",
        "smart_home": d_dir / "spec_smart_home.parquet",
        "floor_combo": d_dir / "spec_floor_combo.parquet",
    }
    pq.write_table(pa.Table.from_pylist(code_rows), str(pq_map["code_exec"]), compression="zstd")
    pq.write_table(pa.Table.from_pylist(gsm_rows), str(pq_map["gsm_math"]), compression="zstd")
    pq.write_table(pa.Table.from_pylist(home_rows), str(pq_map["smart_home"]), compression="zstd")
    pq.write_table(pa.Table.from_pylist(combo_rows), str(pq_map["floor_combo"]), compression="zstd")
    replay_pq = d_dir / "replay_anchor.parquet"
    pq.write_table(pa.Table.from_pylist(clean_rep), str(replay_pq), compression="zstd")

    arms = _s3_arm_specs(ctx["seed"])
    (sdir / "payload.json").write_text(
        json.dumps({
            "parent_ckpt": str(parent_ckpt),
            "replay_parquet": str(replay_pq),
            "target_parquets": {k: str(v) for k, v in pq_map.items()},
            "arms": arms,
        }),
        encoding="utf-8",
    )
    arm_results = _launch_8gpu_train_arms(sdir, arms)

    base_rep8k = champ["rep8k"]
    base_bm = base_rep8k.get("target_benchmarks") or {}
    screened: list[dict[str, Any]] = []
    for r in arm_results:
        rep = _run_di03_eval(
            Path(r["ckpt_dir"]), f"s3_{r['name']}", sdir / f"rep8k_{r['name']}", sdir / f"rep8k_{r['name']}.json",
            mode="fixed1k", eval_dir=ctx["rep8k_eval_dir"], suite_dir=ctx["suite_dir"], kit_dir=ctx["kit_dir"],
        )
        bm = rep.get("target_benchmarks") or {}
        bm_deltas = {
            cid: round(float(bm.get(cid, {}).get("raw", 0.0)) - float(base_bm.get(cid, {}).get("raw", 0.0)), 4)
            for cid in ("9", "30", "43", "45")
        }
        rep_delta = round(float(rep["balanced_skill"]) - float(base_rep8k["balanced_skill"]), 3)
        print(f"[Stage 3 rep8k] {r['name']:24s} delta={rep_delta:+.3f} raw_deltas(#9,#30,#43,#45)={bm_deltas}", flush=True)
        screened.append({**r, "rep8k": rep, "rep_delta": rep_delta, "target_raw_deltas": bm_deltas})

    # Pick strongest overall specialist / winner per floor target without severe rep-8k damage
    ranked = sorted(screened, key=lambda x: (float(x["rep8k"]["balanced_skill"]), float(x["rep8k"]["balanced_raw"])), reverse=True)
    non_reg = [x for x in ranked if x["rep_delta"] >= -0.35] or ranked

    merge_cands: list[dict[str, Any]] = []
    # Pick best code, best gsm, best home/combo donors for complementary TIES-DSBM merging
    best_by_kind: dict[str, dict[str, Any]] = {}
    for x in non_reg:
        k = x["spec"]["target_kind"]
        if k not in best_by_kind:
            best_by_kind[k] = x
    donors_3 = [Path(v["ckpt_dir"]) for k, v in best_by_kind.items() if k in ("code_exec", "gsm_math", "smart_home")]
    if len(donors_3) < 2:
        donors_3 = [Path(x["ckpt_dir"]) for x in non_reg[:3]]
    if len(donors_3) >= 2:
        ws3 = [round(0.35 / len(donors_3), 3)] * len(donors_3)
        ws4 = [round(0.45 / len(donors_3), 3)] * len(donors_3)
        for name, ws, sp, haw in [
            ("s3_ties_spec_s12_anc65", ws3, 12, 0.70),
            ("s3_ties_spec_s14_anc55", ws4, 14, 0.65),
            ("s3_ties_spec_s16_anc65", ws3, 16, 0.75),
        ]:
            outm = sdir / f"merge_{name}"
            ties_dsbm_merge(
                parent_ckpt, list(zip(donors_3, ws)),
                split_layer=sp, lo_alpha=0.0, trim_density=0.75, sign_consensus=True,
                head_anchor_weight=haw, out_dir=outm,
            )
            merge_cands.append({"name": name, "ckpt_dir": str(outm)})
    if best_by_kind.get("floor_combo"):
        fc_dir = Path(best_by_kind["floor_combo"]["ckpt_dir"])
        for name, w, sp in [("s3_combo_w35_s12", 0.35, 12), ("s3_combo_w50_s12", 0.50, 12)]:
            outm = sdir / f"merge_{name}"
            ties_dsbm_merge(parent_ckpt, [(fc_dir, w)], split_layer=sp, lo_alpha=0.0, trim_density=0.80, sign_consensus=True, head_anchor_weight=(1.0 - w), out_dir=outm)
            merge_cands.append({"name": name, "ckpt_dir": str(outm)})

    merge_screened: list[dict[str, Any]] = []
    for mc in merge_cands:
        rep = _run_di03_eval(
            Path(mc["ckpt_dir"]), f"s3_{mc['name']}", sdir / f"rep8k_{mc['name']}", sdir / f"rep8k_{mc['name']}.json",
            mode="fixed1k", eval_dir=ctx["rep8k_eval_dir"], suite_dir=ctx["suite_dir"], kit_dir=ctx["kit_dir"],
        )
        merge_screened.append({**mc, "rep8k": rep})

    merge_ranked = sorted(merge_screened, key=lambda x: (float(x["rep8k"]["balanced_skill"]), float(x["rep8k"]["balanced_raw"])), reverse=True)
    audit_pool = merge_ranked[:2] if len(merge_ranked) >= 2 else (merge_ranked + non_reg[:1])

    full_audits: list[dict[str, Any]] = []
    for cand in audit_pool:
        cdir = Path(cand["ckpt_dir"])
        cal_res = fit_bundle_calibrator_on_val(cdir, ctx["val_pq"])
        full = _run_di03_eval(
            cdir, f"s3_full_{cand['name']}", sdir / f"full_{cand['name']}",
            ctx["persist_dir"] / f"s3_full_{cand['name']}.json",
            mode="full", eval_dir=ctx["eval_dir"], suite_dir=ctx["suite_dir"], kit_dir=ctx["kit_dir"],
        )
        gates = eval_release_gates(cdir, ctx["template_dir"], ctx["val_pq"], ctx["eval_sealed"], sdir)
        deltas = _compute_benchmark_deltas(ctx["v113_full_index"], Path(full["index_path"]))
        full_audits.append({
            "name": cand["name"],
            "rep8k": cand["rep8k"],
            "cal_fit": cal_res,
            "full_di03": full,
            "gates": gates,
            "deltas_vs_v113": deltas,
        })
        better, reason = _is_better_champion(full, gates, champ)
        print(f"[Stage 3 Full] {cand['name']}: o1={full['balanced_skill']:.2f} promote={better} ({reason})", flush=True)
        if better:
            champ = _promote_champion(
                ctx, stage_label="stage_3", name=cand["name"], cand_dir=cdir,
                rep8k_res=cand["rep8k"], full_res=full, gates_res=gates,
            )

    summary = {
        "stage": 3,
        "updated_utc": _utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "raw_rep8k": [{"name": x["name"], "rep_delta": x["rep_delta"], "target_raw_deltas": x["target_raw_deltas"], "rep8k": x["rep8k"]} for x in ranked],
        "merge_rep8k": [{"name": x["name"], "rep8k": x["rep8k"]} for x in merge_ranked],
        "full_audits": full_audits,
        "champion_after": {"name": champ["name"], "o1": champ["full_di03"]["balanced_skill"], "raw": champ["full_di03"]["balanced_raw"]},
    }
    _atomic_write_json(ctx["persist_dir"] / "stage3_summary.json", summary)
    shutil.rmtree(sdir, ignore_errors=True)
    return summary


# =============================================================================
# STAGE 4: Full v1.1.4 Release Gates, o2_m2 Audit, & Local FP8/INT8 Quant Staging
# =============================================================================

def run_stage_4(ctx: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    champ = _load_or_init_champion(ctx)
    champ_dir = Path(champ["ckpt_dir"])
    rel_dir = Path("/workspace/herb150m_autoresearch_goal/release_v114_staged")
    quants_dir = ctx["scratch_dir"] / "quants_v114"
    print("\n================ STAGE 4: STAGING & VERIFYING v1.1.4 + FP8/INT8 (NO PUSH) ================", flush=True)

    materialize_hf_bundle(champ_dir, rel_dir, ctx["template_dir"])
    dc = json.loads((rel_dir / "decision_config.json").read_text(encoding="utf-8"))
    if dc.get("backbone_id") != "ericlewis/herb-150m":
        raise RuntimeError(f"Invalid backbone_id: {dc.get('backbone_id')}")
    if not any(abs(float(x)) > 1e-8 for x in dc.get("cal_a", [])):
        raise RuntimeError(f"Zero cal_a on release bundle: {dc.get('cal_a')}")

    sdir = ctx["scratch_dir"] / "stage4_eval"
    sdir.mkdir(parents=True, exist_ok=True)
    full_o1 = _run_di03_eval(
        rel_dir, "v114_full_o1_sdpa", sdir / "full_o1_sdpa",
        ctx["persist_dir"] / "v114_full_o1_sdpa.json",
        mode="full", eval_dir=ctx["eval_dir"], suite_dir=ctx["suite_dir"], kit_dir=ctx["kit_dir"],
        orders=1, orders_margin=0.0, attn_impl="sdpa",
    )
    full_o2_sdpa = _run_di03_eval(
        rel_dir, "v114_full_o2_m2_sdpa", sdir / "full_o2_sdpa",
        ctx["persist_dir"] / "v114_full_o2_m2_sdpa.json",
        mode="full", eval_dir=ctx["eval_dir"], suite_dir=ctx["suite_dir"], kit_dir=ctx["kit_dir"],
        orders=2, orders_margin=2.0, attn_impl="sdpa",
    )
    full_o2_flex = _run_di03_eval(
        rel_dir, "v114_full_o2_m2_flex", sdir / "full_o2_flex",
        ctx["persist_dir"] / "v114_full_o2_m2_flex.json",
        mode="full", eval_dir=ctx["eval_dir"], suite_dir=ctx["suite_dir"], kit_dir=ctx["kit_dir"],
        orders=2, orders_margin=2.0, attn_impl="flex_attention",
    )

    gates = eval_release_gates(rel_dir, ctx["template_dir"], ctx["val_pq"], ctx["eval_sealed"], sdir)
    if not gates["gate_ok"]:
        raise RuntimeError(f"Stage 4 BF16 release gates failed: {gates}")

    # Local FP8 & INT8 export + verification WITHOUT HuggingFace Hub download or push
    sys.path.insert(0, "/dev/shm/neg_polish")
    from export_quants import export_quant_bundle, verify_quant_bundle
    from sweep_wise_push43 import build_val_requests, eval_val_balanced
    from transformers import AutoModelForMultipleChoice

    if quants_dir.exists():
        shutil.rmtree(quants_dir)
    quant_reports: dict[str, Any] = {}
    val_reqs, val_meta = build_val_requests(ctx["val_pq"])
    for kind, target_repo in (("fp8", "ericlewis/herb-150m-fp8"), ("int8", "ericlewis/herb-150m-int8")):
        q_out = quants_dir / kind
        files = export_quant_bundle(
            rel_dir,
            q_out,
            kind=kind,
            source_repo="ericlewis/herb-150m",
            source_revision="v1.1.4-staged",
            target_repo=target_repo,
        )
        v_rep = verify_quant_bundle(q_out, kind=kind)
        q_model = AutoModelForMultipleChoice.from_pretrained(str(q_out), trust_remote_code=True, dtype=torch.bfloat16).to("cuda:0").eval()
        with torch.inference_mode():
            pq_res = eval_val_balanced(q_model, val_reqs, val_meta, batch_size=64)
        del q_model
        torch.cuda.empty_cache()
        q_acc = float(pq_res["overall"]["accuracy"])
        if q_acc < 0.859:
            raise RuntimeError(f"{kind} val_balanced parity failed: {q_acc:.6f} < 0.859")
        quant_reports[kind] = {
            "files": len(files),
            "verify": v_rep,
            "val_acc": round(q_acc, 6),
            "val_soft_nll": round(float(pq_res["overall"]["soft_nll"]), 6),
        }
        print(f"[Stage 4 {kind}] val_acc={q_acc:.6f} verify={v_rep}", flush=True)

    deltas_o1 = _compute_benchmark_deltas(ctx["v113_full_index"], Path(full_o1["index_path"]))
    report = {
        "stage": 4,
        "updated_utc": _utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "staged_release_dir": str(rel_dir),
        "champion": {"stage": champ["stage"], "name": champ["name"]},
        "cal_a": dc["cal_a"],
        "cal_b": dc["cal_b"],
        "full_di03_o1_sdpa": full_o1,
        "full_di03_o2_m2_sdpa": full_o2_sdpa,
        "full_di03_o2_m2_flex": full_o2_flex,
        "deltas_o1_vs_v113": deltas_o1,
        "release_gates": gates,
        "quants_staged": quant_reports,
    }
    _atomic_write_json(ctx["persist_dir"] / "stage4_v114_release_report.json", report)
    shutil.rmtree(sdir, ignore_errors=True)
    shutil.rmtree(quants_dir, ignore_errors=True)
    print(
        f"\n=== STAGE 4 COMPLETE (NO HUB PUSH) ===\n"
        f"  staged={rel_dir}\n"
        f"  DI0.3 o1={full_o1['balanced_skill']:.2f} (raw={full_o1['balanced_raw']:.2f})\n"
        f"  DI0.3 o2_m2(sdpa)={full_o2_sdpa['balanced_skill']:.2f} | (flex)={full_o2_flex['balanced_skill']:.2f}\n"
        f"  val_acc={gates['val_acc']:.6f} sealed={gates['eval_sealed_acc']:.6f} flips_20x6={gates['stability_20x6'].get('orders_1_flips')}",
        flush=True,
    )
    return report


def _build_ctx(args: argparse.Namespace) -> dict[str, Any]:
    persist_dir = Path("/workspace/herb150m_autoresearch_goal/v114_campaign")
    scratch_dir = Path("/dev/shm/herb150m_campaign_v114")
    persist_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    repo_root = Path(__file__).resolve().parent.parent
    eval_dir = Path("/dev/shm/autoresearch_8gpu_v2/eval")
    suite_dir = Path("/dev/shm/suite-0.3")
    kit_dir = Path("/dev/shm/neg_polish/eval_kit")
    for extra_p in ("/root/herb_tree_v12", "/dev/shm/neg_polish"):
        if extra_p not in sys.path:
            sys.path.insert(0, extra_p)
    rep8k_gz = Path("/workspace/herb150m_rep_eval/rep-8k.jsonl.gz")
    rep8k_eval_dir = stage_proxy_eval_dir(eval_dir, rep8k_gz, scratch_dir / "rep8k_staged")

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

    v113_idx = Path("/workspace/herb150m_autoresearch_goal/baselines/full_baseline.json")
    if not v113_idx.is_file():
        v113_idx = Path("/workspace/herb150m_autoresearch_v2/baselines/full_baseline.json")

    return {
        "persist_dir": persist_dir,
        "scratch_dir": scratch_dir,
        "repo_root": repo_root,
        "eval_dir": eval_dir,
        "suite_dir": suite_dir,
        "kit_dir": kit_dir,
        "rep8k_gz": rep8k_gz,
        "rep8k_eval_dir": rep8k_eval_dir,
        "template_dir": Path("/root/herb_tree_v12/release_v113"),
        "val_pq": Path("/root/.cache/huggingface/hub/datasets--ericlewis--herb-decisions-combined-v1/snapshots/3a6e6369391a0eadd68259f3fc76f3c43705bba4/data/val_balanced.parquet"),
        "eval_sealed": Path("/dev/shm/neg_polish/data/eval_sealed.jsonl"),
        "v113_full_index": v113_idx,
        "split": split,
        "seed": int(args.seed),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="all", choices=["2", "1", "3", "4", "all"])
    p.add_argument("--seed", type=int, default=20261130)
    # Internal worker dispatch flags
    p.add_argument("--s1-score-worker", action="store_true")
    p.add_argument("--s1-score-in", default="")
    p.add_argument("--s1-score-out", default="")
    p.add_argument("--s1-ckpt", default="")
    p.add_argument("--worker-train-arm", type=int, default=-1)
    p.add_argument("--worker-stage-dir", default="")
    args = p.parse_args()

    if args.s1_score_worker:
        _s1_o4_score_worker(args)
        return
    if args.worker_train_arm >= 0:
        _train_worker_generic(args)
        return

    ctx = _build_ctx(args)
    stages = ["2", "1", "3", "4"] if args.stage == "all" else [args.stage]
    for st in stages:
        if st == "2":
            run_stage_2(ctx)
        elif st == "1":
            run_stage_1(ctx)
        elif st == "3":
            run_stage_3(ctx)
        elif st == "4":
            run_stage_4(ctx)


if __name__ == "__main__":
    main()
