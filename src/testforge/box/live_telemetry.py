"""Live Cluster Telemetry, Background Poller, Spark Fleet Health, and Official DI 0.3 Leaderboard."""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RTX_SSH_TARGET = "root@93.91.156.110"
RTX_SSH_PORT = "41362"
AMBER_150M_SCORE = 42.75

SPARK_NODES: list[tuple[str, str]] = [
    ("bolt", "Reserved teammate node"),
    ("breeze", "Karpo-31B Wave 17 worker"),
    ("bliss", "Karpo-31B Wave 17 worker"),
    ("bubbles", "Karpo-31B Wave 17 worker"),
    ("banana", "Karpo-31B Wave 17 worker"),
    ("bunny", "150M RLCD rollout worker"),
    ("blossom", "150M RLCD rollout worker"),
    ("buttercup", "Karpo-31B S2 -> W17 worker"),
]

_WAVE_RE = re.compile(r"rtx6000_(v\d+(?:_\d+)?|pilot|ablations|migration)")


def _extract_wave(rel_parts: tuple[str, ...], model_id: str) -> tuple[str, float]:
    top = rel_parts[0] if rel_parts else ""
    m = _WAVE_RE.search(top)
    if m:
        w = m.group(1)
        nums = re.findall(r"\d+", w)
        if nums:
            major = int(nums[0])
            minor = int(nums[1]) if len(nums) > 1 else 0
            return w, major + 0.1 * minor
    m2 = re.match(r"^(v\d+(?:_\d+)?)", model_id)
    if m2:
        w = m2.group(1)
        nums = re.findall(r"\d+", w)
        return w, (int(nums[0]) + (0.1 * int(nums[1]) if len(nums) > 1 else 0.0)) if nums else (99.0)
    return top[:16] or "other", 0.0


def scan_official_di03_leaderboard(runs_dir: str | Path) -> dict[str, Any]:
    """Scan local `runs/**/scores.json` for official complete (140,178-req) DI 0.3 runs."""
    root = Path(runs_dir)
    if not root.is_dir():
        return {
            "total_official_runs": 0,
            "amber_150m_comparator": AMBER_150M_SCORE,
            "best_380m": None,
            "best_150m": None,
            "best_klm": None,
            "entries": [],
            "progression": [],
        }

    entries: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for path in sorted(root.rglob("scores.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if int(data.get("completed") or 0) != 140_178:
            continue
        if data.get("decision_index") is None:
            continue

        model_id = str(data.get("engine") or path.parent.name)
        gen_utc = str(data.get("generated_utc") or "")
        dedup_key = (model_id, gen_utc)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        rel = path.relative_to(root)
        wave, wave_order = _extract_wave(rel.parts, model_id)
        low_id = model_id.lower()
        size_class = "KLM-1.6" if "klm" in low_id else ("380M" if "380m" in low_id else "150M")

        scores_blk = data.get("scores") or {}
        lat_blk = data.get("latency_ms") or {}
        areas = [
            {
                "id": str(a.get("id", "")),
                "label": str(a.get("label", a.get("id", ""))),
                "raw": round(float(a.get("raw", 0.0)), 4),
                "skill": round(float(a.get("skill", 0.0)), 4),
                "n": int(a.get("n", 0)),
            }
            for a in (data.get("areas") or [])
        ]
        entries.append(
            {
                "model_id": model_id,
                "wave": wave,
                "wave_order": wave_order,
                "size_class": size_class,
                "decision_index": round(float(data["decision_index"]), 2),
                "raw_index": round(float(data.get("raw_index") or 0.0), 2),
                "breadth_skill": round(float(scores_blk.get("breadth_skill") or 0.0), 2),
                "completed": int(data["completed"]),
                "counts": dict(data.get("counts") or {}),
                "latency_ms": {
                    "median": lat_blk.get("median"),
                    "p95": lat_blk.get("p95"),
                    "mean": lat_blk.get("mean"),
                },
                "areas": areas,
                "generated_utc": gen_utc,
                "source_relpath": str(rel),
            }
        )

    entries.sort(key=lambda e: (-e["decision_index"], -e["raw_index"], e["model_id"]))
    for rank, e in enumerate(entries, start=1):
        e["rank"] = rank

    by_wave: dict[str, dict[str, Any]] = {}
    for e in entries:
        w = e["wave"]
        slot = by_wave.setdefault(
            w, {"wave": w, "wave_order": e["wave_order"], "best_150m": None, "best_380m": None, "best_klm": None}
        )
        if e["size_class"] == "380M":
            if slot["best_380m"] is None or e["decision_index"] > slot["best_380m"]["decision_index"]:
                slot["best_380m"] = {"model_id": e["model_id"], "decision_index": e["decision_index"]}
        elif e["size_class"] == "KLM-1.6":
            if slot["best_klm"] is None or e["decision_index"] > slot["best_klm"]["decision_index"]:
                slot["best_klm"] = {"model_id": e["model_id"], "decision_index": e["decision_index"]}
        else:
            if slot["best_150m"] is None or e["decision_index"] > slot["best_150m"]["decision_index"]:
                slot["best_150m"] = {"model_id": e["model_id"], "decision_index": e["decision_index"]}
    progression = sorted(by_wave.values(), key=lambda x: (x["wave_order"], x["wave"]))

    best_380m = next((e for e in entries if e["size_class"] == "380M"), None)
    best_150m = next((e for e in entries if e["size_class"] == "150M"), None)
    best_klm = next((e for e in entries if e["size_class"] == "KLM-1.6"), None)
    return {
        "total_official_runs": len(entries),
        "amber_150m_comparator": AMBER_150M_SCORE,
        "best_380m": best_380m,
        "best_150m": best_150m,
        "best_klm": best_klm,
        "entries": entries,
        "progression": progression,
    }


def _probe_rtx_cluster() -> dict[str, Any]:
    remote_py = r"""
import glob, json, shutil, subprocess
from pathlib import Path

out = {
    "online": True,
    "gpus": [],
    "shm": None,
    "root_disk": None,
    "runs": {},
    "pipeline_log": [],
    "logs": {"klm_pipeline": [], "rlcd_polish": [], "karpo_teacher": []},
    "active_log": "klm_pipeline",
    "rlcd_rollouts": None,
    "active_procs": [],
    "stages_meta": {
        "s1_summary": None,
        "s2_summary": None,
        "klm_soup_ready": False,
        "rlcd_summary": None,
        "rlcd_portable_ready": False,
        "rlcd_soup50_ready": False,
        "workflow_bench_lean": None,
        "klm_screen": None,
        "rlcd_screen": None,
        "klm_screen_models_done": 0,
        "rlcd_screen_models_done": 0,
        "klm_full_shards_done": 0,
        "rlcd_full_shards_done": 0,
        "v16_portables": 0,
        "v16_screen": None,
        "v16_screen_models_done": 0,
        "v16_active_run": None,
        "v17_portables": 0,
        "v17_screen": None,
        "v17_extra_ready": False,
        "v17_karpo_ready": False,
        "v17_chunks_done": 0,
        "full_di03_receipts": [],
        "full_di03_live": None,
        "karpo": {
            "env_ready": False,
            "model_ready": False,
            "model_gb": None,
            "stage1_ready": False,
            "stage2_ready": False,
            "score_summary": None,
            "score_pct": None,
        },
    },
}

try:
    du = shutil.disk_usage("/dev/shm")
    out["shm"] = {
        "total_gb": round(du.total / (1024 ** 3), 1),
        "used_gb": round(du.used / (1024 ** 3), 1),
        "free_gb": round(du.free / (1024 ** 3), 1),
        "used_pct": round((du.used / max(1, du.total)) * 100.0, 1),
    }
    rdu = shutil.disk_usage("/")
    out["root_disk"] = {
        "total_gb": round(rdu.total / (1024 ** 3), 1),
        "used_gb": round(rdu.used / (1024 ** 3), 1),
        "free_gb": round(rdu.free / (1024 ** 3), 1),
        "used_pct": round((rdu.used / max(1, rdu.total)) * 100.0, 1),
    }
except Exception:
    pass

try:
    nv = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
        text=True, timeout=3,
    )
    for ln in nv.strip().splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 7:
            out["gpus"].append({
                "index": int(parts[0]),
                "name": parts[1],
                "util_pct": float(parts[2]) if parts[2] not in ("N/A", "[N/A]", "") else 0.0,
                "mem_used_mb": float(parts[3]),
                "mem_total_mb": float(parts[4]),
                "temp_c": float(parts[5]) if parts[5] not in ("N/A", "[N/A]", "") else 0.0,
                "power_w": float(parts[6]) if parts[6] not in ("N/A", "[N/A]", "") else 0.0,
            })
except Exception as exc:
    out["gpu_error"] = str(exc)

try:
    ps_out = subprocess.check_output(["ps", "-eo", "pid,etime,args"], text=True, timeout=2)
    for ln in ps_out.splitlines():
        if any(k in ln for k in ("run_v15_klm", "run_v16_150m", "run_v16_arm_pa", "run_v16_priority_pa", "run_v16_pa_full_di03", "run_v17_150m", "run_v17_arms", "run_v17_priority", "run_v17_pipeline", "run_v16_train", "run_v17_train", "train_from_scratch", "train_rlcd_polish", "eval_workflow_lean", "eval_v16_workflow_lean", "score_v16_karpo", "score_v17_karpo", "prepare_v17_pack", "sync_and_score_v17", "download_karpo", "run_v11_screen", "run_v11_full", "shard_worker")):
            if "grep" not in ln and "bash -c" not in ln and "/tmp/" not in ln[:20]:
                out["active_procs"].append(ln.strip()[:180])
except Exception:
    pass

run_paths = {
    "v15_klm_s1": "/dev/shm/v15_klm/runs/v15_klm_s1/telemetry.jsonl",
    "v15_klm_s2": "/dev/shm/v15_klm/runs/v15_klm_s2/telemetry.jsonl",
    "v14_rlcd_polish": "/dev/shm/v15_rlcd/runs/v14_rlcd_polish/telemetry.jsonl",
}
for wave_raw_root in (Path("/dev/shm/v16_karpo/raw"), Path("/dev/shm/v17_karpo/raw")):
    if wave_raw_root.is_dir():
        for tp in sorted(wave_raw_root.glob("*/telemetry.jsonl")):
            run_paths[tp.parent.name] = str(tp)
for name, pstr in run_paths.items():
    p = Path(pstr)
    if not p.is_file():
        continue
    trains, evals = [], []
    for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        ev = obj.get("event")
        if ev == "train":
            trains.append({
                "step": obj.get("step"),
                "total_steps": obj.get("total_steps"),
                "loss": obj.get("loss"),
                "grad_norm": obj.get("grad_norm", obj.get("gnorm")),
                "tok_per_sec": obj.get("tok_per_sec"),
                "eta_s": obj.get("eta_s"),
                "gpu_mem_gb": obj.get("gpu_mem_gb"),
                "mean_kl_anchor": obj.get("mean_kl_anchor"),
                "ips_clip_frac": obj.get("ips_clip_frac"),
                "ips_ess_ratio": obj.get("ips_ess_ratio"),
            })
        elif ev == "eval":
            ema0 = obj.get("val_ema_0") or obj.get("val_raw") or {}
            evals.append({
                "step": obj.get("step"),
                "epoch": obj.get("epoch"),
                "accuracy": ema0.get("accuracy"),
                "kl": ema0.get("kl"),
                "ece": ema0.get("ece"),
                "soft_nll": ema0.get("soft_nll"),
            })
    if len(trains) > 100:
        stride = max(1, len(trains) // 100)
        sampled = trains[::stride]
        if sampled[-1] != trains[-1]:
            sampled.append(trains[-1])
    else:
        sampled = trains
    out["runs"][name] = {
        "train_points": sampled,
        "eval_points": evals,
        "latest_train": trains[-1] if trains else None,
        "latest_eval": evals[-1] if evals else None,
        "n_train": len(trains),
    }

def _read_tail(path_obj, n=25):
    if path_obj and path_obj.is_file():
        return path_obj.read_text(encoding="utf-8", errors="ignore").splitlines()[-n:]
    return []

def _newest_log(paths):
    cands = [p for p in paths if p and p.is_file()]
    if not cands:
        return None
    return max(cands, key=lambda p: p.stat().st_mtime)

klm_log = _newest_log([
    Path("/dev/shm/v15_klm/logs/full_di03.log"),
    Path("/dev/shm/v15_klm/logs/screen.log"),
    Path("/dev/shm/v15_klm/logs/pipeline.log"),
])
out["pipeline_log"] = _read_tail(klm_log, 25)
if not out["pipeline_log"]:
    meta_gpu0 = sorted(Path("/dev/shm/v15_klm/full_di03_meta").glob("*/gpu-0.log")) if Path("/dev/shm/v15_klm/full_di03_meta").is_dir() else []
    if meta_gpu0:
        out["pipeline_log"] = _read_tail(meta_gpu0[-1], 25)
out["logs"]["klm_pipeline"] = out["pipeline_log"]

rlcd_logs = sorted(Path("/dev/shm/v15_rlcd/logs").glob("*.log"), key=lambda x: x.stat().st_mtime, reverse=True) if Path("/dev/shm/v15_rlcd/logs").is_dir() else []
out["logs"]["rlcd_polish"] = _read_tail(rlcd_logs[0] if rlcd_logs else None, 25)

karpo_score_log = _newest_log([
    Path("/dev/shm/v16_karpo/logs/full_di03.log"),
    Path("/dev/shm/v16_karpo/logs/launcher.log"),
    Path("/dev/shm/v16_karpo/logs/pa_launcher.log"),
    Path("/dev/shm/v16_karpo/logs/train_driver.log"),
    Path("/dev/shm/v16_karpo/logs/pa_train_driver.log"),
    Path("/dev/shm/v16_karpo/logs/screen.log"),
    Path("/dev/shm/v16_karpo/logs/pa_screen.log"),
    Path("/dev/shm/v16_karpo/logs/score.log"),
    Path("/dev/shm/v17_karpo/logs/launcher.log"),
    Path("/dev/shm/v17_karpo/logs/prepare_v17.log"),
    Path("/dev/shm/v17_karpo/logs/rescue_v17.log"),
    Path("/dev/shm/v17_karpo/logs/w17_train_driver.log"),
    Path("/dev/shm/v17_karpo/logs/w17_screen.log"),
    Path("/dev/shm/v17_karpo/logs/score.log"),
])
karpo_dl_log = Path("/dev/shm/v16_karpo/logs/download.log")
out["logs"]["karpo_teacher"] = _read_tail(karpo_score_log if karpo_score_log else karpo_dl_log, 25)

procs_joined = "\n".join(out["active_procs"])
if any(k in procs_joined for k in ("score_v16_karpo", "score_v17_karpo", "prepare_v17_pack", "sync_and_score_v17", "download_karpo", "run_v16_150m", "run_v16_arm_pa", "run_v17_150m", "run_v17_arms", "run_v17_pipeline", "train_from_scratch", "/dev/shm/v16_karpo", "/dev/shm/v17_karpo")):
    out["active_log"] = "karpo_teacher"
elif "train_rlcd_polish" in procs_joined or "run_v11_" in procs_joined or "eval_workflow_lean" in procs_joined:
    out["active_log"] = "rlcd_polish"
else:
    out["active_log"] = "klm_pipeline"

def _read_json(pstr):
    p = Path(pstr)
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None

out["rlcd_rollouts"] = _read_json("/dev/shm/v15_rlcd/data/spark_rlcd_rollouts_summary.json")

sm = out["stages_meta"]
s1 = _read_json("/dev/shm/v15_klm/runs/v15_klm_s1/summary.json")
if s1:
    ev = (s1.get("final_val_ema") or {})
    sm["s1_summary"] = {
        "acc": (ev.get("overall") or {}).get("accuracy"),
        "cal_kl": (ev.get("overall_calibrated") or {}).get("kl"),
        "cal_ece": (ev.get("overall_calibrated") or {}).get("ece"),
    }
s2 = _read_json("/dev/shm/v15_klm/runs/v15_klm_s2/summary.json")
if s2:
    ev = (s2.get("final_val_ema") or {})
    sm["s2_summary"] = {
        "acc": (ev.get("overall") or {}).get("accuracy"),
        "cal_kl": (ev.get("overall_calibrated") or {}).get("kl"),
        "cal_ece": (ev.get("overall_calibrated") or {}).get("ece"),
    }
sm["klm_soup_ready"] = Path("/dev/shm/v15_klm/runs/v15_klm_s1s2/model.safetensors").is_file()

rs = _read_json("/dev/shm/v15_rlcd/runs/v14_rlcd_polish/summary.json")
if rs:
    sm["rlcd_summary"] = {
        "steps": rs.get("steps"),
        "halt_triggered": rs.get("halt_triggered"),
        "best_val_nll": rs.get("best_val_nll"),
        "val_acc": ((rs.get("final_val") or {}).get("overall") or {}).get("accuracy"),
    }
sm["rlcd_portable_ready"] = Path("/dev/shm/v15_rlcd/portables/v14_rlcd_polish/model.safetensors").is_file()
sm["rlcd_soup50_ready"] = Path("/dev/shm/v15_rlcd/portables/v14_rlcd_soup50/model.safetensors").is_file()
sm["workflow_bench_lean"] = _read_json("/dev/shm/v15_rlcd/screen/workflow_bench_lean.json")

sm["klm_screen"] = _read_json("/dev/shm/v15_klm/screen/screen_summary.json")
sm["rlcd_screen"] = _read_json("/dev/shm/v15_rlcd/screen/screen_summary.json")
sm["klm_screen_models_done"] = len(glob.glob("/dev/shm/v15_klm/screen/*/summary.json")) + len(glob.glob("/dev/shm/v15_klm/screen/*.json"))
sm["rlcd_screen_models_done"] = len(glob.glob("/dev/shm/v15_rlcd/screen/*/summary.json")) + len(glob.glob("/dev/shm/v15_rlcd/screen/*.json"))
sm["klm_full_shards_done"] = len(glob.glob("/dev/shm/v15_klm/full_di03/**/shard_*.json", recursive=True))
sm["rlcd_full_shards_done"] = len(glob.glob("/dev/shm/v15_rlcd/full_di03/**/shard_*.json", recursive=True))
sm["v16_portables"] = len(glob.glob("/dev/shm/v16_karpo/portables/*/model.safetensors"))
sm["v16_screen"] = _read_json("/dev/shm/v16_karpo/screen_pa/screen_summary.json") or _read_json("/dev/shm/v16_karpo/screen/screen_summary.json")
sm["v16_screen_models_done"] = len(glob.glob("/dev/shm/v16_karpo/screen_pa/*/summary.json")) or len(glob.glob("/dev/shm/v16_karpo/screen/*/summary.json"))
for wp in sorted(Path("/dev/shm/v16_karpo/raw").glob("*/telemetry.jsonl")) if Path("/dev/shm/v16_karpo/raw").is_dir() else []:
    rtag = wp.parent.name
    robj = out["runs"].get(rtag) or {}
    if robj.get("latest_train"):
        sm["v16_active_run"] = {"tag": rtag, **robj["latest_train"]}
sm["v17_portables"] = len(glob.glob("/dev/shm/v17_karpo/portables/*/model.safetensors"))
sm["v17_screen"] = _read_json("/dev/shm/v17_karpo/screen/screen_summary.json")
sm["v17_extra_ready"] = Path("/dev/shm/v17_karpo/data/v17_extra_unscored.parquet").is_file()
sm["v17_karpo_ready"] = Path("/dev/shm/v17_karpo/data/v17_extra_karpo_kd.parquet").is_file()
sm["v17_chunk_names"] = sorted(Path(p).name for p in glob.glob("/dev/shm/v17_karpo/tmp/chunks/v17_stage1/chunk_*.done"))
sm["v17_chunks_done"] = len(sm["v17_chunk_names"])

for mroot in (
    Path("/dev/shm/v15_klm/full_di03_meta"),
    Path("/dev/shm/v15_rlcd/full_di03_meta"),
    Path("/dev/shm/v16_karpo/full_di03_meta"),
    Path("/dev/shm/v17_karpo/full_di03_meta"),
):
    if not mroot.is_dir():
        continue
    for run_dir in sorted(mroot.iterdir()):
        if not run_dir.is_dir() or (run_dir / "inference_receipt.json").is_file():
            continue
        tot_done = 0
        max_el = 0.0
        n_sh = 0
        for glog in sorted(run_dir.glob("gpu-*.log")):
            for ln in reversed(glog.read_text(encoding="utf-8", errors="ignore").splitlines()):
                if not ln.strip().startswith("{"):
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                if obj.get("completed") is not None:
                    tot_done += int(obj["completed"])
                    max_el = max(max_el, float(obj.get("elapsed_seconds") or 0.0))
                    n_sh += 1
                    break
        if tot_done > 0 or n_sh > 0:
            rate = round(tot_done / max(1.0, max_el), 2) if max_el > 0 else 0.0
            eta_s = round((140178 - tot_done) / max(0.05, rate)) if (rate > 0 and 0 < tot_done < 140178) else None
            sm["full_di03_live"] = {
                "model_id": run_dir.name,
                "completed": tot_done,
                "total": 140178,
                "pct": round(min(99.9, 100.0 * tot_done / 140178.0), 1),
                "req_per_sec": rate,
                "eta_s": eta_s,
                "active_shards": n_sh,
            }

for rec_p in sorted(
    glob.glob("/dev/shm/v15_klm/full_di03_meta/*/inference_receipt.json")
    + glob.glob("/dev/shm/v15_rlcd/full_di03_meta/*/inference_receipt.json")
    + glob.glob("/dev/shm/v16_karpo/full_di03_meta/*/inference_receipt.json")
    + glob.glob("/dev/shm/v17_karpo/full_di03_meta/*/inference_receipt.json")
):
    rd = _read_json(rec_p)
    if rd:
        sm["full_di03_receipts"].append({
            "model_id": rd.get("model_id"),
            "requests": rd.get("requests"),
            "counts": rd.get("counts"),
            "elapsed_seconds": rd.get("elapsed_seconds"),
        })

kdir = Path("/dev/shm/v16_karpo/model")
dl_text = karpo_dl_log.read_text(encoding="utf-8", errors="ignore") if karpo_dl_log.is_file() else ""
sm["karpo"]["env_ready"] = Path("/opt/v16_karpo_venv/bin/python").is_file() or Path("/dev/shm/v16_karpo/.venv/bin/python").is_file()
sm["karpo"]["model_ready"] = (kdir / "readout.safetensors").is_file() and ("KARPO_DOWNLOAD_COMPLETE" in dl_text or (kdir / "model-00012-of-00012.safetensors").is_file())
if "total_gb=" in dl_text:
    for tok in dl_text.split():
        if tok.startswith("total_gb="):
            try:
                sm["karpo"]["model_gb"] = float(tok.split("=", 1)[1])
            except Exception:
                pass
sm["karpo"]["stage1_ready"] = Path("/dev/shm/v16_karpo/data/v16_stage1_karpo_kd.parquet").is_file()
sm["karpo"]["stage2_ready"] = Path("/dev/shm/v16_karpo/data/v16_stage2_karpo_kd.parquet").is_file()
sm["karpo"]["score_summary"] = _read_json("/dev/shm/v16_karpo/data/karpo_score_summary.json")
s1_names = sorted(Path(p).name for p in glob.glob("/dev/shm/v16_karpo/tmp/chunks/stage1/chunk_*.done"))
s2_names = sorted(Path(p).name for p in glob.glob("/dev/shm/v16_karpo/tmp/chunks/stage2/chunk_*.done"))
s1_done = len(s1_names)
s2_done = len(s2_names)
sm["karpo"]["s1_chunk_names"] = s1_names
sm["karpo"]["s2_chunk_names"] = s2_names
sm["karpo"]["chunks_done"] = s1_done + s2_done
sm["karpo"]["chunks_total"] = 220
if s1_done + s2_done > 0:
    sm["karpo"]["score_pct"] = round(min(99.0, max(1.0, 100.0 * (s1_done + s2_done) / 220.0)), 1)
if karpo_score_log.is_file():
    s2_dts, s2_agrees = [], []
    err_sum = nan_sum = 0
    for ln in karpo_score_log.read_text(encoding="utf-8", errors="ignore").splitlines()[-80:]:
        if "err=" not in ln:
            continue
        for tok in ln.split():
            if tok.startswith("err="):
                try: err_sum += int(tok.split("=", 1)[1])
                except Exception: pass
            elif tok.startswith("nan="):
                try: nan_sum += int(tok.split("=", 1)[1])
                except Exception: pass
            elif tok.startswith("agree=") and tok.endswith("%"):
                try: s2_agrees.append(float(tok.split("=", 1)[1][:-1]))
                except Exception: pass
            elif "stage2 chunk" in ln and tok.startswith("dt=") and tok.endswith("s"):
                try: s2_dts.append(float(tok.split("=", 1)[1][:-1]))
                except Exception: pass
    if s2_agrees:
        sm["karpo"]["avg_agree_pct"] = round(sum(s2_agrees[-16:]) / len(s2_agrees[-16:]), 1)
    sm["karpo"]["err_total"] = err_sum
    sm["karpo"]["nan_total"] = nan_sum
    avg_dt = (sum(s2_dts[-12:]) / len(s2_dts[-12:])) if s2_dts else 265.0
    sm["karpo"]["s2_avg_dt"] = round(avg_dt, 1)
    if s1_done >= 160 and s2_done < 60:
        sm["karpo"]["s2_eta_s"] = round(max(0, 60 - s2_done) * avg_dt / 8.0)

print(json.dumps(out))
"""
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=3",
        "-o", "StrictHostKeyChecking=no",
        "-p", RTX_SSH_PORT,
        RTX_SSH_TARGET,
        "python3 -",
    ]
    try:
        res = subprocess.run(cmd, input=remote_py, text=True, capture_output=True, timeout=12, check=False)
        if res.returncode != 0:
            return {"online": False, "error": res.stderr.strip() or f"ssh exit {res.returncode}", "gpus": [], "runs": {}}
        lines = [ln for ln in res.stdout.splitlines() if ln.strip().startswith("{")]
        if not lines:
            return {"online": False, "error": "no JSON from RTX6K probe", "gpus": [], "runs": {}}
        return json.loads(lines[-1])
    except Exception as exc:
        return {"online": False, "error": str(exc), "gpus": [], "runs": {}}


def _probe_one_spark(host: str, role: str) -> dict[str, Any]:
    script = (
        "df -h --output=size,used,avail,pcent / | tail -n 1; "
        "cat /proc/loadavg | awk '{print $1}'; "
        "free -g | awk '/^Mem:/ {print $3\" \"$2}'; "
        "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null || echo NA; "
        "echo 'S1_NAMES:'$(ls -1 ~/karpo_work/chunks/stage1/chunk_*.done 2>/dev/null | xargs -r -n1 basename | tr '\\n' ','); "
        "echo 'S2_NAMES:'$(ls -1 ~/karpo_work/chunks/stage2/chunk_*.done 2>/dev/null | xargs -r -n1 basename | tr '\\n' ','); "
        "echo 'V17_NAMES:'$(ls -1 ~/karpo_work/chunks/v17_stage1/chunk_*.done 2>/dev/null | xargs -r -n1 basename | tr '\\n' ','); "
        "echo 'RLCD_SHARDS:'$(ls ~/tern_rlcd/shards/v16_rlcd*.parquet 2>/dev/null | wc -l); "
        "echo 'KARPO_PROG:'$(cat ~/karpo_work/progress.json 2>/dev/null || tail -n 1 ~/karpo_work/score_s2.log 2>/dev/null || echo NONE); "
        "ps -eo args | grep -v 'bash -c' | grep -v 'earlyoom' | grep -v grep | grep -E 'spark_rlcd_rollout|score_karpo|snapshot_download|karpo_work|rsync.*karpo_work|vllm serve|vllm\\.entrypoints' | head -n 4 || echo IDLE"
    )
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=2",
        "-o", "StrictHostKeyChecking=no",
        host,
        script,
    ]
    try:
        res = subprocess.run(cmd, text=True, capture_output=True, timeout=4, check=False)
        if res.returncode != 0:
            return {"host": host, "role": role, "online": False, "activity": "Offline", "activity_kind": "idle", "error": res.stderr.strip() or f"exit {res.returncode}"}
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        df_parts = lines[0].split() if len(lines) >= 1 else []
        disk_size = df_parts[0] if len(df_parts) >= 4 else "?"
        disk_used = df_parts[1] if len(df_parts) >= 4 else "?"
        disk_avail = df_parts[2] if len(df_parts) >= 4 else "?"
        disk_pct = int(df_parts[3].rstrip("%")) if len(df_parts) >= 4 and df_parts[3].rstrip("%").isdigit() else None
        load_1m = float(lines[1]) if len(lines) >= 2 else None
        ram_parts = lines[2].split() if len(lines) >= 3 else []
        ram_used_gb = int(ram_parts[0]) if len(ram_parts) >= 2 and ram_parts[0].isdigit() else None
        ram_total_gb = int(ram_parts[1]) if len(ram_parts) >= 2 and ram_parts[1].isdigit() else None
        gpu_raw = lines[3] if len(lines) >= 4 else "NA"
        gpu_util = float(gpu_raw) if gpu_raw.replace(".", "", 1).isdigit() else None

        s1_names: list[str] = []
        s2_names: list[str] = []
        v17_names: list[str] = []
        rollout_shards = 0
        karpo_progress: Any = None
        proc_lines: list[str] = []
        for ln in lines[4:]:
            if ln.startswith("S1_NAMES:"):
                raw_n = ln.split(":", 1)[1].strip()
                s1_names = [x for x in raw_n.split(",") if x.endswith(".done")]
            elif ln.startswith("S2_NAMES:"):
                raw_n = ln.split(":", 1)[1].strip()
                s2_names = [x for x in raw_n.split(",") if x.endswith(".done")]
            elif ln.startswith("V17_NAMES:"):
                raw_n = ln.split(":", 1)[1].strip()
                v17_names = [x for x in raw_n.split(",") if x.endswith(".done")]
            elif ln.startswith("RLCD_SHARDS:"):
                v = ln.split(":", 1)[1].strip()
                rollout_shards = int(v) if v.isdigit() else 0
            elif ln.startswith("KARPO_PROG:"):
                raw_p = ln.split(":", 1)[1].strip()
                if raw_p.startswith("{"):
                    try:
                        karpo_progress = json.loads(raw_p)
                    except Exception:
                        karpo_progress = raw_p
                elif raw_p != "NONE":
                    karpo_progress = raw_p
            else:
                proc_lines.append(ln)
        s1_chunks = len(s1_names)
        s2_chunks = len(s2_names)
        proc_txt = " ".join(proc_lines)

        if host == "bolt":
            activity, activity_kind = "Reserved", "reserved"
        elif "v17_stage1" in proc_txt or "v17_extra" in proc_txt:
            activity, activity_kind = "Karpo W17", "karpo"
        elif "score_karpo_buttercup" in proc_txt or "--dataset stage2" in proc_txt:
            activity, activity_kind = "Karpo S2", "karpo"
        elif "score_karpo_spark" in proc_txt:
            activity, activity_kind = "Karpo S1", "karpo"
        elif ("rsync" in proc_txt or "tar" in proc_txt) and "karpo_work" in proc_txt:
            activity, activity_kind = "31B Sync", "karpo"
        elif "snapshot_download" in proc_txt or "karpo-decision-31B" in proc_txt:
            activity, activity_kind = "31B Fetch", "karpo"
        elif "score" in proc_txt or "karpo_work" in proc_txt:
            activity, activity_kind = "Karpo 31B", "karpo"
        elif "spark_rlcd_rollout" in proc_txt:
            activity, activity_kind = "Rollouts", "rollouts"
        elif "vllm" in proc_txt:
            activity, activity_kind = "vLLM", "eval"
        elif gpu_util is not None and gpu_util > 20:
            activity, activity_kind = "Compute", "train"
        else:
            activity, activity_kind = "Standby", "idle"

        return {
            "host": host,
            "role": role,
            "online": True,
            "disk_size": disk_size,
            "disk_used": disk_used,
            "disk_avail": disk_avail,
            "disk_used_pct": disk_pct,
            "load_1m": load_1m,
            "ram_used_gb": ram_used_gb,
            "ram_total_gb": ram_total_gb,
            "gpu_util": gpu_util,
            "karpo_s1_chunks": s1_chunks,
            "karpo_s2_chunks": s2_chunks,
            "karpo_s1_names": s1_names,
            "karpo_s2_names": s2_names,
            "karpo_v17_names": v17_names,
            "karpo_v17_chunks": len(v17_names),
            "rollout_shards": rollout_shards,
            "karpo_progress": karpo_progress,
            "activity": activity,
            "activity_kind": activity_kind,
        }
    except Exception as exc:
        return {"host": host, "role": role, "online": False, "activity": "Offline", "activity_kind": "idle", "error": str(exc)}


def _fmt_eta_short(eta_s: Any) -> str:
    if eta_s is None:
        return "--"
    sec = max(0, int(round(float(eta_s))))
    h, m = sec // 3600, (sec % 3600) // 60
    return f"{h}h {m}m" if h > 0 else f"{m}m {sec % 60}s"


def _build_mission_brief(
    rtx: dict[str, Any],
    sparks: list[dict[str, Any]],
    active_stage: str,
    leaderboard: dict[str, Any] | None = None,
) -> dict[str, Any]:
    runs = rtx.get("runs") or {}
    sm = rtx.get("stages_meta") or {}
    rlcd_roll = rtx.get("rlcd_rollouts") or {}
    karpo = sm.get("karpo") or {}
    procs_joined = "\n".join(rtx.get("active_procs") or [])
    receipts = sm.get("full_di03_receipts") or []

    s1_sum = sm.get("s1_summary")
    s2_sum = sm.get("s2_summary")
    soup_ready = bool(sm.get("klm_soup_ready"))
    rlcd_sum = sm.get("rlcd_summary")

    s1_lt = (runs.get("v15_klm_s1") or {}).get("latest_train") or {}
    s2_lt = (runs.get("v15_klm_s2") or {}).get("latest_train") or {}
    rlcd_lt = (runs.get("v14_rlcd_polish") or {}).get("latest_train") or {}

    rlcd_port_ready = bool(sm.get("rlcd_portable_ready"))
    rlcd_soup_ready = bool(sm.get("rlcd_soup50_ready"))
    wf_lean = sm.get("workflow_bench_lean")
    klm_scr = sm.get("klm_screen")
    rlcd_scr = sm.get("rlcd_screen")

    s1_pct = 100 if s1_sum else (round(100 * (s1_lt.get("step") or 0) / max(1, s1_lt.get("total_steps") or 5240)) if s1_lt else 0)
    s2_pct = 100 if soup_ready else (96 if s2_sum else (round(100 * (s2_lt.get("step") or 0) / max(1, s2_lt.get("total_steps") or 1824)) if s2_lt else 0))
    rlcd_pct = 100 if rlcd_sum else (round(100 * (rlcd_lt.get("step") or 0) / max(1, rlcd_lt.get("total_steps") or 783)) if rlcd_lt else 0)
    klm_train_pct = round(0.5 * s1_pct + 0.5 * s2_pct)

    if rlcd_sum and rlcd_port_ready and rlcd_soup_ready:
        rlcd_stage_pct = 100
    elif rlcd_sum and rlcd_port_ready:
        rlcd_stage_pct = 90
    elif rlcd_sum:
        rlcd_stage_pct = 80
    elif rlcd_lt:
        rlcd_stage_pct = min(75, round(0.75 * rlcd_pct))
    else:
        rlcd_stage_pct = 0

    screen_running = any(k in procs_joined for k in ("run_v15_klm_screen", "run_v11_screen", "eval_workflow_lean"))
    scr_bits = (
        (1 if klm_scr else min(0.8, 0.25 * float(sm.get("klm_screen_models_done") or 0)))
        + (1 if rlcd_scr else min(0.8, 0.25 * float(sm.get("rlcd_screen_models_done") or 0)))
        + (1 if wf_lean else 0.0)
    )
    if klm_scr and rlcd_scr and wf_lean:
        screen_pct = 100
    elif screen_running or scr_bits > 0:
        screen_pct = max(12 if screen_running else 0, min(95, round((scr_bits / 3.0) * 100)))
    else:
        screen_pct = 0

    full_running = any(k in procs_joined for k in ("run_v15_klm_full", "run_v11_full"))
    klm_full_done = any("klm" in str(r.get("model_id", "")).lower() for r in receipts)
    rlcd_full_done = any("rlcd" in str(r.get("model_id", "")).lower() for r in receipts)
    full_live = sm.get("full_di03_live") or {}
    shards_seen = int(sm.get("klm_full_shards_done") or 0) + int(sm.get("rlcd_full_shards_done") or 0)
    if klm_full_done and rlcd_full_done:
        di03_pct = 100
    elif full_live.get("pct") is not None:
        done_runs = int(klm_full_done) + int(rlcd_full_done)
        di03_pct = round(min(99.5, 50.0 * done_runs + 0.5 * float(full_live["pct"])), 1)
    elif full_running or receipts or shards_seen > 0:
        done_runs = int(klm_full_done) + int(rlcd_full_done)
        di03_pct = max(10 if full_running else 0, min(95, max(50 * done_runs, shards_seen * 4)))
    else:
        di03_pct = 0

    karpo_s1 = bool(karpo.get("stage1_ready"))
    karpo_s2 = bool(karpo.get("stage2_ready"))
    karpo_running = "score_v16_karpo_teacher.py" in procs_joined
    s1_done_set = set(karpo.get("s1_chunk_names") or [])
    s2_done_set = set(karpo.get("s2_chunk_names") or [])
    for spk in sparks:
        s1_done_set.update(spk.get("karpo_s1_names") or [])
        s2_done_set.update(spk.get("karpo_s2_names") or [])
    spark_s1_chunks = min(160, len(s1_done_set)) if s1_done_set else sum(int(s.get("karpo_s1_chunks") or 0) for s in sparks)
    spark_s2_chunks = min(60, len(s2_done_set)) if s2_done_set else sum(int(s.get("karpo_s2_chunks") or 0) for s in sparks)
    sparks_karpo_active = any(s.get("activity_kind") == "karpo" for s in sparks)
    chunks_done = min(220, spark_s1_chunks + spark_s2_chunks) if (s1_done_set or s2_done_set) else min(220, int(karpo.get("chunks_done") or 0))
    if karpo_s1 and karpo_s2:
        karpo_pct = 100
    elif karpo_running or sparks_karpo_active or chunks_done > 0:
        spct = 100.0 * chunks_done / 220.0
        karpo_pct = max(28, min(97, round(25 + 0.72 * spct)))
    elif karpo.get("env_ready"):
        karpo_pct = 25
    elif karpo.get("model_ready"):
        karpo_pct = 15
    else:
        karpo_pct = 0

    overall_pct = min(
        100,
        max(
            0,
            round(
                0.15 * 100
                + 0.20 * klm_train_pct
                + 0.15 * rlcd_stage_pct
                + 0.15 * screen_pct
                + 0.15 * di03_pct
                + 0.20 * karpo_pct
            ),
        ),
    )

    milestones = [
        {
            "id": "rollouts",
            "short": "Rollouts",
            "title": "5-Spark Corpus",
            "status": "done",
            "pct": 100,
            "metric": "",
        },
        {
            "id": "klm_train",
            "short": "KLM",
            "title": "KLM-1.6 S1+S2",
            "status": "done" if klm_train_pct == 100 else ("active" if klm_train_pct > 0 else "queued"),
            "pct": klm_train_pct,
            "metric": "",
        },
        {
            "id": "rlcd",
            "short": "RLCD",
            "title": "150M Polish",
            "status": "done" if rlcd_stage_pct == 100 else ("active" if rlcd_sum or "train_rlcd_polish" in procs_joined or rlcd_lt else "queued"),
            "pct": rlcd_stage_pct,
            "metric": "",
        },
        {
            "id": "screen",
            "short": "Screen",
            "title": "Screen",
            "status": "done" if screen_pct == 100 else ("active" if screen_running or screen_pct > 0 else "queued"),
            "pct": screen_pct,
            "metric": "",
        },
        {
            "id": "di03",
            "short": "DI 0.3",
            "title": "DI 0.3",
            "status": "done" if di03_pct == 100 else ("active" if full_running or di03_pct > 0 else "queued"),
            "pct": di03_pct,
            "metric": "",
        },
        {
            "id": "karpo",
            "short": "Karpo",
            "title": "Karpo-31B",
            "status": "done" if karpo_pct == 100 else ("active" if karpo_running else "queued"),
            "pct": karpo_pct,
            "metric": "",
        },
    ]

    track_a_pct = round(0.55 * klm_train_pct + 0.20 * (100 if klm_scr else (40 if "run_v15_klm_screen" in procs_joined else 0)) + 0.25 * (100 if klm_full_done else (50 if "run_v15_klm_full" in procs_joined else 0)))
    track_b_pct = round(0.55 * rlcd_stage_pct + 0.25 * (100 if (rlcd_scr and wf_lean) else (45 if (wf_lean or rlcd_scr or "run_v11_screen" in procs_joined or "eval_workflow_lean" in procs_joined) else 0)) + 0.20 * (100 if rlcd_full_done else (50 if ("run_v11_full" in procs_joined) else 0)))

    tracks = [
        {
            "id": "track_a",
            "title": "KLM-1.6 (1.6B)",
            "pct": min(100, track_a_pct),
            "status": "done" if track_a_pct == 100 else ("running" if ("run_v15_klm" in procs_joined or not soup_ready) else "ready"),
            "badge": "Done" if track_a_pct == 100 else ("DI 0.3" if "run_v15_klm_full" in procs_joined else ("Active" if ("run_v15_klm" in procs_joined or not soup_ready) else "Ready")),
            "note": "",
        },
        {
            "id": "track_b",
            "title": "Tern 150M RLCD",
            "pct": min(100, track_b_pct),
            "status": "done" if track_b_pct == 100 else ("running" if any(k in procs_joined for k in ("train_rlcd_polish", "run_v11_", "eval_workflow_lean")) else "ready"),
            "badge": "Done" if track_b_pct == 100 else ("DI 0.3" if "run_v11_full" in procs_joined else ("Active" if any(k in procs_joined for k in ("train_rlcd_polish", "run_v11_", "eval_workflow_lean")) else "Ready")),
            "note": "",
        },
        {
            "id": "track_c",
            "title": "Karpo-31B (220k)",
            "pct": min(100, karpo_pct),
            "status": "done" if karpo_pct == 100 else ("running" if karpo_running else "ready"),
            "badge": "Done" if karpo_pct == 100 else (f"{chunks_done}/220" if karpo_running else "Staged"),
            "note": "",
        },
    ]

    stages = [
        {
            "id": "spark_rlcd",
            "label": "5-Spark RLCD Rollouts (50,160 steps)",
            "state": "DONE",
            "cls": "ok",
            "detail": f"clip {(rlcd_roll.get('aggregate_ips_clip_frac') or 0.042045)*100:.2f}% · ESS {(rlcd_roll.get('aggregate_ips_ess_ratio') or 0.692435)*100:.1f}%",
        },
        {
            "id": "klm_s1",
            "label": "KLM-1.6 Stage 1 (1,023,732 rows · seq 2048)",
            "state": "DONE" if s1_sum else (f"RUNNING {s1_pct}%" if s1_lt else "QUEUED"),
            "cls": "ok" if s1_sum else ("cyan" if s1_lt else "dim"),
            "active": bool(not s1_sum and active_stage == "v15_klm_s1"),
            "detail": f"EMA val acc {s1_sum['acc']*100:.2f}% · cal KL {s1_sum['cal_kl']:.4f}" if s1_sum else (f"step {s1_lt.get('step')}/{s1_lt.get('total_steps')}" if s1_lt else ""),
        },
        {
            "id": "klm_s2",
            "label": "KLM-1.6 Stage 2 (60,000 rows · seq 8192) + Soup",
            "state": "DONE" if soup_ready else ("SOUPING" if s2_sum else (f"RUNNING {s2_pct}%" if s2_lt else "QUEUED")),
            "cls": "ok" if soup_ready else ("cyan" if (s2_lt or s2_sum) else "dim"),
            "active": bool(not soup_ready and (active_stage == "v15_klm_s2" or s2_lt)),
            "detail": f"EMA val acc {s2_sum['acc']*100:.2f}%" if s2_sum else (f"step {s2_lt.get('step')}/{s2_lt.get('total_steps')} · ETA {_fmt_eta_short(s2_lt.get('eta_s'))}" if s2_lt else ""),
        },
        {
            "id": "rlcd_polish",
            "label": "Tern 150M 8-GPU RLCD Polish (>=2:1 + Soup50)",
            "state": "DONE" if (rlcd_sum and rlcd_port_ready and rlcd_soup_ready) else ("PACKAGING" if rlcd_sum else (f"RUNNING {rlcd_pct}%" if rlcd_lt or "train_rlcd_polish" in procs_joined else "QUEUED")),
            "cls": "ok" if (rlcd_sum and rlcd_port_ready and rlcd_soup_ready) else ("cyan" if rlcd_sum or rlcd_lt or "train_rlcd_polish" in procs_joined else "dim"),
            "active": bool("train_rlcd_polish" in procs_joined or (rlcd_sum and not (rlcd_port_ready and rlcd_soup_ready))),
            "detail": f"val acc {rlcd_sum['val_acc']*100:.2f}% · NLL {rlcd_sum['best_val_nll']:.4f}" if rlcd_sum else "",
        },
        {
            "id": "di03_evals",
            "label": "Screening & Official 140,178-req DI 0.3 (Track A & B)",
            "state": f"{len(receipts)} FULL DONE" if receipts else ("SCREENING" if (screen_running or full_running or klm_scr or rlcd_scr) else "QUEUED"),
            "cls": "ok" if receipts else ("cyan" if (screen_running or full_running or klm_scr or rlcd_scr) else "dim"),
            "active": bool(screen_running or full_running),
            "detail": ", ".join(r["model_id"] for r in receipts) if receipts else "",
        },
        {
            "id": "karpo_31b",
            "label": "Wave 16: karpo-decision-31B 8-GPU Teacher Scoring",
            "state": "DONE" if (karpo_s1 and karpo_s2) else ("SCORING" if karpo_running else ("STAGED" if karpo.get("model_ready") else "DOWNLOADING")),
            "cls": "ok" if (karpo_s1 and karpo_s2) else ("cyan" if karpo.get("model_ready") else "warn"),
            "active": bool(karpo_running or "download_karpo" in procs_joined),
            "detail": f"{karpo.get('model_gb') or 58.3} GB on /dev/shm" if karpo.get("model_ready") else "",
        },
    ]

    completed: list[str] = []
    completed.append(f"5-Spark RLCD Corpus: {(rlcd_roll.get('total_rows') or 50160):,} rollout steps staged")
    if s1_sum:
        completed.append(f"KLM-1.6 S1 complete: {s1_sum['acc']*100:.2f}% val acc (cal KL {s1_sum['cal_kl']:.4f})")
    if soup_ready:
        completed.append("KLM-1.6 S2 + v15_klm_s1s2 soup complete")
    if karpo.get("model_ready"):
        completed.append(f"karpo-decision-31B staged ({karpo.get('model_gb') or 58.3} GB)")
    if rlcd_sum:
        completed.append(f"Tern RLCD polish complete ({rlcd_sum['steps']} steps)")
    for rec in receipts:
        completed.append(f"Full DI 0.3 ready: {rec['model_id']}")

    alerts: list[str] = []
    if not rtx.get("online"):
        alerts.append("RTX PRO 6000 cluster unreachable over SSH")
    shm = rtx.get("shm") or {}
    root_disk = rtx.get("root_disk") or {}
    if shm.get("free_gb") is not None and shm["free_gb"] < 30.0:
        alerts.append(f"Low /dev/shm space: {shm['free_gb']} GB free")
    if root_disk.get("free_gb") is not None and root_disk["free_gb"] < 5.0:
        alerts.append(f"Low / root disk: {root_disk['free_gb']} GB free")
    offline_sparks = [s["host"] for s in sparks if not s.get("online")]
    if offline_sparks:
        alerts.append(f"Spark nodes offline: {', '.join(offline_sparks)}")
    if rlcd_sum and rlcd_sum.get("halt_triggered"):
        alerts.append("Tern RLCD polish triggered safety guardrail halt")

    v16_active = sm.get("v16_active_run") or {}
    v16_train_running = any(k in procs_joined for k in ("run_v16_150m", "run_v16_arm_pa", "run_v16_priority_pa", "run_v17_150m", "run_v17_arms", "run_v17_priority", "run_v16_train", "run_v17_train", "train_from_scratch"))
    v17_chunks_set = set(sm.get("v17_chunk_names") or [])
    for spk in sparks:
        v17_chunks_set.update(spk.get("karpo_v17_names") or [])
    v17_chunks_done = min(240, len(v17_chunks_set))
    v17_karpo_running = any(k in procs_joined for k in ("score_v17_karpo", "prepare_v17_pack", "sync_and_score_v17")) or any(s.get("activity") == "Karpo W17" for s in sparks)

    eta_human = "--"
    if karpo_running:
        flight_phase = "KARPO-31B"
        eta_human = _fmt_eta_short(karpo.get("s2_eta_s"))
        headline = f"S1 160/160 ✓ · S2 {spark_s2_chunks}/60" if spark_s1_chunks >= 160 else f"Distilling 220k ({chunks_done}/220)"
        next_up = ""
    elif v16_train_running:
        flight_phase = "WAVE 17 TRAIN" if ("v17" in procs_joined or (v16_active.get("tag", "").startswith("v17"))) else "WAVE 16 TRAIN"
        eta_human = _fmt_eta_short(v16_active.get("eta_s"))
        atag = v16_active.get("tag") or "Tern 150M"
        astep = v16_active.get("step") or 0
        atot = max(1, int(v16_active.get("total_steps") or 1))
        apct = round(100.0 * astep / atot) if v16_active.get("step") is not None else 0
        headline = f"{atag} · {apct}% ({astep}/{atot})" if v16_active.get("step") is not None else f"Training {atag}"
        next_up = ""
    elif v17_karpo_running and any(k in procs_joined for k in ("score_v17_karpo", "prepare_v17_pack", "sync_and_score_v17")):
        flight_phase = "KARPO W17"
        headline = f"Wave 17 Expansion ({v17_chunks_done}/240)"
        next_up = ""
    elif full_running:
        flight_phase = "DI 0.3 EVAL"
        which_h = full_live.get("model_id") or ("Tern 150M RLCD" if "run_v11_full" in procs_joined else "KLM-1.6 S2")
        if full_live.get("eta_s") is not None:
            eta_human = _fmt_eta_short(full_live.get("eta_s"))
        headline = (
            f"{which_h} · {full_live['completed']:,}/{full_live['total']:,} ({full_live['pct']}%)"
            if full_live.get("completed")
            else f"Evaluating {which_h} (140k)"
        )
        next_up = ""
    elif screen_running:
        flight_phase = "SCREENING"
        headline = "Screening Wave 16 150M" if ("v16_karpo" in procs_joined or sm.get("v16_portables")) else "Screening Tracks A & B"
        next_up = ""
    elif "train_rlcd_polish" in procs_joined or (rlcd_lt and not rlcd_sum):
        flight_phase = "TRAINING"
        eta_human = _fmt_eta_short(rlcd_lt.get("eta_s"))
        headline = f"Tern 150M RLCD ({rlcd_pct}%)"
        next_up = ""
    elif active_stage == "v15_klm_s2" and s2_lt and not soup_ready:
        flight_phase = "TRAINING"
        eta_human = _fmt_eta_short(s2_lt.get("eta_s"))
        headline = f"KLM-1.6 Stage 2 ({s2_pct}%)"
        next_up = ""
    elif karpo_s1 and karpo_s2 and di03_pct == 100:
        flight_phase = "COMPLETE"
        headline = "Evaluations & 220k teacher complete"
        next_up = ""
    elif rlcd_sum and soup_ready:
        flight_phase = "READY"
        headline = "Training complete · Queued"
        next_up = ""
    else:
        flight_phase = "STANDBY"
        headline = f"{active_stage} active"
        next_up = ""

    sparks_on = sum(1 for s in sparks if s.get("online"))
    sparks_busy = sum(1 for s in sparks if s.get("online") and (s.get("activity_kind") not in ("idle", None) or (s.get("gpu_util") or 0) > 15 or (s.get("load_1m") or 0) > 1.5))
    rtx_busy = sum(1 for g in (rtx.get("gpus") or []) if g.get("util_pct", 0) > 10 or g.get("mem_used_mb", 0) > 1000)
    lb = leaderboard or {}
    entries = lb.get("entries") or []
    best_150_entry = lb.get("best_150m") or {}
    best_150 = best_150_entry.get("decision_index") or 38.62
    best_klm = (lb.get("best_klm") or {}).get("decision_index")
    rlcd_entry = next((e for e in entries if "rlcd" in str(e.get("model_id", "")).lower()), None)

    if full_running:
        which = full_live.get("model_id") or ("Tern 150M" if "run_v11_full" in procs_joined else "KLM-1.6 S2")
        live_tag = f" ({full_live['pct']}%, ETA {eta_human})" if full_live.get("pct") is not None and eta_human != "--" else ""
        summary_sentence = f"8 RTX evaluating {which}{live_tag} · {sparks_busy}/{sparks_on} Sparks live"
    elif v16_train_running:
        summary_sentence = f"8 RTX {headline} (ETA {eta_human}) · {sparks_busy}/{sparks_on} Sparks live"
    elif screen_running:
        summary_sentence = f"8 RTX screening {sm.get('v16_screen_models_done') or ''} models · {sparks_busy}/{sparks_on} Sparks live"
    elif karpo_running:
        summary_sentence = f"8 RTX distilling Karpo-31B ({chunks_done}/220) · {sparks_busy}/{sparks_on} Sparks live"
    elif karpo_s1 and karpo_s2 and di03_pct == 100 and not v17_karpo_running:
        summary_sentence = f"100% complete · Tern 150M at {best_150:.2f} DI 0.3"
    elif rlcd_sum and soup_ready:
        summary_sentence = f"{rtx_busy}/8 RTX busy · {sparks_busy}/{sparks_on} Sparks live"
    else:
        summary_sentence = f"{rtx_busy}/8 RTX · {sparks_on}/8 Sparks online"

    klm_bit = f"KLM {best_klm:.2f}" if best_klm is not None else "KLM S2 22.28 (1k)"
    summary_description = f"Tern 150M ({best_150:.2f}) → Amber (42.75) → Karpo-31B (75.05) · {klm_bit}"

    # 16-unit resource allocation breakdown (8x RTX PRO 6000 + 8x DGX Spark)
    if "run_v11_full" in procs_joined:
        rtx_label, rtx_kind = ("DI 0.3 · W16/17" if ("v16_karpo" in procs_joined or "v17_karpo" in procs_joined) else "DI 0.3 · 150M"), "eval"
    elif "run_v15_klm_full" in procs_joined:
        rtx_label, rtx_kind = "DI 0.3 · KLM", "eval"
    elif karpo_running or any(k in procs_joined for k in ("score_v17_karpo", "prepare_v17_pack", "sync_and_score_v17")):
        rtx_label, rtx_kind = "Karpo 31B", "karpo"
    elif screen_running:
        rtx_label, rtx_kind = "Screening", "eval"
    elif v16_train_running or "train_rlcd_polish" in procs_joined:
        rtx_label, rtx_kind = "150M Train", "train"
    else:
        rtx_label, rtx_kind = "Standby", "idle"

    alloc_counts = {"eval": 0, "karpo": 0, "rollouts": 0, "train": 0, "reserved": 0, "idle": 0}
    units: list[dict[str, Any]] = []
    for g in (rtx.get("gpus") or []):
        util = float(g.get("util_pct") or 0.0)
        vram = float(g.get("mem_used_mb") or 0.0)
        busy = util > 8.0 or vram > 1000.0
        kind = rtx_kind if (rtx_kind != "idle" and busy) else ("train" if busy else "idle")
        lbl = rtx_label if (rtx_kind != "idle" and busy) else ("Active" if busy else "Standby")
        alloc_counts[kind] = alloc_counts.get(kind, 0) + 1
        units.append({
            "id": f"rtx-{g.get('index')}",
            "group": "rtx",
            "name": f"RTX {g.get('index')}",
            "spec": f"{vram/1024.0:.0f}G",
            "util_pct": round(util),
            "activity": lbl,
            "kind": kind,
        })
    for s in sparks:
        kind = str(s.get("activity_kind") or ("reserved" if s.get("host") == "bolt" else "idle"))
        alloc_counts[kind] = alloc_counts.get(kind, 0) + 1
        units.append({
            "id": f"spark-{s.get('host')}",
            "group": "spark",
            "name": str(s.get("host")),
            "spec": f"{s.get('ram_used_gb') or 0}/{s.get('ram_total_gb') or 128}G",
            "util_pct": round(float(s.get("gpu_util") or (35.0 if kind not in ("idle", "reserved") else 0.0))),
            "activity": str(s.get("activity") or "Standby"),
            "kind": kind,
        })

    free_units = [u for u in units if u["kind"] != "reserved"]
    idle_free_gpus = sum(1 for u in free_units if u["kind"] == "idle")
    if idle_free_gpus > 0:
        idle_names = [u["name"] for u in free_units if u["kind"] == "idle"]
        alerts.insert(0, f"{idle_free_gpus} FREE GPU(S) IDLE ({', '.join(idle_names[:4])}) — deploy work now")

    # Exact area delta summary for RLCD Soup50 vs v14 frontier
    rlcd_delta_note = ""
    if rlcd_entry and best_150_entry and rlcd_entry.get("areas") and best_150_entry.get("areas"):
        b_map = {a["id"]: float(a["skill"]) for a in best_150_entry["areas"]}
        d_map = {a["id"]: (float(a["skill"]) - b_map[a["id"]]) * 100.0 for a in rlcd_entry["areas"] if a["id"] in b_map}
        parts = []
        for aid, short_lbl in (("language", "Lang"), ("retrieval", "Ret"), ("tools", "Tools"), ("knowledge", "Know")):
            if aid in d_map and abs(d_map[aid]) >= 0.05:
                parts.append(f"{short_lbl} {d_map[aid]:+.2f}")
        rlcd_delta_note = " · ".join(parts[:3])

    avg_rtx_util = round(sum(float(g.get("util_pct") or 0.0) for g in (rtx.get("gpus") or [])) / max(1, len(rtx.get("gpus") or [])))
    karpo_sparks = [s for s in sparks if s.get("activity_kind") == "karpo"]
    w17_karpo_sparks = [s for s in karpo_sparks if s.get("activity") == "Karpo W17"]
    w16_karpo_sparks = [s for s in karpo_sparks if s.get("activity") != "Karpo W17"]
    rollout_sparks = [s for s in sparks if s.get("activity_kind") == "rollouts"]
    total_rollout_shards = sum(int(s.get("rollout_shards") or 0) for s in sparks)

    agree_str = f" · {karpo['avg_agree_pct']:.1f}% agree · {karpo.get('err_total') or 0} err" if karpo.get("avg_agree_pct") else ""
    eta_str = f" · ETA {eta_human}" if eta_human != "--" else ""
    w16_meta = f"S1 {spark_s1_chunks}/160 · S2 {spark_s2_chunks}/60{agree_str}{eta_str} · {avg_rtx_util}% RTX util"

    w17_frac = 0.0
    w17_live_bits = []
    for ks in w17_karpo_sparks:
        kp = ks.get("karpo_progress")
        if isinstance(kp, dict) and kp.get("dataset") == "v17_stage1" and kp.get("chunk_rows"):
            w17_frac += min(1.0, float(kp.get("rows_in_chunk") or 0) / float(kp["chunk_rows"]))
            if not w17_live_bits:
                w17_live_bits.append(f"{ks['host']} ch{(kp.get('chunk') or 0)+1} {kp.get('rows_in_chunk')}/{kp.get('chunk_rows')} ({kp.get('rows_per_sec')} r/s)")
    w17_meta = (" · ".join(w17_live_bits) + " · Knowledge+Tools+Arts") if w17_live_bits else (f"{len(w17_karpo_sparks)}× Spark · loading Karpo-31B" if w17_karpo_sparks else "")

    def _w17_ws() -> dict[str, Any]:
        return {
            "id": "spark_w17",
            "title": f"{len(w17_karpo_sparks)}× Spark · Wave 17 Expansion (240k)",
            "pct": round(min(100.0, 100.0 * (v17_chunks_done + w17_frac) / 240.0), 1),
            "progress_text": f"{v17_chunks_done} / 240 chunks",
            "meta": w17_meta or "Knowledge, Tools & Arts pool",
            "color": "violet",
            "active_count": len(w17_karpo_sparks),
        }

    if full_running:
        which_ws = full_live.get("model_id") or ("Tern 150M RLCD" if "run_v11_full" in procs_joined else "KLM-1.6 S2")
        workstreams = [
            {
                "id": "rtx_work",
                "title": f"8× RTX PRO 6000 · {which_ws} DI 0.3",
                "pct": float(full_live.get("pct") or 10.0),
                "progress_text": f"{full_live['completed']:,} / 140,178 reqs" if full_live.get("completed") else "Starting shards...",
                "meta": f"{full_live.get('req_per_sec') or '--'} req/s · ETA {eta_human}",
                "color": "cyan",
                "active_count": rtx_busy,
            },
        ]
        if w17_karpo_sparks or v17_chunks_done > 0:
            workstreams.append(_w17_ws())
    elif v16_train_running or screen_running:
        tr_pct = round(100.0 * (v16_active.get("step") or 0) / max(1, int(v16_active.get("total_steps") or 1)), 1) if v16_active.get("step") is not None else (round(min(99.0, 100.0 * int(sm.get("v16_screen_models_done") or 0) / 15.0), 1) if screen_running else 12.0)
        workstreams = [
            {
                "id": "rtx_work",
                "title": f"8× RTX PRO 6000 · {headline}",
                "pct": tr_pct,
                "progress_text": f"{sm.get('v16_portables') or 0} portables · {avg_rtx_util}% util",
                "meta": f"ETA {eta_human} · tok/s {round(float(v16_active.get('tok_per_sec') or 0)):,}" if v16_active.get("tok_per_sec") else ("Screening candidates" if screen_running else "DDP training"),
                "color": "cyan",
                "active_count": rtx_busy,
            },
        ]
        if w17_karpo_sparks or v17_chunks_done > 0:
            workstreams.append(_w17_ws())
    elif karpo_running:
        w16_title = (
            f"{rtx_busy}× RTX + {len(w16_karpo_sparks)}× Spark · Wave 16 Karpo-31B (220k)"
            if w16_karpo_sparks else f"{rtx_busy}× RTX · Wave 16 Karpo-31B (220k)"
        )
        workstreams = [
            {
                "id": "karpo_fleet",
                "title": w16_title,
                "pct": round(min(100.0, 100.0 * chunks_done / 220.0), 1),
                "progress_text": f"{chunks_done} / 220 chunks",
                "meta": w16_meta,
                "color": "cyan",
                "active_count": rtx_busy + len(w16_karpo_sparks),
            },
        ]
        if w17_karpo_sparks or v17_chunks_done > 0:
            workstreams.append(_w17_ws())
    elif v17_karpo_running:
        workstreams = [
            {
                "id": "karpo_w17",
                "title": f"{rtx_busy}× RTX + {len(w17_karpo_sparks)}× Spark · Karpo-31B Wave 17 (240k)",
                "pct": round(min(100.0, 100.0 * (v17_chunks_done + w17_frac) / 240.0), 1),
                "progress_text": f"{v17_chunks_done} / 240 chunks",
                "meta": w17_meta or f"{avg_rtx_util}% RTX util",
                "color": "violet",
                "active_count": rtx_busy + len(w17_karpo_sparks),
            },
        ]
    else:
        workstreams = [
            {
                "id": "rtx_work",
                "title": f"8× RTX PRO 6000 · {rtx_label}",
                "pct": 100.0 if (di03_pct == 100 and karpo_pct == 100) else 0.0,
                "progress_text": f"{avg_rtx_util}% util",
                "meta": "Completed" if di03_pct == 100 else "IDLE",
                "color": "ok" if di03_pct == 100 else "bad",
                "active_count": rtx_busy,
            },
        ]
        if w17_karpo_sparks or v17_chunks_done > 0:
            workstreams.append(_w17_ws())

    workstreams.append({
        "id": "spark_rollouts",
        "title": f"{len(rollout_sparks)}× Spark · 150M On-Policy Rollouts",
        "pct": 100.0 if rollout_sparks else 0.0,
        "progress_text": f"{total_rollout_shards} parquet shards saved",
        "meta": (", ".join(s["host"] for s in rollout_sparks) + " · Round 5 Soup50 (<4GB VRAM)") if rollout_sparks else "None active",
        "color": "ok" if rollout_sparks else "dim",
        "active_count": len(rollout_sparks),
    })

    w16_eval_done = any("v16" in str(e.get("model_id", "")).lower() for e in entries)
    s1_done_flag = karpo_s1 or spark_s1_chunks >= 160
    s2_done_flag = karpo_s2 or spark_s2_chunks >= 60
    train_done_flag = bool(sm.get("v16_screen") or w16_eval_done)
    screen_done_flag = bool(sm.get("v16_screen"))
    queue = [
        {"label": "1. S1 160k", "state": "done" if s1_done_flag else "active"},
        {"label": "2. S2 60k", "state": "done" if s2_done_flag else ("active" if s1_done_flag and karpo_running else "pending")},
        {"label": "3. W16 Train", "state": "done" if train_done_flag else ("active" if v16_train_running else "pending")},
        {"label": "4. Screen", "state": "done" if screen_done_flag else ("active" if screen_running else "pending")},
        {"label": "5. DI 0.3 (140k)", "state": "done" if w16_eval_done else ("active" if full_running else "pending")},
        {"label": "6. W17 -> >42.75", "state": "done" if float(best_150) >= AMBER_150M_SCORE else ("active" if ("v17" in procs_joined or w16_eval_done) else "pending")},
    ]

    area_order = [("knowledge", "Know"), ("arts", "Arts"), ("language", "Lang"), ("tools", "Tools"), ("retrieval", "Ret")]
    best_areas_map = {str(a.get("id")): float(a.get("skill") or 0.0) for a in (best_150_entry.get("areas") or [])}
    area_bars = [
        {"id": aid, "label": lbl, "skill_pct": round(best_areas_map.get(aid, 0.0) * 100.0, 1)}
        for aid, lbl in area_order
        if aid in best_areas_map
    ]

    klm_s2_scr = ((klm_scr or {}).get("s2") or {}) if isinstance(klm_scr, dict) else {}
    best_150_lbl = str(best_150_entry.get("model_id") or "v14 3-Way Soup").replace("_q1_o1", "")[:22]
    outcomes: list[dict[str, Any]] = [
        {
            "label": best_150_lbl,
            "tag": "150M Best",
            "score": round(float(best_150), 2),
            "pct_of_goal": round(min(100.0, 100.0 * float(best_150) / AMBER_150M_SCORE), 1),
            "note": (f"+{float(best_150) - AMBER_150M_SCORE:.2f} vs Amber" if float(best_150) >= AMBER_150M_SCORE else f"-{AMBER_150M_SCORE - float(best_150):.2f} to Amber"),
            "color": "ok" if float(best_150) >= AMBER_150M_SCORE else "cyan",
        },
    ]
    latest_other_150 = next(
        (e for e in sorted(entries, key=lambda x: str(x.get("generated_utc") or ""), reverse=True)
         if e.get("size_class") == "150M" and e.get("model_id") != best_150_entry.get("model_id")),
        None,
    )
    if latest_other_150 and latest_other_150 != rlcd_entry:
        ls = float(latest_other_150["decision_index"])
        outcomes.append({
            "label": str(latest_other_150["model_id"]).replace("_q1_o1", "")[:22],
            "tag": "Latest 150M",
            "score": round(ls, 2),
            "pct_of_goal": round(min(100.0, 100.0 * ls / AMBER_150M_SCORE), 1),
            "note": f"{ls - float(best_150):+.2f} vs best",
            "color": "ok" if ls >= AMBER_150M_SCORE else "cyan",
        })
    if rlcd_entry:
        rs = float(rlcd_entry["decision_index"])
        outcomes.append({
            "label": "RLCD Soup50",
            "tag": "New DI 0.3",
            "score": round(rs, 2),
            "pct_of_goal": round(min(100.0, 100.0 * rs / AMBER_150M_SCORE), 1),
            "note": f"{rs - float(best_150):+.2f}" + (f" · {rlcd_delta_note}" if rlcd_delta_note else ""),
            "color": "ok" if rs >= float(best_150) else "warn",
        })
    if best_klm is not None:
        outcomes.append({
            "label": "KLM-1.6 S2",
            "tag": "1.6B DI 0.3",
            "score": round(float(best_klm), 2),
            "pct_of_goal": round(min(100.0, 100.0 * float(best_klm) / AMBER_150M_SCORE), 1),
            "note": f"{float(best_klm) - AMBER_150M_SCORE:+.2f} vs Amber",
            "color": "violet",
        })
    else:
        di1k_klm = klm_s2_scr.get("di1k") or 22.28
        outcomes.append({
            "label": "KLM-1.6 S2",
            "tag": f"DI 0.3 ({full_live.get('pct') or 0}%)",
            "score": round(float(di1k_klm), 2),
            "pct_of_goal": round(min(100.0, 100.0 * float(di1k_klm) / AMBER_150M_SCORE), 1),
            "note": "fixed-1k · full DI 0.3 running",
            "color": "violet",
        })
    outcomes.append({
        "label": "Amber 150M",
        "tag": "Target",
        "score": AMBER_150M_SCORE,
        "pct_of_goal": 100.0,
        "note": "Step 1 Gate",
        "color": "warn",
    })

    state_of_affairs = {
        "idle_free_gpus": idle_free_gpus,
        "free_gpus_active": len(free_units) - idle_free_gpus,
        "free_gpus_total": len(free_units),
        "runway": {
            "best_150m": round(float(best_150), 2),
            "best_150m_id": best_150_entry.get("model_id") or "v14_soup_3way_eq_q1_o1",
            "latest_150m": round(float(rlcd_entry["decision_index"]), 2) if rlcd_entry else None,
            "latest_150m_id": rlcd_entry.get("model_id") if rlcd_entry else None,
            "latest_delta": round(float(rlcd_entry["decision_index"]) - float(best_150), 2) if rlcd_entry else None,
            "latest_note": rlcd_delta_note,
            "amber_goal": AMBER_150M_SCORE,
            "gap_to_amber": round(float(best_150) - AMBER_150M_SCORE, 2),
            "karpo_ceiling": 75.05,
        },
        "workstreams": workstreams,
        "queue": queue,
        "outcomes": outcomes,
        "area_bars": area_bars,
        "disk_guard": {
            "shm_free_gb": shm.get("free_gb"),
            "root_free_gb": root_disk.get("free_gb"),
        },
    }

    return {
        "overall_pct": overall_pct,
        "flight_phase": flight_phase,
        "eta_human": eta_human,
        "summary_sentence": summary_sentence,
        "summary_description": summary_description,
        "resource_allocation": {"counts": alloc_counts, "total": len(units), "units": units},
        "state_of_affairs": state_of_affairs,
        "milestones": milestones,
        "tracks": tracks,
        "goals": {"amber_150m": AMBER_150M_SCORE, "karpo_31b_ceiling": 75.05},
        "headline": headline,
        "completed": completed,
        "next_up": next_up,
        "alerts": alerts,
        "stages": stages,
    }


class LiveClusterPoller:
    """Thread-safe live telemetry collector with optional background daemon refresh."""

    def __init__(self, ttl_seconds: float = 15.0, runs_dir: str | Path | None = None) -> None:
        self.ttl_seconds = float(ttl_seconds)
        self.runs_dir = Path(runs_dir) if runs_dir else None
        self._lock = threading.Lock()
        self._cache: dict[str, Any] | None = None
        self._last_good_rtx: dict[str, Any] | None = None
        self._cache_ts: float = 0.0
        self._stop_evt = threading.Event()
        self._bg_thread: threading.Thread | None = None

    def start_background(self, interval_seconds: float = 10.0) -> None:
        with self._lock:
            if self._bg_thread is not None and self._bg_thread.is_alive():
                return
            self._stop_evt.clear()
            iv = max(2.0, float(interval_seconds))

            def _loop() -> None:
                while not self._stop_evt.is_set():
                    try:
                        self.poll(force=True)
                    except Exception:
                        pass
                    self._stop_evt.wait(iv)

            self._bg_thread = threading.Thread(target=_loop, name="testforge-live-poller", daemon=True)
            self._bg_thread.start()

    def stop_background(self) -> None:
        self._stop_evt.set()
        t = self._bg_thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)

    def poll(self, *, force: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            bg_alive = self._bg_thread is not None and self._bg_thread.is_alive()
            if not force and self._cache is not None:
                if bg_alive or (now - self._cache_ts) < self.ttl_seconds:
                    return self._cache

        with ThreadPoolExecutor(max_workers=9) as pool:
            rtx_fut = pool.submit(_probe_rtx_cluster)
            spark_futs = [pool.submit(_probe_one_spark, h, r) for h, r in SPARK_NODES]
            rtx = rtx_fut.result()
            sparks = [f.result() for f in spark_futs]

        if rtx.get("online") and (rtx.get("gpus") or []):
            with self._lock:
                self._last_good_rtx = rtx
        elif self._last_good_rtx is not None:
            err = rtx.get("error")
            rtx = dict(self._last_good_rtx)
            rtx["stale_error"] = err

        runs = rtx.get("runs") or {}
        sm = rtx.get("stages_meta") or {}
        procs_joined = "\n".join(rtx.get("active_procs") or [])
        active_stage = "idle"
        if "score_v16_karpo" in procs_joined:
            active_stage = "v16_karpo_scoring"
        elif any(k in procs_joined for k in ("score_v17_karpo", "prepare_v17_pack", "sync_and_score_v17")):
            active_stage = "v17_karpo_scoring"
        elif "run_v15_klm_full" in procs_joined or "run_v11_full" in procs_joined:
            active_stage = "di03_eval"
        elif "run_v15_klm_screen" in procs_joined or "run_v11_screen" in procs_joined or "eval_workflow_lean" in procs_joined or "eval_v16_workflow_lean" in procs_joined:
            active_stage = "screening"
        elif "run_v16_150m" in procs_joined or "run_v16_arm_pa" in procs_joined or "run_v16_priority_pa" in procs_joined or "run_v17_150m" in procs_joined or "run_v17_priority" in procs_joined or "train_from_scratch" in procs_joined:
            active_stage = (sm.get("v16_active_run") or {}).get("tag") or "v16_150m_train"
        elif "train_rlcd_polish" in procs_joined:
            active_stage = "v14_rlcd_polish"
        else:
            finished_map = {
                "v14_rlcd_polish": bool(sm.get("rlcd_summary")),
                "v15_klm_s2": bool(sm.get("s2_summary") or sm.get("klm_soup_ready")),
                "v15_klm_s1": bool(sm.get("s1_summary")),
            }
            for st_name in ("v14_rlcd_polish", "v15_klm_s2", "v15_klm_s1"):
                if finished_map.get(st_name):
                    continue
                r_obj = runs.get(st_name)
                if r_obj and r_obj.get("latest_train"):
                    lt = r_obj["latest_train"]
                    if int(lt.get("step") or 0) < int(lt.get("total_steps") or 1):
                        active_stage = st_name
                        break
            if active_stage == "idle" and any("v15_klm_s2" in p for p in (rtx.get("active_procs") or [])):
                active_stage = "v15_klm_s2"
            elif active_stage == "idle" and runs.get("v15_klm_s2") and not (sm.get("s2_summary") or sm.get("klm_soup_ready")):
                active_stage = "v15_klm_s2"
            elif active_stage == "idle" and sm.get("rlcd_summary") and sm.get("klm_soup_ready") and not (sm.get("klm_screen") and sm.get("rlcd_screen")):
                active_stage = "ready_to_screen"

        lb = scan_official_di03_leaderboard(self.runs_dir) if self.runs_dir else None
        mission_brief = _build_mission_brief(rtx, sparks, active_stage, leaderboard=lb)
        payload = {
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "active_stage": active_stage,
            "mission_brief": mission_brief,
            "rtx6k": rtx,
            "sparks": sparks,
            "fleet_summary": {
                "sparks_online": sum(1 for s in sparks if s.get("online")),
                "sparks_total": len(sparks),
                "rtx_online": bool(rtx.get("online")),
                "rtx_gpus": len(rtx.get("gpus") or []),
            },
        }
        with self._lock:
            self._cache = payload
            self._cache_ts = time.monotonic()
        return payload
