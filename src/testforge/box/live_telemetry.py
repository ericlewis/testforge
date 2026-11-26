"""Live 4-Cluster (32x RTX PRO 6000) + 8-Spark (40 GPU) Telemetry & Official DI 0.3 Leaderboard."""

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

RTX_CLUSTERS: list[dict[str, str]] = [
    {"id": "rtx1", "label": "RTX-1", "tier": "Max-Q", "target": "root@93.91.156.110", "port": "41362"},
    {"id": "rtx2", "label": "RTX-2", "tier": "Server", "target": "root@69.7.162.133", "port": "14131"},
    {"id": "rtx3", "label": "RTX-3", "tier": "WS", "target": "root@ssh7.vast.ai", "port": "18474"},
    {"id": "rtx4", "label": "RTX-4", "tier": "WS", "target": "root@ssh7.vast.ai", "port": "11518"},
]

SPARK_NODES: list[tuple[str, str]] = [
    ("bolt", "Reserved teammate node"),
    ("breeze", "Karpo-31B v21_v10_s2 scorer"),
    ("bliss", "Karpo-31B v21_v10_s2 scorer"),
    ("bubbles", "Karpo-31B v21_v10_s2 scorer"),
    ("banana", "Karpo-31B v21_v10_s2 scorer"),
    ("buttercup", "Karpo-31B v21_v10_s2 scorer"),
    ("bunny", "Hard-example miner (203k TSJ)"),
    ("blossom", "Cross-cluster soup sweeper"),
]

_WAVE_RE = re.compile(r"rtx6000_(v\d+(?:_\d+)?|pilot|ablations|migration)")


def _extract_wave(rel_parts: tuple[str, ...], model_id: str) -> tuple[str, float]:
    """Derive wave label and numeric sort key from run path or model ID."""
    low = model_id.lower()
    if low.startswith(("v205", "xcluster_w205")):
        return "v20.5", 20.5
    if low.startswith(("v20p", "v20r", "v20l", "xcluster_r6")):
        return "v20", 20.0
    if low.startswith("v21"):
        return "v21", 21.0
    top = rel_parts[0] if rel_parts else ""
    m = _WAVE_RE.search(top)
    if m:
        w = m.group(1)
        nums = re.findall(r"\d+", w)
        if nums:
            major = int(nums[0])
            minor = int(nums[1]) if len(nums) > 1 else 0
            return w, major + 0.1 * minor
    m2 = re.match(r"^(v\d+(?:_\d+)?)", low)
    if m2:
        w = m2.group(1)
        nums = re.findall(r"\d+", w)
        return w, (int(nums[0]) + (0.1 * int(nums[1]) if len(nums) > 1 else 0.0)) if nums else 99.0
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
        if int(data.get("completed") or 0) < 140_000 or data.get("complete") is False:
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


def _fmt_eta_short(eta_s: Any) -> str:
    if eta_s is None:
        return "--"
    sec = max(0, int(round(float(eta_s))))
    h, m = sec // 3600, (sec % 3600) // 60
    return f"{h}h {m}m" if h > 0 else f"{m}m {sec % 60}s"


def _classify_rtx_cluster(c: dict[str, Any]) -> None:
    """Compute display `kind`, `phase`, `headline`, `pct`, `eta_s`, and throughput for one RTX cluster."""
    gpus = c.get("gpus") or []
    busy_gpus = sum(1 for g in gpus if float(g.get("util_pct") or 0) > 8.0 or float(g.get("mem_used_mb") or 0) > 1000.0)
    avg_util = round(sum(float(g.get("util_pct") or 0.0) for g in gpus) / max(1, len(gpus)))
    tot_power = round(sum(float(g.get("power_w") or 0.0) for g in gpus))
    c["gpus_busy"] = busy_gpus
    c["gpus_total"] = len(gpus) or 8
    c["avg_util"] = avg_util
    c["total_power_w"] = tot_power

    if not c.get("online"):
        c.update({"kind": "idle", "phase": "OFFLINE", "headline": "SSH unreachable", "pct": 0.0, "eta_s": None, "eta_human": "--", "tok_per_sec": 0.0, "best_val_str": ""})
        return

    procs = "\n".join(c.get("active_procs") or [])
    active_runs = c.get("active_runs") or []
    di03_live = c.get("di03_live")

    if di03_live or ("native_di03_8gpu" in procs and "--mode full" in procs):
        d_pct = float((di03_live or {}).get("pct") or 5.0)
        d_eta = (di03_live or {}).get("eta_s")
        mid = str((di03_live or {}).get("model_id") or "DI 0.3")
        c.update({
            "kind": "eval",
            "phase": "DI 0.3",
            "headline": f"{mid} ({d_pct:.0f}%)",
            "pct": d_pct,
            "eta_s": d_eta,
            "eta_human": _fmt_eta_short(d_eta),
            "tok_per_sec": 0.0,
            "best_val_str": f"{(di03_live or {}).get('completed', 0):,}/140.6k",
        })
        return

    if active_runs:
        tok_sum = sum(float(r.get("tok_per_sec") or 0.0) for r in active_runs)
        pcts = [float(r.get("pct") or 0.0) for r in active_runs]
        etas = [float(r["eta_s"]) for r in active_runs if r.get("eta_s") is not None]
        max_eta = max(etas) if etas else None
        avg_pct = round(sum(pcts) / len(pcts), 1)
        tags = [str(r.get("tag") or "") for r in active_runs]
        joined = " ".join(tags).lower()
        if "v21" in joined or "32k" in joined:
            phase = "W21 32K"
        elif "v205" in joined:
            phase = "W20.5 2×4"
        elif len(active_runs) >= 2:
            phase = f"{c['label'].replace('RTX-', 'W20')} 2×4" if "v20" in joined else "2×4 Train"
        elif "v20l" in joined:
            phase = "W20L S2"
        else:
            phase = "150M Train"
        best_vals = []
        for r in active_runs:
            bv = r.get("best_eval") or r.get("latest_eval")
            if bv and bv.get("kl") is not None:
                best_vals.append((float(bv["kl"]), bv.get("accuracy"), bv.get("ece")))
        val_str = ""
        if best_vals:
            kl, acc, _ece = min(best_vals, key=lambda x: x[0])
            acc_s = f"{acc*100:.2f}% " if acc is not None else ""
            val_str = f"{acc_s}kl {kl:.4f}"
        head_tag = tags[0] if len(tags) == 1 else f"{len(tags)}×4-GPU arms"
        c.update({
            "kind": "train",
            "phase": phase,
            "headline": f"{head_tag} · {avg_pct:.0f}%",
            "pct": avg_pct,
            "eta_s": max_eta,
            "eta_human": _fmt_eta_short(max_eta),
            "tok_per_sec": round(tok_sum),
            "best_val_str": val_str,
        })
        return

    if "prepare_v17_pack" in procs:
        done_c = int(c.get("v21_longctx_chunks") or 0)
        c.update({
            "kind": "karpo",
            "phase": "KARPO 32K",
            "headline": f"v21_longctx ({done_c}/16)",
            "pct": round(100.0 * done_c / 16.0, 1),
            "eta_s": None,
            "eta_human": "--",
            "tok_per_sec": 0.0,
            "best_val_str": "",
        })
        return

    if "native_di03_8gpu" in procs or busy_gpus > 0:
        c.update({
            "kind": "eval" if "native_di03" in procs else "train",
            "phase": "SCREEN" if "native_di03" in procs else "ACTIVE",
            "headline": "Screening fixed-1k" if "native_di03" in procs else "Initializing / Souping",
            "pct": 50.0,
            "eta_s": None,
            "eta_human": "--",
            "tok_per_sec": 0.0,
            "best_val_str": "",
        })
        return

    c.update({
        "kind": "idle",
        "phase": "IDLE",
        "headline": "No active GPU process",
        "pct": 0.0,
        "eta_s": None,
        "eta_human": "--",
        "tok_per_sec": 0.0,
        "best_val_str": "",
    })


def _probe_one_rtx(cluster: dict[str, str]) -> dict[str, Any]:
    """Probe a single 8-GPU RTX PRO 6000 cluster over SSH."""
    remote_py = r"""
import glob, json, re, shutil, subprocess, time
from pathlib import Path

now = time.time()
out = {
    "online": True,
    "gpus": [],
    "shm": None,
    "root_disk": None,
    "active_procs": [],
    "active_runs": [],
    "di03_live": None,
    "di03_completed": [],
    "latest_fixed1k": None,
    "v21_longctx_chunks": 0,
}

try:
    du = shutil.disk_usage("/dev/shm")
    out["shm"] = {"total_gb": round(du.total / (1024 ** 3), 1), "free_gb": round(du.free / (1024 ** 3), 1)}
    rdu = shutil.disk_usage("/")
    out["root_disk"] = {"total_gb": round(rdu.total / (1024 ** 3), 1), "free_gb": round(rdu.free / (1024 ** 3), 1)}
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
    keys = ("train_from_scratch", "native_di03_8gpu", "prepare_v17_pack", "run_v21_", "run_w205", "run_v20l", "run_v20r", "run_v20p", "run_w3", "run_rtx4_", "build_v3", "chain_post_", "chain_after_", "watchdog_resume")
    full_lines = []
    for ln in ps_out.splitlines():
        if any(k in ln for k in keys) and "grep" not in ln and "bash -c" not in ln:
            full_lines.append(ln.strip())
            out["active_procs"].append(ln.strip()[:260])
except Exception:
    full_lines = []

procs_joined = "\n".join(full_lines)
active_out_dirs = set(re.findall(r"--out-dir\s+(\S+)", procs_joined))

STEP_RE = re.compile(r"\[step\s+(\d+)/(\d+)\]\s+loss=([0-9.]+).*?tok/s=([0-9.]+)\s+eta=([0-9.]+)s")
VAL_RE = re.compile(r"\[epoch\s+([0-9.]+)\s+step\s+(\d+)\s+VAL\].*?ema\([^)]*\)\s+acc=([0-9.]+)\s+kl=([0-9.]+)\s+ece=([0-9.]+)")

seen_tags = set()
if "train_from_scratch" in procs_joined:
    log_cands = []
    for base in glob.glob("/dev/shm/v*_karpo"):
        b = Path(base)
        for lp in sorted((b / "logs").glob("train_*.log")) if (b / "logs").is_dir() else []:
            try:
                if (now - lp.stat().st_mtime) < 1800:
                    log_cands.append(lp)
            except Exception:
                pass
    for od in sorted(active_out_dirs):
        p = Path(od)
        tag = p.name
        seen_tags.add(tag)
        rec = {"tag": tag, "step": 0, "total_steps": 0, "pct": 0.0, "loss": None, "tok_per_sec": 0.0, "eta_s": None, "latest_eval": None, "best_eval": None}
        tp = p / "telemetry.jsonl"
        if tp.is_file():
            best_kl = None
            for ln in tp.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                ev = obj.get("event")
                if ev == "train":
                    st = int(obj.get("step") or 0)
                    tot = max(1, int(obj.get("total_steps") or 1))
                    rec.update({
                        "step": st,
                        "total_steps": tot,
                        "pct": round(min(99.9, 100.0 * st / tot), 1),
                        "loss": obj.get("loss"),
                        "tok_per_sec": float(obj.get("tok_per_sec") or 0.0),
                        "eta_s": obj.get("eta_s"),
                    })
                elif ev == "eval":
                    ema = obj.get("val_ema_0") or obj.get("val_raw") or {}
                    ev_obj = {"step": obj.get("step"), "accuracy": ema.get("accuracy"), "kl": ema.get("kl"), "ece": ema.get("ece")}
                    rec["latest_eval"] = ev_obj
                    if ema.get("kl") is not None and (best_kl is None or float(ema["kl"]) < best_kl):
                        best_kl = float(ema["kl"])
                        rec["best_eval"] = ev_obj
        if rec["total_steps"] == 0:
            for lp in log_cands:
                if tag in lp.name:
                    txt = lp.read_text(encoding="utf-8", errors="ignore")
                    sm = STEP_RE.findall(txt)
                    if sm:
                        st, tot, loss, tps, eta = sm[-1]
                        st_i, tot_i = int(st), max(1, int(tot))
                        rec.update({"step": st_i, "total_steps": tot_i, "pct": round(min(99.9, 100.0 * st_i / tot_i), 1), "loss": float(loss), "tok_per_sec": float(tps), "eta_s": float(eta)})
                    vm = VAL_RE.findall(txt)
                    if vm:
                        evals = [{"step": int(v[1]), "accuracy": float(v[2]), "kl": float(v[3]), "ece": float(v[4])} for v in vm]
                        rec["latest_eval"] = evals[-1]
                        rec["best_eval"] = min(evals, key=lambda x: x["kl"])
                    break
        out["active_runs"].append(rec)

di03_dirs = sorted(
    glob.glob("/dev/shm/v*_karpo/di03/*")
    + glob.glob("/dev/shm/v*_karpo/di03_v2/*")
    + glob.glob("/dev/shm/v*_soup/di03_v2/*")
)
for d in di03_dirs:
    dp = Path(d)
    if not dp.is_dir():
        continue
    sp = dp / "scored" / "scores.json"
    if (dp / "summary.json").is_file() and sp.is_file():
        try:
            sobj = json.loads(sp.read_text(encoding="utf-8"))
            if int(sobj.get("completed") or 0) >= 140000 and sobj.get("complete") is not False and sobj.get("decision_index") is not None:
                out["di03_completed"].append(sobj)
        except Exception:
            pass
    elif (dp / "shards").is_dir() and "native_di03_8gpu" in procs_joined:
        shard_files = sorted((dp / "shards").glob("out_*.jsonl"))
        if shard_files:
            done_lines = 0
            newest_m = 0.0
            oldest_m = now
            for sf in shard_files:
                try:
                    stt = sf.stat()
                    newest_m = max(newest_m, stt.st_mtime)
                    oldest_m = min(oldest_m, stt.st_ctime)
                    with sf.open("rb") as fh:
                        done_lines += sum(1 for _ in fh)
                except Exception:
                    pass
            pct = round(min(99.9, 100.0 * done_lines / 140620.0), 1)
            el = max(5.0, newest_m - oldest_m) if newest_m > oldest_m else None
            rate = (done_lines / el) if el else None
            eta_s = round((140620 - done_lines) / rate) if (rate and rate > 10 and done_lines < 140620) else None
            out["di03_live"] = {
                "model_id": dp.name,
                "completed": done_lines,
                "total": 140620,
                "pct": pct,
                "req_per_sec": round(rate, 1) if rate else None,
                "eta_s": eta_s,
                "active_shards": len(shard_files),
            }

best_fk = None
for fp in glob.glob("/dev/shm/v*_karpo/screen/*/summary.json"):
    try:
        fd = json.loads(Path(fp).read_text(encoding="utf-8"))
        sc = float(fd.get("balanced_skill") or 0.0)
        if best_fk is None or sc > best_fk["balanced_skill"]:
            best_fk = {"name": fd.get("name") or Path(fp).parent.name, "balanced_skill": sc}
    except Exception:
        pass
out["latest_fixed1k"] = best_fk
out["v21_longctx_chunks"] = len(glob.glob("/dev/shm/v21_karpo/tmp/chunks/v21_longctx/*.parquet"))
print(json.dumps(out))
"""
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=3",
        "-o", "StrictHostKeyChecking=no",
        "-p", cluster["port"],
        cluster["target"],
        "python3 -",
    ]
    base = {"id": cluster["id"], "label": cluster["label"], "tier": cluster["tier"], "online": False, "gpus": [], "active_runs": []}
    try:
        res = subprocess.run(cmd, input=remote_py, text=True, capture_output=True, timeout=10, check=False)
        if res.returncode != 0:
            base["error"] = res.stderr.strip() or f"ssh exit {res.returncode}"
            _classify_rtx_cluster(base)
            return base
        lines = [ln for ln in res.stdout.splitlines() if ln.strip().startswith("{")]
        if not lines:
            base["error"] = "no JSON from RTX probe"
            _classify_rtx_cluster(base)
            return base
        parsed = json.loads(lines[-1])
        parsed.update({"id": cluster["id"], "label": cluster["label"], "tier": cluster["tier"]})
        _classify_rtx_cluster(parsed)
        return parsed
    except Exception as exc:
        base["error"] = str(exc)
        _classify_rtx_cluster(base)
        return base


def _probe_rtx_cluster() -> dict[str, Any]:
    """Compatibility wrapper probing RTX-1."""
    return _probe_one_rtx(RTX_CLUSTERS[0])


def _probe_one_spark(host: str, role: str) -> dict[str, Any]:
    """Probe one DGX Spark node (Karpo scorer, bunny miner, blossom sweeper, or bolt reserved)."""
    script = r"""
df -h --output=size,used,avail,pcent / | tail -n 1
cat /proc/loadavg | awk '{print $1}'
free -g | awk '/^Mem:/ {print $3" "$2" "$7}'
nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null || echo "NA 0"
karpo_dir=$(ps -eo args | sed -n 's/.*--out-dir \([^ ]*\).*/\1/p' | head -n 1)
if [ -z "$karpo_dir" ] || [ ! -d "$karpo_dir" ]; then
  karpo_dir=$(ls -td ~/karpo_work/chunks/v* 2>/dev/null | head -n 1)
fi
karpo_ds=$(basename "${karpo_dir:-v21_v10_s2}")
echo "SPARK_DATASET:$karpo_ds"
echo "V21_CHUNKS:"$(ls -1 "${karpo_dir:-$HOME/karpo_work/chunks/v21_v10_s2}"/*.parquet 2>/dev/null | xargs -r -n1 basename | tr '\n' ',')
latest_prog=$(ls -t ~/tern_miner/progress_*.json 2>/dev/null | head -n 1)
if [ -n "$latest_prog" ]; then
  echo "MINER_PROG:${latest_prog##*/}:"$(tr -d '\n' < "$latest_prog")
elif pgrep -af 'clean_hard_mine|run_w34' >/dev/null 2>&1; then
  echo "MINER_ACTIVE:"$(pgrep -af 'clean_hard_mine|run_w34' | head -n 1 | xargs -r -n1 basename | tr '\n' ' ')
fi
latest_cal=$(ls -t ~/tern_sweeper/cal_champions_w*.json 2>/dev/null | head -n 1)
latest_sweep=$(ls -t ~/tern_sweeper/sweep_r*.log 2>/dev/null | head -n 1)
if [ -n "$latest_cal" ]; then
  echo "CAL_INFO:${latest_cal##*/}"
elif [ -n "$latest_sweep" ]; then
  best_line=$(grep "SWEEP_DONE" "$latest_sweep" 2>/dev/null | tail -n 8 | tr '\n' ';')
  done_cnt=$(grep -c "SWEEP_DONE" "$latest_sweep" 2>/dev/null || echo 0)
  echo "SWEEP_INFO:${latest_sweep##*/}#${done_cnt}#${best_line}"
fi
ps -eo args | grep -v 'bash -c' | grep -v 'earlyoom' | grep -v grep | grep -E 'score_karpo_spark|mine_hard_examples|clean_hard_mine|run_w34|extract_cal_logits|chain_pass|run_soup_sweep|chain_round|hf-bucket' | head -n 4 || echo IDLE
"""
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=3",
        "-o", "StrictHostKeyChecking=no",
        host,
        script,
    ]
    try:
        res = subprocess.run(cmd, text=True, capture_output=True, timeout=6, check=False)
        if res.returncode != 0:
            return {"host": host, "role": role, "online": False, "activity": "Offline", "activity_kind": "idle", "error": res.stderr.strip() or f"exit {res.returncode}"}
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        df_parts = lines[0].split() if len(lines) >= 1 else []
        disk_avail = df_parts[2] if len(df_parts) >= 4 else "?"
        disk_pct = int(df_parts[3].rstrip("%")) if len(df_parts) >= 4 and df_parts[3].rstrip("%").isdigit() else None
        load_1m = float(lines[1]) if len(lines) >= 2 else None
        ram_parts = lines[2].split() if len(lines) >= 3 else []
        ram_used_gb = int(ram_parts[0]) if len(ram_parts) >= 2 and ram_parts[0].isdigit() else None
        ram_total_gb = int(ram_parts[1]) if len(ram_parts) >= 2 and ram_parts[1].isdigit() else None
        ram_avail_gb = int(ram_parts[2]) if len(ram_parts) >= 3 and ram_parts[2].isdigit() else None
        gpu_parts = [p.strip() for p in (lines[3] if len(lines) >= 4 else "NA").replace(",", " ").split()]
        gpu_util = float(gpu_parts[0]) if gpu_parts and gpu_parts[0].replace(".", "", 1).isdigit() else None
        gpu_power = float(gpu_parts[1]) if len(gpu_parts) > 1 and gpu_parts[1].replace(".", "", 1).isdigit() else None

        v21_names: list[str] = []
        spark_dataset = "v21_v10_s2"
        miner_progress: dict[str, Any] | None = None
        sweeper_progress: dict[str, Any] | None = None
        proc_lines: list[str] = []
        for ln in lines[4:]:
            if ln.startswith("SPARK_DATASET:"):
                val = ln.split(":", 1)[1].strip()
                if val:
                    spark_dataset = val
            elif ln.startswith("V21_CHUNKS:"):
                raw_n = ln.split(":", 1)[1].strip()
                v21_names = [x for x in raw_n.split(",") if x.endswith(".parquet")]
            elif ln.startswith("MINER_ACTIVE:"):
                miner_progress = {"pass_tag": "w34", "done_rows": 0, "total_rows": 1, "pct": None, "rows_per_sec": None}
            elif ln.startswith("MINER_PROG:"):
                try:
                    _, fname, jstr = ln.split(":", 2)
                    mp = json.loads(jstr)
                    done_r = int(mp.get("done_rows") or 0)
                    tot_r = max(1, int(mp.get("total_rows") or 203525))
                    miner_progress = {
                        "pass_tag": fname.replace("progress_", "").replace(".json", ""),
                        "done_rows": done_r,
                        "total_rows": tot_r,
                        "pct": round(100.0 * done_r / tot_r, 1),
                        "rows_per_sec": mp.get("rows_per_sec"),
                    }
                except Exception:
                    pass
            elif ln.startswith("CAL_INFO:"):
                cname = ln.split(":", 1)[1].strip()
                m_w = re.search(r"(w\d+)", cname)
                sweeper_progress = {"round": m_w.group(1) if m_w else "cal", "done_count": 0, "best_di1k": None, "best_tag": cname}
            elif ln.startswith("SWEEP_INFO:"):
                try:
                    _, body = ln.split(":", 1)
                    fname, cnt_s, recs_s = body.split("#", 2)
                    best_di1k, best_tag = None, None
                    for chunk in recs_s.split(";"):
                        if "{" in chunk:
                            obj = json.loads(chunk[chunk.find("{"):])
                            sc = float(obj.get("di1k") or 0.0)
                            if best_di1k is None or sc > best_di1k:
                                best_di1k = sc
                                best_tag = obj.get("tag")
                    sweeper_progress = {
                        "round": fname.replace("sweep_", "").replace(".log", ""),
                        "done_count": int(cnt_s) if cnt_s.isdigit() else 0,
                        "best_di1k": best_di1k,
                        "best_tag": best_tag,
                    }
                except Exception:
                    pass
            else:
                proc_lines.append(ln)

        proc_txt = " ".join(proc_lines)
        if host == "bolt":
            activity, activity_kind = "Reserved", "reserved"
        elif "score_karpo" in proc_txt or "v21_v10_s2" in proc_txt:
            ds_short = spark_dataset.split("_", 1)[0]
            activity, activity_kind = f"Karpo {ds_short}", "karpo"
        elif "mine_hard_examples" in proc_txt or "clean_hard_mine" in proc_txt or "run_w34" in proc_txt or "chain_pass" in proc_txt:
            activity, activity_kind = "Hard Miner", "rollouts"
        elif "extract_cal_logits" in proc_txt:
            activity, activity_kind = "Calibrator", "eval"
        elif "run_soup_sweep" in proc_txt or "chain_round" in proc_txt:
            activity, activity_kind = "Soup Sweep", "eval"
        elif gpu_util is not None and gpu_util > 15:
            activity, activity_kind = "Compute", "train"
        else:
            activity, activity_kind = "Standby", "idle"

        return {
            "host": host,
            "role": role,
            "online": True,
            "disk_avail": disk_avail,
            "disk_used_pct": disk_pct,
            "load_1m": load_1m,
            "ram_used_gb": ram_used_gb,
            "ram_total_gb": ram_total_gb,
            "ram_avail_gb": ram_avail_gb,
            "gpu_util": gpu_util,
            "gpu_power_w": gpu_power,
            "karpo_dataset": spark_dataset,
            "karpo_v21_names": v21_names,
            "karpo_v21_chunks": len(v21_names),
            "miner_progress": miner_progress,
            "sweeper_progress": sweeper_progress,
            "activity": activity,
            "activity_kind": activity_kind,
        }
    except Exception as exc:
        return {"host": host, "role": role, "online": False, "activity": "Offline", "activity_kind": "idle", "error": str(exc)}


def _build_mission_brief(
    rtx_clusters: list[dict[str, Any]],
    sparks: list[dict[str, Any]],
    leaderboard: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the 40-GPU Mission Brief across 4x RTX clusters + 8x DGX Sparks."""
    alloc_counts = {"eval": 0, "karpo": 0, "rollouts": 0, "train": 0, "reserved": 0, "idle": 0}
    units: list[dict[str, Any]] = []

    for c in rtx_clusters:
        ckind = str(c.get("kind") or "idle")
        cphase = str(c.get("phase") or "Standby")
        gpus = c.get("gpus") or []
        if not gpus and not c.get("online"):
            for i in range(8):
                alloc_counts["idle"] += 1
                units.append({"id": f"{c['id']}-{i}", "group": "rtx", "cluster": c["id"], "name": f"{c['label']} G{i}", "spec": "0G", "util_pct": 0, "power_w": 0, "activity": "Offline", "kind": "idle"})
            continue
        for g in gpus:
            util = float(g.get("util_pct") or 0.0)
            vram_mb = float(g.get("mem_used_mb") or 0.0)
            pwr = float(g.get("power_w") or 0.0)
            busy = util > 8.0 or vram_mb > 1000.0 or ckind in ("train", "eval", "karpo")
            ukind = ckind if (ckind != "idle" and busy) else ("train" if busy else "idle")
            ulbl = cphase if (ckind != "idle" and busy) else ("Active" if busy else "Standby")
            alloc_counts[ukind] = alloc_counts.get(ukind, 0) + 1
            units.append({
                "id": f"{c['id']}-{g.get('index')}",
                "group": "rtx",
                "cluster": c["id"],
                "name": f"{c['label']} G{g.get('index')}",
                "spec": f"{vram_mb/1024.0:.0f}G",
                "util_pct": round(util),
                "power_w": round(pwr),
                "activity": ulbl,
                "kind": ukind,
            })

    for s in sparks:
        skind = str(s.get("activity_kind") or ("reserved" if s.get("host") == "bolt" else "idle"))
        alloc_counts[skind] = alloc_counts.get(skind, 0) + 1
        units.append({
            "id": f"spark-{s.get('host')}",
            "group": "spark",
            "name": str(s.get("host")),
            "spec": f"{s.get('ram_used_gb') or 0}/{s.get('ram_total_gb') or 128}G",
            "util_pct": round(float(s.get("gpu_util") or (35.0 if skind not in ("idle", "reserved") else 0.0))),
            "power_w": round(float(s.get("gpu_power_w") or 0.0)),
            "activity": str(s.get("activity") or "Standby"),
            "kind": skind,
        })

    free_units = [u for u in units if u["kind"] != "reserved"]
    idle_free_gpus = sum(1 for u in free_units if u["kind"] == "idle")

    alerts: list[str] = []
    if idle_free_gpus > 0:
        idle_names = [u["name"] for u in free_units if u["kind"] == "idle"]
        alerts.append(f"{idle_free_gpus} FREE GPU(S) IDLE ({', '.join(idle_names[:4])})")
    for c in rtx_clusters:
        if not c.get("online"):
            alerts.append(f"{c['label']} unreachable")
        shm = c.get("shm") or {}
        rd = c.get("root_disk") or {}
        if shm.get("free_gb") is not None and shm["free_gb"] < 30.0:
            alerts.append(f"{c['label']} low /dev/shm: {shm['free_gb']} GB free")
        if rd.get("free_gb") is not None and rd["free_gb"] < 5.0:
            alerts.append(f"{c['label']} low / disk: {rd['free_gb']} GB free")
    for s in sparks:
        if not s.get("online"):
            alerts.append(f"Spark {s['host']} offline")
        elif s.get("ram_avail_gb") is not None and s["ram_avail_gb"] < 6:
            alerts.append(f"{s['host']} low RAM: {s['ram_avail_gb']} GiB avail")

    # Spark Karpo chunk rollup (dynamically tracks active dataset e.g. v25 120k or v21 36)
    karpo_sparks = [s for s in sparks if s.get("activity_kind") == "karpo"]
    active_ds = next((s.get("karpo_dataset") for s in karpo_sparks if s.get("karpo_dataset")), None)
    if not active_ds:
        active_ds = next((s.get("karpo_dataset") for s in sparks if s.get("karpo_dataset")), "v21_v10_s2")
    spark_ds_short = active_ds.split("_", 1)[0]
    spark_chunks_total = 120 if "120k" in active_ds else 36
    v21_chunk_set: set[str] = set()
    for s in sparks:
        if not active_ds or s.get("karpo_dataset") == active_ds:
            v21_chunk_set.update(s.get("karpo_v21_names") or [])
    v21_chunks_done = min(spark_chunks_total, len(v21_chunk_set))
    bunny_node = next((s for s in sparks if s.get("host") == "bunny"), None)
    blossom_node = next((s for s in sparks if s.get("host") == "blossom"), None)

    # Pick primary RTX driver for central dial sweep & ETA (prefer DI 0.3 eval -> soonest finishing training cluster)
    eval_clusters = [c for c in rtx_clusters if c.get("kind") == "eval"]
    train_clusters = [c for c in rtx_clusters if c.get("kind") == "train"]
    karpo_clusters = [c for c in rtx_clusters if c.get("kind") == "karpo"]
    if eval_clusters:
        primary_c = eval_clusters[0]
        flight_phase = "DI 0.3 EVAL"
    elif train_clusters:
        with_eta = [c for c in train_clusters if c.get("eta_s") is not None]
        primary_c = min(with_eta, key=lambda x: x["eta_s"]) if with_eta else train_clusters[0]
        flight_phase = primary_c["phase"]
    elif karpo_clusters:
        primary_c = karpo_clusters[0]
        flight_phase = primary_c["phase"]
    else:
        primary_c = rtx_clusters[0]
        flight_phase = "STANDBY"

    eta_human = str(primary_c.get("eta_human") or "--")
    rtx_active_clusters = sum(1 for c in rtx_clusters if c.get("kind") != "idle")
    total_tok_per_sec = round(sum(float(c.get("tok_per_sec") or 0.0) for c in rtx_clusters))
    total_power_w = round(sum(float(c.get("total_power_w") or 0.0) for c in rtx_clusters) + sum(float(s.get("gpu_power_w") or 0.0) for s in sparks))

    rtx_pct = float(primary_c.get("pct") or 0.0)
    workstreams = [
        {
            "id": "rtx_work",
            "title": f"{primary_c['label']} · {primary_c['headline']}",
            "pct": rtx_pct,
            "progress_text": primary_c.get("best_val_str") or primary_c["headline"],
            "meta": f"{total_tok_per_sec:,} tok/s fleet · ETA {eta_human}",
            "color": "cyan",
            "active_count": sum(int(c.get("gpus_busy") or 0) for c in rtx_clusters),
        },
        {
            "id": "spark_v21",
            "title": f"{len(karpo_sparks)}× Spark · Karpo-31B {active_ds}",
            "pct": round(100.0 * v21_chunks_done / max(1, spark_chunks_total), 1),
            "progress_text": f"{v21_chunks_done} / {spark_chunks_total} chunks",
            "meta": "Synced to HF bucket",
            "color": "violet",
            "active_count": len(karpo_sparks),
        },
    ]

    lb = leaderboard or {}
    entries = lb.get("entries") or []
    best_150_entry = lb.get("best_150m") or {}
    best_150 = float(best_150_entry.get("decision_index") or 40.86)
    latest_150_entry = next(
        (e for e in sorted(entries, key=lambda x: str(x.get("generated_utc") or ""), reverse=True) if e.get("size_class") == "150M"),
        best_150_entry,
    )

    sparks_busy = sum(1 for s in sparks if s.get("online") and s.get("activity_kind") not in ("idle", "reserved", None))
    sparks_on = sum(1 for s in sparks if s.get("online"))
    summary_sentence = f"{rtx_active_clusters}/4 RTX clusters ({total_tok_per_sec/1000.0:.0f}k tok/s) · {sparks_busy}/{sparks_on} Sparks · {spark_ds_short} {v21_chunks_done}/{spark_chunks_total}"
    summary_description = f"Herb-150M ({best_150:.2f}) → Amber (42.75) · Karpo-31B (75.05)"

    clusters_brief = [
        {
            "id": c["id"],
            "label": c["label"],
            "tier": c["tier"],
            "online": bool(c.get("online")),
            "gpus_busy": c.get("gpus_busy", 0),
            "gpus_total": c.get("gpus_total", 8),
            "avg_util": c.get("avg_util", 0),
            "total_power_w": c.get("total_power_w", 0),
            "kind": c.get("kind", "idle"),
            "phase": c.get("phase", "--"),
            "headline": c.get("headline", ""),
            "pct": c.get("pct", 0.0),
            "eta_s": c.get("eta_s"),
            "eta_human": c.get("eta_human", "--"),
            "tok_per_sec": c.get("tok_per_sec", 0),
            "best_val_str": c.get("best_val_str", ""),
            "latest_fixed1k": c.get("latest_fixed1k"),
            "shm_free_gb": (c.get("shm") or {}).get("free_gb"),
            "root_free_gb": (c.get("root_disk") or {}).get("free_gb"),
        }
        for c in rtx_clusters
    ]

    spark_aux = {
        "spark_dataset": spark_ds_short,
        "spark_chunks_done": v21_chunks_done,
        "spark_chunks_total": spark_chunks_total,
        "v21_chunks_done": v21_chunks_done,
        "v21_chunks_total": spark_chunks_total,
        "karpo_active": len(karpo_sparks),
        "bunny": (bunny_node or {}).get("miner_progress"),
        "blossom": (blossom_node or {}).get("sweeper_progress"),
    }

    return {
        "overall_pct": round(rtx_pct),
        "flight_phase": flight_phase,
        "eta_human": eta_human,
        "summary_sentence": summary_sentence,
        "summary_description": summary_description,
        "resource_allocation": {"counts": alloc_counts, "total": len(units), "units": units},
        "clusters": clusters_brief,
        "spark_aux": spark_aux,
        "state_of_affairs": {
            "idle_free_gpus": idle_free_gpus,
            "free_gpus_active": len(free_units) - idle_free_gpus,
            "free_gpus_total": len(free_units),
            "total_tok_per_sec": total_tok_per_sec,
            "total_power_kw": round(total_power_w / 1000.0, 2),
            "runway": {
                "best_150m": round(best_150, 2),
                "best_150m_id": best_150_entry.get("model_id") or "v19_emb_aux_v18_7525_q1_o1",
                "latest_150m": round(float(latest_150_entry["decision_index"]), 2) if latest_150_entry else None,
                "latest_150m_id": (latest_150_entry or {}).get("model_id"),
                "amber_goal": AMBER_150M_SCORE,
                "gap_to_amber": round(best_150 - AMBER_150M_SCORE, 2),
                "karpo_ceiling": 75.05,
            },
            "workstreams": workstreams,
        },
        "alerts": alerts,
    }


class LiveClusterPoller:
    """Thread-safe 12-node telemetry collector + Official DI 0.3 auto-ingestor."""

    def __init__(self, ttl_seconds: float = 15.0, runs_dir: str | Path | None = None) -> None:
        self.ttl_seconds = float(ttl_seconds)
        self.runs_dir = Path(runs_dir) if runs_dir else None
        self._lock = threading.Lock()
        self._cache: dict[str, Any] | None = None
        self._last_good_rtx_by_id: dict[str, dict[str, Any]] = {}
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

    def _ingest_di03_completed(self, rtx_clusters: list[dict[str, Any]]) -> None:
        """Persist new Official 140,178-row DI 0.3 scores.json from remote clusters into local runs/."""
        if self.runs_dir is None:
            return
        for c in rtx_clusters:
            for sobj in c.get("di03_completed") or []:
                engine = str(sobj.get("engine") or "").strip()
                if not engine or int(sobj.get("completed") or 0) < 140_000 or sobj.get("complete") is False:
                    continue
                safe_engine = re.sub(r"[^A-Za-z0-9._-]+", "_", engine)
                low_eng = safe_engine.lower()
                if any(f"v{n}" in low_eng or f"z{n}" in low_eng for n in range(27, 50)):
                    wave_dir = "rtx6000_v27_karpo_20261125"
                elif "v21" in low_eng:
                    wave_dir = "rtx6000_v21_karpo_kd_20261124"
                else:
                    wave_dir = "rtx6000_v20_karpo_kd_20261124"
                dest = self.runs_dir / wave_dir / "full_di03" / safe_engine / "scores.json"
                dest.parent.mkdir(parents=True, exist_ok=True)
                rendered = json.dumps(sobj, indent=2) + "\n"
                if not dest.is_file() or dest.read_text(encoding="utf-8", errors="ignore") != rendered:
                    tmp = dest.with_suffix(".tmp.json")
                    tmp.write_text(rendered, encoding="utf-8")
                    tmp.replace(dest)

    def poll(self, *, force: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            bg_alive = self._bg_thread is not None and self._bg_thread.is_alive()
            if not force and self._cache is not None:
                if bg_alive or (now - self._cache_ts) < self.ttl_seconds:
                    return self._cache

        with ThreadPoolExecutor(max_workers=12) as pool:
            rtx_futs = [pool.submit(_probe_one_rtx, cl) for cl in RTX_CLUSTERS]
            spark_futs = [pool.submit(_probe_one_spark, h, r) for h, r in SPARK_NODES]
            raw_clusters = [f.result() for f in rtx_futs]
            sparks = [f.result() for f in spark_futs]

        rtx_clusters: list[dict[str, Any]] = []
        for c in raw_clusters:
            cid = c["id"]
            if c.get("online") and (c.get("gpus") or []):
                with self._lock:
                    self._last_good_rtx_by_id[cid] = c
                rtx_clusters.append(c)
            else:
                prev = self._last_good_rtx_by_id.get(cid)
                if prev is not None:
                    stale = dict(prev)
                    stale["stale_error"] = c.get("error")
                    rtx_clusters.append(stale)
                else:
                    rtx_clusters.append(c)

        self._ingest_di03_completed(rtx_clusters)
        for c in rtx_clusters:
            c["di03_completed"] = [
                {
                    "engine": s.get("engine"),
                    "decision_index": s.get("decision_index"),
                    "raw_index": s.get("raw_index"),
                    "generated_utc": s.get("generated_utc"),
                }
                for s in (c.get("di03_completed") or [])
            ]

        lb = scan_official_di03_leaderboard(self.runs_dir) if self.runs_dir else None
        mission_brief = _build_mission_brief(rtx_clusters, sparks, leaderboard=lb)
        rtx1 = rtx_clusters[0]
        payload = {
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "active_stage": mission_brief["flight_phase"],
            "mission_brief": mission_brief,
            "rtx_clusters": rtx_clusters,
            "rtx6k": rtx1,
            "sparks": sparks,
            "fleet_summary": {
                "sparks_online": sum(1 for s in sparks if s.get("online")),
                "sparks_total": len(sparks),
                "rtx_clusters_online": sum(1 for c in rtx_clusters if c.get("online")),
                "rtx_clusters_total": len(rtx_clusters),
                "rtx_online": any(c.get("online") for c in rtx_clusters),
                "rtx_gpus": sum(len(c.get("gpus") or []) for c in rtx_clusters),
            },
        }
        with self._lock:
            self._cache = payload
            self._cache_ts = time.monotonic()
        return payload
