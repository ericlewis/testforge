"""Optional W&B / Trackio experiment tracking and Official DI 0.3 backfill."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Any

try:
    import wandb  # type: ignore[import-not-found]
except Exception:
    wandb = None

try:
    import trackio  # type: ignore[import-not-found]
except Exception:
    trackio = None

DEFAULT_PROJECT = "herb-150m"

WATCHED_DI03_BENCHMARKS: dict[str, str] = {
    "43": "cruxeval",
    "44": "cladder",
    "30": "gsm8k",
    "32": "musr",
    "28": "winogrande",
    "57": "mmlu_pro",
    "31": "chessbench",
    "50": "habermas",
    "22": "pop909",
    "23": "cfcolor",
    "20": "bpomp",
    "21": "humicroedit",
    "9": "home_appliance",
    "3": "api_bank",
    "56": "phish",
    "10": "sgd",
    "34": "sata_bench",
    "27": "arc_c",
    "42": "nli4ct",
    "6": "router",
}

_WAVE_DIR_RE = re.compile(r"rtx6000_(v\d+(?:_\d+)?|pilot|ablations|migration)", re.IGNORECASE)
_STEP_NAME_RE = re.compile(r"step_(\d+)")
_ORDERS_NAME_RE = re.compile(r"(?:^|[_-])(?:orders|o)([1-4])(?:$|[_-])", re.IGNORECASE)


def _infer_orders(canonical: str, summary: dict[str, Any] | None = None) -> int:
    """Infers option-order averaging count from summary config or run name (`_o2`, `_o4`, `orders2`, ...)."""
    if isinstance(summary, dict) and summary.get("orders") is not None:
        try:
            n = int(summary["orders"])
            if 1 <= n <= 4:
                return n
        except (TypeError, ValueError):
            pass
    m = _ORDERS_NAME_RE.search(canonical or "")
    if m:
        return int(m.group(1))
    low = (canonical or "").lower()
    if "orders4" in low or "_o4" in low:
        return 4
    if "orders3" in low or "_o3" in low:
        return 3
    if "orders2" in low or "_o2" in low:
        return 2
    return 1


def _has_per_request_timing(scores_data: dict[str, Any], summary: dict[str, Any] | None = None) -> bool:
    """Returns True only when individual per-request latency timings were actually recorded."""
    if isinstance(summary, dict):
        if summary.get("per_request_timing_available") is False:
            return False
        if summary.get("timing_granularity") == "chunk":
            return False
        if summary.get("per_request_timing_available") is True:
            return True
    if scores_data.get("per_request_timing_available") is False:
        return False
    if scores_data.get("timing_granularity") == "chunk":
        return False
    engine = str(scores_data.get("engine") or "").strip().lower()
    if engine.startswith("native_typed_"):
        return False
    return True


def _has_wandb_auth() -> bool:
    if os.environ.get("WANDB_API_KEY") or os.environ.get("WANDB_MODE"):
        return True
    netrc = Path.home() / ".netrc"
    try:
        if not netrc.is_file():
            return False
        txt = netrc.read_text(encoding="utf-8", errors="ignore")
        return ("api.wandb.ai" in txt) or ("api.forge.coreweave.com" in txt) or ("wandb" in txt.lower())
    except Exception:
        return False


def _resolve_backend(backend: str) -> str | None:
    req = (backend or "auto").strip().lower()
    if req in ("none", "off", "disabled"):
        return None
    if req == "wandb":
        return "wandb" if (wandb is not None and _has_wandb_auth()) else None
    if req == "trackio":
        return "trackio" if trackio is not None else None
    if wandb is not None and _has_wandb_auth():
        return "wandb"
    if trackio is not None:
        return "trackio"
    return None


def _sanitize_metrics(metrics: dict[str, Any]) -> dict[str, float | int]:
    clean: dict[str, float | int] = {}
    for k, v in metrics.items():
        if v is None or isinstance(v, bool):
            if isinstance(v, bool):
                clean[k] = int(v)
            continue
        if isinstance(v, int):
            clean[k] = v
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv):
            clean[k] = fv
    return clean


class TrackerSession:
    """Fault-tolerant W&B / Trackio session wrapper (never breaks training or evals)."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        backend: str = "auto",
        project: str | None = None,
        name: str | None = None,
        group: str | None = None,
        tags: list[str] | None = None,
        config: dict[str, Any] | None = None,
        job_type: str | None = None,
        resume: str = "allow",
    ) -> None:
        self.backend: str | None = None
        self.run: Any = None
        self.url: str | None = None
        if not enabled:
            return
        chosen = _resolve_backend(backend)
        if chosen is None:
            return
        proj = project or os.environ.get("WANDB_PROJECT") or os.environ.get("TRACKIO_PROJECT") or DEFAULT_PROJECT
        clean_tags = [str(t) for t in (tags or []) if t]
        try:
            if chosen == "wandb":
                assert wandb is not None
                settings = wandb.Settings(console="off", silent=True)
                self.run = wandb.init(
                    project=proj,
                    name=name,
                    group=group,
                    tags=clean_tags or None,
                    config=config or {},
                    job_type=job_type,
                    resume=resume,
                    reinit="finish_previous",
                    settings=settings,
                )
                self.backend = "wandb"
                self.url = getattr(self.run, "url", None)
            elif chosen == "trackio":
                assert trackio is not None
                self.run = trackio.init(
                    project=proj,
                    name=name,
                    group=group,
                    config=config or {},
                    resume=resume,
                    embed=False,
                    auto_log_gpu=False,
                    auto_log_cpu=False,
                )
                self.backend = "trackio"
        except Exception as exc:
            print(f"[tracking] {chosen} disabled: {type(exc).__name__}: {exc}", flush=True)
            self.backend = None
            self.run = None
            self.url = None

    @property
    def active(self) -> bool:
        return self.backend is not None and self.run is not None

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        if not self.active:
            return
        clean = _sanitize_metrics(metrics)
        if not clean:
            return
        try:
            if self.backend == "wandb":
                self.run.log(clean, step=step)
            elif self.backend == "trackio":
                assert trackio is not None
                trackio.log(clean, step=step)
        except Exception:
            pass

    def log_table(self, key: str, columns: list[str], rows: list[list[Any]]) -> None:
        if not self.active or not rows:
            return
        try:
            if self.backend == "wandb" and wandb is not None:
                self.run.log({key: wandb.Table(columns=columns, data=rows)})
            elif self.backend == "trackio" and trackio is not None:
                trackio.log({key: trackio.Table(columns=columns, data=rows)})
        except Exception:
            pass

    def finish(self) -> None:
        if not self.active:
            return
        try:
            if self.backend == "wandb":
                self.run.finish()
            elif self.backend == "trackio" and trackio is not None:
                trackio.finish()
        except Exception:
            pass
        finally:
            self.run = None
            self.backend = None


def extract_di03_metrics(scores_data: dict[str, Any], summary: dict[str, Any] | None = None) -> dict[str, float]:
    """Extract DI 0.3 headline, 5 area skills, latency, and 20 watched benchmark metrics."""
    out: dict[str, float] = {}
    scores = scores_data.get("scores") or {}
    for src_key, dst_key in (
        ("decision_index", "di03/decision_index"),
        ("raw_index", "di03/raw_index"),
        ("completed", "di03/completed"),
    ):
        val = scores_data.get(src_key)
        if val is not None:
            out[dst_key] = float(val)
    if "balanced_skill" in scores and "di03/decision_index" not in out:
        out["di03/decision_index"] = float(scores["balanced_skill"])
    if "balanced_raw" in scores and "di03/raw_index" not in out:
        out["di03/raw_index"] = float(scores["balanced_raw"])
    if scores.get("breadth_skill") is not None:
        out["di03/breadth_skill"] = float(scores["breadth_skill"])

    lat = scores_data.get("latency_ms") or {}
    if _has_per_request_timing(scores_data, summary):
        if lat.get("median") is not None:
            out["di03/latency_median_ms"] = float(lat["median"])
        if lat.get("p95") is not None:
            out["di03/latency_p95_ms"] = float(lat["p95"])

    if summary:
        if summary.get("elapsed_s") is not None:
            out["di03/elapsed_s"] = float(summary["elapsed_s"])
        if summary.get("breadth_skill") is not None and "di03/breadth_skill" not in out:
            out["di03/breadth_skill"] = float(summary["breadth_skill"])
        if summary.get("throughput_rows_per_sec") is not None:
            out["di03/throughput_rows_per_sec"] = float(summary["throughput_rows_per_sec"])
        elif summary.get("requests") is not None and summary.get("elapsed_s"):
            el = float(summary["elapsed_s"])
            if el > 0.0:
                out["di03/throughput_rows_per_sec"] = round(float(summary["requests"]) / el, 4)
        if summary.get("chunk_wall_ms_total") is not None:
            out["di03/chunk_wall_ms_total"] = float(summary["chunk_wall_ms_total"])

    for area in scores_data.get("areas") or []:
        aid = str(area.get("id") or "").strip().lower()
        if aid and area.get("skill") is not None:
            out[f"di03/area/{aid}"] = round(float(area["skill"]) * 100.0, 4)

    bms = scores_data.get("benchmarks") or scores_data.get("index_benchmarks") or {}
    for bid, slug in WATCHED_DI03_BENCHMARKS.items():
        bobj = bms.get(bid)
        if not isinstance(bobj, dict):
            continue
        raw_v = bobj.get("index_skill")
        if raw_v is None:
            raw_v = bobj.get("skill")
        if raw_v is not None:
            out[f"di03/bm/{slug}"] = round(float(raw_v) * 100.0, 4)
    return out


def _canonical_engine_name(raw_name: str, parent_dir_name: str) -> str:
    name = (raw_name or parent_dir_name).strip()
    if name.endswith("_di03_v2"):
        name = name[:-8]
    elif name.endswith("_di03"):
        name = name[:-5]
    return name or parent_dir_name


def _infer_wave(rel_parts: tuple[str, ...], canonical: str) -> str:
    top = rel_parts[0] if rel_parts else ""
    m = _WAVE_DIR_RE.search(top)
    if m:
        return m.group(1).lower()
    m2 = re.match(r"^(?:[vz]\d+)", canonical.lower())
    return m2.group(0) if m2 else (top[:16] or "other")


def _parse_step_from_name(name: str) -> int | None:
    m = _STEP_NAME_RE.search(name)
    return int(m.group(1)) if m else None


def backfill_di03_runs(
    runs_dir: str | Path,
    *,
    project: str = DEFAULT_PROJECT,
    backend: str = "wandb",
    max_individual_runs: int = 60,
) -> dict[str, Any]:
    """Scan local `runs/**/scores.json`, deduplicate, and log progression + top/recent runs."""
    root = Path(runs_dir)
    if not root.is_dir():
        return {"total_complete_files": 0, "unique_runs": 0, "individual_logged": 0, "project_url": None}

    by_key: dict[tuple[str, float], dict[str, Any]] = {}
    total_complete = 0
    for sc_path in sorted(root.rglob("scores.json")):
        try:
            data = json.loads(sc_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if int(data.get("completed") or 0) < 140_000 or data.get("complete") is False:
            continue
        if data.get("decision_index") is None:
            continue
        total_complete += 1
        rel_parts = sc_path.relative_to(root).parts
        canonical = _canonical_engine_name(str(data.get("engine") or ""), sc_path.parent.name)
        di = round(float(data["decision_index"]), 2)
        gen_utc = str(data.get("generated_utc") or "")
        sum_path = sc_path.parent / "summary.json"
        summary = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.is_file() else None
        metrics = extract_di03_metrics(data, summary)
        wave = _infer_wave(rel_parts, canonical)
        low = canonical.lower()
        size = "380m" if "380m" in low else ("klm" if "klm" in low else "150m")
        orders = _infer_orders(canonical, summary)
        per_req_timing = _has_per_request_timing(data, summary)
        timing_granularity = (
            str(summary.get("timing_granularity"))
            if isinstance(summary, dict) and summary.get("timing_granularity")
            else ("per_request" if per_req_timing else "chunk")
        )
        rec = {
            "canonical": canonical,
            "di": di,
            "generated_utc": gen_utc,
            "wave": wave,
            "size": size,
            "orders": orders,
            "timing_granularity": timing_granularity,
            "per_request_timing_available": per_req_timing,
            "config_meta": {
                k: summary[k]
                for k in ("layout", "render_format", "quantize", "use_bf16", "attn_implementation", "orders_margin")
                if isinstance(summary, dict) and k in summary
            },
            "metrics": metrics,
            "rel_path": str(sc_path.relative_to(root)),
        }
        key = (canonical, di)
        prev = by_key.get(key)
        if prev is None or (gen_utc and (not prev["generated_utc"] or gen_utc < prev["generated_utc"])):
            by_key[key] = rec

    unique = sorted(by_key.values(), key=lambda r: (r["generated_utc"] or "9999", r["canonical"]))
    runs_150m = [r for r in unique if r["size"] == "150m"]

    project_url: str | None = None
    # 1) Progression timeline + leaderboard table
    prog = TrackerSession(
        enabled=True,
        backend=backend,
        project=project,
        name="herb_150m_di03_progression",
        group="progression",
        job_type="backfill",
        tags=["progression", "150m", "di03"],
        config={"total_complete_files": total_complete, "unique_runs": len(unique), "unique_150m": len(runs_150m)},
    )
    if prog.active:
        project_url = prog.url.rsplit("/runs/", 1)[0] if prog.url and "/runs/" in prog.url else prog.url
    best_so_far = 0.0
    for idx, rec in enumerate(runs_150m, start=1):
        best_so_far = max(best_so_far, rec["di"])
        prog.log({**rec["metrics"], "di03/best_so_far": best_so_far, "di03/orders": rec["orders"]}, step=idx)
    table_cols = [
        "rank_di", "name", "size", "orders", "wave", "decision_index", "raw_index", "breadth_skill",
        "knowledge", "language", "retrieval", "tools", "arts", "habermas", "pop909", "cfcolor",
        "cladder", "cruxeval", "home_appliance", "api_bank", "phish", "generated_utc",
    ]
    sorted_all = sorted(unique, key=lambda r: (-r["di"], r["generated_utc"]))
    table_rows = []
    for rk, rec in enumerate(sorted_all, start=1):
        m = rec["metrics"]
        table_rows.append([
            rk, rec["canonical"], rec["size"], rec["orders"], rec["wave"],
            m.get("di03/decision_index"), m.get("di03/raw_index"), m.get("di03/breadth_skill"),
            m.get("di03/area/knowledge"), m.get("di03/area/language"), m.get("di03/area/retrieval"),
            m.get("di03/area/tools"), m.get("di03/area/arts"), m.get("di03/bm/habermas"),
            m.get("di03/bm/pop909"), m.get("di03/bm/cfcolor"), m.get("di03/bm/cladder"),
            m.get("di03/bm/cruxeval"), m.get("di03/bm/home_appliance"), m.get("di03/bm/api_bank"),
            m.get("di03/bm/phish"), rec["generated_utc"],
        ])
    prog.log_table("di03/leaderboard_all_runs", table_cols, table_rows)
    prog.finish()

    # 2) Early-step DI 0.3 curve (step 300/600/900/1200)
    early_pts = []
    for rec in runs_150m:
        if "v36_early1200" in rec["canonical"]:
            if "final_ema" in rec["canonical"]:
                st = 1200
            else:
                st = _parse_step_from_name(rec["canonical"]) or 0
            if st > 0:
                early_pts.append((st, rec))
    if early_pts:
        curve = TrackerSession(
            enabled=True,
            backend=backend,
            project=project,
            name="v36_early1200_di03_curve",
            group="v36_early",
            job_type="di03_curve",
            tags=["v36_early", "rtx1", "step_curve"],
            config={"backbone": "z30c_v35a_45_v34d_30_v34c_25_fullsoup", "max_steps": 1200},
        )
        for st, rec in sorted(early_pts, key=lambda kv: kv[0]):
            curve.log(rec["metrics"], step=st)
        curve.finish()

    # 3) Individual runs: prioritize top 25 DI + most recent 35 chronologically (up to max_individual_runs)
    chosen: dict[tuple[str, float], dict[str, Any]] = {}
    for rec in sorted_all[:25]:
        chosen[(rec["canonical"], rec["di"])] = rec
    for rec in reversed(unique):
        if len(chosen) >= max_individual_runs:
            break
        chosen[(rec["canonical"], rec["di"])] = rec

    ind_count = 0
    for rec in sorted(chosen.values(), key=lambda r: (r["generated_utc"] or "9999", r["canonical"])):
        sess = TrackerSession(
            enabled=True,
            backend=backend,
            project=project,
            name=rec["canonical"],
            group=rec["wave"],
            job_type="di03_eval",
            tags=[rec["size"], f"o{rec['orders']}", rec["wave"]],
            config={
                "wave": rec["wave"],
                "size": rec["size"],
                "orders": rec["orders"],
                "timing_granularity": rec["timing_granularity"],
                "per_request_timing_available": rec["per_request_timing_available"],
                "generated_utc": rec["generated_utc"],
                "rel_path": rec["rel_path"],
                **rec.get("config_meta", {}),
            },
        )
        st = _parse_step_from_name(rec["canonical"]) or 0
        sess.log({**rec["metrics"], "di03/orders": rec["orders"]}, step=st)
        sess.finish()
        ind_count += 1

    return {
        "total_complete_files": total_complete,
        "unique_runs": len(unique),
        "unique_150m": len(runs_150m),
        "individual_logged": ind_count,
        "project_url": project_url,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Backfill Official DI 0.3 receipts into W&B / Trackio.")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--project", default=DEFAULT_PROJECT)
    p.add_argument("--backend", default="wandb", choices=["auto", "wandb", "trackio"])
    p.add_argument("--max-individual", type=int, default=60)
    args = p.parse_args(argv)
    res = backfill_di03_runs(
        args.runs_dir,
        project=args.project,
        backend=args.backend,
        max_individual_runs=args.max_individual,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
