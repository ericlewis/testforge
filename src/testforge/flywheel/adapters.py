"""GPU scheduler and execution/verification adapters for the unattended Flywheel worker.

Connects TestForge (`CaseLibraryStore`, `HypothesisLedger`, `FlywheelOrchestrator`,
`evaluate_step_one_benchmark_gate`, `query_spark_fleet_status`) to DGX Spark Docker
workers and Tern's existing training / evaluation / local-cycle tooling without touching
active `tf-v2-*` containers or mutating `/Users/ericlewis/Developer/Tern/`.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from testforge.box.sealed_eval import evaluate_step_one_benchmark_gate
from testforge.box.spark_monitor import query_spark_fleet_status
from testforge.flywheel.orchestrator import HypothesisRecord

ExecFn = Callable[[Sequence[str], str | None, float], tuple[int, str, str]]
ProbeFn = Callable[..., dict[str, Any]]


def _default_exec(cmd: Sequence[str], cwd: str | None = None, timeout_sec: float = 30.0) -> tuple[int, str, str]:
    proc = subprocess.run(
        list(cmd),
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    return int(proc.returncode), proc.stdout, proc.stderr


def _parse_size_gib(text: str) -> float | None:
    if not text:
        return None
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(Ti|Gi|Mi|Ki|T|G|M|K)?", str(text).strip(), re.I)
    if not m:
        return None
    val = float(m.group(1))
    unit = (m.group(2) or "G").lower()
    if unit.startswith("t"):
        return val * 1024.0
    if unit.startswith("g"):
        return val
    if unit.startswith("m"):
        return val / 1024.0
    if unit.startswith("k"):
        return val / (1024.0 * 1024.0)
    return val


def _parse_first_float(text: str) -> float | None:
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(text or ""))
    return float(m.group(1)) if m else None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_slug(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", str(text).strip()).strip("-.")
    return (cleaned or "job")[:48].lower()


@dataclass
class GPUAllocation:
    host: str
    gpu_util_pct: float
    free_disk_gib: float
    avail_mem_gib: float
    checked_ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunHandle:
    adapter_name: str
    job_id: str
    host: str
    remote_run_dir: str
    container_name: str = ""
    control_container_name: str = ""
    command: list[str] = field(default_factory=list)
    control_command: list[str] = field(default_factory=list)
    started_ts: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RunHandle":
        return cls(
            adapter_name=str(data.get("adapter_name") or ""),
            job_id=str(data.get("job_id") or ""),
            host=str(data.get("host") or ""),
            remote_run_dir=str(data.get("remote_run_dir") or ""),
            container_name=str(data.get("container_name") or ""),
            control_container_name=str(data.get("control_container_name") or ""),
            command=[str(x) for x in (data.get("command") or [])],
            control_command=[str(x) for x in (data.get("control_command") or [])],
            started_ts=float(data.get("started_ts") or 0.0),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class RunPollResult:
    state: str  # "running" | "completed" | "failed" | "vanished"
    detail: str = ""
    artifact_dir: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    checkpoint_sha256: str = ""
    gpu_hours: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SealedEvalOutcome:
    passed_seal: bool
    seal_reason: str
    complete_public_index: bool
    baseline_metrics: dict[str, float] = field(default_factory=dict)
    candidate_metrics: dict[str, float] = field(default_factory=dict)
    predictions_sha256: str = ""
    export_sha256: str = ""
    scores_path: str = ""
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FreeGPUScheduler:
    """Enforces `configs/dgx_spark_fleet.json` safety rails & allocates genuinely free Spark GPUs."""

    def __init__(
        self,
        *,
        fleet_config_path: str | Path = "configs/dgx_spark_fleet.json",
        allowed_hosts: Sequence[str] | None = None,
        max_gpu_util_pct: float = 15.0,
        min_free_disk_gib: float | None = None,
        min_avail_mem_gib: float = 24.0,
        busy_container_prefixes: Sequence[str] = ("tf-", "tern-"),
        require_no_containers: bool = False,
        probe_fn: ProbeFn | None = None,
    ):
        self.fleet_config_path = Path(fleet_config_path)
        self.allowed_hosts = tuple(allowed_hosts) if allowed_hosts else None
        self.max_gpu_util_pct = float(max_gpu_util_pct)
        self.min_avail_mem_gib = float(min_avail_mem_gib)
        self.busy_container_prefixes = tuple(busy_container_prefixes)
        self.require_no_containers = bool(require_no_containers)
        self._probe_fn = probe_fn or query_spark_fleet_status

        self.hands_off_hosts: set[str] = set()
        self.low_disk_hosts: set[str] = set()
        cfg_min_disk = 20.0
        if self.fleet_config_path.is_file():
            cfg = json.loads(self.fleet_config_path.read_text(encoding="utf-8"))
            rails = cfg.get("safety_rails") or {}
            self.hands_off_hosts = {str(x) for x in (rails.get("active_training_nodes_hands_off") or [])}
            self.low_disk_hosts = {str(x) for x in (rails.get("low_disk_nodes_requiring_cleanup") or [])}
            if rails.get("min_free_disk_gib_for_writes") is not None:
                cfg_min_disk = float(rails["min_free_disk_gib_for_writes"])
        self.min_free_disk_gib = float(cfg_min_disk if min_free_disk_gib is None else min_free_disk_gib)

    def evaluate_fleet(
        self,
        *,
        leased_hosts: Sequence[str] = (),
        timeout_sec: int = 6,
    ) -> tuple[list[GPUAllocation], list[dict[str, Any]]]:
        """Probes nodes and returns `(eligible_allocations, full_node_status_table)`."""
        leased = set(str(h) for h in leased_hosts)
        allowed = set(self.allowed_hosts) if self.allowed_hosts is not None else None

        # Only probe allowed/non-excluded hosts to avoid touching hands-off machines
        probe_hosts: list[str] | None = None
        if self.fleet_config_path.is_file():
            cfg = json.loads(self.fleet_config_path.read_text(encoding="utf-8"))
            all_hosts = [str(n["ssh_host"]) for n in (cfg.get("nodes") or [])]
            probe_hosts = [
                h
                for h in all_hosts
                if (allowed is None or h in allowed)
            ]
        elif allowed is not None:
            probe_hosts = sorted(allowed)

        report = self._probe_fn(
            self.fleet_config_path,
            hosts=probe_hosts,
            timeout_sec=timeout_sec,
        )
        now_ts = time.time()
        eligible: list[GPUAllocation] = []
        statuses: list[dict[str, Any]] = []

        for node in report.get("nodes") or []:
            host = str(node.get("ssh_host") or "")
            reasons: list[str] = []
            if allowed is not None and host not in allowed:
                reasons.append("not in allowed_hosts")
            if host in self.hands_off_hosts:
                reasons.append("listed in safety_rails.active_training_nodes_hands_off")
            if host in self.low_disk_hosts:
                reasons.append("listed in safety_rails.low_disk_nodes_requiring_cleanup")
            if host in leased:
                reasons.append("currently leased by an active worker job")
            if not node.get("reachable"):
                reasons.append(f"unreachable: {node.get('error', 'probe failed')}")

            gpu_util = _parse_first_float(str(node.get("gpu") or ""))
            disk_gib = _parse_size_gib(str(node.get("disk") or ""))
            avail_mem_txt = str(node.get("memory") or "").split("/", 1)[0]
            mem_gib = _parse_size_gib(avail_mem_txt)
            containers = [str(c) for c in (node.get("containers") or [])]
            container_names = [c.split(":", 1)[0].strip() for c in containers]

            if node.get("reachable"):
                if gpu_util is None:
                    reasons.append("missing GPU utilization reading")
                elif gpu_util > self.max_gpu_util_pct:
                    reasons.append(f"gpu_util={gpu_util:.1f}% > {self.max_gpu_util_pct:.1f}%")

                if disk_gib is None:
                    reasons.append("missing free disk reading")
                elif disk_gib < self.min_free_disk_gib:
                    reasons.append(f"free_disk={disk_gib:.1f}GiB < {self.min_free_disk_gib:.1f}GiB")

                if mem_gib is None:
                    reasons.append("missing available RAM reading")
                elif mem_gib < self.min_avail_mem_gib:
                    reasons.append(f"avail_mem={mem_gib:.1f}GiB < {self.min_avail_mem_gib:.1f}GiB")

                busy_ctrs = [
                    cname
                    for cname in container_names
                    if any(cname.startswith(pref) for pref in self.busy_container_prefixes)
                ]
                if busy_ctrs:
                    reasons.append(f"busy container(s) active: {', '.join(busy_ctrs)}")
                elif self.require_no_containers and container_names:
                    reasons.append(f"existing container(s) present: {', '.join(container_names)}")

            ok = len(reasons) == 0 and gpu_util is not None and disk_gib is not None and mem_gib is not None
            if ok:
                eligible.append(
                    GPUAllocation(
                        host=host,
                        gpu_util_pct=float(gpu_util),
                        free_disk_gib=float(disk_gib),
                        avail_mem_gib=float(mem_gib),
                        checked_ts=now_ts,
                    )
                )
            statuses.append(
                {
                    "ssh_host": host,
                    "eligible": ok,
                    "reasons": reasons if reasons else ["ready"],
                    "gpu_util_pct": gpu_util,
                    "free_disk_gib": round(disk_gib, 2) if disk_gib is not None else None,
                    "avail_mem_gib": round(mem_gib, 2) if mem_gib is not None else None,
                    "containers": containers,
                }
            )

        eligible.sort(key=lambda a: (a.avail_mem_gib, a.free_disk_gib, -a.gpu_util_pct), reverse=True)
        return eligible, statuses

    def allocate_free_gpu(
        self,
        *,
        leased_hosts: Sequence[str] = (),
        timeout_sec: int = 6,
    ) -> tuple[GPUAllocation | None, list[dict[str, Any]]]:
        eligible, statuses = self.evaluate_fleet(leased_hosts=leased_hosts, timeout_sec=timeout_sec)
        return (eligible[0] if eligible else None), statuses


class SparkTestForgeTrainAdapter:
    """Launches & polls matched TestForge `train_from_scratch` runs on DGX Spark Docker."""

    name = "spark_testforge_train"

    def __init__(
        self,
        *,
        docker_image: str = "tern-ultrabert-ettin-ddp:20261115",
        remote_workspace_dir: str = "/home/ericlewis/Developer/testforge-eval",
        remote_data_dir: str = "/home/ericlewis/Developer/testforge-data",
        remote_models_dir: str = "/home/ericlewis/Developer/testforge-models",
        remote_runs_root: str = "/home/ericlewis/Developer/testforge-runs",
        exec_fn: ExecFn | None = None,
    ):
        self.docker_image = docker_image
        self.remote_workspace_dir = remote_workspace_dir
        self.remote_data_dir = remote_data_dir
        self.remote_models_dir = remote_models_dir
        self.remote_runs_root = remote_runs_root
        self._exec = exec_fn or _default_exec

    def _build_docker_cmd(
        self,
        *,
        container_name: str,
        remote_out_dir: str,
        job_spec: Mapping[str, Any],
        train_parquets: Sequence[str],
    ) -> list[str]:
        backbone = str(job_spec.get("backbone") or "/models/tern-decisions-17m-38edb718")
        val_parquets = [str(x) for x in (job_spec.get("val_parquets") or ["/data/flywheel_turn001_when2call/when2call_pref_val.parquet"])]
        cal_parquets = [str(x) for x in (job_spec.get("cal_parquets") or [])]

        train_args = [
            "python3",
            "-u",
            "-m",
            "testforge.training.train_from_scratch",
            "--backbone",
            backbone,
            "--train-parquet",
            *[str(p) for p in train_parquets],
            "--val-parquet",
            *val_parquets,
            "--out-dir",
            "/run_out",
            "--render-format",
            str(job_spec.get("render_format") or "lean_start"),
            "--attention-mode",
            str(job_spec.get("attention_mode") or "tree"),
            "--max-seq-len",
            str(int(job_spec.get("max_seq_len") or 2048)),
            "--batch-size",
            str(int(job_spec.get("batch_size") or 16)),
            "--grad-accum",
            str(int(job_spec.get("grad_accum") or 2)),
            "--epochs",
            str(int(job_spec.get("epochs") or 1)),
            "--eval-every",
            str(int(job_spec.get("eval_every") or 200)),
            "--log-every",
            str(int(job_spec.get("log_every") or 20)),
        ]
        if cal_parquets:
            train_args.extend(["--cal-parquet", *cal_parquets])
        if job_spec.get("pack_shared_state", True):
            train_args.append("--pack-shared-state")
        if job_spec.get("pre_head_norm", True):
            train_args.append("--pre-head-norm")
        if job_spec.get("head"):
            train_args.extend(["--head", str(job_spec["head"])])
        for extra in job_spec.get("extra_train_args") or []:
            train_args.append(str(extra))

        inner = shlex.join(train_args) + " > /run_out/train.log 2>&1"
        return [
            "docker",
            "run",
            "-d",
            "--gpus",
            "all",
            "--ipc=host",
            "--name",
            container_name,
            "-v",
            f"{self.remote_workspace_dir}:/workspace:ro",
            "-v",
            f"{self.remote_data_dir}:/data:ro",
            "-v",
            f"{self.remote_models_dir}:/models:ro",
            "-v",
            f"{remote_out_dir}:/run_out",
            "-w",
            "/workspace",
            "-e",
            "PYTHONPATH=/workspace/src",
            "-e",
            "HF_HUB_OFFLINE=1",
            "-e",
            "TRANSFORMERS_OFFLINE=1",
            self.docker_image,
            "-c",
            inner,
        ]

    def launch(
        self,
        job_spec: Mapping[str, Any],
        allocation: GPUAllocation,
        *,
        job_id: str,
        dry_run: bool = False,
    ) -> RunHandle:
        slug = _safe_slug(job_id)
        remote_dir = f"{self.remote_runs_root}/{slug}"
        ctr_name = f"tf-{slug}"
        train_parquets = [str(x) for x in (job_spec.get("train_parquets") or [])]
        if not train_parquets:
            raise ValueError(f"Job '{job_id}' missing 'train_parquets' for {self.name}")

        cmd = self._build_docker_cmd(
            container_name=ctr_name,
            remote_out_dir=f"{remote_dir}/cand",
            job_spec=job_spec,
            train_parquets=train_parquets,
        )
        ctrl_parquets = [str(x) for x in (job_spec.get("control_train_parquets") or [])]
        ctrl_ctr = f"tf-{slug}-ctrl" if ctrl_parquets else ""
        ctrl_cmd = (
            self._build_docker_cmd(
                container_name=ctrl_ctr,
                remote_out_dir=f"{remote_dir}/ctrl",
                job_spec=job_spec,
                train_parquets=ctrl_parquets,
            )
            if ctrl_parquets
            else []
        )

        if not dry_run:
            mkdir_cmd = f"mkdir -p {shlex.quote(remote_dir + '/cand')}"
            if ctrl_parquets:
                mkdir_cmd += f" {shlex.quote(remote_dir + '/ctrl')}"
            rc, out, err = self._exec(
                ["ssh", "-o", "BatchMode=yes", allocation.host, f"{mkdir_cmd} && {shlex.join(cmd)}"],
                None,
                30.0,
            )
            if rc != 0:
                raise RuntimeError(f"Failed launching {ctr_name} on {allocation.host}: {(err or out).strip()}")
            if ctrl_cmd:
                # Chain matched control safely after or alongside only when requested
                rc2, out2, err2 = self._exec(
                    ["ssh", "-o", "BatchMode=yes", allocation.host, shlex.join(ctrl_cmd)],
                    None,
                    30.0,
                )
                if rc2 != 0:
                    raise RuntimeError(f"Failed launching control {ctrl_ctr}: {(err2 or out2).strip()}")

        return RunHandle(
            adapter_name=self.name,
            job_id=job_id,
            host=allocation.host,
            remote_run_dir=remote_dir,
            container_name=ctr_name,
            control_container_name=ctrl_ctr,
            command=cmd,
            control_command=ctrl_cmd,
            started_ts=time.time(),
            metadata={"dry_run": bool(dry_run)},
        )

    def poll(self, handle: RunHandle) -> RunPollResult:
        elapsed_hr = max(0.0, (time.time() - float(handle.started_ts or time.time())) / 3600.0)
        cand_dir = shlex.quote(f"{handle.remote_run_dir}/cand")
        ctr = shlex.quote(handle.container_name)
        remote_probe = (
            f"status=$(docker inspect --format '{{{{.State.Running}}}}|{{{{.State.ExitCode}}}}' {ctr} 2>/dev/null || echo 'MISSING|-1'); "
            f"has_sum=0; sum_json=''; "
            f"if [ -f {cand_dir}/summary.json ]; then has_sum=1; sum_json=$(cat {cand_dir}/summary.json | tr '\\n' ' '); fi; "
            f"echo \"CTR:$status\"; echo \"HASSUM:$has_sum\"; echo \"SUM:$sum_json\""
        )
        rc, out, err = self._exec(["ssh", "-o", "BatchMode=yes", handle.host, remote_probe], None, 20.0)
        if rc != 0:
            return RunPollResult(state="running", detail=f"ssh poll transient error: {(err or out).strip()[:160]}", gpu_hours=elapsed_hr)

        running = False
        exit_code = -1
        missing = False
        has_summary = False
        metrics: dict[str, float] = {}

        for line in out.splitlines():
            if line.startswith("CTR:"):
                raw_s = line.split("CTR:", 1)[1].strip()
                r_part, e_part = (raw_s.split("|", 1) + ["-1"])[:2]
                missing = r_part == "MISSING"
                running = r_part.lower() == "true"
                try:
                    exit_code = int(e_part)
                except ValueError:
                    exit_code = -1
            elif line.startswith("HASSUM:1"):
                has_summary = True
            elif line.startswith("SUM:") and line[4:].strip():
                try:
                    sobj = json.loads(line[4:].strip())
                    for k in ("val_raw", "val_ema_0", "val_ema_1", "soft_nll", "ece", "loss"):
                        if isinstance(sobj.get(k), (int, float)):
                            metrics[k] = float(sobj[k])
                except json.JSONDecodeError:
                    pass

        if running:
            return RunPollResult(state="running", detail=f"{handle.container_name} running", artifact_dir=f"{handle.remote_run_dir}/cand", metrics=metrics, gpu_hours=elapsed_hr)
        if has_summary or (not missing and exit_code == 0):
            return RunPollResult(state="completed", detail="completed", artifact_dir=f"{handle.remote_run_dir}/cand", metrics=metrics, gpu_hours=elapsed_hr)
        if missing:
            return RunPollResult(state="vanished", detail=f"Container {handle.container_name} missing without summary.json", gpu_hours=elapsed_hr)
        return RunPollResult(state="failed", detail=f"Container {handle.container_name} exited with code {exit_code}", gpu_hours=elapsed_hr)


class TernLocalCycleAdapter:
    """Adapter around Tern's local flywheel runner (`run.py`) and read-only `backlog.json` ingestion."""

    name = "tern_local_cycle"

    def __init__(
        self,
        *,
        tern_root: str | Path = "/Users/ericlewis/Developer/Tern",
        python_bin: str | Path | None = None,
        exec_fn: ExecFn | None = None,
    ):
        self.tern_root = Path(tern_root)
        self.python_bin = Path(python_bin) if python_bin else (self.tern_root / ".venv" / "bin" / "python")
        self._exec = exec_fn or _default_exec

    def query_status(self, cycle_dir: str | Path) -> dict[str, Any]:
        cdir = Path(cycle_dir)
        run_py = cdir / "run.py"
        if not run_py.is_file():
            return {"exists": False, "error": f"Missing {run_py}"}
        rc, out, err = self._exec([str(self.python_bin), "-B", str(run_py), "--status"], str(self.tern_root), 20.0)
        return {"exists": True, "returncode": rc, "stdout": out.strip(), "stderr": err.strip()}

    def refresh_evidence(self, cycle_dir: str | Path) -> dict[str, Any]:
        cdir = Path(cycle_dir)
        run_py = cdir / "run.py"
        rc, out, err = self._exec(
            [str(self.python_bin), "-B", str(run_py), "--refresh-evidence"],
            str(self.tern_root),
            60.0,
        )
        return {"returncode": rc, "stdout": out.strip(), "stderr": err.strip()}

    @staticmethod
    def import_tern_backlog_to_hypothesis(
        backlog_path: str | Path,
        *,
        train_adapter: str = "spark_testforge_train",
        eval_adapter: str = "tern_di_eval",
    ) -> tuple[HypothesisRecord, dict[str, Any]]:
        """Parses Tern's `backlog.json` into a TestForge `HypothesisRecord` + queued job spec (read-only)."""
        bp = Path(backlog_path)
        raw = json.loads(bp.read_text(encoding="utf-8"))
        bid = str(raw.get("id") or bp.stem)
        scope = raw.get("scope") if isinstance(raw.get("scope"), Mapping) else {}
        inc_release = str(raw.get("release") or "unknown-incumbent")
        scope_name = str(scope.get("name") or bid)
        intervention = str(scope.get("intervention") or "Intervention from Tern backlog")
        exit_test = str(scope.get("exit_test") or "Verify disjoint confirmation and public Decision Index.")

        hyp = HypothesisRecord(
            hypothesis_id=f"HYP-TERN-{_safe_slug(bid).upper()}",
            target_slice=f"{raw.get('case', '')}:{raw.get('observed', '')}->{raw.get('target', '')}",
            expected_delta=exit_test,
            patch_scope={
                "source_backlog_id": bid,
                "scope_name": scope_name,
                "edit_path": list(raw.get("edit_path") or []),
                "paired_case": str(raw.get("paired_case") or ""),
                "render_format": "lean_start",
            },
            rollback_rule=str(scope.get("control") or "Reject if matched control or BFCL required recall regresses."),
            status="proposed",
            metrics={
                "call_probability": float(raw["call_probability"]) if isinstance(raw.get("call_probability"), (int, float)) else 0.0,
            },
        )
        job_spec = {
            "train_adapter": train_adapter,
            "eval_adapter": eval_adapter,
            "incumbent_release_id": inc_release,
            "candidate_release_id": f"tern-{_safe_slug(bid)}",
            "source_backlog_path": str(bp),
            "intervention": intervention,
            "control_description": str(scope.get("control") or ""),
            "datasets_used": ["flywheel_turn001_when2call"],
            "files_to_modify": [],
        }
        return hyp, job_spec


class TernDecisionIndexEvalAdapter:
    """Runs or verifies sealed Tern Decision Index outputs (rejecting tampered/smoke claims)."""

    name = "tern_di_eval"

    def __init__(self, *, exec_fn: ExecFn | None = None):
        self._exec = exec_fn or _default_exec

    def launch(
        self,
        train_handle: RunHandle,
        job_spec: Mapping[str, Any],
        *,
        dry_run: bool = False,
    ) -> RunHandle:
        eval_dir = str(job_spec.get("eval_dir") or f"{train_handle.remote_run_dir}/eval")
        eval_cmd = [str(x) for x in (job_spec.get("eval_command") or [])]
        eval_host = str(job_spec.get("eval_host") or train_handle.host or "local")

        if eval_cmd and not dry_run:
            if eval_host and eval_host != "local":
                rc, out, err = self._exec(
                    ["ssh", "-o", "BatchMode=yes", eval_host, shlex.join(eval_cmd)],
                    None,
                    60.0,
                )
            else:
                rc, out, err = self._exec(eval_cmd, job_spec.get("eval_cwd"), 60.0)
            if rc != 0:
                raise RuntimeError(f"Eval launch failed ({eval_host}): {(err or out).strip()}")

        return RunHandle(
            adapter_name=self.name,
            job_id=train_handle.job_id,
            host=eval_host,
            remote_run_dir=eval_dir,
            command=eval_cmd,
            started_ts=time.time(),
            metadata={"dry_run": bool(dry_run), "eval_dir": eval_dir},
        )

    @staticmethod
    def _find_scores_path(root: Path) -> Path | None:
        for cand in (root / "scored" / "scores.json", root / "scores.json"):
            if cand.is_file():
                return cand
        return None

    @staticmethod
    def verify_sealed_directory(
        eval_dir: str | Path,
        *,
        candidate_release_id: str = "candidate",
        baseline_metrics: Mapping[str, float] | None = None,
    ) -> SealedEvalOutcome:
        """Verifies sealed prediction digests and extracts metrics strictly from `scores.json`."""
        root = Path(eval_dir)
        base_m = dict(baseline_metrics or {})

        completed_p = root / "completed.json"
        results_p = root / "results.jsonl"
        scores_p = TernDecisionIndexEvalAdapter._find_scores_path(root)
        if not completed_p.is_file() or not results_p.is_file() or scores_p is None:
            missing = [
                n
                for n, ok in (
                    ("completed.json", completed_p.is_file()),
                    ("results.jsonl", results_p.is_file()),
                    ("scores.json", scores_p is not None),
                )
                if not ok
            ]
            return SealedEvalOutcome(
                passed_seal=False,
                seal_reason=f"Missing sealed eval artifact(s): {', '.join(missing)}",
                complete_public_index=False,
                baseline_metrics=base_m,
            )

        completed = json.loads(completed_p.read_text(encoding="utf-8"))
        scores = json.loads(scores_p.read_text(encoding="utf-8"))

        actual_pred_sha = _sha256_file(results_p)
        expected_pred_sha = str(completed.get("predictions_sha256") or "").strip()
        if not expected_pred_sha or actual_pred_sha != expected_pred_sha:
            return SealedEvalOutcome(
                passed_seal=False,
                seal_reason=f"Prediction SHA256 mismatch: expected {expected_pred_sha!r}, got {actual_pred_sha!r}",
                complete_public_index=False,
                baseline_metrics=base_m,
                predictions_sha256=actual_pred_sha,
            )

        export_sha = str(completed.get("export_sha256") or "")
        counts = completed.get("counts") if isinstance(completed.get("counts"), Mapping) else {}
        unsupported_cnt = int(counts.get("unsupported") or 0)
        err_cnt = int(counts.get("error") or counts.get("errors") or 0)
        if err_cnt > 0:
            return SealedEvalOutcome(
                passed_seal=False,
                seal_reason=f"Sealed run recorded {err_cnt} unhandled inference error(s)",
                complete_public_index=False,
                baseline_metrics=base_m,
                predictions_sha256=actual_pred_sha,
                export_sha256=export_sha,
            )

        n_completed = int(scores.get("completed") or 0)
        is_complete = bool(scores.get("complete", False)) and n_completed >= 140_178
        di = float(scores.get("decision_index") or 0.0)
        raw_idx = float(scores.get("raw_index") or 0.0)

        area_scores: dict[str, float] = {}
        raw_areas = scores.get("areas") or []
        if isinstance(raw_areas, list):
            for a in raw_areas:
                if isinstance(a, Mapping):
                    ak = str(a.get("id") or a.get("area") or a.get("name") or "")
                    if ak:
                        area_scores[ak] = round(float(a.get("skill") or 0.0) * 100.0, 2)
        elif isinstance(raw_areas, Mapping):
            for ak, av in raw_areas.items():
                if isinstance(av, Mapping):
                    area_scores[str(ak)] = round(float(av.get("skill") or 0.0) * 100.0, 2)

        step1_gate = evaluate_step_one_benchmark_gate(
            candidate_release_id=candidate_release_id,
            candidate_score=di,
            eligible_requests_scored=n_completed,
            unsupported_count=unsupported_cnt,
            inference_error_count=err_cnt,
            model_sha256=str(export_sha or actual_pred_sha)[:16],
            renderer_sha256=str(completed.get("environment_sha256") or actual_pred_sha)[:16],
            suite_sha256=str(completed.get("status_sha256") or actual_pred_sha)[:16],
            scorer_sha256=str(scores.get("suite") or "di03"),
            predictions_sha256=actual_pred_sha,
            area_scores=area_scores,
            is_mock_or_smoke=not is_complete,
        )

        # Map Decision Index (0-100) cleanly to s_sentinel (0-1) for MultiMetricPromotionGate
        cand_metrics: dict[str, float] = {
            "decision_index": di,
            "raw_index": raw_idx,
            "s_sentinel": float(scores.get("s_sentinel")) if isinstance(scores.get("s_sentinel"), (int, float)) else (di / 100.0),
            "completed_requests": float(n_completed),
            "choice_flip_rate": float(scores.get("choice_flip_rate") or 0.0),
        }
        for opt_k in ("when2call_raw", "bfcl_skill", "cefr_mae", "finance_top1", "ece", "throughput_sps"):
            if isinstance(scores.get(opt_k), (int, float)):
                cand_metrics[opt_k] = float(scores[opt_k])

        if "s_sentinel" not in base_m and "decision_index" in base_m:
            base_m["s_sentinel"] = float(base_m["decision_index"]) / 100.0

        return SealedEvalOutcome(
            passed_seal=True,
            seal_reason="sealed_verified",
            complete_public_index=is_complete,
            baseline_metrics=base_m,
            candidate_metrics=cand_metrics,
            predictions_sha256=actual_pred_sha,
            export_sha256=export_sha,
            scores_path=str(scores_p),
            detail={"area_scores": area_scores, "step_one_gate": step1_gate},
        )

    def poll_and_verify(
        self,
        eval_handle: RunHandle,
        *,
        job_spec: Mapping[str, Any],
    ) -> tuple[str, SealedEvalOutcome | None]:
        eval_dir = str(eval_handle.metadata.get("eval_dir") or eval_handle.remote_run_dir)
        base_m = dict(job_spec.get("baseline_metrics") or {})
        rel_id = str(job_spec.get("candidate_release_id") or eval_handle.job_id)

        local_dir = Path(eval_dir)
        if local_dir.is_dir():
            if not (local_dir / "completed.json").is_file() or TernDecisionIndexEvalAdapter._find_scores_path(local_dir) is None:
                return "running", None
            outcome = self.verify_sealed_directory(local_dir, candidate_release_id=rel_id, baseline_metrics=base_m)
            return ("completed" if outcome.passed_seal else "failed"), outcome

        # Remote eval check over SSH
        qdir = shlex.quote(eval_dir)
        rc, out, _err = self._exec(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                eval_handle.host,
                f"if [ -f {qdir}/completed.json ] && ([ -f {qdir}/scored/scores.json ] || [ -f {qdir}/scores.json ]); then echo READY; else echo PENDING; fi",
            ],
            None,
            20.0,
        )
        if rc != 0 or "PENDING" in out:
            return "running", None
        return "failed", SealedEvalOutcome(
            passed_seal=False,
            seal_reason="Remote sealed eval finished; copy/sync eval_dir locally before final cryptographic digest verification.",
            complete_public_index=False,
            baseline_metrics=base_m,
        )


class SubprocessCommandAdapter:
    """Generic argv-template adapter for local or remote Tern scripts (`train.py`, `score_pair.py`, etc.)."""

    name = "subprocess_command"

    def __init__(self, *, exec_fn: ExecFn | None = None):
        self._exec = exec_fn or _default_exec

    def launch(
        self,
        job_spec: Mapping[str, Any],
        allocation: GPUAllocation,
        *,
        job_id: str,
        dry_run: bool = False,
    ) -> RunHandle:
        cmd = [str(x) for x in (job_spec.get("command") or [])]
        if not cmd:
            raise ValueError(f"Job '{job_id}' missing 'command' for {self.name}")
        run_dir = str(job_spec.get("run_dir") or f"/tmp/testforge_{_safe_slug(job_id)}")
        if not dry_run:
            target = cmd
            if allocation.host and allocation.host != "local":
                target = ["ssh", "-o", "BatchMode=yes", allocation.host, shlex.join(cmd)]
            rc, out, err = self._exec(target, job_spec.get("cwd"), float(job_spec.get("timeout_sec") or 60.0))
            if rc != 0:
                raise RuntimeError(f"Command failed for '{job_id}': {(err or out).strip()}")
        return RunHandle(
            adapter_name=self.name,
            job_id=job_id,
            host=allocation.host,
            remote_run_dir=run_dir,
            command=cmd,
            started_ts=time.time(),
            metadata={"dry_run": bool(dry_run)},
        )

    def poll(self, handle: RunHandle) -> RunPollResult:
        elapsed_hr = max(0.0, (time.time() - float(handle.started_ts or time.time())) / 3600.0)
        rdir = Path(handle.remote_run_dir)
        if (rdir / "summary.json").is_file():
            data = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
            metrics = {k: float(v) for k, v in data.items() if isinstance(v, (int, float))}
            return RunPollResult(state="completed", detail="summary.json found", artifact_dir=str(rdir), metrics=metrics, gpu_hours=elapsed_hr)
        if (rdir / "failed.flag").is_file():
            return RunPollResult(state="failed", detail="failed.flag present", artifact_dir=str(rdir), gpu_hours=elapsed_hr)
        return RunPollResult(state="running", detail="waiting for summary.json", artifact_dir=str(rdir), gpu_hours=elapsed_hr)
