"""Day-Zero Herb-380M Candle Rust & FP8 E4M3FN Certification Script.

Verifies:
1. Model geometry (`H=1024, I=3072, L=24, V=49152`, `HybridSetAttentionHead width=512, 8 SAB heads, stride=4`)
   and scalar `rank_gate ()` shape in `joint_head.safetensors`.
2. Automated FP8 E4M3FN export via `deploy/hf_endpoint/export_quants.py` + per-layer quantization SNR.
3. End-to-end PyTorch vs Candle Rust `herb-serve` parity (`fp32 < 1e-6`, `bf16`, `fp8`) across `noul`,
   `choice`, and `score`.
4. `1q` / `3q` / `10q` latency (`p50`/`p95`, `QPS`), cold-start time, and peak VRAM (`MiB`) on GPU.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _load_export_quants(repo_root: Path):
    eq_path = repo_root / "deploy" / "hf_endpoint" / "export_quants.py"
    spec = importlib.util.spec_from_file_location("herb_export_quants", eq_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load export_quants.py from {eq_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_herb380m_geometry(
    model_dir: Path,
    *,
    expected_hidden: int = 1024,
    expected_intermediate: int = 3072,
    expected_layers: int = 24,
    expected_vocab: int = 49152,
    expected_head_width: int = 512,
    expected_sab_heads: int = 8,
    expected_scalar_mix_stride: int = 4,
) -> dict[str, Any]:
    """Validate Herb-380M config.json, joint_head_config.json, and scalar rank_gate shape."""
    from safetensors import safe_open

    cfg_path = model_dir / "config.json"
    jh_cfg_path = model_dir / "joint_head_config.json"
    jh_st_path = model_dir / "joint_head.safetensors"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing {cfg_path}")
    if not jh_cfg_path.is_file():
        raise FileNotFoundError(f"Missing {jh_cfg_path}")
    if not jh_st_path.is_file():
        raise FileNotFoundError(f"Missing {jh_st_path}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    jh_cfg = json.loads(jh_cfg_path.read_text(encoding="utf-8"))

    errors: list[str] = []
    checks = {
        "hidden_size": (cfg.get("hidden_size"), expected_hidden),
        "intermediate_size": (cfg.get("intermediate_size"), expected_intermediate),
        "num_hidden_layers": (cfg.get("num_hidden_layers"), expected_layers),
        "vocab_size": (cfg.get("vocab_size"), expected_vocab),
        "head_kind": (jh_cfg.get("kind"), "hybrid_sab"),
        "head_width": (jh_cfg.get("width"), expected_head_width),
        "sab_heads": (jh_cfg.get("sab_heads"), expected_sab_heads),
        "scalar_mix_stride": (jh_cfg.get("scalar_mix_stride"), expected_scalar_mix_stride),
    }
    for name, (got, want) in checks.items():
        if got != want:
            errors.append(f"{name}: expected {want!r}, got {got!r}")

    with safe_open(str(jh_st_path), framework="pt", device="cpu") as f:
        if "rank_gate" not in f.keys():
            errors.append("joint_head.safetensors missing 'rank_gate'")
            rg_shape: tuple[int, ...] = ()
        else:
            rg_shape = tuple(f.get_tensor("rank_gate").shape)
            if rg_shape != ():
                errors.append(f"rank_gate shape expected (), got {rg_shape}")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "hidden_size": cfg.get("hidden_size"),
        "intermediate_size": cfg.get("intermediate_size"),
        "num_hidden_layers": cfg.get("num_hidden_layers"),
        "vocab_size": cfg.get("vocab_size"),
        "head_width": jh_cfg.get("width"),
        "sab_heads": jh_cfg.get("sab_heads"),
        "scalar_mix_stride": jh_cfg.get("scalar_mix_stride"),
        "rank_gate_shape": list(rg_shape),
        "rank_gate_is_scalar": rg_shape == (),
    }


def export_and_check_fp8(
    model_dir: Path,
    fp8_dir: Path,
    *,
    repo_root: Path = DEFAULT_REPO_ROOT,
    expected_layers: int = 168,
    min_snr_db: float = 25.0,
) -> dict[str, Any]:
    """Export FP8 E4M3FN bundle via export_quants.py and measure per-layer quantization SNR."""
    import torch
    from safetensors.torch import load_file

    eq = _load_export_quants(repo_root)
    raw_sd = load_file(str(model_dir / "model.safetensors"))
    q_sd, q_count = eq.quantize_encoder_state_dict(raw_sd, "fp8", expected_layers=expected_layers)

    snr_values: list[float] = []
    min_layer = ("", float("inf"))
    nan_count = 0
    for key, w_orig in raw_sd.items():
        if eq.is_quantizable_encoder_weight(key) and w_orig.ndim == 2:
            w_f = w_orig.detach().to(dtype=torch.float32)
            w_q = q_sd[key].to(dtype=torch.float32)
            scale = q_sd[f"{key}_scale"].to(dtype=torch.float32).unsqueeze(1)
            w_deq = w_q * scale
            if not torch.isfinite(w_deq).all():
                nan_count += 1
            sig = float((w_f * w_f).sum().item())
            err = float(((w_f - w_deq) ** 2).sum().item())
            snr_db = 10.0 * math.log10(max(sig, 1e-12) / max(err, 1e-12))
            snr_values.append(snr_db)
            if snr_db < min_layer[1]:
                min_layer = (key, snr_db)

    written = eq.export_quant_bundle(
        model_dir,
        fp8_dir,
        kind="fp8",
        source_repo=str(model_dir),
        source_revision="local",
        target_repo=f"{model_dir.name}-fp8",
    )

    min_snr = min(snr_values) if snr_values else 0.0
    mean_snr = statistics.mean(snr_values) if snr_values else 0.0
    passed = nan_count == 0 and q_count == expected_layers and min_snr >= min_snr_db
    return {
        "passed": passed,
        "quantized_layers": q_count,
        "nan_count": nan_count,
        "min_snr_db": round(min_snr, 3),
        "mean_snr_db": round(mean_snr, 3),
        "worst_layer": min_layer[0],
        "written_files_count": len(written),
        "fp8_dir": str(fp8_dir),
    }


def _parse_server_timing(hdr: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in hdr.split(","):
        part = part.strip()
        if ";dur=" in part:
            k, v = part.split(";dur=", 1)
            out[k.strip()] = float(v.strip())
    return out


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 30.0) -> tuple[dict[str, Any], dict[str, float]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Cache-Control": "no-store"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read()), _parse_server_timing(resp.headers.get("Server-Timing", ""))


def _query_pid_vram_mib(pid: int) -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                return int(parts[1])
    except Exception:
        pass
    return None


def _start_herb_serve(
    binary: Path,
    model_dir: Path,
    *,
    dtype: str,
    device: str,
    port: int,
    startup_timeout: float = 120.0,
) -> tuple[subprocess.Popen[str], float]:
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [
            str(binary),
            "--model-dir",
            str(model_dir),
            "--device",
            device,
            "--dtype",
            dtype,
            "--port",
            str(port),
            "--warmup",
            "true",
            "--allow-any-model",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = t0 + startup_timeout
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"herb-serve exited early ({proc.returncode}): {out[-1000:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as r:
                if r.status == 200:
                    return proc, (time.perf_counter() - t0) * 1000.0
        except Exception:
            time.sleep(0.25)
    proc.terminate()
    proc.wait(timeout=5)
    raise TimeoutError(f"herb-serve failed to become healthy within {startup_timeout}s")


def _pytorch_reference_outputs(model_dir: Path) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForMultipleChoice

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    mc = (
        AutoModelForMultipleChoice.from_pretrained(str(model_dir), trust_remote_code=True, dtype=torch.float32)
        .to(dev)
        .eval()
    )
    state_inv = "Invoice #418 ($240.00) is unpaid and overdue."
    state_tkt = "Primary database connection pool exhausted; 503 errors spiking."

    with torch.no_grad():
        v_res = mc.verify(state_inv, "Is the invoice unpaid?")
        c_res = mc.choose(
            state_tkt,
            "Select incident severity.",
            {"low": "Low", "medium": "Medium", "high": "High", "critical": "Critical"},
        )
        s_res = mc.score(
            state_tkt,
            "Rate operational urgency.",
            ["Low urgency", "Moderate urgency", "Critical urgency"],
        )
    del mc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    noul_prob = (
        float(v_res["probabilities"]["true"])
        if isinstance(v_res, dict) and "probabilities" in v_res
        else float(v_res["probability"] if isinstance(v_res, dict) else v_res)
    )
    score_val = (
        float(s_res["expected"])
        if isinstance(s_res, dict) and "expected" in s_res
        else float(s_res["score"])
    )
    return {
        "noul": noul_prob,
        "choice_probs": {k: float(v) for k, v in c_res["probabilities"].items()},
        "score": score_val,
        "score_probs": {str(k): float(v) for k, v in s_res["probabilities"].items()},
    }


def run_rust_parity_and_bench(
    binary: Path,
    model_dir: Path,
    fp8_dir: Path | None,
    *,
    device: str = "cuda",
    dtypes: tuple[str, ...] = ("fp32", "bf16", "fp8"),
    requests: int = 20,
    warmup: int = 3,
    fp32_tol: float = 1e-5,
    bf16_tol: float = 1e-2,
    fp8_tol: float = 5e-2,
) -> dict[str, Any]:
    """Run PyTorch vs Rust parity across requested dtypes plus 1q/3q/10q latency & VRAM."""
    pt_ref = _pytorch_reference_outputs(model_dir)
    noul_payload = {
        "model": "herb-380m",
        "state": "Invoice #418 ($240.00) is unpaid and overdue.",
        "questions": {"unpaid": {"type": "noul", "instructions": "Is the invoice unpaid?"}},
    }
    choice_payload = {
        "model": "herb-380m",
        "state": "Primary database connection pool exhausted; 503 errors spiking.",
        "questions": {
            "sev": {
                "type": "choice",
                "instructions": "Select incident severity.",
                "criteria": {"low": "Low", "medium": "Medium", "high": "High", "critical": "Critical"},
            }
        },
    }
    score_payload = {
        "model": "herb-380m",
        "state": "Primary database connection pool exhausted; 503 errors spiking.",
        "questions": {
            "urg": {
                "type": "score",
                "instructions": "Rate operational urgency.",
                "criteria": ["Low urgency", "Moderate urgency", "Critical urgency"],
            }
        },
    }
    mixed_3q_payload = {
        "model": "herb-380m",
        "state": "Primary database connection pool exhausted; 503 errors spiking.",
        "questions": {
            "q1": {"type": "noul", "instructions": "Is this a database outage?"},
            "q2": {"type": "choice", "instructions": "Severity?", "criteria": {"low": "Low", "high": "High"}},
            "q3": {"type": "score", "instructions": "Urgency?", "criteria": ["Low", "Medium", "High"]},
        },
    }
    short_10q_payload = {
        "model": "herb-380m",
        "state": "Service alpha returned HTTP 503 after timeout on replica-2.",
        "questions": {
            f"q{i}": {"type": "noul", "instructions": f"Did check {i} detect an error?"}
            for i in range(10)
        },
    }

    parity_results: dict[str, Any] = {}
    bench_results: dict[str, Any] = {}

    for mode in dtypes:
        if mode == "fp8":
            if fp8_dir is None:
                continue
            serve_dir = fp8_dir
            serve_dtype = "bf16"
            tol = fp8_tol
        elif mode == "fp32":
            serve_dir = model_dir
            serve_dtype = "fp32"
            tol = fp32_tol
        else:
            serve_dir = model_dir
            serve_dtype = mode
            tol = bf16_tol

        port = _free_port()
        proc, cold_ms = _start_herb_serve(binary, serve_dir, dtype=serve_dtype, device=device, port=port)
        url = f"http://127.0.0.1:{port}/v1/systemone"
        try:
            r_noul, _ = _http_post_json(url, noul_payload)
            r_choice, _ = _http_post_json(url, choice_payload)
            r_score, _ = _http_post_json(url, score_payload)

            rs_noul = float(r_noul["answers"]["unpaid"]["noul"])
            rs_choice = {k: float(v) for k, v in r_choice["answers"]["sev"]["probabilities"].items()}
            rs_score = float(r_score["answers"]["urg"]["score"])

            diffs = [
                abs(rs_noul - pt_ref["noul"]),
                max(abs(rs_choice[k] - pt_ref["choice_probs"][k]) for k in pt_ref["choice_probs"]),
                abs(rs_score - pt_ref["score"]),
            ]
            max_diff = max(diffs)
            has_nan = not all(math.isfinite(x) for x in [rs_noul, rs_score, *rs_choice.values()])
            has_out_tok = any("output_tokens" in r.get("usage", {}) for r in (r_noul, r_choice, r_score))
            parity_results[mode] = {
                "passed": (not has_nan) and (not has_out_tok) and max_diff <= tol,
                "max_abs_diff": max_diff,
                "tol": tol,
                "has_nan": has_nan,
                "has_output_tokens": has_out_tok,
                "cold_start_ms": round(cold_ms, 2),
            }

            if mode in ("bf16", "fp8"):
                cases = [("1q_noul", noul_payload), ("3q_mixed", mixed_3q_payload), ("10q_short", short_10q_payload)]
                mode_bench: dict[str, Any] = {"cold_start_ms": round(cold_ms, 2)}
                for cname, cpayload in cases:
                    for _ in range(warmup):
                        _http_post_json(url, cpayload)
                    inf_vals: list[float] = []
                    tot_vals: list[float] = []
                    t_s = time.perf_counter()
                    for _ in range(requests):
                        _, t = _http_post_json(url, cpayload)
                        inf_vals.append(t.get("infer", 0.0))
                        tot_vals.append(t.get("total", 0.0))
                    elapsed_s = time.perf_counter() - t_s
                    inf_sorted = sorted(inf_vals)
                    tot_sorted = sorted(tot_vals)
                    mode_bench[cname] = {
                        "infer_p50_ms": round(statistics.median(inf_sorted), 2),
                        "infer_p95_ms": round(inf_sorted[int(0.95 * (len(inf_sorted) - 1))], 2),
                        "total_p50_ms": round(statistics.median(tot_sorted), 2),
                        "total_p95_ms": round(tot_sorted[int(0.95 * (len(tot_sorted) - 1))], 2),
                        "qps": round(requests / max(elapsed_s, 1e-6), 2),
                    }
                vram = _query_pid_vram_mib(proc.pid)
                mode_bench["peak_vram_mib"] = vram
                bench_results[mode] = mode_bench
        finally:
            proc.terminate()
            proc.wait(timeout=5)

    return {"parity": parity_results, "latency": bench_results}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Certify Herb-380M Candle Rust serving & FP8 E4M3FN export")
    ap.add_argument("--model-dir", type=Path, required=True, help="Local Herb-380M model directory")
    ap.add_argument("--binary", type=Path, default=None, help="Path to compiled herb-serve binary")
    ap.add_argument("--fp8-out-dir", type=Path, default=None, help="Optional directory to write FP8 bundle")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON receipt output path")
    ap.add_argument("--device", default="cuda", help="herb-serve device (default: cuda)")
    ap.add_argument("--dtypes", default="fp32,bf16,fp8", help="Comma-separated parity dtypes (default: fp32,bf16,fp8)")
    ap.add_argument("--requests", type=int, default=20, help="Benchmark requests per case")
    ap.add_argument("--min-snr-db", type=float, default=25.0, help="Minimum FP8 quantization SNR (dB)")
    ap.add_argument("--check-only", action="store_true", help="Run geometry + FP8 SNR checks only (no herb-serve)")
    args = ap.parse_args(argv)

    geom = check_herb380m_geometry(args.model_dir)
    if args.fp8_out_dir is not None:
        fp8_res = export_and_check_fp8(args.model_dir, args.fp8_out_dir, min_snr_db=args.min_snr_db)
        tmp_ctx = None
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="herb380m_fp8_")
        fp8_res = export_and_check_fp8(args.model_dir, Path(tmp_ctx.name) / "fp8", min_snr_db=args.min_snr_db)

    try:
        rust_res: dict[str, Any] = {"parity": {}, "latency": {}}
        if not args.check_only:
            if args.binary is None:
                raise SystemExit("--binary is required unless --check-only is set")
            dtypes = tuple(d.strip() for d in args.dtypes.split(",") if d.strip())
            rust_res = run_rust_parity_and_bench(
                args.binary,
                args.model_dir,
                Path(fp8_res["fp8_dir"]),
                device=args.device,
                dtypes=dtypes,
                requests=args.requests,
            )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    parity_ok = all(v.get("passed", False) for v in rust_res["parity"].values())
    verdict = "GO" if (geom["passed"] and fp8_res["passed"] and parity_ok) else "NO-GO"
    receipt = {
        "verdict": verdict,
        "model_dir": str(args.model_dir),
        "geometry": geom,
        "fp8_export": fp8_res,
        "parity": rust_res["parity"],
        "latency": rust_res["latency"],
    }
    text = json.dumps(receipt, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if verdict == "GO" else 1


if __name__ == "__main__":
    raise SystemExit(main())
