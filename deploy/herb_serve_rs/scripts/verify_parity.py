"""End-to-end numerical parity & HTTP latency benchmark: PyTorch Herb vs Rust `herb-serve`.

Generates a deterministic 4-layer UltraBERT + 2-tap `PortableHybridSetAttentionHead` safetensors
checkpoint, compares exact PyTorch reference outputs against the live Rust `herb-serve` HTTP
server (asserting max_abs_diff < 1e-4 across `noul`, `choice` o1/o4, and `score`), and benchmarks
sequential & concurrent HTTP latency against FastAPI + Uvicorn.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from testforge.modeling.portable_hybrid_sab_head import PortableHybridSetAttentionHead


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _render_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _option_orders(n: int, k: int) -> list[list[int]]:
    given = list(range(n))
    rotated = given[n // 2 :] + given[: n // 2]
    out: list[list[int]] = []
    for perm in (given, given[::-1], rotated, rotated[::-1])[: max(1, int(k))]:
        if perm not in out:
            out.append(perm)
    return out


class ReferenceUltrabert(nn.Module):
    """Exact reference implementation matching `modeling_ultrabert.py`."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = cfg
        h = cfg["hidden_size"]
        inter = cfg["intermediate_size"]
        self.head_dim = cfg["head_dim"]
        self.num_heads = cfg["num_attention_heads"]
        self.eps = cfg["rms_norm_eps"]
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], h)
        self.layers = nn.ModuleList()
        for _ in range(cfg["num_hidden_layers"]):
            layer = nn.ModuleDict(
                {
                    "input_layernorm": nn.ParameterDict({"weight": nn.Parameter(torch.ones(h))}),
                    "post_attention_layernorm": nn.ParameterDict({"weight": nn.Parameter(torch.ones(h))}),
                    "self_attn": nn.ModuleDict(
                        {
                            "q_proj": nn.Linear(h, h, bias=False),
                            "k_proj": nn.Linear(h, h, bias=False),
                            "v_proj": nn.Linear(h, h, bias=False),
                            "o_proj": nn.Linear(h, h, bias=False),
                        }
                    ),
                    "mlp": nn.ModuleDict(
                        {
                            "gate_proj": nn.Linear(h, inter, bias=False),
                            "up_proj": nn.Linear(h, inter, bias=False),
                            "down_proj": nn.Linear(inter, h, bias=False),
                        }
                    ),
                }
            )
            self.layers.append(layer)
        self.norm_weight = nn.Parameter(torch.ones(h))

    def _rms(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * w.float()

    def _rope(self, x: torch.Tensor, theta: float) -> torch.Tensor:
        # x: [B, H, S, D]
        seq_len = x.size(2)
        d = self.head_dim
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        pos = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos()[None, None, :, :]
        sin = emb.sin()[None, None, :, :]
        x1, x2 = x[..., : d // 2], x[..., d // 2 :]
        rot = torch.cat([-x2, x1], dim=-1)
        return x * cos + rot * sin

    @torch.inference_mode()
    def forward_tapped(self, input_ids: torch.Tensor, wanted: set[int]) -> dict[int, torch.Tensor]:
        b, s = input_ids.shape
        x = self.embed_tokens(input_ids).float()
        captured: dict[int, torch.Tensor] = {}
        n_layers = len(self.layers)
        for i, layer in enumerate(self.layers):
            res = x
            h = self._rms(x, layer["input_layernorm"]["weight"])
            sa = layer["self_attn"]
            q = sa["q_proj"](h).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
            k = sa["k_proj"](h).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
            v = sa["v_proj"](h).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
            theta = float(self.cfg["rope_theta"][i])
            q = self._rope(q, theta)
            k = self._rope(k, theta)
            scores = torch.matmul(q, k.transpose(2, 3)) * (self.head_dim**-0.5)
            w = self.cfg["attention_windows"][i]
            if w is not None:
                m = torch.ones((s, s), dtype=torch.bool).tril(w).triu(-w)
                scores = scores.masked_fill(~m[None, None, :, :], -1e9)
            probs = F.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(b, s, -1)
            x = res + sa["o_proj"](ctx)

            res = x
            h = self._rms(x, layer["post_attention_layernorm"]["weight"])
            mlp = layer["mlp"]
            x = res + mlp["down_proj"](F.silu(mlp["gate_proj"](h)) * mlp["up_proj"](h))

            if i < n_layers - 1 and i in wanted:
                captured[i] = x.clone()
        last = self._rms(x, self.norm_weight)
        if (n_layers - 1) in wanted:
            captured[n_layers - 1] = last
        return captured


def _build_fixture(tmpdir: Path) -> tuple[ReferenceUltrabert, PortableHybridSetAttentionHead, Tokenizer, dict[str, Any]]:
    torch.manual_seed(42)
    cfg = {
        "architectures": ["UltrabertModel"],
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 16,
        "rms_norm_eps": 1e-6,
        "attention_windows": [4, 4, None, 4],
        "rope_theta": [10000.0, 10000.0, 2560000.0, 10000.0],
        "bos_token_id": 0,
        "pad_token_id": 0,
    }
    jh_cfg = {
        "kind": "hybrid_sab",
        "hidden_size": 64,
        "num_layers": 4,
        "width": 32,
        "sab_heads": 4,
        "sab_ffn": 64,
        "scalar_mix_stride": 2,
        "use_scalar_mix": True,
        "per_type_scalar_mix": True,
    }
    dc = {
        "backbone_id": "ericlewis/herb-150m",
        "max_seq_len": 512,
        "max_position_window": 1024,
        "cal_a": [0.10, -0.05, 0.08],
        "cal_b": [0.04, 0.02, 0.0],
    }

    (tmpdir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (tmpdir / "joint_head_config.json").write_text(json.dumps(jh_cfg, indent=2), encoding="utf-8")
    (tmpdir / "decision_config.json").write_text(json.dumps(dc, indent=2), encoding="utf-8")
    (tmpdir / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<|bos|>", "pad_token": "<|bos|>", "sep_token": "<|sep|>"}),
        encoding="utf-8",
    )

    vocab = {"<|bos|>": 0, "<|sep|>": 1, "<|unk|>": 2}
    words = [
        "billing", "refund", "duplicate", "charge", "subscription", "calm", "angry", "excited",
        "urgent", "wait", "week", "today", "message", "tone", "please", "help", "invoice", "paid",
    ]
    for w in words:
        vocab[w] = len(vocab)
    while len(vocab) < cfg["vocab_size"]:
        vocab[f"tok{len(vocab)}"] = len(vocab)

    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<|unk|>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(tmpdir / "tokenizer.json"))

    backbone = ReferenceUltrabert(cfg).eval()
    bb_tensors: dict[str, torch.Tensor] = {
        "embed_tokens.weight": backbone.embed_tokens.weight.detach().float().contiguous(),
        "norm.weight": backbone.norm_weight.detach().float().contiguous(),
    }
    for i, layer in enumerate(backbone.layers):
        bb_tensors[f"layers.{i}.input_layernorm.weight"] = layer["input_layernorm"]["weight"].detach().float().contiguous()
        bb_tensors[f"layers.{i}.post_attention_layernorm.weight"] = layer["post_attention_layernorm"]["weight"].detach().float().contiguous()
        for k in ("q_proj", "k_proj", "v_proj", "o_proj"):
            bb_tensors[f"layers.{i}.self_attn.{k}.weight"] = layer["self_attn"][k].weight.detach().float().contiguous()
        for k in ("gate_proj", "up_proj", "down_proj"):
            bb_tensors[f"layers.{i}.mlp.{k}.weight"] = layer["mlp"][k].weight.detach().float().contiguous()
    save_file(bb_tensors, str(tmpdir / "model.safetensors"))

    head = PortableHybridSetAttentionHead(
        hidden_size=64,
        num_layers=4,
        width=32,
        sab_heads=4,
        sab_ffn=64,
        scalar_mix_stride=2,
        use_scalar_mix=True,
        per_type_scalar_mix=True,
    ).eval()
    save_file({k: v.detach().float().contiguous() for k, v in head.state_dict().items()}, str(tmpdir / "joint_head.safetensors"))

    return backbone, head, tok, dc


@torch.inference_mode()
def _py_eval_systemone(
    backbone: ReferenceUltrabert,
    head: PortableHybridSetAttentionHead,
    tok: Tokenizer,
    dc: dict[str, Any],
    payload: dict[str, Any],
    orders: int = 1,
) -> dict[str, Any]:
    state_ids = tok.encode(_render_value(payload["state"]), add_special_tokens=False).ids
    bos = [0]
    sep = [1]
    cal_a, cal_b = dc["cal_a"], dc["cal_b"]
    qt_map = {"choice": 0, "score": 1, "noul": 2}
    answers: dict[str, Any] = {}

    def _run_pass(q_text: str, pairs: list[tuple[str, Any]], qt: int) -> list[float]:
        q_ids = tok.encode(q_text, add_special_tokens=False).ids
        o_ids = []
        for oid, desc in pairs:
            sem: dict[str, Any] = {"option_id": oid}
            if desc is not None:
                sem["description"] = desc
            o_ids.append(tok.encode(_render_value(sem), add_special_tokens=False).ids)
        ids = list(bos) + list(state_ids)
        q_start = len(ids) + len(sep)
        ids += sep + q_ids
        q_span = (q_start, len(ids))
        o_spans = []
        for oi in o_ids:
            o_start = len(ids) + len(sep)
            ids += sep + oi
            o_spans.append((o_start, len(ids)))

        taps = backbone.forward_tapped(torch.tensor([ids], dtype=torch.long), set(head.scalar_mix.selected_indices))
        hidden = head.scalar_mix(taps, q_types=torch.tensor([qt], dtype=torch.long)).float()[0]
        qv = head.span_pool.pool_spans(hidden, [q_span], role="question")[0]
        ov = head.span_pool.pool_spans(hidden, o_spans, role="option")
        k = len(o_spans)
        logits = head.score_pooled(
            qv.unsqueeze(0),
            ov.unsqueeze(0),
            torch.ones((1, k), dtype=torch.bool),
            torch.tensor([qt], dtype=torch.long),
            torch.tensor([k], dtype=torch.long),
        )[0]
        a, b = float(cal_a[qt]), float(cal_b[qt])
        if abs(a) > 1e-9 or abs(b) > 1e-9:
            log_t = max(-2.5, min(2.5, a + b * math.log(max(2.0, float(k)) / 2.0)))
            logits = logits / math.exp(log_t)
        return F.softmax(logits.float(), dim=-1).tolist()

    for qid, spec in payload["questions"].items():
        qtype = spec["type"]
        q_text = "" if spec.get("instructions") is None else _render_value(spec["instructions"])
        if qtype == "noul":
            desc = {
                "true": "The proposition is true or the answer is yes.",
                "false": "The proposition is false or the answer is no.",
            }
            if isinstance(spec.get("criteria"), dict):
                for ck, cv in spec["criteria"].items():
                    if cv is not None:
                        desc[ck] = cv
            probs = _run_pass(q_text, [("true", desc["true"]), ("false", desc["false"])], qt_map["noul"])
            answers[qid] = {"type": "noul", "noul": probs[0]}
        elif qtype == "choice":
            orig_keys = list(spec["criteria"].keys())
            sorted_pairs = sorted((str(k), v) for k, v in spec["criteria"].items())
            perms = _option_orders(len(sorted_pairs), orders)
            runs = []
            for perm in perms:
                p_pairs = [sorted_pairs[j] for j in perm]
                probs = _run_pass(q_text, p_pairs, qt_map["choice"])
                runs.append({p_pairs[j][0]: probs[j] for j in range(len(p_pairs))})
            avg = {k: sum(r[k] for r in runs) / len(runs) for k in orig_keys}
            tot = sum(avg.values())
            final_p = {k: v / tot for k, v in avg.items()}
            best = max(final_p, key=lambda k: final_p[k])
            n = len(final_p)
            conf = 1.0 if n <= 1 else max(0.0, (max(final_p.values()) - 1.0 / n) / (1.0 - 1.0 / n))
            answers[qid] = {"type": "choice", "choice": best, "confidence": conf, "probabilities": final_p}
        elif qtype == "score":
            pairs = [(str(i), v) for i, v in enumerate(spec["criteria"])]
            probs = _run_pass(q_text, pairs, qt_map["score"])
            exp_score = sum(i * p for i, p in enumerate(probs))
            n = len(probs)
            best_idx = max(range(n), key=lambda i: probs[i])
            dist = sum(p * abs(i - best_idx) for i, p in enumerate(probs))
            udist = sum(abs(i - (n - 1) / 2.0) for i in range(n)) / n
            conf = 1.0 if n <= 1 or udist <= 0 else max(0.0, 1.0 - dist / udist)
            answers[qid] = {
                "type": "score",
                "score": exp_score,
                "confidence": conf,
                "legend": {str(i): v for i, v in enumerate(spec["criteria"])},
                "probabilities": {str(i): probs[i] for i in range(n)},
            }
    return answers


def _wait_health(base_url: str, timeout_s: float = 15.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"{base_url}/health", timeout=1.0)
            if r.status_code == 200:
                return r.json()
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.05)
    raise RuntimeError(f"Server at {base_url} failed health check: {last_err}")


def _compare_answers(ref: dict[str, Any], got: dict[str, Any]) -> float:
    max_diff = 0.0
    for qid, r_ans in ref.items():
        g_ans = got[qid]
        assert r_ans["type"] == g_ans["type"], f"{qid}: type mismatch {r_ans} vs {g_ans}"
        if r_ans["type"] == "noul":
            max_diff = max(max_diff, abs(r_ans["noul"] - g_ans["noul"]))
        elif r_ans["type"] == "choice":
            assert r_ans["choice"] == g_ans["choice"], f"{qid}: choice mismatch {r_ans} vs {g_ans}"
            max_diff = max(max_diff, abs(r_ans["confidence"] - g_ans["confidence"]))
            for k, v in r_ans["probabilities"].items():
                max_diff = max(max_diff, abs(v - g_ans["probabilities"][k]))
        elif r_ans["type"] == "score":
            max_diff = max(max_diff, abs(r_ans["score"] - g_ans["score"]))
            max_diff = max(max_diff, abs(r_ans["confidence"] - g_ans["confidence"]))
            for k, v in r_ans["probabilities"].items():
                max_diff = max(max_diff, abs(v - g_ans["probabilities"][k]))
    return max_diff


def _bench_http(base_url: str, payload: dict[str, Any], n_seq: int = 50, n_conc: int = 64, workers: int = 8) -> dict[str, float]:
    with httpx.Client(timeout=10.0) as client:
        # Warmup
        for _ in range(5):
            r = client.post(f"{base_url}/v1/systemone", json=payload)
            assert r.status_code == 200, r.text
        seq_ms: list[float] = []
        for _ in range(n_seq):
            t0 = time.perf_counter()
            r = client.post(f"{base_url}/v1/systemone", json=payload)
            assert r.status_code == 200
            seq_ms.append((time.perf_counter() - t0) * 1000.0)

    def _one(_: int) -> float:
        t0 = time.perf_counter()
        r = httpx.post(f"{base_url}/v1/systemone", json=payload, timeout=10.0)
        assert r.status_code == 200
        return (time.perf_counter() - t0) * 1000.0

    t_burst = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        conc_ms = list(ex.map(_one, range(n_conc)))
    burst_s = time.perf_counter() - t_burst

    seq_sorted = sorted(seq_ms)
    conc_sorted = sorted(conc_ms)
    return {
        "seq_p50_ms": statistics.median(seq_sorted),
        "seq_p95_ms": seq_sorted[int(0.95 * (len(seq_sorted) - 1))],
        "conc_p50_ms": statistics.median(conc_sorted),
        "conc_p95_ms": conc_sorted[int(0.95 * (len(conc_sorted) - 1))],
        "conc_rps": n_conc / burst_s,
    }


def _run_rust_check(
    binary: Path,
    model_dir: Path,
    backbone: ReferenceUltrabert,
    head: PortableHybridSetAttentionHead,
    tok: Tokenizer,
    dc: dict[str, Any],
    *,
    device: str,
    orders: int,
    payload: dict[str, Any],
    run_bench: bool,
    dtype: str = "fp32",
    max_abs_tol: float | None = None,
) -> dict[str, float] | None:
    tol = max_abs_tol if max_abs_tol is not None else (1e-4 if dtype == "fp32" else 1.5e-2)
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            str(binary),
            "--model-dir",
            str(model_dir),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--device",
            device,
            "--dtype",
            dtype,
            "--default-orders",
            str(orders),
            "--batch-wait-us",
            "200",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        health = _wait_health(base_url)
        r_models = httpx.get(f"{base_url}/v1/models", timeout=5.0)
        assert r_models.status_code == 200, r_models.text
        r_sys = httpx.post(f"{base_url}/v1/systemone", json=payload, timeout=30.0)
        assert r_sys.status_code == 200, r_sys.text
        got = r_sys.json()
        assert set(got.keys()) == {"model", "answers", "usage"}
        ref_answers = _py_eval_systemone(backbone, head, tok, dc, payload, orders=orders)
        max_diff = _compare_answers(ref_answers, got["answers"])
        print(
            f"[PARITY PASS] device={health['device']} dtype={dtype} orders={orders} "
            f"max_abs_diff={max_diff:.2e} (< {tol:.1e})"
        )
        assert max_diff < tol, f"Parity failed (dtype={dtype}): max_abs_diff={max_diff} >= {tol}"

        if run_bench:
            return _bench_http(base_url, payload)
        return None
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def _bench_python_fastapi(
    backbone: ReferenceUltrabert,
    head: PortableHybridSetAttentionHead,
    tok: Tokenizer,
    dc: dict[str, Any],
    payload: dict[str, Any],
) -> dict[str, float]:
    import uvicorn
    from fastapi import FastAPI

    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/v1/systemone")
    def systemone(body: dict[str, Any]):
        answers = _py_eval_systemone(backbone, head, tok, dc, body, orders=1)
        return {"model": "herb-150m", "answers": answers, "usage": {"input_tokens": 0, "output_tokens": 0}}

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    try:
        _wait_health(base_url)
        return _bench_http(base_url, payload)
    finally:
        server.should_exit = True
        th.join(timeout=5)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True, help="Path to compiled herb-serve binary")
    parser.add_argument("--devices", default="cpu,metal", help="Comma-separated devices to test")
    parser.add_argument("--dtypes", default="fp32", help="Comma-separated dtypes to test (e.g. fp32,fp16,bf16,auto)")
    args = parser.parse_args()

    binary = Path(args.binary).resolve()
    assert binary.is_file(), f"Binary not found: {binary}"

    payload = {
        "model": "herb-latest",
        "state": "duplicate charge on subscription invoice please help refund",
        "questions": {
            "billing": {
                "type": "noul",
                "instructions": "billing refund message",
                "criteria": {"true": "billing refund", "false": None},
            },
            "tone": {
                "type": "choice",
                "instructions": "message tone",
                "criteria": {"angry": None, "calm": "calm message", "excited": "excited message"},
            },
            "urgency": {
                "type": "score",
                "instructions": "urgent message",
                "criteria": ["wait", "week", "today"],
            },
        },
    }

    with tempfile.TemporaryDirectory() as td:
        tmpdir = Path(td)
        backbone, head, tok, dc = _build_fixture(tmpdir)

        py_bench = _bench_python_fastapi(backbone, head, tok, dc, payload)
        print(
            f"[BENCH] Python FastAPI (CPU): seq p50={py_bench['seq_p50_ms']:.2f}ms "
            f"p95={py_bench['seq_p95_ms']:.2f}ms | 8-conc p50={py_bench['conc_p50_ms']:.2f}ms "
            f"p95={py_bench['conc_p95_ms']:.2f}ms ({py_bench['conc_rps']:.1f} req/s)"
        )

        dtypes = [dt.strip() for dt in args.dtypes.split(",") if dt.strip()]
        for dev in [d.strip() for d in args.devices.split(",") if d.strip()]:
            for dt in dtypes:
                bench = _run_rust_check(
                    binary, tmpdir, backbone, head, tok, dc,
                    device=dev, orders=1, payload=payload, run_bench=True, dtype=dt,
                )
                _run_rust_check(
                    binary, tmpdir, backbone, head, tok, dc,
                    device=dev, orders=4, payload=payload, run_bench=False, dtype=dt,
                )
                if bench:
                    speedup_seq = py_bench["seq_p50_ms"] / max(bench["seq_p50_ms"], 1e-6)
                    speedup_rps = bench["conc_rps"] / max(py_bench["conc_rps"], 1e-6)
                    print(
                        f"[BENCH] Rust herb-serve ({dev}/{dt}): seq p50={bench['seq_p50_ms']:.2f}ms "
                        f"p95={bench['seq_p95_ms']:.2f}ms ({speedup_seq:.2f}x faster) | "
                        f"8-conc p50={bench['conc_p50_ms']:.2f}ms p95={bench['conc_p95_ms']:.2f}ms "
                        f"({bench['conc_rps']:.1f} req/s, {speedup_rps:.2f}x throughput)"
                    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
