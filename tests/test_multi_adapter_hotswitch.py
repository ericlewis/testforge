"""Unit and CPU-smoke tests for multi-adapter hot-switching & perf certifier."""

from __future__ import annotations

import json
import py_compile
import struct
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import verify_multi_adapter_hotswitch as vmh  # noqa: E402

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


def _write_mock_flat_safetensors(
    path: Path,
    tensor_specs: dict[str, tuple[str, list[int]]],
    *,
    fill_payload: bool = False,
) -> None:
    """Write a structurally valid safetensors file without needing torch."""
    dtype_nbytes = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8}
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, (dtype, shape) in tensor_specs.items():
        numel = 1
        for dim in shape:
            numel *= int(dim)
        nbytes = numel * dtype_nbytes[dtype]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    hb = json.dumps(header).encode("utf-8")
    hb += b" " * (-len(hb) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hb)))
        fh.write(hb)
        if fill_payload:
            fh.write(b"\x00" * offset)
        elif offset > 0:
            fh.seek(offset - 1, 1)
            fh.write(b"\x00")


def _herb150_lora_specs(
    *,
    layers: int = 24,
    rank: int = 32,
    hidden: int = 768,
    inter: int = 1152,
    dtype: str = "BF16",
    include_span_head: bool = False,
) -> dict[str, tuple[str, list[int]]]:
    specs: dict[str, tuple[str, list[int]]] = {}
    proj_shapes = {
        "self_attn.q_proj": (hidden, hidden),
        "self_attn.k_proj": (hidden, hidden),
        "self_attn.v_proj": (hidden, hidden),
        "self_attn.o_proj": (hidden, hidden),
        "mlp.gate_proj": (hidden, inter),
        "mlp.up_proj": (hidden, inter),
        "mlp.down_proj": (inter, hidden),
    }
    for layer_idx in range(layers):
        for proj, (in_f, out_f) in proj_shapes.items():
            specs[f"backbone.layers.{layer_idx}.{proj}.lora_A"] = (dtype, [rank, in_f])
            specs[f"backbone.layers.{layer_idx}.{proj}.lora_B"] = (dtype, [out_f, rank])
    if include_span_head:
        specs["span_head.start_proj.weight"] = (dtype, [192, hidden])
        specs["span_head.width_emb.weight"] = (dtype, [48, 1])
        specs["span_head.cal_span_T"] = ("F32", [])
    return specs


# ---------------------------------------------------------------------------
# Pure-Python Schema, Sizing, Latency & Contract Tests (No PyTorch Needed)
# ---------------------------------------------------------------------------


def test_script_compiles_and_cli_parses() -> None:
    script = SCRIPTS_DIR / "verify_multi_adapter_hotswitch.py"
    py_compile.compile(str(script), doraise=True)
    args = vmh.parse_args(
        [
            "--cpu-smoke",
            "--stress-steps",
            "110",
            "--threads",
            "4",
            "--guardrail-adapter",
            "/tmp/guardrail_tool_lora.safetensors",
        ]
    )
    assert args.cpu_smoke is True
    assert args.stress_steps == 110
    assert args.threads == 4
    assert str(args.guardrail_adapter) == "/tmp/guardrail_tool_lora.safetensors"


def test_validate_adapter_safetensors_schema_24layer_text_and_span(tmp_path: Path) -> None:
    guard_path = tmp_path / "guardrail_tool_lora.safetensors"
    _write_mock_flat_safetensors(guard_path, _herb150_lora_specs(layers=24, rank=32, include_span_head=False))
    res_g = vmh.validate_adapter_safetensors_schema(
        guard_path,
        "guardrail_tool",
        expected_layers=24,
        expected_rank=32,
        expected_dtype="BF16",
        min_mb=14.0,
        max_mb=22.0,
    )
    assert res_g["passed"] is True, res_g["errors"]
    assert res_g["lora_tensor_count"] == 336
    assert res_g["span_head_tensor_count"] == 0
    assert res_g["dtypes"] == ["BF16"]
    assert res_g["ranks"] == [32]
    assert 15.0 <= res_g["file_size_mb"] <= 18.0

    span_path = tmp_path / "span_evidence.safetensors"
    _write_mock_flat_safetensors(span_path, _herb150_lora_specs(layers=24, rank=32, include_span_head=True))
    res_s = vmh.validate_adapter_safetensors_schema(
        span_path,
        "evidence",
        expected_layers=24,
        expected_rank=32,
        expected_dtype="BF16",
        min_mb=14.0,
        max_mb=22.0,
    )
    assert res_s["passed"] is True, res_s["errors"]
    assert res_s["lora_tensor_count"] == 336
    assert res_s["span_head_tensor_count"] == 3


def test_validate_adapter_safetensors_rejects_bad_schema(tmp_path: Path) -> None:
    bad_dtype = tmp_path / "bad_dtype.safetensors"
    _write_mock_flat_safetensors(bad_dtype, _herb150_lora_specs(layers=24, rank=32, dtype="F32"))
    res_d = vmh.validate_adapter_safetensors_schema(bad_dtype, "router", expected_layers=24, expected_rank=32)
    assert res_d["passed"] is False
    assert any("dtype=BF16" in err for err in res_d["errors"])

    bad_span = tmp_path / "span_no_head.safetensors"
    _write_mock_flat_safetensors(bad_span, _herb150_lora_specs(layers=24, rank=32, include_span_head=False))
    res_s = vmh.validate_adapter_safetensors_schema(bad_span, "pii", expected_layers=24, expected_rank=32)
    assert res_s["passed"] is False
    assert any("missing span_head" in err for err in res_s["errors"])

    bad_key = tmp_path / "bad_key.safetensors"
    specs = _herb150_lora_specs(layers=24, rank=32)
    specs["unexpected.rogue.weight"] = ("BF16", [4, 4])
    _write_mock_flat_safetensors(bad_key, specs)
    res_k = vmh.validate_adapter_safetensors_schema(bad_key, "guardrail_tool", expected_layers=24, expected_rank=32)
    assert res_k["passed"] is False
    assert any("Unexpected non-Candle keys" in err for err in res_k["errors"])


def test_helpers_diff_timing_and_probes(tmp_path: Path) -> None:
    resolved = vmh.resolve_adapter_paths(
        adapters_dir=tmp_path,
        router_adapter=None,
        guardrail_adapter=tmp_path / "custom_guard.safetensors",
    )
    assert set(resolved.keys()) == set(vmh.ALL_ADAPTERS)
    assert resolved["router"] == tmp_path / "router_lora.safetensors"
    assert resolved["guardrail_tool"] == tmp_path / "custom_guard.safetensors"

    assert vmh.max_abs_diff_nested({"a": [1.0, 2.5]}, {"a": [1.0, 2.5]}) == 0.0
    assert vmh.max_abs_diff_nested({"a": [1.0, 2.5]}, {"a": [1.0, 2.25]}) == pytest.approx(0.25)

    st = vmh.parse_server_timing("queue;dur=0.12, gpu_infer;dur=2.41, infer;dur=2.65, total;dur=2.88")
    assert st == {"queue": 0.12, "gpu_infer": 2.41, "infer": 2.65, "total": 2.88}

    summary = vmh.summarize_latencies_ms([1.0, 2.0, 3.0, 4.0, 5.0])
    assert summary["p50"] == 3.0
    assert summary["min"] == 1.0
    assert summary["max"] == 5.0

    probes = vmh.build_decision_probes()
    assert len(probes) == 4
    span_probes = vmh.build_span_probes()
    assert set(span_probes.keys()) == set(vmh.SPAN_ADAPTERS)


def test_herb_serve_1q_payloads_and_bf16_tol_gates() -> None:
    r1 = vmh.router_1q_payload("herb-150m", adapter="router")
    g1 = vmh.guardrail_1q_payload("herb-150m", adapter="router")
    assert len(r1["questions"]) == 1
    assert len(g1["questions"]) == 1
    assert r1["adapter"] == "router"
    assert "adapter" not in vmh.router_1q_payload("herb-150m", adapter=None)

    # Exact 0.0 off-adapter + 0.003085 dynamic-batch BF16 tolerance passes; >0.01 fails; >=4ms fails
    ok_gates = vmh.evaluate_herb_serve_gates(
        off_diff=0.0,
        router_off_diff=0.0,
        g_off_diff=0.0,
        mixed_max_diff=0.003085,
        mixed_concurrent_bf16_tolerance=0.01,
        router_shift=0.12,
        guard_shift=0.25,
        router_1q_p50_ms=3.47,
        guard_1q_p50_ms=3.51,
        max_gpu_infer_ms=4.0,
        has_output_tokens=False,
        span_violations=[0, 0, 0, 0],
    )
    assert all(ok_gates.values())

    bad_off = vmh.evaluate_herb_serve_gates(
        off_diff=1e-6,
        router_off_diff=0.0,
        g_off_diff=0.0,
        mixed_max_diff=0.003,
        mixed_concurrent_bf16_tolerance=0.01,
        router_shift=0.12,
        guard_shift=0.25,
        router_1q_p50_ms=3.47,
        guard_1q_p50_ms=3.51,
        max_gpu_infer_ms=4.0,
        has_output_tokens=False,
        span_violations=[0, 0, 0, 0],
    )
    assert bad_off["exact_zero_off_adapter"] is False

    bad_lat = vmh.evaluate_herb_serve_gates(
        off_diff=0.0,
        router_off_diff=0.0,
        g_off_diff=0.0,
        mixed_max_diff=0.003,
        mixed_concurrent_bf16_tolerance=0.01,
        router_shift=0.12,
        guard_shift=0.25,
        router_1q_p50_ms=4.05,
        guard_1q_p50_ms=3.51,
        max_gpu_infer_ms=4.0,
        has_output_tokens=False,
        span_violations=[0, 0, 0, 0],
    )
    assert bad_lat["router_1q_under_ms_gate"] is False

    bad_mix = vmh.evaluate_herb_serve_gates(
        off_diff=0.0,
        router_off_diff=0.0,
        g_off_diff=0.0,
        mixed_max_diff=0.02,
        mixed_concurrent_bf16_tolerance=0.01,
        router_shift=0.12,
        guard_shift=0.25,
        router_1q_p50_ms=3.47,
        guard_1q_p50_ms=3.51,
        max_gpu_infer_ms=4.0,
        has_output_tokens=False,
        span_violations=[0, 0, 0, 0],
    )
    assert bad_mix["mixed_concurrent_bf16_tol"] is False


# ---------------------------------------------------------------------------
# PyTorch Multi-Adapter Hot-Switch & Zero-Interference Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch required for multi-adapter TaskLoRA runtime smoke")
def test_verify_multi_adapter_hotswitch_cpu_smoke_cli(tmp_path: Path) -> None:
    out_json = tmp_path / "multi_adapter_smoke_receipt.json"
    rc = vmh.main(
        [
            "--cpu-smoke",
            "--stress-steps",
            "105",
            "--threads",
            "4",
            "--bench-warmup",
            "2",
            "--bench-iters",
            "6",
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    receipt = json.loads(out_json.read_text(encoding="utf-8"))
    assert receipt["verdict"] == "GO"
    assert receipt["schema_passed"] is True
    assert set(receipt["schema_audits"].keys()) == set(vmh.ALL_ADAPTERS)

    cert = receipt["pytorch_cert"]
    assert cert["all_gates_passed"] is True
    assert cert["loaded_adapters"] == list(vmh.ALL_ADAPTERS)
    assert cert["parity"]["base_none_decision_max_abs_diff"] == 0.0
    assert max(cert["parity"]["base_none_span_hidden_max_abs_diffs"].values()) == 0.0
    assert cert["parity"]["text_alone_vs_all6_max_abs_diffs"]["router"] == 0.0
    assert cert["parity"]["text_alone_vs_all6_max_abs_diffs"]["guardrail_tool"] == 0.0
    assert cert["parity"]["router_vs_guardrail_tool_max_abs_diff"] > 1e-4
    for mode in vmh.SPAN_ADAPTERS:
        sp = cert["parity"]["span_alone_vs_all6"][mode]
        assert sp["hidden_max_abs_diff"] == 0.0
        assert sp["pair_logits_max_abs_diff"] == 0.0
        assert sp["contract_violations"] == 0
    assert cert["stress"]["sequential_steps"] == 105
    assert cert["stress"]["sequential_max_abs_diff"] == 0.0
    assert cert["stress"]["sequential_context_leaks"] == 0
    assert cert["stress"]["threaded_max_abs_diff"] == 0.0
    assert cert["stress"]["threaded_context_mismatches"] == 0


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch required for TaskLoRA negative control")
def test_crosstalk_negative_control_fails_closed(tmp_path: Path) -> None:
    """Confirm certify logic detects weight/context drift when an adapter is zeroed out."""
    paths = vmh.synthesize_smoke_adapters(
        tmp_path,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        rank=8,
        alpha=8.0,
        dtype=torch.bfloat16,
    )
    # Zero out guardrail_tool lora_B so non-degeneracy gate must reject it
    from testforge.modeling.span_head import load_flat_safetensors, save_flat_safetensors

    gd = load_flat_safetensors(paths["guardrail_tool"])
    for k in list(gd.keys()):
        if k.endswith(".lora_B"):
            gd[k] = torch.zeros_like(gd[k])
    save_flat_safetensors(gd, paths["guardrail_tool"])

    model = vmh.TinySmokeDecisionModel(hidden_size=32, intermediate_size=64, num_hidden_layers=2).eval()
    device = torch.device("cpu")
    decision_batch = {
        "input_ids": torch.tensor([[1, 14, 29, 88, 42, 7, 2]], dtype=torch.long),
        "attention_mask": torch.ones((1, 7), dtype=torch.long),
    }
    span_inputs = {m: vmh._encode_span_probe_cpu_smoke(p, device) for m, p in vmh.build_span_probes().items()}
    cert = vmh.run_pytorch_certification(
        model=model,
        span_backbone=lambda input_ids, attention_mask=None: model.backbone.encode(
            input_ids, attention_mask=attention_mask
        ),
        decision_batch=decision_batch,
        span_inputs=span_inputs,
        adapter_paths=paths,
        device=device,
        dtype=torch.float32,
        rank=8,
        alpha=8.0,
        stress_steps=20,
        threads=2,
        bench_warmup=1,
        bench_iters=2,
        seed=42,
    )
    assert cert["gates"]["nonzero_adapter_effects"] is False
    assert cert["all_gates_passed"] is False
