"""CPU-friendly unit tests for scripts/verify_triton_flex_parity.py and deploy/spark_train/Dockerfile.aarch64."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import verify_triton_flex_parity as vtf  # noqa: E402


def test_bidirectional_sliding_window_and_packed_boundary_masks() -> None:
    # 2 packed segments inside seq len 8 (docs [0,0,0,0, 1,1,1,-pad]) with radius=1
    valid = np.array(
        [
            [True, True, True, True, True, True, True, False],
            [True, True, True, False, True, True, True, True],
        ],
        dtype=bool,
    )
    docs = np.array(
        [
            [0, 0, 0, 0, 1, 1, 1, 1],
            [0, 0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=np.int64,
    )
    mask = vtf.build_bidirectional_window_mask_np(valid, docs, window_radius=1)
    assert mask.shape == (2, 8, 8)

    # Bidirectional within doc 0: token 1 attends to {0, 1, 2}, NOT token 3 (dist 2)
    assert list(mask[0, 1]) == [True, True, True, False, False, False, False, False]
    # Boundary between doc 0 (idx 3) and doc 1 (idx 4) MUST NOT leak attention even at distance 1
    assert mask[0, 3, 4] is np.bool_(False)
    assert mask[0, 4, 3] is np.bool_(False)
    # Rightmost valid token in doc 0 (idx 3) attends only to {2, 3}
    assert list(mask[0, 3]) == [False, False, True, True, False, False, False, False]
    # Padding query (batch 0, idx 7) attends strictly to self-diagonal so softmax never produces NaN
    assert list(mask[0, 7]) == [False, False, False, False, False, False, False, True]
    # Padding key (batch 1, idx 3) is ignored by neighbor valid tokens (idx 2, idx 4)
    assert mask[1, 2, 3] is np.bool_(False)
    assert mask[1, 4, 3] is np.bool_(False)


def test_forward_backward_optimizer_and_fp32_vs_bf16_master_parity() -> None:
    rng = np.random.default_rng(7)
    b, l, h = 2, 12, 16
    valid = np.ones((b, l), dtype=bool)
    valid[0, -2:] = False
    docs = np.zeros((b, l), dtype=np.int64)
    docs[:, 6:] = 1
    mask = vtf.build_bidirectional_window_mask_np(valid, docs, window_radius=2)

    x = rng.normal(0.0, 0.5, size=(b, l, h)).astype(np.float32)
    wq = rng.normal(0.0, 0.25, size=(h, h)).astype(np.float32)
    wk = rng.normal(0.0, 0.25, size=(h, h)).astype(np.float32)
    wv = rng.normal(0.0, 0.25, size=(h, h)).astype(np.float32)
    wo = rng.normal(0.0, 0.25, size=(h, h)).astype(np.float32)

    # Exact FP32 baseline step (forward, backward grads, optimizer weight updates)
    step_fp32_a = vtf.run_numpy_bidirectional_step(x, wq, wk, wv, wo, mask, num_heads=4, lr=0.05, bf16_autocast_sim=False)
    step_fp32_b = vtf.run_numpy_bidirectional_step(x, wq, wk, wv, wo, mask, num_heads=4, lr=0.05, bf16_autocast_sim=False)
    assert vtf.compare_arrays("out", step_fp32_a["output"], step_fp32_b["output"])["max_abs_diff"] == 0.0
    for k in ("wq", "wk", "wv", "wo"):
        assert vtf.compare_arrays(f"grad_{k}", step_fp32_a["grads"][k], step_fp32_b["grads"][k])["max_abs_diff"] == 0.0
        assert vtf.compare_arrays(f"upd_{k}", step_fp32_a["updated_weights"][k], step_fp32_b["updated_weights"][k])["max_abs_diff"] == 0.0

    # BF16 autocast sim with FP32 master weights & backward precision stays within BF16 7-bit mantissa bounds vs FP32
    step_bf16 = vtf.run_numpy_bidirectional_step(x, wq, wk, wv, wo, mask, num_heads=4, lr=0.05, bf16_autocast_sim=True)
    out_diff = vtf.compare_arrays("bf16_out", step_fp32_a["output"], step_bf16["output"])
    assert out_diff["max_abs_diff"] < 2e-2 and out_diff["rel_l2"] < 2e-2
    for k in ("wq", "wk", "wv", "wo"):
        grad_diff = vtf.compare_arrays(f"bf16_grad_{k}", step_fp32_a["grads"][k], step_bf16["grads"][k])
        upd_diff = vtf.compare_arrays(f"bf16_upd_{k}", step_fp32_a["updated_weights"][k], step_bf16["updated_weights"][k])
        assert grad_diff["max_abs_diff"] < 1e-3
        assert upd_diff["max_abs_diff"] < 1e-3


def test_profiler_kernel_trace_classifier_separates_sparse_flex_and_dense_sdpa() -> None:
    dense_kernels = [
        "aten::scaled_dot_product_attention",
        "aten::_scaled_dot_product_flash_attention",
        "flash_fwd_kernel",
        "flash_bwd_dq_dk_dv_kernel",
    ]
    sparse_kernels = [
        "torch.ops.higher_order.flex_attention",
        "triton_tem_fused_flex_attention_0",
        "triton_poi_fused_add_mul_1",
        "flex_attention_backward",
    ]

    dense_rep = vtf.analyze_profiler_trace(dense_kernels)
    sparse_rep = vtf.analyze_profiler_trace(sparse_kernels)
    assert dense_rep["has_dense_execution"] is True
    assert dense_rep["has_sparse_execution"] is False
    assert sparse_rep["has_sparse_execution"] is True
    assert sparse_rep["distinct_sparse_vs_dense"] is True
    assert "triton_tem_fused_flex_attention_0" in sparse_rep["sparse_flex_kernels"]


def test_spark_aarch64_dockerfile_and_cli_env_check(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    df = repo_root / "deploy" / "spark_train" / "Dockerfile.aarch64"
    text = df.read_text(encoding="utf-8")

    assert "--platform=linux/arm64" in text
    assert 'TORCH_CUDA_ARCH_LIST="12.1"' in text
    for required_pkg in ("python3-dev", "gcc", "build-essential", "zstd", "transformers>=5.24.1", "soundfile", "safetensors"):
        assert required_pkg in text
    assert "TRITON_CACHE_DIR" in text
    assert "TORCHINDUCTOR_CACHE_DIR" in text
    # Zero repo code baked in & zero stealth model/infra strings
    assert not any(line.strip().startswith(("COPY ", "ADD ")) for line in text.splitlines())
    lowered = text.lower()
    for forbidden in ("embeddinggemma", "eg2", "hermes", "herb-linear-agents", "bolt-1"):
        assert forbidden not in lowered

    out_json = tmp_path / "env_check.json"
    assert vtf.main(["--check-env-only", "--json-out", str(out_json)]) == 0
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["ok"] is True
    assert "gcc_path" in parsed["jit"]


@pytest.mark.skipif(not vtf._HAS_TORCH, reason="PyTorch not installed in CPU-only hub venv")
def test_torch_runtime_parity_when_torch_available() -> None:
    res = vtf.run_torch_parity_suite(device_str="cpu", seq_len=64, batch_size=2, hidden_size=64, num_heads=4, window_radius=8, steps=2)
    assert res["eager_vs_flex"]["max_out_diff"] < 1e-3
    assert res["eager_vs_flex"]["max_grad_diff"] < 1e-3
    assert res["eager_vs_flex"]["max_updated_weight_diff"] < 1e-3
