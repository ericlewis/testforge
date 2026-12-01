"""Unit tests for scripts/certify_herb380m_rust.py."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from scripts.certify_herb380m_rust import check_herb380m_geometry, export_and_check_fp8


def _write_synthetic_380m_dir(root: Path, *, rank_gate_shape: tuple[int, ...] = ()) -> None:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["UltrabertModel"],
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_hidden_layers": 24,
        "vocab_size": 49152,
        "num_attention_heads": 8,
        "head_dim": 128,
        "model_type": "ultrabert",
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    jh_cfg = {
        "kind": "hybrid_sab",
        "hidden_size": 1024,
        "num_layers": 24,
        "width": 512,
        "sab_heads": 8,
        "sab_ffn": 1024,
        "scalar_mix_stride": 4,
    }
    (root / "joint_head_config.json").write_text(json.dumps(jh_cfg), encoding="utf-8")

    rg = torch.tensor(0.25, dtype=torch.float32) if rank_gate_shape == () else torch.tensor([0.25], dtype=torch.float32)
    save_file({"rank_gate": rg}, str(root / "joint_head.safetensors"))


class TestCertifyHerb380mRust(unittest.TestCase):
    def test_geometry_passes_for_valid_380m_and_fails_on_rank_gate_vec1(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d_ok = Path(td) / "ok"
            _write_synthetic_380m_dir(d_ok, rank_gate_shape=())
            res_ok = check_herb380m_geometry(d_ok)
            self.assertTrue(res_ok["passed"], res_ok)
            self.assertTrue(res_ok["rank_gate_is_scalar"])
            self.assertEqual(res_ok["rank_gate_shape"], [])

            d_bad = Path(td) / "bad"
            _write_synthetic_380m_dir(d_bad, rank_gate_shape=(1,))
            res_bad = check_herb380m_geometry(d_bad)
            self.assertFalse(res_bad["passed"])
            self.assertFalse(res_bad["rank_gate_is_scalar"])
            self.assertEqual(res_bad["rank_gate_shape"], [1])

    def test_export_and_check_fp8_computes_high_snr_across_168_layers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            dst = Path(td) / "fp8"
            _write_synthetic_380m_dir(src, rank_gate_shape=())
            sd: dict[str, torch.Tensor] = {
                "embed_tokens.weight": torch.randn(32, 16, dtype=torch.bfloat16)
            }
            suffixes = (
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            )
            gen = torch.Generator().manual_seed(42)
            for layer_idx in range(24):
                for suf in suffixes:
                    sd[f"layers.{layer_idx}.{suf}"] = torch.randn(16, 16, generator=gen, dtype=torch.float32) * 0.05
            save_file(sd, str(src / "model.safetensors"))

            res = export_and_check_fp8(src, dst, expected_layers=168, min_snr_db=25.0)
            self.assertTrue(res["passed"], res)
            self.assertEqual(res["quantized_layers"], 168)
            self.assertEqual(res["nan_count"], 0)
            self.assertGreaterEqual(res["min_snr_db"], 25.0)
            self.assertTrue((dst / "model.safetensors").is_file())
            self.assertTrue((dst / "SHA256SUMS").is_file())


if __name__ == "__main__":
    unittest.main()
