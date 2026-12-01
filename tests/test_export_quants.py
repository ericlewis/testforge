"""CPU-only unit tests for `deploy/hf_endpoint/export_quants.py` metadata & key selection."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

EXPORT_PATH = Path(__file__).resolve().parents[1] / "deploy" / "hf_endpoint" / "export_quants.py"


def _load_export_mod():
    spec = importlib.util.spec_from_file_location("herb_export_quants", EXPORT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestExportQuants(unittest.TestCase):
    def test_quantizable_encoder_weight_selection_24_layers(self) -> None:
        mod = _load_export_mod()
        keys = ["embed_tokens.weight", "norm.weight"]
        for layer_idx in range(24):
            keys.extend(
                [
                    f"layers.{layer_idx}.input_layernorm.weight",
                    f"layers.{layer_idx}.post_attention_layernorm.weight",
                    f"layers.{layer_idx}.self_attn.q_proj.weight",
                    f"layers.{layer_idx}.self_attn.k_proj.weight",
                    f"layers.{layer_idx}.self_attn.v_proj.weight",
                    f"layers.{layer_idx}.self_attn.o_proj.weight",
                    f"layers.{layer_idx}.mlp.gate_proj.weight",
                    f"layers.{layer_idx}.mlp.up_proj.weight",
                    f"layers.{layer_idx}.mlp.down_proj.weight",
                ]
            )
        selected = [k for k in keys if mod.is_quantizable_encoder_weight(k)]
        self.assertEqual(len(selected), 168)
        self.assertNotIn("embed_tokens.weight", selected)
        self.assertNotIn("layers.0.input_layernorm.weight", selected)

    def test_build_quant_config_preserves_auto_map_and_sets_metadata(self) -> None:
        mod = _load_export_mod()
        src_cfg = {
            "architectures": ["UltrabertModel"],
            "auto_map": {
                "AutoModelForMultipleChoice": "modeling_herb.HerbForDecisions",
                "AutoModelForDecision": "modeling_herb.HerbForDecision",
            },
        }
        fp8_cfg = mod.build_quant_config(src_cfg, "fp8")
        int8_cfg = mod.build_quant_config(src_cfg, "int8")

        self.assertEqual(fp8_cfg["auto_map"]["AutoModelForDecision"], "modeling_herb.HerbForDecision")
        self.assertEqual(fp8_cfg["herb_quantization"]["method"], "fp8_e4m3fn_channelwise")
        self.assertEqual(fp8_cfg["herb_quantization"]["weight_dtype"], "float8_e4m3fn")
        self.assertEqual(fp8_cfg["herb_quantization"]["quantized_layers"], 168)

        self.assertEqual(int8_cfg["auto_map"]["AutoModelForMultipleChoice"], "modeling_herb.HerbForDecisions")
        self.assertEqual(int8_cfg["herb_quantization"]["method"], "int8_channelwise")
        self.assertEqual(int8_cfg["herb_quantization"]["weight_dtype"], "int8")
        self.assertEqual(int8_cfg["herb_quantization"]["default_compute"], "w8a16")

        with self.assertRaises(ValueError):
            mod.build_quant_config(src_cfg, "int4")

    def test_herb_380m_config_and_fp8_export_compatibility(self) -> None:
        mod = _load_export_mod()
        src_cfg = {
            "architectures": ["UltrabertModel"],
            "model_type": "ultrabert",
            "hidden_size": 1024,
            "intermediate_size": 3072,
            "num_hidden_layers": 24,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "head_width": 512,
            "vocab_size": 49152,
            "max_position_embeddings": 32768,
            "auto_map": {
                "AutoModelForMultipleChoice": "modeling_herb.HerbForDecisions",
                "AutoModelForDecision": "modeling_herb.HerbForDecision",
            },
        }
        fp8_cfg = mod.build_quant_config(src_cfg, "fp8", quantized_layers=168)
        self.assertEqual(fp8_cfg["hidden_size"], 1024)
        self.assertEqual(fp8_cfg["intermediate_size"], 3072)
        self.assertEqual(fp8_cfg["head_dim"], 128)
        self.assertEqual(fp8_cfg["head_width"], 512)
        self.assertEqual(fp8_cfg["vocab_size"], 49152)
        self.assertEqual(fp8_cfg["herb_quantization"]["method"], "fp8_e4m3fn_channelwise")
        self.assertEqual(fp8_cfg["herb_quantization"]["quantized_layers"], 168)
        self.assertEqual(fp8_cfg["auto_map"]["AutoModelForDecision"], "modeling_herb.HerbForDecision")
        # Both H=1024 and I=3072 are exact 128-byte aligned multiples for FP8 Tensor Core kernels.
        self.assertEqual(fp8_cfg["hidden_size"] % 128, 0)
        self.assertEqual(fp8_cfg["intermediate_size"] % 128, 0)

    def test_verify_quant_bundle_rejects_malformed_pipeline_and_blocks_publish(self) -> None:
        import json
        import sys
        import tempfile
        import types
        from unittest.mock import MagicMock, patch
        try:
            import torch
            from safetensors.torch import save_file
        except ImportError as exc:
            self.skipTest(f"PyTorch/safetensors not installed: {exc}")

        mod = _load_export_mod()

        class _FakeMC:
            def to(self, _dev):
                return self

            def eval(self):
                return self

            def verify(self, _state, _q):
                return {"value": False, "probabilities": {"true": 0.08, "false": 0.92}}

            def choose(self, _state, _q, _opts):
                return {"choice": "ach", "probabilities": {"ach": 0.94, "card": 0.06}}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "src_repo"
            src_dir.mkdir()
            (src_dir / "config.json").write_text(
                json.dumps({"architectures": ["UltrabertModel"], "auto_map": {}}), encoding="utf-8"
            )
            mock_sd = {"embed_tokens.weight": torch.randn(16, 4), "norm.weight": torch.ones(4)}
            for li in range(24):
                for suf in (
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                    "self_attn.o_proj.weight",
                    "mlp.gate_proj.weight",
                    "mlp.up_proj.weight",
                    "mlp.down_proj.weight",
                ):
                    mock_sd[f"layers.{li}.{suf}"] = torch.randn(2, 2)
            save_file(mock_sd, str(src_dir / "model.safetensors"))
            bundle_dir = root / "bundle"
            bundle_dir.mkdir()

            fake_transformers = types.SimpleNamespace(
                AutoModelForMultipleChoice=types.SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeMC()),
                pipeline=lambda *a, **kw: (lambda _payload: {}),
            )

            # 1) Direct verify_quant_bundle must fail loudly on `{}` pipeline output.
            with patch.dict(sys.modules, {"transformers": fake_transformers}):
                with self.assertRaises(ValueError):
                    mod.verify_quant_bundle(bundle_dir, kind="fp8")

            # 2) End-to-end main(--verify --push) with `{}` pipeline must fail with ZERO publish calls.
            fake_api = MagicMock()
            fake_api.model_info.return_value = types.SimpleNamespace(sha="deadbeef1234")
            fake_api.create_commit.return_value = types.SimpleNamespace(
                oid="cafebabe5678", commit_url="https://example.invalid/commit/cafebabe"
            )
            fake_hf = types.SimpleNamespace(
                HfApi=lambda: fake_api,
                CommitOperationAdd=lambda **kw: kw,
                snapshot_download=lambda *a, **kw: str(src_dir),
            )
            with patch.dict(sys.modules, {"transformers": fake_transformers, "huggingface_hub": fake_hf}):
                with self.assertRaises(ValueError):
                    mod.main(["--work-dir", str(root / "work_fail"), "--verify", "--push"])
            self.assertEqual(fake_api.create_commit.call_count, 0)

            # 3) Valid pipeline response passes verify_quant_bundle and permits publishing.
            good_transformers = types.SimpleNamespace(
                AutoModelForMultipleChoice=types.SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeMC()),
                pipeline=lambda *a, **kw: (
                    lambda _payload: {"unpaid": {"noul": 0.05}, "method": {"choice": "ach"}}
                ),
            )
            with patch.dict(sys.modules, {"transformers": good_transformers, "huggingface_hub": fake_hf}):
                res = mod.verify_quant_bundle(bundle_dir, kind="fp8")
                self.assertAlmostEqual(res["pipeline_noul"], 0.05, places=6)
                self.assertEqual(res["pipeline_choice"], "ach")
                rc = mod.main(["--work-dir", str(root / "work_ok"), "--verify", "--push"])
            self.assertEqual(rc, 0)
            self.assertEqual(fake_api.create_commit.call_count, 2)


if __name__ == "__main__":
    unittest.main()
