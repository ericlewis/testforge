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


if __name__ == "__main__":
    unittest.main()
