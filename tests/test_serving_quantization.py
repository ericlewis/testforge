"""Unit tests for serving precision, FP8 quantization, and layer compilation helpers."""

from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import patch

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


class _TinyHead(nn.Module if _HAS_TORCH else object):
    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, 4, bias=False)
        self.scale = nn.Parameter(torch.ones(1, dtype=torch.float32))


class _TinyEncoder(nn.Module if _HAS_TORCH else object):
    def __init__(self, hidden: int = 16, n_layers: int = 2) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(32, hidden)
        self.layers = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(n_layers)])


class _TypedWrapper(nn.Module if _HAS_TORCH else object):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = _TinyEncoder()
        self.head = _TinyHead()


class _ClefModel(nn.Module if _HAS_TORCH else object):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _TinyEncoder()
        self.head = _TinyHead()


class _EngineWrapper:
    def __init__(self) -> None:
        self.model = _ClefModel()


class TestModeNormalization(unittest.TestCase):
    def test_normalize_quantize_mode_aliases_and_rejections(self) -> None:
        from testforge.modeling.quantization import normalize_quantize_mode

        self.assertEqual(normalize_quantize_mode(None), "none")
        self.assertEqual(normalize_quantize_mode(""), "none")
        self.assertEqual(normalize_quantize_mode("fp32"), "none")
        self.assertEqual(normalize_quantize_mode("BF16"), "bf16")
        for alias in ("fp8", "fp8_w8a8", "fp8_per_row", "fp8-per-row"):
            self.assertEqual(normalize_quantize_mode(alias), "fp8")
        for alias in ("fp8_w8a16", "fp8_weight_only"):
            self.assertEqual(normalize_quantize_mode(alias), "fp8_w8a16")

        for bad in ("per_tensor", "fp8_per_tensor", "int3", "unknown_quant"):
            with self.assertRaises(ValueError):
                normalize_quantize_mode(bad)


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed in local environment")
class TestServingQuantization(unittest.TestCase):
    def test_resolve_encoder_and_head(self) -> None:
        from testforge.modeling.quantization import resolve_encoder_and_head

        tm = _TypedWrapper()
        root, enc, head = resolve_encoder_and_head(tm)
        self.assertIs(root, tm)
        self.assertIs(enc, tm.backbone)
        self.assertIs(head, tm.head)

        eng = _EngineWrapper()
        root2, enc2, head2 = resolve_encoder_and_head(eng)
        self.assertIs(root2, eng.model)
        self.assertIs(enc2, eng.model.encoder)
        self.assertIs(head2, eng.model.head)

        with self.assertRaises(TypeError):
            resolve_encoder_and_head(object())

    def test_bf16_casts_encoder_and_keeps_head_fp32(self) -> None:
        from testforge.modeling.quantization import prepare_for_serving

        m = _TypedWrapper()
        info = prepare_for_serving(m, quantize="bf16", compile_layers=False)
        self.assertEqual(info["quantize"], "bf16")
        self.assertEqual(info["encoder_linear_count"], 2)
        self.assertEqual(m.backbone.embed_tokens.weight.dtype, torch.bfloat16)
        self.assertTrue(all(p.dtype == torch.bfloat16 for p in m.backbone.parameters()))
        self.assertTrue(all(p.dtype == torch.float32 for p in m.head.parameters()))
        self.assertTrue(all(not p.requires_grad for p in m.parameters()))
        self.assertFalse(m.training)

    def test_mocked_torchao_fp8_and_w8a16_with_storage_bytes(self) -> None:
        from testforge.modeling.quantization import compute_weight_storage_bytes, prepare_for_serving

        calls: list[tuple[torch.dtype, object]] = []

        class _FakePerRow:
            pass

        class _FakeDynCfg:
            def __init__(self, *, granularity=None) -> None:
                self.granularity = granularity

        class _FakeWOCfg:
            pass

        class _FakeQuantHolder(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.empty((16, 16), dtype=torch.bfloat16), requires_grad=False)
                # Simulate torchao tensor subclass attributes read by compute_weight_storage_bytes
                self.weight.qdata = torch.empty((16, 16), dtype=torch.uint8)
                self.weight.scale = torch.empty((16, 1), dtype=torch.float32)

        def _fake_quantize_(mod: nn.Module, cfg: object) -> None:
            calls.append((mod.embed_tokens.weight.dtype, cfg))

        fake_tq = types.ModuleType("torchao.quantization")
        fake_tq.PerRow = _FakePerRow
        fake_tq.Float8DynamicActivationFloat8WeightConfig = _FakeDynCfg
        fake_tq.Float8WeightOnlyConfig = _FakeWOCfg
        fake_tq.quantize_ = _fake_quantize_
        fake_tao = types.ModuleType("torchao")
        fake_tao.quantization = fake_tq

        with patch.dict(sys.modules, {"torchao": fake_tao, "torchao.quantization": fake_tq}):
            eng = _EngineWrapper()
            info_fp8 = prepare_for_serving(eng, quantize="fp8")
            self.assertEqual(info_fp8["quantize"], "fp8")
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], torch.bfloat16)  # cast happened before quantize_
            self.assertIsInstance(calls[0][1], _FakeDynCfg)
            self.assertIsInstance(calls[0][1].granularity, _FakePerRow)
            self.assertTrue(all(p.dtype == torch.float32 for p in eng.model.head.parameters()))

            m2 = _TypedWrapper()
            info_wo = prepare_for_serving(m2, quantize="fp8_w8a16")
            self.assertEqual(info_wo["quantize"], "fp8_w8a16")
            self.assertEqual(calls[1][0], torch.bfloat16)
            self.assertIsInstance(calls[1][1], _FakeWOCfg)

        holder = _FakeQuantHolder()
        self.assertEqual(compute_weight_storage_bytes(holder), 256 + 64)

    def test_compile_layers_wraps_blocks(self) -> None:
        from testforge.modeling.quantization import prepare_for_serving

        m = _TypedWrapper()
        compile_calls: list[tuple[bool, bool]] = []

        def _fake_compile(mod: nn.Module, *, dynamic: bool = False, fullgraph: bool = False) -> nn.Module:
            compile_calls.append((dynamic, fullgraph))
            return nn.Sequential(mod)

        with patch("torch.compile", side_effect=_fake_compile):
            info = prepare_for_serving(m, quantize="bf16", compile_layers=True)

        self.assertEqual(info["compile_layers"], True)
        self.assertEqual(info["compiled_blocks"], 2)
        self.assertEqual(info["compiled_target"], "encoder.layers")
        self.assertEqual(compile_calls, [(True, False), (True, False)])
        self.assertTrue(all(isinstance(blk, nn.Sequential) for blk in m.backbone.layers))

    def test_hf_adapter_forwards_serving_flags_and_preserves_defaults(self) -> None:
        from testforge.box.engines import HFDecisionEngineAdapter
        from testforge.modeling.decision_model import TypedDecisionModel

        default_adapter = HFDecisionEngineAdapter("rel-default", "/tmp/does-not-exist")
        self.assertEqual(default_adapter.quantize, "none")
        self.assertFalse(default_adapter.compile_layers)

        fake_model = _TypedWrapper()
        prepared: list[tuple[str | None, bool]] = []
        fake_model.prepare_for_serving = lambda *, quantize="none", compile_layers=False, **kw: (  # type: ignore[attr-defined]
            prepared.append((quantize, compile_layers)) or {"quantize": quantize, "compile_layers": compile_layers}
        )

        adapter = HFDecisionEngineAdapter(
            "rel-fp8",
            "/tmp/fake-model",
            quantize="fp8",
            compile_layers=True,
        )
        fake_tr = types.ModuleType("transformers")
        fake_auto_tok = types.SimpleNamespace(from_pretrained=lambda *a, **kw: object())
        fake_tr.AutoTokenizer = fake_auto_tok

        with (
            patch.dict(sys.modules, {"transformers": fake_tr}),
            patch.object(TypedDecisionModel, "from_hf_pretrained", return_value=fake_model),
        ):
            adapter._ensure_loaded()

        self.assertEqual(prepared, [("fp8", True)])
        self.assertEqual(adapter.serving_info, {"quantize": "fp8", "compile_layers": True})
