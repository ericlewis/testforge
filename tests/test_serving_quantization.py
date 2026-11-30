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


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed in local environment")
class TestHerbOnnxCPU(unittest.TestCase):
    def _build_temp_export(self, root_dir: str) -> tuple[str, object]:
        import json
        from pathlib import Path
        import numpy as np
        from safetensors.torch import save_file
        from testforge.modeling.heads import HybridSetAttentionHead

        d = Path(root_dir)
        cfg = {"hidden_size": 16, "num_hidden_layers": 4, "pad_token_id": 0}
        jh_cfg = {
            "hidden_size": 16,
            "num_layers": 4,
            "width": 16,
            "sab_heads": 2,
            "sab_ffn": 32,
            "scalar_mix_stride": 2,
            "use_scalar_mix": True,
            "per_type_scalar_mix": True,
        }
        head = HybridSetAttentionHead(
            hidden_size=16,
            num_layers=4,
            width=16,
            sab_heads=2,
            sab_ffn=32,
            scalar_mix_stride=2,
            use_scalar_mix=True,
            per_type_scalar_mix=True,
        ).float()
        save_file({k: v.contiguous() for k, v in head.state_dict().items()}, str(d / "joint_head.safetensors"))
        (d / "config.json").write_text(json.dumps(cfg))
        (d / "joint_head_config.json").write_text(json.dumps(jh_cfg))
        (d / "decision_config.json").write_text(
            json.dumps({"cal_a": [0.3, -0.2, 0.1], "cal_b": [0.05, 0.0, 0.0], "max_seq_len": 128})
        )
        (d / "herb_backbone_int8.onnx").write_bytes(b"mock-onnx")

        class _Tok:
            sep_token_id = 1
            bos_token_id = 2
            pad_token_id = 0

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [3 + (ord(c) % 20) for c in (text or "x")[:24]]

        class _FakeNode:
            def __init__(self, name: str, typ: str, shape: list[object]) -> None:
                self.name = name
                self.type = typ
                self.shape = shape

        class _FakeSess:
            def __init__(self, path: str, sess_options: object = None, providers: list[str] | None = None) -> None:
                self.path = path
                self.providers = providers

            def get_inputs(self) -> list[_FakeNode]:
                return [
                    _FakeNode("input_ids", "tensor(int64)", ["batch", "seq"]),
                    _FakeNode("attention_mask", "tensor(bool)", ["batch", "seq"]),
                ]

            def get_outputs(self) -> list[_FakeNode]:
                return [_FakeNode("stacked_taps", "tensor(float)", [2, "batch", "seq", 16])]

            def run(self, out_names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
                ids = feed["input_ids"]
                bsz, seq_len = ids.shape
                rng = np.random.default_rng(int(ids.sum()) & 0xFFFF)
                arr = rng.normal(0.0, 0.5, size=(2, bsz, seq_len, 16)).astype(np.float32)
                return [arr]

        fake_ort = types.SimpleNamespace(
            GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL=99),
            SessionOptions=lambda: types.SimpleNamespace(),
            InferenceSession=_FakeSess,
        )
        return str(d), (fake_ort, _Tok())

    def test_choose_verify_score_decide_batch_and_calibrator(self) -> None:
        import tempfile
        from testforge.modeling.onnx_runner import HerbOnnxCPU

        with tempfile.TemporaryDirectory() as tmp:
            root, (fake_ort, tok) = self._build_temp_export(tmp)
            with patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                runner = HerbOnnxCPU.from_pretrained(root, tokenizer=tok, intra_op_num_threads=2)

            self.assertTrue(all(p.dtype == torch.float32 for p in runner.head.parameters()))
            res_cal = runner.choose({"x": 1}, "Pick?", {"A": "alpha", "B": "beta"}, calibrate=True)
            res_raw = runner.choose({"x": 1}, "Pick?", {"A": "alpha", "B": "beta"}, calibrate=False)
            self.assertEqual(res_cal["type"], "choice")
            self.assertEqual(res_cal["choice"], res_raw["choice"])  # monotone temperature preserves argmax
            self.assertAlmostEqual(sum(res_cal["probabilities"].values()), 1.0, places=5)

            v_res = runner.verify("sky is blue", "Is it true?")
            self.assertEqual(v_res["type"], "noul")
            self.assertIn("value", v_res)

            s_res = runner.score("good review", "Rate quality", ["1", "2", "3"])
            self.assertEqual(s_res["type"], "score")
            self.assertIn(s_res["score"], ["0", "1", "2"])
            self.assertEqual(list(s_res["probabilities"].keys()), ["0", "1", "2"])

            batch = runner.decide_batch(
                [
                    {"state": "a", "question": "q1", "options": ["x", "y"]},
                    {"state": "b", "question": "q2"},
                    {"state": "c", "question": "q3", "levels": ["1", "2"]},
                ]
            )
            self.assertEqual([b["type"] for b in batch], ["choice", "noul", "score"])

    def test_missing_onnxruntime_raises_clear_importerror(self) -> None:
        from testforge.modeling.onnx_runner import HerbOnnxCPU

        with patch.dict(sys.modules, {"onnxruntime": None}):
            with self.assertRaises(ImportError):
                HerbOnnxCPU.from_pretrained("/tmp/nonexistent")

    def test_onnx_validation_rejects_unsupported_configs_and_mismatched_taps(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from testforge.modeling.onnx_runner import HerbOnnxCPU

        # 1) Unsupported decision_config variants must fail explicitly at load
        unsupported_cases = [
            {"render_format": "plain"},
            {"layout": "qo_first"},
            {"noul_mask_verbalizer": True},
            {"sequence": "tree"},
            {"head_type": "cosine"},
        ]
        for bad_dc in unsupported_cases:
            with tempfile.TemporaryDirectory() as tmp:
                root, (fake_ort, tok) = self._build_temp_export(tmp)
                dc_path = Path(root) / "decision_config.json"
                dc = json.loads(dc_path.read_text(encoding="utf-8"))
                dc.update(bad_dc)
                dc_path.write_text(json.dumps(dc), encoding="utf-8")
                with patch.dict(sys.modules, {"onnxruntime": fake_ort}):
                    with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_dc}"):
                        HerbOnnxCPU.from_pretrained(root, tokenizer=tok)

        # 2) Scalar-mix checkpoint must reject graph lacking stacked_taps or exposing wrong tap count
        with tempfile.TemporaryDirectory() as tmp:
            root, (fake_ort, tok) = self._build_temp_export(tmp)

            class _FakeNode:
                def __init__(self, name: str, typ: str, shape: list[object]) -> None:
                    self.name = name
                    self.type = typ
                    self.shape = shape

            def _make_ort(outputs_spec: list[_FakeNode]):
                class _Sess:
                    def __init__(self, path: str, sess_options: object = None, providers: list[str] | None = None) -> None:
                        _ = (path, sess_options, providers)

                    def get_inputs(self):
                        return [
                            _FakeNode("input_ids", "tensor(int64)", ["batch", "seq"]),
                            _FakeNode("attention_mask", "tensor(bool)", ["batch", "seq"]),
                        ]

                    def get_outputs(self):
                        return outputs_spec

                return types.SimpleNamespace(
                    GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL=99),
                    SessionOptions=lambda: types.SimpleNamespace(),
                    InferenceSession=_Sess,
                )

            # Graph only exposes 3D last_hidden_state (no stacked_taps) -> MUST fail, never silently fall back!
            ort_no_taps = _make_ort([_FakeNode("last_hidden_state", "tensor(float)", ["batch", "seq", 16])])
            with patch.dict(sys.modules, {"onnxruntime": ort_no_taps}):
                with self.assertRaisesRegex(ValueError, "stacked_taps"):
                    HerbOnnxCPU.from_pretrained(root, tokenizer=tok)

            # Graph exposes 1 tap when scalar_mix requires 2 taps -> MUST fail!
            ort_wrong_taps = _make_ort([_FakeNode("stacked_taps", "tensor(float)", [1, "batch", "seq", 16])])
            with patch.dict(sys.modules, {"onnxruntime": ort_wrong_taps}):
                with self.assertRaisesRegex(ValueError, "provides 1 layer taps"):
                    HerbOnnxCPU.from_pretrained(root, tokenizer=tok)

    def test_real_onnxruntime_lean_baseline_and_mixed_length_batch_parity(self) -> None:
        import importlib.util
        import json
        import tempfile
        from pathlib import Path
        import torch.nn as nn
        import torch.nn.functional as F
        from safetensors.torch import save_file
        from testforge.modeling.heads import HybridSetAttentionHead
        from testforge.modeling.onnx_runner import HerbOnnxCPU

        if importlib.util.find_spec("onnxruntime") is None or importlib.util.find_spec("onnx") is None:
            self.skipTest("onnx / onnxruntime not installed")

        class _ExportableTapBackbone(nn.Module):
            """Tiny attention-consuming encoder exported to real FP32 ONNX emitting [2, B, L, H] stacked_taps."""

            def __init__(self, vocab_size: int = 64, hidden_size: int = 16) -> None:
                super().__init__()
                self.emb = nn.Embedding(vocab_size, hidden_size)
                self.q1 = nn.Linear(hidden_size, hidden_size, bias=False)
                self.k1 = nn.Linear(hidden_size, hidden_size, bias=False)
                self.v1 = nn.Linear(hidden_size, hidden_size, bias=False)
                self.lin2 = nn.Linear(hidden_size, hidden_size, bias=False)

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
                x = self.emb(input_ids)  # [B, L, H]
                m = attention_mask.to(torch.float32)  # [B, L]
                q = self.q1(x)
                k = self.k1(x)
                v = self.v1(x)
                scores = torch.matmul(q, k.transpose(-2, -1)) * 0.25
                key_bias = (1.0 - m).unsqueeze(1) * -1e4  # [B, 1, L]
                attn = torch.softmax(scores + key_bias, dim=-1)
                h1 = torch.tanh(torch.matmul(attn, v)) * m.unsqueeze(-1)
                h2 = torch.tanh(self.lin2(h1)) * m.unsqueeze(-1)
                return torch.stack([h1, h2], dim=0)  # [2, B, L, H]

        class _Tok:
            sep_token_id = 1
            bos_token_id = 2
            pad_token_id = 0

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                _ = add_special_tokens
                return [3 + (ord(c) % 50) for c in (text or "x")]

        torch.manual_seed(42)
        bb = _ExportableTapBackbone(vocab_size=64, hidden_size=16).eval()
        head = HybridSetAttentionHead(
            hidden_size=16,
            num_layers=4,
            width=16,
            sab_heads=2,
            sab_ffn=32,
            scalar_mix_stride=2,
            use_scalar_mix=True,
            per_type_scalar_mix=True,
        ).float().eval()
        cal_a = [0.25, -0.15, 0.35]
        cal_b = [0.10, 0.05, 0.0]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            onnx_file = root / "herb_backbone_fp32.onnx"
            dummy_ids = torch.tensor([[2, 5, 6, 7, 0], [2, 8, 9, 0, 0]], dtype=torch.long)
            dummy_mask = torch.tensor([[True, True, True, True, False], [True, True, True, False, False]], dtype=torch.bool)
            torch.onnx.export(
                bb,
                (dummy_ids, dummy_mask),
                str(onnx_file),
                input_names=["input_ids", "attention_mask"],
                output_names=["stacked_taps"],
                dynamic_axes={
                    "input_ids": {0: "batch", 1: "seq"},
                    "attention_mask": {0: "batch", 1: "seq"},
                    "stacked_taps": {1: "batch", 2: "seq"},
                },
                opset_version=18,
                dynamo=False,
            )
            save_file({k: v.contiguous() for k, v in head.state_dict().items()}, str(root / "joint_head.safetensors"))
            (root / "config.json").write_text(json.dumps({"hidden_size": 16, "num_hidden_layers": 4, "pad_token_id": 0}))
            (root / "joint_head_config.json").write_text(
                json.dumps(
                    {
                        "kind": "hybrid_sab",
                        "hidden_size": 16,
                        "num_layers": 4,
                        "width": 16,
                        "sab_heads": 2,
                        "sab_ffn": 32,
                        "scalar_mix_stride": 2,
                        "use_scalar_mix": True,
                        "per_type_scalar_mix": True,
                    }
                )
            )
            (root / "decision_config.json").write_text(
                json.dumps(
                    {
                        "render_format": "lean_start",
                        "layout": "state_first",
                        "sequence": "sequential",
                        "head_type": "hybrid_sab",
                        "noul_mask_verbalizer": False,
                        "cal_a": cal_a,
                        "cal_b": cal_b,
                        "max_seq_len": 256,
                    }
                )
            )

            tok = _Tok()
            runner = HerbOnnxCPU.from_pretrained(root, onnx_path=onnx_file, tokenizer=tok, intra_op_num_threads=1)

            # 1) Lean-format baseline: compare FP32 ONNX logits & calibrated probs against direct PyTorch reference (atol=1e-4)
            raw_s = runner._tokenize_state({"invoice": "paid", "via": "ach"})
            _, _, passes = runner._prepare_question_spec(
                raw_s,
                question="How was it paid?",
                options={"ach": "bank transfer", "card": "credit card", "wire": "wire"},
                kind="choice",
            )
            ids_0, u_len_0, q_span_0, o_spans_0, qt_0 = passes[0]
            onnx_raw = runner._score_spans_batch(passes, calibrate=False)[0]
            onnx_cal = runner._score_spans_batch(passes, calibrate=True)[0]
            with torch.no_grad():
                taps_pt = bb(
                    torch.tensor([ids_0], dtype=torch.long),
                    torch.ones((1, u_len_0), dtype=torch.bool),
                )
                captured = {idx: taps_pt[pos] for pos, idx in enumerate(head.scalar_mix.selected_indices)}
                h_pt = head.scalar_mix(captured, q_types=torch.tensor([qt_0], dtype=torch.long)).float()[0]
                qv = head.span_pool.pool_spans(h_pt, [q_span_0], role="question")
                ov = head.span_pool.pool_spans(h_pt, o_spans_0, role="option").unsqueeze(0)
                pt_raw = head.score_pooled(
                    qv,
                    ov,
                    torch.ones((1, len(o_spans_0)), dtype=torch.bool),
                    torch.tensor([qt_0], dtype=torch.long),
                    torch.tensor([len(o_spans_0)], dtype=torch.long),
                )[0]
                pt_cal = runner._apply_calibrator(pt_raw, q_type_id=qt_0, num_opts=len(o_spans_0))
            self.assertTrue(torch.allclose(onnx_raw, pt_raw, atol=1e-4))
            self.assertTrue(torch.allclose(F.softmax(onnx_cal, dim=-1), F.softmax(pt_cal, dim=-1), atol=1e-4))

            # 2) Mixed-length batch parity: short + long states padded together must match unpadded solo runs within 1e-4
            reqs = [
                {"state": "short", "question": "Pick?", "options": {"A": "alpha", "B": "beta"}},
                {
                    "state": "this is a substantially longer state context with many extra tokens to force right padding",
                    "question": "Is true?",
                },
                {"state": "medium context text here", "question": "Rate?", "levels": ["low", "mid", "high"]},
            ]
            solo_results = [runner.decide_batch([r], calibrate=True)[0] for r in reqs]
            batched_results = runner.decide_batch(reqs, batch_size=3, calibrate=True)
            for solo, bat in zip(solo_results, batched_results):
                self.assertEqual(solo["type"], bat["type"])
                for k, p_solo in solo["probabilities"].items():
                    self.assertAlmostEqual(float(p_solo), float(bat["probabilities"][k]), delta=1e-4)
