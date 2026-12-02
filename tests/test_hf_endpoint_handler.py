"""Unit tests for `deploy/hf_endpoint/handler.py` (no GPU / network / torch required)."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import math
import os
import struct
import sys
import types
import unittest
import wave
import zlib
from pathlib import Path
from unittest.mock import patch

HANDLER_PATH = Path(__file__).resolve().parents[1] / "deploy" / "hf_endpoint" / "handler.py"
SERVER_PATH = Path(__file__).resolve().parents[1] / "deploy" / "hf_endpoint" / "server.py"
CLIENT_PATH = Path(__file__).resolve().parents[1] / "deploy" / "hf_endpoint" / "client.py"

try:
    import numpy as _numpy  # noqa: F401
except ImportError:
    _numpy = None  # type: ignore[assignment]

try:
    import fastapi as _fastapi  # noqa: F401
    import httpx as _httpx  # noqa: F401
    from fastapi.testclient import TestClient

    _HAS_FASTAPI_TESTCLIENT = True
except ImportError:
    TestClient = None  # type: ignore[assignment]
    _HAS_FASTAPI_TESTCLIENT = False


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_handler_module():
    return _load_module("hf_endpoint_handler", HANDLER_PATH)


def _load_client_module():
    return _load_module("hf_endpoint_client", CLIENT_PATH)


def _load_server_module():
    return _load_module("hf_endpoint_server", SERVER_PATH)


class _FakeModel:
    def __init__(self, load_args: tuple, load_kwargs: dict) -> None:
        self.load_args = load_args
        self.load_kwargs = load_kwargs
        self.moved_to: str | None = None
        self.eval_called = False
        self.calls: list[tuple[str, tuple, dict]] = []
        self.vision_encoder = None
        self.audio_encoder = None
        self.box_head = None

    def to(self, device: str) -> "_FakeModel":
        self.moved_to = device
        return self

    def eval(self) -> "_FakeModel":
        self.eval_called = True
        return self

    def decide(self, *args, **kwargs) -> dict:
        self.calls.append(("decide", args, kwargs))
        return {"type": kwargs.get("kind") or "choice", "ok": True, "orders": kwargs.get("orders")}

    def box(self, *args, **kwargs) -> dict:
        self.calls.append(("box", args, kwargs))
        return {
            "type": "box",
            "top": 0.1,
            "left": 0.2,
            "bottom": 0.8,
            "right": 0.9,
            "confidence": 0.94,
            "input_tokens": 19,
        }

    def ask_many(self, *args, **kwargs) -> list[dict]:
        self.calls.append(("ask_many", args, kwargs))
        out = []
        for q in args[1]:
            if isinstance(q, dict) and q.get("type") == "choice":
                opts = q.get("options") or q.get("criteria") or {"a": "A", "b": "B"}
                keys = list(opts.keys()) if isinstance(opts, dict) else [str(x) for x in opts]
                if set(keys) == {"angry", "calm", "excited"}:
                    probs = {"angry": 0.15, "calm": 0.8, "excited": 0.05}
                    best = "calm"
                else:
                    probs = {k: (0.85 if idx == 0 else 0.15 / max(1, len(keys) - 1)) for idx, k in enumerate(keys)}
                    best = keys[0]
                out.append(
                    {
                        "type": "choice",
                        "choice": best,
                        "probabilities": probs,
                        "truncated": False,
                        "dropped_state_tokens": 0,
                        "input_tokens": 35,
                    }
                )
            elif isinstance(q, dict) and q.get("type") == "score":
                lvls = q.get("levels") or q.get("criteria") or ["0", "1", "2", "3"]
                keys = list(lvls.keys()) if isinstance(lvls, dict) else [str(i) for i in range(len(lvls))]
                if len(keys) == 3:
                    probs = {keys[0]: 0.1, keys[1]: 0.1, keys[2]: 0.8}
                    expected = 1.7
                else:
                    probs = {
                        k: (0.85 if idx == len(keys) - 1 else 0.15 / max(1, len(keys) - 1))
                        for idx, k in enumerate(keys)
                    }
                    expected = 2.7
                out.append(
                    {
                        "type": "score",
                        "score": keys[-1],
                        "expected": expected,
                        "probabilities": probs,
                        "truncated": False,
                        "dropped_state_tokens": 0,
                        "input_tokens": 42,
                    }
                )
            else:
                out.append(
                    {
                        "type": "noul",
                        "value": True,
                        "probabilities": {"false": 0.08, "true": 0.92},
                        "truncated": False,
                        "dropped_state_tokens": 0,
                        "input_tokens": 28,
                        "ok": True,
                    }
                )
        return out

    def decide_batch(self, *args, **kwargs) -> list[dict]:
        self.calls.append(("decide_batch", args, kwargs))
        return [{"type": "choice", "ok": True} for _ in args[0]]


def _make_fake_modules(*, cuda_available: bool = True, model_cls: type[_FakeModel] = _FakeModel):
    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16_sentinel"
    fake_torch.float16 = "fp16_sentinel"
    fake_torch.float32 = "fp32_sentinel"
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: cuda_available)

    created: list[_FakeModel] = []

    class _FakeAutoModelForMultipleChoice:
        @staticmethod
        def from_pretrained(*args, **kwargs) -> _FakeModel:
            m = model_cls(args, kwargs)
            created.append(m)
            return m

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoModelForMultipleChoice = _FakeAutoModelForMultipleChoice

    return {"torch": fake_torch, "transformers": fake_transformers}, created


class _FakeVLModel(_FakeModel):
    def __init__(self, load_args: tuple, load_kwargs: dict) -> None:
        super().__init__(load_args, load_kwargs)
        self.vision_encoder = object()

    def decide(self, *args, **kwargs) -> dict:
        self.calls.append(("decide", args, kwargs))
        kind = kwargs.get("kind") or ("choice" if kwargs.get("options") else "noul")
        if kind == "noul":
            return {"verdict": True, "score": 0.91, "probabilities": {"true": 0.91, "false": 0.09}, "input_tokens": 25}
        if kind == "score":
            return {"score": "2", "expected": 1.8, "probabilities": {"0": 0.1, "1": 0.1, "2": 0.8}, "input_tokens": 30}
        return {"choice": "a", "probabilities": {"a": 0.85, "b": 0.15}, "input_tokens": 28}

    def ask_many(self, *args, **kwargs) -> list[dict]:
        self.calls.append(("ask_many", args, kwargs))
        out = []
        for q in args[1]:
            qt = q.get("type") if isinstance(q, dict) else "noul"
            if qt == "choice":
                opts = q.get("options") or q.get("criteria") or {"a": "A", "b": "B"}
                keys = list(opts.keys()) if isinstance(opts, dict) else [str(x) for x in opts]
                probs = {k: (0.85 if idx == 0 else 0.15 / max(1, len(keys) - 1)) for idx, k in enumerate(keys)}
                out.append({"choice": keys[0], "probabilities": probs, "input_tokens": 35})
            elif qt == "score":
                lvls = q.get("levels") or q.get("criteria") or ["0", "1", "2"]
                keys = list(lvls.keys()) if isinstance(lvls, dict) else [str(i) for i in range(len(lvls))]
                probs = {k: (0.8 if idx == len(keys) - 1 else 0.2 / max(1, len(keys) - 1)) for idx, k in enumerate(keys)}
                out.append({"score": keys[-1], "expected": 1.8, "probabilities": probs, "input_tokens": 40})
            else:
                out.append({"verdict": True, "score": 0.92, "probabilities": {"true": 0.92, "false": 0.08}, "input_tokens": 28})
        return out


class _FakeOmniModel(_FakeVLModel):
    def __init__(self, load_args: tuple, load_kwargs: dict) -> None:
        super().__init__(load_args, load_kwargs)
        self.audio_encoder = object()


class _FakeBoxVLModel(_FakeVLModel):
    def __init__(self, load_args: tuple, load_kwargs: dict) -> None:
        super().__init__(load_args, load_kwargs)
        self.box_head = object()


def _make_test_png_bytes(width: int = 8, height: int = 8) -> bytes:
    raw_rows = b"".join(b"\x00" + (b"\x10\x40\xc0" * width) for _ in range(height))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_rows)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _make_test_wav_bytes(duration_s: float = 0.05, sample_rate: int = 16000) -> bytes:
    n_samples = max(1, int(round(duration_s * sample_rate)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        samples = [int(8000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)) for i in range(n_samples)]
        wf.writeframes(struct.pack(f"<{n_samples}h", *samples))
    return buf.getvalue()


class TestEndpointHandler(unittest.TestCase):
    def test_init_cuda_defaults_and_cpu_fallback(self) -> None:
        handler_mod = _load_handler_module()

        mods_cuda, created_cuda = _make_fake_modules(cuda_available=True)
        with patch.dict(sys.modules, mods_cuda), patch.dict(os.environ, {}, clear=True):
            h = handler_mod.EndpointHandler("/repository")
            self.assertEqual(h.device, "cuda")
            self.assertEqual(len(created_cuda), 1)
            m = created_cuda[0]
            self.assertEqual(m.load_args, ("/repository",))
            self.assertTrue(m.load_kwargs["trust_remote_code"])
            self.assertEqual(m.load_kwargs["dtype"], "bf16_sentinel")
            self.assertEqual(m.load_kwargs["on_overflow"], "truncate")
            self.assertEqual(m.moved_to, "cuda")
            self.assertTrue(m.eval_called)

        mods_cpu, created_cpu = _make_fake_modules(cuda_available=False)
        with patch.dict(sys.modules, mods_cpu), patch.dict(os.environ, {}, clear=True):
            h_cpu = handler_mod.EndpointHandler("")
            self.assertEqual(h_cpu.device, "cpu")
            m_cpu = created_cpu[0]
            self.assertEqual(m_cpu.load_args, ("ericlewis/herb-150m",))
            self.assertEqual(m_cpu.load_kwargs["dtype"], "fp32_sentinel")
            self.assertEqual(m_cpu.moved_to, "cpu")

    def test_init_env_overrides(self) -> None:
        handler_mod = _load_handler_module()
        mods, created = _make_fake_modules(cuda_available=True)
        compile_calls: list[str] = []
        mark_calls: list[bool] = []
        mods["torch"].compiler = types.SimpleNamespace(cudagraph_mark_step_begin=lambda: mark_calls.append(True))

        env = {
            "HERB_DTYPE": "float32",
            "HERB_QUANTIZE": "fp8",
            "HERB_QUANTIZE_COMPUTE": "w8a8",
            "HERB_COMPILE": "1",
            "HERB_COMPILE_MODE": "reduce-overhead",
            "HERB_MAX_SEQ_LEN": "32768",
            "HERB_DEFAULT_ORDERS": "4",
            "HERB_ON_OVERFLOW": "error",
        }
        with patch.dict(sys.modules, mods), patch.dict(os.environ, env, clear=True):
            # Attach compile + verify on _FakeModel dynamically for this test
            def _compile(self_m, *, mode: str = "reduce-overhead"):
                compile_calls.append(mode)
                return self_m

            def _verify(self_m, state, question, **kw):
                self_m.calls.append(("verify", (state, question), kw))
                return {"type": "noul", "value": False, "probabilities": {"true": 0.1, "false": 0.9}}

            with patch.object(_FakeModel, "compile", _compile, create=True), patch.object(
                _FakeModel, "verify", _verify, create=True
            ):
                h = handler_mod.EndpointHandler("/repo")
                m = created[0]
                self.assertEqual(m.load_kwargs["dtype"], "fp32_sentinel")
                self.assertEqual(m.load_kwargs["quantize"], "fp8")
                self.assertEqual(m.load_kwargs["quantize_compute"], "w8a8")
                self.assertNotIn("compile_layers", m.load_kwargs)
                self.assertEqual(compile_calls, ["reduce-overhead"])
                self.assertEqual(m.calls[0][0], "verify")
                self.assertEqual(m.calls[0][1], ("warmup", "warmup?"))
                self.assertEqual(len(mark_calls), 1)
                self.assertEqual(m.load_kwargs["max_seq_len"], 32768)
                self.assertEqual(m.load_kwargs["on_overflow"], "error")
                self.assertEqual(h.default_orders, 4)

                h({"state": "s", "question": "q?"})
                self.assertEqual(len(mark_calls), 2)

    def test_single_choice_verify_and_score_payloads(self) -> None:
        handler_mod = _load_handler_module()
        mods, created = _make_fake_modules(cuda_available=True)
        with patch.dict(sys.modules, mods), patch.dict(os.environ, {}, clear=True):
            h = handler_mod.EndpointHandler("/repo")
            m = created[0]

            # Flat choice payload
            res_choice = h(
                {
                    "state": {"amount": 650},
                    "question": "Next action?",
                    "options": {"a": "Approve", "b": "Escalate"},
                    "orders": 4,
                    "calibrate": False,
                }
            )
            self.assertTrue(res_choice["ok"])
            name, args, kw = m.calls[-1]
            self.assertEqual(name, "decide")
            self.assertEqual(args, ({"amount": 650}, "Next action?"))
            self.assertEqual(kw["options"], {"a": "Approve", "b": "Escalate"})
            self.assertEqual(kw["orders"], 4)
            self.assertIs(kw["calibrate"], False)

            # HF envelope with verify -> noul normalization & parameter override
            payload = {
                "inputs": {"state": "Paid.", "question": "Unpaid?", "orders": 1},
                "parameters": {"kind": "verify", "orders": 2, "on_overflow": "error"},
            }
            h(payload)
            _, args, kw = m.calls[-1]
            self.assertEqual(args, ("Paid.", "Unpaid?"))
            self.assertEqual(kw["kind"], "noul")
            self.assertEqual(kw["orders"], 2)
            self.assertEqual(kw["on_overflow"], "error")
            # Caller dict was not mutated
            self.assertIn("inputs", payload)
            self.assertIn("parameters", payload)

            # Score payload
            h(
                {
                    "state": "Great answer",
                    "question": "Rate",
                    "type": "score",
                    "levels": ["poor", "fair", "good", "excellent"],
                }
            )
            _, args, kw = m.calls[-1]
            self.assertEqual(kw["kind"], "score")
            self.assertEqual(kw["levels"], ["poor", "fair", "good", "excellent"])

    def test_ask_many_and_decide_batch(self) -> None:
        handler_mod = _load_handler_module()
        mods, created = _make_fake_modules(cuda_available=True)
        with patch.dict(sys.modules, mods), patch.dict(os.environ, {}, clear=True):
            h = handler_mod.EndpointHandler("/repo")
            m = created[0]

            out_many = h(
                {
                    "inputs": {"state": "ctx", "questions": ["q1", "q2"]},
                    "parameters": {"batch_size": 8, "max_batch_tokens": 4096, "orders": 4},
                }
            )
            self.assertEqual(len(out_many), 2)
            name, args, kw = m.calls[-1]
            self.assertEqual(name, "ask_many")
            self.assertEqual(args, ("ctx", ["q1", "q2"]))
            self.assertEqual(kw["batch_size"], 8)
            self.assertEqual(kw["max_batch_tokens"], 4096)
            self.assertEqual(kw["orders"], 4)

            out_batch = h({"requests": [{"state": "s1", "question": "q1"}]})
            self.assertEqual(len(out_batch), 1)
            name, args, _ = m.calls[-1]
            self.assertEqual(name, "decide_batch")
            self.assertEqual(args[0], [{"state": "s1", "question": "q1"}])

            out_batch_env = h(
                {
                    "inputs": [{"state": "s1", "question": "q1"}, {"state": "s2", "question": "q2"}],
                    "parameters": {"orders": 4},
                }
            )
            self.assertEqual(len(out_batch_env), 2)
            name, args, kw = m.calls[-1]
            self.assertEqual(name, "decide_batch")
            self.assertEqual(len(args[0]), 2)
            self.assertEqual(kw["orders"], 4)

    def test_keyed_questions_predict_and_client(self) -> None:
        handler_mod = _load_handler_module()
        client_mod = _load_client_module()
        mods, created = _make_fake_modules(cuda_available=True)
        with patch.dict(sys.modules, mods), patch.dict(os.environ, {}, clear=True):
            h = handler_mod.EndpointHandler("/repo")
            m = created[0]

            out = h(
                {
                    "state": "The customer asks for a refund of a duplicate payment.",
                    "questions": {
                        "refund": {"type": "noul", "instructions": "Does the customer request a refund?"},
                        "rail": {
                            "type": "choice",
                            "instructions": "Which rail?",
                            "criteria": {"ach": "ACH", "card": "Card"},
                        },
                        "urgency": {
                            "type": "score",
                            "criteria": ["Can wait", "This week", "Today", "Now"],
                        },
                    },
                }
            )
            self.assertIsInstance(out, dict)
            self.assertEqual(out["model"], "herb-150m")
            self.assertEqual(out["usage"], {"input_tokens": 28 + 35 + 42, "output_tokens": 0})
            self.assertEqual(set(out["answers"].keys()), {"refund", "rail", "urgency"})
            self.assertAlmostEqual(out["answers"]["refund"]["noul"], 0.92)
            self.assertAlmostEqual(out["answers"]["rail"]["confidence"], 0.70, places=6)
            self.assertIsInstance(out["answers"]["urgency"]["score"], float)
            self.assertAlmostEqual(out["answers"]["urgency"]["score"], 2.7, places=6)
            self.assertEqual(
                out["answers"]["urgency"]["legend"],
                {"0": "Can wait", "1": "This week", "2": "Today", "3": "Now"},
            )
            self.assertAlmostEqual(out["answers"]["urgency"]["confidence"], 0.70, places=6)
            name, args, _ = m.calls[-1]
            self.assertEqual(name, "ask_many")
            self.assertEqual(args[0], "The customer asks for a refund of a duplicate payment.")
            self.assertEqual(len(args[1]), 3)
            self.assertEqual(args[1][0]["type"], "noul")
            self.assertEqual(args[1][1]["options"], {"ach": "ACH", "card": "Card"})
            self.assertEqual(args[1][2]["levels"], ["Can wait", "This week", "Today", "Now"])
            self.assertEqual(args[1][2]["question"], "")

            server_src = SERVER_PATH.read_text()
            self.assertIn('"/v1/predict"', server_src)
            self.assertIn('"/v1/systemone"', server_src)
            self.assertIn('"/v1/models"', server_src)

            # HF envelope wrapping keyed questions
            out_env = h(
                {
                    "inputs": {
                        "state": "Paid via ACH.",
                        "questions": {"unpaid": {"type": "verify", "instructions": "Is it unpaid?"}},
                    },
                    "parameters": {"orders": 2},
                }
            )
            self.assertIn("unpaid", out_env["answers"])
            _, args_env, kw_env = m.calls[-1]
            self.assertEqual(args_env[1][0]["type"], "noul")
            self.assertEqual(kw_env["orders"], 2)

        # Verify HerbEndpointClient.predict request URL & JSON payload
        captured: dict[str, object] = {}

        class _FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        def _fake_urlopen(req, timeout=0):
            captured["url"] = req.full_url
            captured["body"] = json.loads(req.data.decode("utf-8"))
            captured["timeout"] = timeout
            return _FakeResp(json.dumps({"answers": {"refund": {"type": "noul", "value": True}}}).encode("utf-8"))

        client = client_mod.HerbEndpointClient("https://example.endpoints.huggingface.cloud/")
        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            res = client.predict(
                "The customer asks for a refund of a duplicate payment.",
                {"refund": {"type": "noul", "instructions": "Does the customer request a refund?"}},
            )
        self.assertTrue(res["answers"]["refund"]["value"])
        self.assertEqual(captured["url"], "https://example.endpoints.huggingface.cloud/v1/predict")
        self.assertEqual(
            captured["body"],
            {
                "state": "The customer asks for a refund of a duplicate payment.",
                "questions": {"refund": {"type": "noul", "instructions": "Does the customer request a refund?"}},
            },
        )

    def test_invalid_payloads_raise_value_error(self) -> None:
        handler_mod = _load_handler_module()
        mods, _ = _make_fake_modules(cuda_available=True)
        with patch.dict(sys.modules, mods), patch.dict(os.environ, {}, clear=True):
            h = handler_mod.EndpointHandler("/repo")
            with self.assertRaises(ValueError):
                h({})
            with self.assertRaises(ValueError):
                h({"state": "only state"})
            with self.assertRaises(ValueError):
                h(["not", "a", "dict"])  # type: ignore[arg-type]

    def test_systemone_strict_contract_models_and_client(self) -> None:
        handler_mod = _load_handler_module()
        client_mod = _load_client_module()
        mods, created = _make_fake_modules(cuda_available=True)

        env = {
            "HERB_MODEL_NAME": "herb-150m",
            "HERB_MODEL_ALIASES": "jev-compat, herb-custom",
            "HERB_MODEL_DESCRIPTION": "Custom Herb model.",
            "HERB_MODEL_RELEASE_DATE": "2026-11-29",
            "HERB_STANDARD_MAX_SEQ_LEN": "8192",
            "HERB_LONG_CONTEXT_MAX_SEQ_LEN": "32768",
        }
        with patch.dict(sys.modules, mods), patch.dict(os.environ, env, clear=True):
            h = handler_mod.EndpointHandler("/repo")
            m = created[0]

            models_resp = h.list_models()
            self.assertEqual(set(models_resp.keys()), {"models"})
            names = [entry["name"] for entry in models_resp["models"]]
            self.assertEqual(names, ["herb-150m", "herb-latest", "jev-compat", "herb-custom"])
            self.assertEqual(models_resp["models"][0]["description"], "Custom Herb model.")
            self.assertEqual(models_resp["models"][0]["release_date"], "2026-11-29")

            resp = h.systemone(
                {
                    "model": "herb-latest",
                    "state": "I was charged twice for my subscription this month.",
                    "questions": {
                        "billing": {
                            "type": "noul",
                            "instructions": "Is this message about billing?",
                            "criteria": {"true": None, "false": "Not about billing"},
                        },
                        "tone": {
                            "type": "choice",
                            "instructions": "What is the tone?",
                            "criteria": {
                                "angry": None,
                                "calm": "A neutral or polite message",
                                "excited": "An enthusiastic message",
                            },
                        },
                        "urgency": {
                            "type": "score",
                            "instructions": "How urgent is this message?",
                            "criteria": ["Can wait", "Needs attention this week", "Needs attention today"],
                        },
                    },
                },
                long_context=True,
            )

            self.assertEqual(set(resp.keys()), {"model", "answers", "usage"})
            self.assertEqual(resp["model"], "herb-150m")
            self.assertEqual(resp["usage"], {"input_tokens": 28 + 35 + 42, "output_tokens": 0})

            billing = resp["answers"]["billing"]
            self.assertEqual(set(billing.keys()), {"type", "noul"})
            self.assertEqual(billing["type"], "noul")
            self.assertAlmostEqual(billing["noul"], 0.92, places=6)

            tone = resp["answers"]["tone"]
            self.assertEqual(set(tone.keys()), {"type", "choice", "confidence", "probabilities"})
            self.assertEqual(tone["choice"], "calm")
            self.assertAlmostEqual(tone["confidence"], 0.70, places=6)

            urgency = resp["answers"]["urgency"]
            self.assertEqual(set(urgency.keys()), {"type", "score", "confidence", "legend", "probabilities"})
            self.assertIsInstance(urgency["score"], float)
            self.assertAlmostEqual(urgency["score"], 1.7, places=6)
            self.assertAlmostEqual(urgency["confidence"], 0.55, places=6)
            self.assertEqual(
                urgency["legend"],
                {"0": "Can wait", "1": "Needs attention this week", "2": "Needs attention today"},
            )

            # Verify noul null-criteria stripping and long_context max_seq_len propagation
            _, args, kw = m.calls[-1]
            self.assertEqual(args[1][0]["criteria"], {"false": "Not about billing"})
            self.assertEqual(kw["max_seq_len"], 32768)

            # Standard context uses HERB_STANDARD_MAX_SEQ_LEN when long_context=False
            h.systemone(
                {
                    "model": "herb-150m",
                    "state": "short",
                    "questions": {"q": {"type": "noul", "instructions": "ok?"}},
                },
                long_context=False,
            )
            _, _, kw_std = m.calls[-1]
            self.assertEqual(kw_std["max_seq_len"], 8192)

            # Unknown model rejected
            with self.assertRaisesRegex(ValueError, "Unknown model"):
                h.systemone(
                    {
                        "model": "unknown-model",
                        "state": "text",
                        "questions": {"q": {"type": "noul"}},
                    }
                )

            # Assets and box rejected
            with self.assertRaisesRegex(ValueError, "Image assets"):
                h.systemone(
                    {
                        "model": "herb-150m",
                        "state": "photo",
                        "questions": {"q": {"type": "noul"}},
                        "assets": {"photo": {"type": "image", "format": "png", "data_base64": "AA=="}},
                    }
                )
            with self.assertRaisesRegex(ValueError, "Box questions"):
                h.systemone(
                    {
                        "model": "herb-150m",
                        "state": "photo",
                        "questions": {"rect": {"type": "box", "instructions": "Locate box."}},
                    }
                )

        # HERB_ALLOW_ANY_MODEL=1 permits arbitrary model names
        with patch.dict(sys.modules, mods), patch.dict(os.environ, {"HERB_ALLOW_ANY_MODEL": "1"}, clear=True):
            h_any = handler_mod.EndpointHandler("/repo")
            res_any = h_any.systemone(
                {
                    "model": "jev-latest",
                    "state": "hello",
                    "questions": {"q": {"type": "noul"}},
                }
            )
            self.assertEqual(res_any["model"], "herb-150m")

        # Verify HerbEndpointClient.models() and systemone()
        captured_calls: list[dict[str, object]] = []

        class _FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        def _fake_urlopen(req, timeout=0):
            captured_calls.append(
                {
                    "url": req.full_url,
                    "method": req.get_method(),
                    "headers": {k.lower(): v for k, v in req.header_items()},
                    "body": json.loads(req.data.decode("utf-8")) if req.data else None,
                }
            )
            if req.full_url.endswith("/v1/models"):
                return _FakeResp(
                    json.dumps(
                        {"models": [{"name": "herb-150m", "description": "Herb", "release_date": "2026-11-29"}]}
                    ).encode("utf-8")
                )
            return _FakeResp(
                json.dumps(
                    {
                        "model": "herb-150m",
                        "answers": {"q": {"type": "noul", "noul": 0.9}},
                        "usage": {"input_tokens": 10, "output_tokens": 0},
                    }
                ).encode("utf-8")
            )

        client = client_mod.HerbEndpointClient("https://example.endpoints.huggingface.cloud/", api_token="tok-123")
        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            m_res = client.models()
            s_res = client.systemone(
                "Duplicate payment.",
                {"q": {"type": "noul", "instructions": "Billing?"}},
                model="herb-latest",
                long_context=True,
            )
        self.assertEqual(m_res["models"][0]["name"], "herb-150m")
        self.assertEqual(s_res["answers"]["q"]["noul"], 0.9)
        self.assertEqual(captured_calls[0]["url"], "https://example.endpoints.huggingface.cloud/v1/models")
        self.assertEqual(captured_calls[0]["method"], "GET")
        self.assertEqual(captured_calls[1]["url"], "https://example.endpoints.huggingface.cloud/v1/systemone")
        self.assertEqual(captured_calls[1]["method"], "POST")
        self.assertEqual(
            captured_calls[1]["headers"]["typesafe-danger-zone-long-context"],  # type: ignore[index]
            "true",
        )
        self.assertEqual(
            captured_calls[1]["headers"]["authorization"],  # type: ignore[index]
            "Bearer tok-123",
        )
        self.assertEqual(
            captured_calls[1]["body"],
            {
                "model": "herb-latest",
                "state": "Duplicate payment.",
                "questions": {"q": {"type": "noul", "instructions": "Billing?"}},
            },
        )

    def test_deploy_rust_runtime_container_spec_and_env(self) -> None:
        fake_hf = types.ModuleType("huggingface_hub")
        fake_hf.CommitOperationAdd = object
        fake_hf.HfApi = object
        fake_hf.create_inference_endpoint = lambda *a, **kw: None
        fake_hf.get_inference_endpoint = lambda *a, **kw: None
        fake_hf.get_token = lambda: None
        fake_hf_err = types.ModuleType("huggingface_hub.errors")
        fake_hf_err.HfHubHTTPError = Exception
        deploy_path = Path(__file__).resolve().parents[1] / "deploy" / "hf_endpoint" / "deploy.py"
        with patch.dict(sys.modules, {"huggingface_hub": fake_hf, "huggingface_hub.errors": fake_hf_err}):
            deploy_mod = _load_module("hf_endpoint_deploy_test", deploy_path)
            args = deploy_mod.parse_args(
                [
                    "--runtime",
                    "rust",
                    "--image-url",
                    "ghcr.io/ericlewis/herb-serve:rust-cu126",
                    "--env",
                    "HERB_BATCH_WAIT_US=250",
                ]
            )
            img, cmd, cargs = deploy_mod._custom_container_spec(args)
            env = deploy_mod._parse_env_vars(args)
            self.assertEqual(img["url"], "ghcr.io/ericlewis/herb-serve:rust-cu126")
            self.assertEqual(cmd, ["/usr/local/bin/herb-serve"])
            self.assertEqual(cargs, ["--host", "0.0.0.0", "--port", "8000"])
            self.assertEqual(env["HF_MODEL_DIR"], "/repository")
            self.assertEqual(env["HERB_DEVICE"], "cuda")
            self.assertEqual(env["HERB_DTYPE"], "auto")
            self.assertEqual(env["HERB_BATCH_WAIT_US"], "250")

    def test_deploy_playground_runtime_guardrails_dry_run_and_scaling_preserve(self) -> None:
        fake_hf = types.ModuleType("huggingface_hub")
        fake_hf.CommitOperationAdd = object
        fake_hf.HfApi = lambda: (_ for _ in ()).throw(AssertionError("HfApi should not be instantiated in --dry-run"))
        fake_hf.create_inference_endpoint = lambda *a, **kw: None
        fake_hf.get_inference_endpoint = lambda *a, **kw: None
        fake_hf.get_token = lambda: None
        fake_hf_err = types.ModuleType("huggingface_hub.errors")
        fake_hf_err.HfHubHTTPError = Exception
        deploy_path = Path(__file__).resolve().parents[1] / "deploy" / "hf_endpoint" / "deploy.py"
        with patch.dict(sys.modules, {"huggingface_hub": fake_hf, "huggingface_hub.errors": fake_hf_err}):
            deploy_mod = _load_module("hf_endpoint_deploy_guardrails_test", deploy_path)

            # 1. Protected herb-150m-rs refuses bare herb-serve / rust runtime without --allow-unsafe-overwrite
            unsafe_args = deploy_mod.parse_args(
                [
                    "--name",
                    "herb-150m-rs",
                    "--runtime",
                    "rust",
                    "--image-url",
                    "ghcr.io/ericlewis/herb-serve:rust-cu126",
                ]
            )
            with self.assertRaises(ValueError):
                deploy_mod.validate_deploy_safety(unsafe_args)

            # 2. Override flag allows explicit unsafe overwrite if truly desired
            forced_args = deploy_mod.parse_args(
                [
                    "--name",
                    "herb-150m-rs",
                    "--runtime",
                    "rust",
                    "--image-url",
                    "ghcr.io/ericlewis/herb-serve:rust-cu126",
                    "--allow-unsafe-overwrite",
                ]
            )
            deploy_mod.validate_deploy_safety(forced_args)

            # 3. Playground runtime preserves native entrypoint, redacts password, and preserves existing scaling
            pg_args = deploy_mod.parse_args(
                [
                    "--name",
                    "herb-150m-rs",
                    "--runtime",
                    "playground",
                    "--image-url",
                    "ghcr.io/ericlewis/typesafe-playground:herb-sha-3a7dbfd",
                    "--revision",
                    "6bff1d3c",
                    "--registry-username",
                    "ericlewis",
                    "--registry-password",
                    "ghp_super_secret_should_redact",
                    "--dry-run",
                ]
            )
            plan = deploy_mod.build_deploy_plan(
                pg_args,
                revision="6bff1d3c",
                existing_raw={"compute": {"scaling": {"minReplica": 1, "maxReplica": 8, "scaleToZeroTimeout": 30}}},
            )
            self.assertEqual(plan["runtime"], "playground")
            self.assertEqual(plan["container_command"], [])
            self.assertEqual(plan["container_args"], [])
            self.assertEqual(plan["custom_image"]["credentials"]["password"], "<redacted>")
            self.assertEqual(plan["scaling"], {"min_replica": 1, "max_replica": 8, "scale_to_zero_timeout": None})
            self.assertEqual(plan["env"]["HERB_DTYPE"], "auto")

            # 4. --dry-run exits 0 cleanly without instantiating HfApi
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = deploy_mod.main(
                    [
                        "--name",
                        "herb-150m-rs",
                        "--runtime",
                        "playground",
                        "--image-url",
                        "ghcr.io/ericlewis/typesafe-playground:herb-sha-3a7dbfd",
                        "--dry-run",
                    ]
                )
            self.assertEqual(rc, 0)
            out_json = json.loads(buf.getvalue())
            self.assertTrue(out_json["dry_run"])

            # 5. Turnkey --preset herb-380m-rs L4 launch spec (rust-sha-cc2b598, HERB_WARMUP=1, CLI overrides respected)
            buf380 = io.StringIO()
            with patch("sys.stdout", buf380):
                rc380 = deploy_mod.main(
                    [
                        "--preset",
                        "herb-380m-rs",
                        "--revision",
                        "deadbeef",
                        "--dry-run",
                    ]
                )
            self.assertEqual(rc380, 0)
            plan380 = json.loads(buf380.getvalue())
            self.assertTrue(plan380["dry_run"])
            self.assertEqual(plan380["name"], "herb-380m-rs")
            self.assertEqual(plan380["repository"], "ericlewis/herb-380m")
            self.assertEqual(plan380["revision"], "deadbeef")
            self.assertEqual(plan380["runtime"], "rust")
            self.assertEqual(plan380["custom_image"]["url"], "ghcr.io/ericlewis/herb-serve:rust-sha-b016597")
            self.assertEqual(plan380["custom_image"]["port"], 8000)
            self.assertEqual(plan380["scaling"], {"min_replica": 1, "max_replica": 5, "scale_to_zero_timeout": None})
            self.assertEqual(plan380["env"]["HERB_WARMUP"], "true")
            self.assertEqual(plan380["env"]["HERB_DTYPE"], "auto")
            preset_args = deploy_mod.parse_args(["--preset", "herb-380m-rs", "--max-replica", "2"])
            self.assertEqual(preset_args.instance_type, "nvidia-l4")
            self.assertEqual(preset_args.min_replica, 1)
            self.assertEqual(preset_args.max_replica, 2)

            # 6. Always-on production guardrail refuses --min-replica 0 on prod endpoints unless overridden
            self.assertEqual(deploy_mod.DEFAULT_MIN_REPLICA, 1)
            for prod_name, rt, img in [
                ("herb-150m-rs", "playground", "ghcr.io/ericlewis/typesafe-playground:herb-sha-3a7dbfd"),
                ("herb-omni", "rust", "ghcr.io/ericlewis/herb-serve:rust-sha-cc2b598"),
                ("herb-380m-rs", "rust", "ghcr.io/ericlewis/herb-serve:rust-sha-cc2b598"),
            ]:
                bad_s2z = deploy_mod.parse_args(
                    ["--name", prod_name, "--runtime", rt, "--image-url", img, "--min-replica", "0"]
                )
                with self.assertRaises(ValueError):
                    deploy_mod.validate_deploy_safety(bad_s2z)
                ok_override = deploy_mod.parse_args(
                    [
                        "--name",
                        prod_name,
                        "--runtime",
                        rt,
                        "--image-url",
                        img,
                        "--min-replica",
                        "0",
                        "--allow-unsafe-overwrite",
                    ]
                )
                deploy_mod.validate_deploy_safety(ok_override)
            self.assertEqual(out_json["scaling"]["max_replica"], 5)

    def test_export_quants_accepts_local_source_dir(self) -> None:
        export_path = Path(__file__).resolve().parents[1] / "deploy" / "hf_endpoint" / "export_quants.py"
        export_mod = _load_module("hf_endpoint_export_quants_test", export_path)
        args = export_mod.parse_args(
            [
                "--source-dir",
                "/tmp/staged_v114",
                "--revision",
                "v1.1.4",
                "--work-dir",
                "/tmp/out_quants",
            ]
        )
        self.assertEqual(args.source_dir, "/tmp/staged_v114")
        self.assertEqual(args.revision, "v1.1.4")
        self.assertEqual(args.work_dir, "/tmp/out_quants")
        self.assertFalse(args.push)

    def test_deploy_max_seq_len_and_omni_v3_preset(self) -> None:
        fake_hf = types.ModuleType("huggingface_hub")
        fake_hf.CommitOperationAdd = object
        fake_hf.HfApi = object
        fake_hf.create_inference_endpoint = lambda *a, **kw: None
        fake_hf.get_inference_endpoint = lambda *a, **kw: None
        fake_hf.get_token = lambda: None
        fake_hf_err = types.ModuleType("huggingface_hub.errors")
        fake_hf_err.HfHubHTTPError = Exception

        deploy_path = Path(__file__).resolve().parents[1] / "deploy" / "hf_endpoint" / "deploy.py"
        with patch.dict(sys.modules, {"huggingface_hub": fake_hf, "huggingface_hub.errors": fake_hf_err}):
            deploy_mod = _load_module("hf_endpoint_deploy_max_seq_test", deploy_path)
            args_150 = deploy_mod.parse_args(["--preset", "herb-150m-rs", "--dry-run"])
            env_150 = deploy_mod._parse_env_vars(args_150)
            self.assertEqual(args_150.repo, "ericlewis/herb-150m")
            self.assertEqual(args_150.revision, "33590c4daff703b2774b86b01f0047e78827613f")
            self.assertEqual(args_150.runtime, "playground")
            self.assertEqual(args_150.image_url, "ghcr.io/ericlewis/typesafe-playground:herb-sha-d045139")
            self.assertEqual(env_150["HERB_MAX_SEQ_LEN"], "32768")
            self.assertEqual(env_150["HERB_WARMUP"], "true")
            self.assertEqual(env_150["HERB_SPAN_ADAPTERS_DIR"], "/repository/adapters")
            self.assertEqual(env_150["HERB_MODEL_REVISION"], "33590c4")

            args_380 = deploy_mod.parse_args(["--preset", "herb-380m-rs", "--dry-run"])
            env_380 = deploy_mod._parse_env_vars(args_380)
            self.assertEqual(args_380.revision, "a59854484a1d7f177e36792590c6d6297f6fdb7e")
            self.assertEqual(env_380["HERB_MAX_SEQ_LEN"], "32768")
            self.assertEqual(env_380["HERB_WARMUP"], "true")
            self.assertEqual(env_380["HERB_MODEL_REVISION"], "a598544")

            args_v3 = deploy_mod.parse_args(["--preset", "herb-omni-v3-rs", "--dry-run"])
            env_v3 = deploy_mod._parse_env_vars(args_v3)
            self.assertEqual(args_v3.repo, "ericlewis/herb-omni-v3")
            self.assertEqual(args_v3.revision, "ec64f901f268a95f843722988b20495b0fee47ea")
            self.assertEqual(args_v3.min_replica, 1)
            self.assertEqual(env_v3["HERB_MAX_SEQ_LEN"], "32768")
            self.assertEqual(env_v3["HERB_MODEL_ID"], "herb-omni-v3")
            self.assertEqual(env_v3["HERB_MODEL_REVISION"], "ec64f90")
            self.assertIn("herb-omni-v3-rs", deploy_mod.PRODUCTION_ALWAYS_ON_ENDPOINTS)

            args_override = deploy_mod.parse_args(
                ["--runtime", "rust", "--max-seq-len", "32768", "--name", "herb-150m-staging"]
            )
            self.assertEqual(deploy_mod._parse_env_vars(args_override)["HERB_MAX_SEQ_LEN"], "32768")

    def test_deploy_ensure_endpoint_merges_live_env_without_wiping_metadata(self) -> None:
        captured: dict[str, object] = {}

        class _FakeEndpoint:
            def __init__(self, raw: dict) -> None:
                self.status = "running"
                self.url = "https://example.endpoints.huggingface.cloud"
                self.raw = raw

            def resume(self) -> None:
                raise AssertionError("running endpoint should not be resumed")

        class _FakeHfApi:
            def update_inference_endpoint(self, **kwargs):
                captured["update_kwargs"] = kwargs
                return _FakeEndpoint(
                    {
                        "compute": {"scaling": {"minReplica": kwargs["min_replica"], "maxReplica": kwargs["max_replica"]}},
                        "model": {"env": kwargs["env"]},
                    }
                )

        live_omni_raw = {
            "compute": {"scaling": {"minReplica": 1, "maxReplica": 5}},
            "model": {
                "env": {
                    "HF_MODEL_DIR": "/repository",
                    "HERB_DEVICE": "cuda",
                    "HERB_DTYPE": "auto",
                    "HERB_BATCH_WAIT_US": "500",
                    "HERB_WARMUP": "true",
                    "HERB_MAX_SEQ_LEN": "32768",
                    "HERB_MODEL_ID": "herb-omni-v3",
                    "HERB_MODEL_NAME": "herb-omni-v3",
                    "HERB_MODEL_ALIASES": "herb-omni-v3,herb-omni-v3-latest,ericlewis/herb-omni-v3,herb-omni,herb-omni-latest,herb-omni-340m,herb-omni-340M",
                    "HERB_MODEL_DESCRIPTION": "Herb-Omni v3 (EarlyInline + SpatialBoxHeadV3)",
                    "HERB_MODEL_RELEASE_DATE": "2026-12-02",
                    "HERB_MODEL_REVISION": "ec64f90",
                    "HERB_CUDA_GRAPH": "false",
                    "HERB_NATIVE_FP8_GEMM": "false",
                    "CUSTOM_SECRET_TOKEN": "super-secret-value",
                }
            },
        }

        fake_hf = types.ModuleType("huggingface_hub")
        fake_hf.CommitOperationAdd = object
        fake_hf.HfApi = _FakeHfApi
        fake_hf.create_inference_endpoint = lambda *a, **kw: None
        fake_hf.get_inference_endpoint = lambda **kw: _FakeEndpoint(live_omni_raw)
        fake_hf.get_token = lambda: None
        fake_hf_err = types.ModuleType("huggingface_hub.errors")
        fake_hf_err.HfHubHTTPError = Exception

        deploy_path = Path(__file__).resolve().parents[1] / "deploy" / "hf_endpoint" / "deploy.py"
        with patch.dict(sys.modules, {"huggingface_hub": fake_hf, "huggingface_hub.errors": fake_hf_err}):
            deploy_mod = _load_module("hf_endpoint_deploy_env_merge_test", deploy_path)

            # 1. Verify updated DEPLOY_PRESETS defaults when creating fresh endpoints (existing_raw=None)
            fresh_380 = deploy_mod._parse_env_vars(deploy_mod.parse_args(["--preset", "herb-380m-rs"]))
            self.assertEqual(fresh_380["HERB_CUDA_GRAPH"], "true")
            self.assertEqual(fresh_380["HERB_NATIVE_FP8_GEMM"], "false")
            fresh_v3 = deploy_mod._parse_env_vars(deploy_mod.parse_args(["--preset", "herb-omni-v3-rs"]))
            self.assertIn("herb-omni", fresh_v3["HERB_MODEL_ALIASES"].split(","))
            self.assertIn("herb-omni-340M", fresh_v3["HERB_MODEL_ALIASES"].split(","))

            # 2. Preset update preserves live endpoint metadata & full aliases while applying explicit CLI overrides
            args_v3 = deploy_mod.parse_args(
                [
                    "--preset",
                    "herb-omni-v3-rs",
                    "--image-url",
                    "ghcr.io/ericlewis/herb-serve:rust-sha-b016597",
                    "--max-seq-len",
                    "16384",
                    "--env",
                    "HERB_MODEL_REVISION=newsha1",
                ]
            )
            stdout_buf = io.StringIO()
            with patch("sys.stdout", stdout_buf):
                deploy_mod.ensure_endpoint(_FakeHfApi(), args_v3, revision="ec64f90")
            sent_env = captured["update_kwargs"]["env"]
            self.assertEqual(sent_env["HERB_MODEL_DESCRIPTION"], "Herb-Omni v3 (EarlyInline + SpatialBoxHeadV3)")
            self.assertEqual(sent_env["HERB_MODEL_RELEASE_DATE"], "2026-12-02")
            self.assertEqual(
                sent_env["HERB_MODEL_ALIASES"],
                "herb-omni-v3,herb-omni-v3-latest,ericlewis/herb-omni-v3,herb-omni,herb-omni-latest,herb-omni-340m,herb-omni-340M",
            )
            self.assertEqual(sent_env["HERB_CUDA_GRAPH"], "false")
            self.assertEqual(sent_env["HERB_NATIVE_FP8_GEMM"], "false")
            # Explicit CLI flags override existing live values
            self.assertEqual(sent_env["HERB_MAX_SEQ_LEN"], "16384")
            self.assertEqual(sent_env["HERB_MODEL_REVISION"], "newsha1")
            # Unredacted secret stays intact in API payload, never printed to stdout
            self.assertEqual(sent_env["CUSTOM_SECRET_TOKEN"], "super-secret-value")
            self.assertNotIn("super-secret-value", stdout_buf.getvalue())
            self.assertIn("<redacted>", stdout_buf.getvalue())

            # 2. build_deploy_plan with existing_raw applies identical merge and redacts secrets in plan JSON
            plan_v3 = deploy_mod.build_deploy_plan(args_v3, revision="ec64f90", existing_raw=live_omni_raw)
            self.assertEqual(plan_v3["env"]["HERB_MODEL_DESCRIPTION"], "Herb-Omni v3 (EarlyInline + SpatialBoxHeadV3)")
            self.assertEqual(plan_v3["env"]["CUSTOM_SECRET_TOKEN"], "<redacted>")

            # 3. 380m-rs preset + playground herb-150m-rs non-preset updates preserve live flags & adapters dir
            live_380_raw = {
                "compute": {"scaling": {"minReplica": 1, "maxReplica": 5}},
                "model": {
                    "env": {
                        "HERB_CUDA_GRAPH": "true",
                        "HERB_NATIVE_FP8_GEMM": "false",
                        "HERB_MODEL_RELEASE_DATE": "2026-12-01",
                        "HERB_MODEL_REVISION": "a598544",
                    }
                },
            }
            args_380 = deploy_mod.parse_args(["--preset", "herb-380m-rs", "--dry-run"])
            plan_380 = deploy_mod.build_deploy_plan(args_380, existing_raw=live_380_raw)
            self.assertEqual(plan_380["env"]["HERB_CUDA_GRAPH"], "true")
            self.assertEqual(plan_380["env"]["HERB_NATIVE_FP8_GEMM"], "false")
            self.assertEqual(plan_380["env"]["HERB_MODEL_RELEASE_DATE"], "2026-12-01")
            self.assertEqual(plan_380["env"]["HERB_MODEL_REVISION"], "a598544")
            self.assertEqual(plan_380["env"]["HERB_MAX_SEQ_LEN"], "32768")

            live_150_raw = {
                "compute": {"scaling": {"minReplica": 1, "maxReplica": 5}},
                "model": {
                    "env": {
                        "HERB_CUDA_GRAPH": "true",
                        "HERB_NATIVE_FP8_GEMM": "false",
                        "HERB_SPAN_ADAPTERS_DIR": "/repository/adapters",
                        "HERB_MODEL_RELEASE_DATE": "2026-12-01",
                        "HERB_MODEL_REVISION": "33590c4",
                        "HERB_MAX_SEQ_LEN": "32768",
                        "HERB_WARMUP": "true",
                    }
                },
            }
            args_150 = deploy_mod.parse_args(
                [
                    "--name",
                    "herb-150m-rs",
                    "--runtime",
                    "playground",
                    "--image-url",
                    "ghcr.io/ericlewis/typesafe-playground:herb-sha-f7fe974",
                ]
            )
            plan_150 = deploy_mod.build_deploy_plan(args_150, existing_raw=live_150_raw)
            self.assertEqual(plan_150["env"]["HERB_SPAN_ADAPTERS_DIR"], "/repository/adapters")
            self.assertEqual(plan_150["env"]["HERB_CUDA_GRAPH"], "true")
            self.assertEqual(plan_150["env"]["HERB_MODEL_REVISION"], "33590c4")
            self.assertEqual(plan_150["env"]["HERB_WARMUP"], "true")

            # 4. Older live endpoint missing HERB_MAX_SEQ_LEN still gets backfilled from preset without losing metadata
            legacy_380_raw = {
                "compute": {"scaling": {"minReplica": 1, "maxReplica": 5}},
                "model": {"env": {"HERB_MODEL_REVISION": "oldrev1"}},
            }
            backfilled_380 = deploy_mod.build_deploy_plan(
                deploy_mod.parse_args(["--preset", "herb-380m-rs", "--dry-run"]),
                existing_raw=legacy_380_raw,
            )
            self.assertEqual(backfilled_380["env"]["HERB_MODEL_REVISION"], "oldrev1")
            self.assertEqual(backfilled_380["env"]["HERB_MAX_SEQ_LEN"], "32768")


@unittest.skipUnless(_HAS_FASTAPI_TESTCLIENT, "fastapi + httpx not installed")
class TestSystemOneFastAPIServer(unittest.TestCase):
    def _make_client_context(self, env: dict[str, str] | None = None):
        mods, _ = _make_fake_modules(cuda_available=True)
        server_mod = _load_server_module()
        return mods, server_mod, env or {}

    def test_systemone_models_openapi_validation_and_auth(self) -> None:
        mods, server_mod, base_env = self._make_client_context()
        with patch.dict(sys.modules, mods), patch.dict(os.environ, base_env, clear=True):
            with TestClient(server_mod.app) as client:
                # Health + GET /v1/models
                r_health = client.get("/health")
                self.assertEqual(r_health.status_code, 200)
                self.assertEqual(r_health.json()["status"], "ok")

                r_models = client.get("/v1/models")
                self.assertEqual(r_models.status_code, 200)
                models_json = r_models.json()
                self.assertEqual(set(models_json.keys()), {"models"})
                self.assertGreaterEqual(len(models_json["models"]), 2)
                self.assertEqual(models_json["models"][0]["name"], "herb-150m")

                # OpenAPI schema contains TypeSafe paths & schemas
                openapi = client.get("/openapi.json").json()
                self.assertIn("/v1/systemone", openapi["paths"])
                self.assertIn("/v1/models", openapi["paths"])
                self.assertIn("HTTPBearer", openapi["components"]["securitySchemes"])
                schemas = openapi["components"]["schemas"]
                for name in ("SystemOneRequest", "SystemOneResponse", "ModelMetadataList"):
                    self.assertIn(name, schemas)

                # Happy path: mixed noul + choice + score, structured instructions, dict/list state
                r_ok = client.post(
                    "/v1/systemone",
                    headers={"TypeSafe-Danger-Zone-Long-Context": "true"},
                    json={
                        "model": "herb-latest",
                        "state": {"subject": "Duplicate charge", "items": [1, 2]},
                        "questions": {
                            "billing": {
                                "type": "noul",
                                "instructions": {"task": "Check billing"},
                                "criteria": {"true": "Billing issue", "false": None},
                            },
                            "tone": {
                                "type": "choice",
                                "instructions": None,
                                "criteria": {
                                    "angry": None,
                                    "calm": "Neutral or polite",
                                    "excited": ["Enthusiastic"],
                                },
                            },
                            "urgency": {
                                "type": "score",
                                "criteria": ["Can wait", "Needs attention this week", "Needs attention today"],
                            },
                        },
                    },
                )
                self.assertEqual(r_ok.status_code, 200, r_ok.text)
                body = r_ok.json()
                self.assertEqual(set(body.keys()), {"model", "answers", "usage"})
                self.assertEqual(body["model"], "herb-150m")
                self.assertEqual(body["usage"], {"input_tokens": 105, "output_tokens": 0})
                self.assertEqual(set(body["answers"]["billing"].keys()), {"type", "noul"})
                self.assertEqual(
                    set(body["answers"]["tone"].keys()), {"type", "choice", "confidence", "probabilities"}
                )
                self.assertAlmostEqual(body["answers"]["tone"]["confidence"], 0.7, places=6)
                urg = body["answers"]["urgency"]
                self.assertEqual(set(urg.keys()), {"type", "score", "confidence", "legend", "probabilities"})
                self.assertIsInstance(urg["score"], float)
                self.assertAlmostEqual(urg["score"], 1.7, places=6)
                self.assertAlmostEqual(urg["confidence"], 0.55, places=6)

                # 422 validation errors
                invalid_payloads = [
                    {"model": "herb-latest", "questions": {"q": {"type": "noul"}}},  # missing state
                    {"model": "herb-latest", "state": None, "questions": {"q": {"type": "noul"}}},
                    {"model": "herb-latest", "state": 123, "questions": {"q": {"type": "noul"}}},
                    {"state": "hi", "questions": {"q": {"type": "noul"}}},  # missing model
                    {"model": "", "state": "hi", "questions": {"q": {"type": "noul"}}},
                    {"model": "herb-latest", "state": "hi", "questions": {}},  # empty questions
                    {"model": "herb-latest", "state": "hi", "questions": {"q": {"type": "choice", "criteria": {}}}},
                    {
                        "model": "herb-latest",
                        "state": "hi",
                        "questions": {"q": {"type": "choice", "criteria": {f"k{i}": "v" for i in range(256)}}},
                    },
                    {"model": "herb-latest", "state": "hi", "questions": {"q": {"type": "score", "criteria": []}}},
                    {
                        "model": "herb-latest",
                        "state": "hi",
                        "questions": {"q": {"type": "score", "criteria": [str(i) for i in range(11)]}},
                    },
                    {"model": "herb-latest", "state": "hi", "questions": {"q": {"type": "score", "criteria": [None]}}},
                    {
                        "model": "herb-latest",
                        "state": "hi",
                        "questions": {"q": {"type": "score", "criteria": {"0": "low"}}},
                    },
                    {
                        "model": "herb-latest",
                        "state": "hi",
                        "questions": {"q": {"type": "noul"}},
                        "assets": {},
                    },
                    {"model": "herb-latest", "state": "hi", "questions": {"q": {"type": "verify"}}},
                ]
                for idx, bad in enumerate(invalid_payloads):
                    r_bad = client.post("/v1/systemone", json=bad)
                    self.assertEqual(r_bad.status_code, 422, f"case {idx} expected 422, got {r_bad.status_code}: {r_bad.text}")

                # Invalid danger-zone header value -> 422
                r_bad_hdr = client.post(
                    "/v1/systemone",
                    headers={"TypeSafe-Danger-Zone-Images": "false"},
                    json={"model": "herb-latest", "state": "hi", "questions": {"q": {"type": "noul"}}},
                )
                self.assertEqual(r_bad_hdr.status_code, 422)

                # 400 application errors: unknown model, box, assets, multipart
                r_unk = client.post(
                    "/v1/systemone",
                    json={"model": "does-not-exist", "state": "hi", "questions": {"q": {"type": "noul"}}},
                )
                self.assertEqual(r_unk.status_code, 400)
                self.assertIn("detail", r_unk.json())

                r_box = client.post(
                    "/v1/systemone",
                    headers={"TypeSafe-Danger-Zone-Images": "true"},
                    json={"model": "herb-latest", "state": "photo", "questions": {"b": {"type": "box"}}},
                )
                self.assertEqual(r_box.status_code, 400)

                r_assets = client.post(
                    "/v1/systemone",
                    headers={"TypeSafe-Danger-Zone-Images": "true"},
                    json={
                        "model": "herb-latest",
                        "state": "photo",
                        "questions": {"q": {"type": "noul"}},
                        "assets": {"photo": {"type": "image", "format": "png", "data_base64": "AA=="}},
                    },
                )
                self.assertEqual(r_assets.status_code, 400)

                r_mp = client.post(
                    "/v1/systemone",
                    files={"request": (None, json.dumps({"model": "herb-latest", "state": "photo", "questions": {"q": {"type": "noul"}}}), "application/json")},
                )
                self.assertEqual(r_mp.status_code, 400)
                self.assertIn("multipart/form-data", r_mp.json()["detail"])

                # Backward compatibility on legacy routes
                self.assertEqual(
                    client.post(
                        "/v1/predict",
                        json={"state": "hi", "questions": {"q": {"type": "verify", "instructions": "ok?"}}},
                    ).status_code,
                    200,
                )
                self.assertEqual(
                    client.post("/v1/verify", json={"state": "hi", "question": "ok?"}).status_code,
                    200,
                )
                self.assertEqual(
                    client.post(
                        "/v1/choose",
                        json={"state": "hi", "question": "which?", "options": {"a": "A", "b": "B"}},
                    ).status_code,
                    200,
                )
                self.assertEqual(
                    client.post(
                        "/v1/score",
                        json={"state": "hi", "question": "rate?", "levels": ["low", "high"]},
                    ).status_code,
                    200,
                )

                # Optional Bearer auth enforcement when HERB_API_KEY is set
                with patch.dict(os.environ, {"HERB_API_KEY": "secret-token"}):
                    self.assertEqual(client.get("/health").status_code, 200)
                    self.assertEqual(client.get("/v1/models").status_code, 401)
                    self.assertEqual(
                        client.post(
                            "/v1/systemone",
                            json={"model": "herb-latest", "state": "hi", "questions": {"q": {"type": "noul"}}},
                        ).status_code,
                        401,
                    )
                    self.assertEqual(
                        client.post(
                            "/v1/systemone",
                            headers={"Authorization": "Bearer wrong-token"},
                            json={"model": "herb-latest", "state": "hi", "questions": {"q": {"type": "noul"}}},
                        ).status_code,
                        401,
                    )
                    self.assertEqual(
                        client.post(
                            "/v1/systemone",
                            files={"request": (None, "{}", "application/json")},
                        ).status_code,
                        401,
                    )
                    self.assertEqual(
                        client.post(
                            "/v1/predict",
                            json={"state": "hi", "question": "ok?"},
                        ).status_code,
                        401,
                    )
                    self.assertEqual(
                        client.get("/v1/models", headers={"Authorization": "Bearer secret-token"}).status_code,
                        200,
                    )
                    self.assertEqual(
                        client.post(
                            "/v1/systemone",
                            headers={"Authorization": "Bearer secret-token"},
                            json={"model": "herb-latest", "state": "hi", "questions": {"q": {"type": "noul"}}},
                        ).status_code,
                        200,
                    )

    def test_multimodal_vl_systemone_and_multipart(self) -> None:
        mods, created = _make_fake_modules(cuda_available=True, model_cls=_FakeVLModel)
        server_mod = _load_server_module()
        png_bytes = _make_test_png_bytes()
        png_b64 = base64.b64encode(png_bytes).decode("ascii")
        wav_b64 = base64.b64encode(_make_test_wav_bytes()).decode("ascii")

        with patch.dict(sys.modules, mods), patch.dict(os.environ, {}, clear=True):
            with TestClient(server_mod.app) as client:
                m = created[0]

                r_health = client.get("/health")
                self.assertEqual(r_health.status_code, 200)
                h_json = r_health.json()
                self.assertEqual(h_json["model"], "herb-240m-vl")
                self.assertEqual(h_json["capabilities"], {"vision": True, "audio": False, "box": False})

                r_models = client.get("/v1/models")
                self.assertEqual(r_models.status_code, 200)
                self.assertEqual(
                    [entry["name"] for entry in r_models.json()["models"]],
                    ["herb-240m-vl", "herb-vl-latest"],
                )

                # JSON base64 image
                r_img = client.post(
                    "/v1/systemone",
                    json={
                        "model": "herb-240m-vl",
                        "state": "Chart screenshot",
                        "high_res": True,
                        "max_patches": 512,
                        "assets": {"chart": {"type": "image", "format": "png", "data_base64": f"data:image/png;base64,{png_b64}"}},
                        "questions": {"up": {"type": "noul", "instructions": "Did revenue rise?"}},
                    },
                )
                self.assertEqual(r_img.status_code, 200, r_img.text)
                self.assertEqual(r_img.json()["model"], "herb-240m-vl")
                _, _, kw = m.calls[-1]
                self.assertEqual(kw["images"], [png_bytes])
                self.assertIs(kw["high_res"], True)
                self.assertEqual(kw["max_patches"], 512)

                # Multipart image upload
                req_json = json.dumps(
                    {
                        "model": "herb-vl-latest",
                        "state": "Uploaded chart",
                        "assets": {"chart": {"type": "image", "format": "png", "part": "chart_file"}},
                        "questions": {"up": {"type": "noul", "instructions": "Did revenue rise?"}},
                    }
                )
                r_mp = client.post(
                    "/v1/systemone",
                    files={
                        "request": (None, req_json, "application/json"),
                        "chart_file": ("chart.png", png_bytes, "image/png"),
                    },
                )
                self.assertEqual(r_mp.status_code, 200, r_mp.text)
                _, _, kw_mp = m.calls[-1]
                self.assertEqual(kw_mp["images"], [png_bytes])

                # Audio rejected on vision-only model
                r_aud = client.post(
                    "/v1/systemone",
                    json={
                        "model": "herb-240m-vl",
                        "state": "Clip",
                        "assets": {"clip": {"type": "audio", "format": "wav", "data_base64": wav_b64}},
                        "questions": {"q": {"type": "noul", "instructions": "Speech?"}},
                    },
                )
                self.assertEqual(r_aud.status_code, 400)
                self.assertIn("audio-capable", r_aud.json()["detail"])

                # Box rejected when box_head is None
                r_box = client.post(
                    "/v1/systemone",
                    json={
                        "model": "herb-240m-vl",
                        "state": "Chart",
                        "assets": {"img": {"type": "image", "format": "png", "data_base64": png_b64}},
                        "questions": {"b": {"type": "box", "instructions": "Locate title"}},
                    },
                )
                self.assertEqual(r_box.status_code, 400)
                self.assertIn("Box questions", r_box.json()["detail"])

    def test_multimodal_omni_audio_av_multipart_and_errors(self) -> None:
        mods, created = _make_fake_modules(cuda_available=True, model_cls=_FakeOmniModel)
        server_mod = _load_server_module()
        png_bytes = _make_test_png_bytes()
        png_b64 = base64.b64encode(png_bytes).decode("ascii")
        wav_bytes = _make_test_wav_bytes()
        wav_b64 = base64.b64encode(wav_bytes).decode("ascii")

        with patch.dict(sys.modules, mods), patch.dict(os.environ, {}, clear=True):
            with TestClient(server_mod.app) as client:
                m = created[0]

                r_health = client.get("/health")
                self.assertEqual(r_health.status_code, 200)
                h_json = r_health.json()
                self.assertEqual(h_json["model"], "herb-omni")
                self.assertEqual(h_json["capabilities"], {"vision": True, "audio": True, "box": False})

                # Joint image + audio via /v1/systemone JSON
                r_av = client.post(
                    "/v1/systemone",
                    json={
                        "model": "herb-omni",
                        "state": "Cross-modal event",
                        "assets": {
                            "img": {"type": "image", "format": "png", "data_base64": png_b64},
                            "clip": {"type": "audio", "format": "wav", "data_base64": wav_b64},
                        },
                        "questions": {"match": {"type": "noul", "instructions": "Do they match?"}},
                    },
                )
                self.assertEqual(r_av.status_code, 200, r_av.text)
                self.assertEqual(r_av.json()["model"], "herb-omni")
                _, _, kw = m.calls[-1]
                self.assertEqual(kw["images"], [png_bytes])
                self.assertIsInstance(kw["audio"], dict)
                self.assertEqual(kw["audio"]["sampling_rate"], 16000)
                self.assertGreater(len(kw["audio"]["array"]), 100)

                # Direct /v1/predict with images + audio
                r_pred = client.post(
                    "/v1/predict",
                    json={
                        "state": "Direct omni predict",
                        "images": [png_b64],
                        "audio": wav_b64,
                        "questions": {"match": {"type": "noul", "instructions": "Match?"}},
                    },
                )
                self.assertEqual(r_pred.status_code, 200, r_pred.text)
                self.assertEqual(r_pred.json()["answers"]["match"]["type"], "noul")
                self.assertAlmostEqual(r_pred.json()["answers"]["match"]["noul"], 0.92, places=6)
                _, _, kw_pred = m.calls[-1]
                self.assertEqual(kw_pred["images"], [png_bytes])
                self.assertEqual(kw_pred["audio"]["sampling_rate"], 16000)

                # Direct / choose + verify + score normalization for HerbMultimodalForDecisions outputs
                r_choose = client.post(
                    "/",
                    json={"state": "s", "question": "q", "options": {"a": "A", "b": "B"}, "kind": "choice"},
                )
                self.assertEqual(r_choose.status_code, 200)
                self.assertEqual(r_choose.json()["type"], "choice")

                r_verify = client.post(
                    "/",
                    json={"state": "s", "question": "q?", "kind": "noul"},
                )
                self.assertEqual(r_verify.status_code, 200)
                self.assertEqual(r_verify.json()["type"], "noul")
                self.assertIs(r_verify.json()["value"], True)
                self.assertAlmostEqual(r_verify.json()["noul"], 0.91, places=6)

                # Multipart image + audio upload
                req_json = json.dumps(
                    {
                        "model": "herb-omni-latest",
                        "state": "Multipart omni",
                        "assets": {
                            "img": {"type": "image", "format": "png", "part": "img_part"},
                            "clip": {"type": "audio", "format": "wav", "part": "aud_part"},
                        },
                        "questions": {"match": {"type": "noul", "instructions": "Match?"}},
                    }
                )
                r_mp = client.post(
                    "/v1/systemone",
                    files={
                        "request": (None, req_json, "application/json"),
                        "img_part": ("frame.png", png_bytes, "image/png"),
                        "aud_part": ("clip.wav", wav_bytes, "audio/wav"),
                    },
                )
                self.assertEqual(r_mp.status_code, 200, r_mp.text)

                # Bad base64 & invalid audio -> 400
                r_bad_b64 = client.post(
                    "/v1/systemone",
                    json={
                        "model": "herb-omni",
                        "state": "Bad",
                        "assets": {"img": {"type": "image", "format": "png", "data_base64": "!!!not-base64!!!"}},
                        "questions": {"q": {"type": "noul", "instructions": "Ok?"}},
                    },
                )
                self.assertEqual(r_bad_b64.status_code, 400)

                r_bad_aud = client.post(
                    "/v1/systemone",
                    json={
                        "model": "herb-omni",
                        "state": "Bad audio",
                        "assets": {
                            "clip": {
                                "type": "audio",
                                "format": "wav",
                                "data_base64": base64.b64encode(b"not-a-valid-wav").decode("ascii"),
                            }
                        },
                        "questions": {"q": {"type": "noul", "instructions": "Ok?"}},
                    },
                )
                self.assertEqual(r_bad_aud.status_code, 400)

    def test_multimodal_box_head_when_enabled(self) -> None:
        mods, created = _make_fake_modules(cuda_available=True, model_cls=_FakeBoxVLModel)
        server_mod = _load_server_module()
        png_a = _make_test_png_bytes(width=8, height=8)
        png_b = _make_test_png_bytes(width=12, height=12)
        b64_a = base64.b64encode(png_a).decode("ascii")
        b64_b = base64.b64encode(png_b).decode("ascii")

        with patch.dict(sys.modules, mods), patch.dict(os.environ, {}, clear=True):
            with TestClient(server_mod.app) as client:
                m = created[0]
                self.assertTrue(client.get("/health").json()["capabilities"]["box"])
                self.assertIn("BoxCoordinates", client.get("/openapi.json").json()["components"]["schemas"])

                # 1. Exact TypeSafe OpenAPI 3.1.0 nested BoxAnswer + default high_res=True
                r = client.post(
                    "/v1/systemone",
                    headers={"TypeSafe-Danger-Zone-Images": "true"},
                    json={
                        "model": "herb-240m-vl",
                        "state": "UI screen",
                        "assets": {"img": {"type": "image", "format": "png", "data_base64": b64_a}},
                        "questions": {
                            "has_btn": {"type": "noul", "instructions": "Is there a submit button?"},
                            "btn_box": {"type": "box", "instructions": "Locate submit button"},
                        },
                    },
                )
                self.assertEqual(r.status_code, 200, r.text)
                body = r.json()
                self.assertEqual(list(body["answers"].keys()), ["has_btn", "btn_box"])
                box_ans = body["answers"]["btn_box"]
                self.assertEqual(set(box_ans.keys()), {"type", "box", "confidence"})
                self.assertEqual(box_ans["type"], "box")
                self.assertEqual(
                    box_ans["box"],
                    {"top": 0.1, "left": 0.2, "bottom": 0.8, "right": 0.9},
                )
                self.assertAlmostEqual(box_ans["confidence"], 0.94, places=6)
                self.assertEqual(body["usage"]["input_tokens"], 28 + 19)
                self.assertEqual(m.calls[-1][0], "box")
                self.assertIs(m.calls[-1][2]["high_res"], True)
                self.assertEqual(m.calls[-1][2]["images"], [png_a])

                # 2. Multi-image placeholder routing: backtick field ref, direct placeholder ref, and question-local assets
                m.calls.clear()
                r2 = client.post(
                    "/v1/systemone",
                    headers={"TypeSafe-Danger-Zone-Images": "true"},
                    json={
                        "model": "herb-240m-vl",
                        "state": {"found": "a3f1c2e8-found", "kitchen": "6e1d0b7c-kitchen"},
                        "assets": {
                            "a3f1c2e8-found": {"type": "image", "format": "png", "data_base64": b64_a},
                            "6e1d0b7c-kitchen": {"type": "image", "format": "png", "data_base64": b64_b},
                            "77b0d4a1-poster": {"type": "image", "format": "png", "data_base64": b64_b},
                        },
                        "questions": {
                            "has_collar": {"type": "noul", "instructions": "Does the dog in `found` have a collar?"},
                            "same_dog": {
                                "type": "noul",
                                "instructions": "Same dog as in 77b0d4a1-poster?",
                            },
                            "mug_backtick": {"type": "box", "instructions": "the coffee mug in `kitchen`"},
                            "poster_direct": {"type": "box", "instructions": "the dog in 77b0d4a1-poster"},
                        },
                    },
                )
                self.assertEqual(r2.status_code, 200, r2.text)
                body2 = r2.json()
                self.assertEqual(
                    list(body2["answers"].keys()),
                    ["has_collar", "same_dog", "mug_backtick", "poster_direct"],
                )
                ask_calls = [c for c in m.calls if c[0] == "ask_many"]
                box_calls = [c for c in m.calls if c[0] == "box"]
                self.assertEqual(len(ask_calls), 2)
                # Cleaned state has human-readable placeholders instead of raw UUID keys
                self.assertEqual(ask_calls[0][1][0], {"found": "[image 1]", "kitchen": "[image 2]"})
                # has_collar only gets state images [a, b], while same_dog also gets question-local poster [a, b, b]
                self.assertEqual(ask_calls[0][2]["images"], [png_a, png_b])
                self.assertEqual(ask_calls[1][2]["images"], [png_a, png_b, png_b])
                self.assertIn("[image 3]", ask_calls[1][1][1][0]["instructions"])
                # Both box calls routed specifically to png_b (not png_a!)
                self.assertEqual(len(box_calls), 2)
                self.assertEqual(box_calls[0][2]["images"], [png_b])
                self.assertEqual(box_calls[1][2]["images"], [png_b])
                self.assertEqual(box_calls[1][1][1], "the dog in [image 3]")

                # 3. Explicit high_res=False is honored on box questions
                m.calls.clear()
                r3 = client.post(
                    "/v1/systemone",
                    json={
                        "model": "herb-240m-vl",
                        "state": "Chart",
                        "high_res": False,
                        "assets": {"img": {"type": "image", "format": "png", "data_base64": b64_a}},
                        "questions": {"b": {"type": "box", "instructions": "the bar"}},
                    },
                )
                self.assertEqual(r3.status_code, 200, r3.text)
                self.assertIs(m.calls[-1][2]["high_res"], False)

                # 4. Content-Encoding: zstd transparent decompression (used by typesafe-sdk >=1KB)
                try:
                    import zstandard as zstd
                except ImportError:
                    zstd = None
                if zstd is not None:
                    z_payload = json.dumps(
                        {
                            "model": "herb-240m-vl",
                            "state": "Zstd compressed state " + ("x" * 1200),
                            "assets": {"img": {"type": "image", "format": "png", "data_base64": b64_a}},
                            "questions": {"b": {"type": "box", "instructions": "the bar"}},
                        }
                    ).encode("utf-8")
                    z_body = zstd.ZstdCompressor().compress(z_payload)
                    r_z = client.post(
                        "/v1/systemone",
                        content=z_body,
                        headers={
                            "Content-Type": "application/json",
                            "Content-Encoding": "zstd",
                            "TypeSafe-Danger-Zone-Images": "true",
                        },
                    )
                    self.assertEqual(r_z.status_code, 200, r_z.text)
                    self.assertEqual(r_z.json()["answers"]["b"]["box"]["top"], 0.1)

                    r_z_bad = client.post(
                        "/v1/systemone",
                        content=b"not-valid-zstd-bytes",
                        headers={"Content-Type": "application/json", "Content-Encoding": "zstd"},
                    )
                    self.assertEqual(r_z_bad.status_code, 400)

                # 5. Cross-reference box (`state: "<shelf_liquids>"`, `instructions: "Where is <water_molecule>?"`)
                #    preserves state scene (`png_a`) as target canvas AND accepts drop-in `jev-latest` alias.
                m.calls.clear()
                r_xref = client.post(
                    "/v1/systemone",
                    headers={"TypeSafe-Danger-Zone-Images": "true"},
                    json={
                        "model": "jev-latest",
                        "state": "<shelf_liquids>",
                        "assets": {
                            "shelf_liquids": {"type": "image", "format": "png", "data_base64": b64_a},
                            "water_molecule": {"type": "image", "format": "png", "data_base64": b64_b},
                        },
                        "questions": {
                            "locate": {"type": "box", "instructions": "Where is <water_molecule>?"},
                        },
                    },
                )
                self.assertEqual(r_xref.status_code, 200, r_xref.text)
                self.assertEqual(m.calls[-1][0], "box")
                self.assertEqual(m.calls[-1][2]["images"], [png_a])

    def test_overflow_value_error_includes_capacity_marker_for_decision_index(self) -> None:
        server_mod = _load_server_module()
        detail = server_mod._format_bad_request_detail(ValueError("Input (40000 tokens) exceeds max_seq_len=32768"))
        self.assertIn("exceeds maximum context length", detail)
        other = server_mod._format_bad_request_detail(ValueError("Unknown model 'bad'"))
        self.assertEqual(other, "Unknown model 'bad'")


if __name__ == "__main__":
    unittest.main()
