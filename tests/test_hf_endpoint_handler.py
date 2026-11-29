"""Unit tests for `deploy/hf_endpoint/handler.py` (no GPU / network / torch required)."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

HANDLER_PATH = Path(__file__).resolve().parents[1] / "deploy" / "hf_endpoint" / "handler.py"
CLIENT_PATH = Path(__file__).resolve().parents[1] / "deploy" / "hf_endpoint" / "client.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_handler_module():
    return _load_module("hf_endpoint_handler", HANDLER_PATH)


def _load_client_module():
    return _load_module("hf_endpoint_client", CLIENT_PATH)


class _FakeModel:
    def __init__(self, load_args: tuple, load_kwargs: dict) -> None:
        self.load_args = load_args
        self.load_kwargs = load_kwargs
        self.moved_to: str | None = None
        self.eval_called = False
        self.calls: list[tuple[str, tuple, dict]] = []

    def to(self, device: str) -> "_FakeModel":
        self.moved_to = device
        return self

    def eval(self) -> "_FakeModel":
        self.eval_called = True
        return self

    def decide(self, *args, **kwargs) -> dict:
        self.calls.append(("decide", args, kwargs))
        return {"type": kwargs.get("kind") or "choice", "ok": True, "orders": kwargs.get("orders")}

    def ask_many(self, *args, **kwargs) -> list[dict]:
        self.calls.append(("ask_many", args, kwargs))
        out = []
        for q in args[1]:
            if isinstance(q, dict) and q.get("type") == "choice":
                opts = q.get("options") or q.get("criteria") or {"a": "A", "b": "B"}
                keys = list(opts.keys()) if isinstance(opts, dict) else [str(x) for x in opts]
                probs = {k: (0.85 if idx == 0 else 0.15 / max(1, len(keys) - 1)) for idx, k in enumerate(keys)}
                out.append({"type": "choice", "choice": keys[0], "probabilities": probs})
            elif isinstance(q, dict) and q.get("type") == "score":
                lvls = q.get("levels") or q.get("criteria") or ["0", "1", "2", "3"]
                keys = list(lvls.keys()) if isinstance(lvls, dict) else [str(i) for i in range(len(lvls))]
                probs = {k: (0.85 if idx == len(keys) - 1 else 0.15 / max(1, len(keys) - 1)) for idx, k in enumerate(keys)}
                out.append({"type": "score", "score": float(len(keys) - 1), "expected": 2.7, "probabilities": probs})
            else:
                out.append({"type": "noul", "value": True, "probabilities": {"false": 0.08, "true": 0.92}, "ok": True})
        return out

    def decide_batch(self, *args, **kwargs) -> list[dict]:
        self.calls.append(("decide_batch", args, kwargs))
        return [{"type": "choice", "ok": True} for _ in args[0]]


def _make_fake_modules(*, cuda_available: bool = True):
    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16_sentinel"
    fake_torch.float16 = "fp16_sentinel"
    fake_torch.float32 = "fp32_sentinel"
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: cuda_available)

    created: list[_FakeModel] = []

    class _FakeAutoModelForMultipleChoice:
        @staticmethod
        def from_pretrained(*args, **kwargs) -> _FakeModel:
            m = _FakeModel(args, kwargs)
            created.append(m)
            return m

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoModelForMultipleChoice = _FakeAutoModelForMultipleChoice

    return {"torch": fake_torch, "transformers": fake_transformers}, created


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
            self.assertEqual(set(out["answers"].keys()), {"refund", "rail", "urgency"})
            self.assertAlmostEqual(out["answers"]["refund"]["noul"], 0.92)
            self.assertAlmostEqual(out["answers"]["rail"]["confidence"], 0.70, places=6)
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

            server_src = (Path(__file__).resolve().parents[1] / "deploy" / "hf_endpoint" / "server.py").read_text()
            self.assertIn('@app.post("/v1/predict")', server_src)
            self.assertIn('@app.post("/v1/systemone")', server_src)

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


if __name__ == "__main__":
    unittest.main()
