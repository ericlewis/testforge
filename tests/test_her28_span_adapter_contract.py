"""Offline contract tests for HER-28: EG2 span + router/guardrail_tool parity spec."""

from __future__ import annotations

import ast
import copy
import json
import re
import unittest
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

try:
    import jsonschema
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource

    _HAS_JSONSCHEMA = True
except ImportError:  # pragma: no cover - verified explicitly under uv --with jsonschema
    _HAS_JSONSCHEMA = False


REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = REPO_ROOT / "docs" / "HER_28_SPAN_AND_ADAPTER_PARITY_SPEC.md"
INDEX_PATH = REPO_ROOT / "docs" / "INDEX.md"
OPENAPI_PATH = REPO_ROOT / "docs" / "openapi_systemone.yaml"
API_RS_PATH = REPO_ROOT / "deploy" / "herb_serve_rs" / "src" / "api.rs"
MOD_RS_PATH = REPO_ROOT / "deploy" / "herb_serve_rs" / "src" / "model" / "mod.rs"
SPAN_HEAD_RS_PATH = REPO_ROOT / "deploy" / "herb_serve_rs" / "src" / "model" / "span_head.rs"
SPAN_HEAD_PY_PATH = REPO_ROOT / "src" / "testforge" / "modeling" / "span_head.py"

FIXTURE_RE = re.compile(
    r"<!--\s*contract-fixture:\s*(?P<schema>\w+)\s+id=(?P<id>[a-zA-Z0-9_.-]+)\s*-->\s*```json\s*(?P<body>.*?)\s*```",
    re.DOTALL,
)


def _extract_fixtures(markdown_text: str) -> dict[str, tuple[str, dict[str, Any]]]:
    fixtures: dict[str, tuple[str, dict[str, Any]]] = {}
    for match in FIXTURE_RE.finditer(markdown_text):
        fid = match.group("id")
        if fid in fixtures:
            raise AssertionError(f"Duplicate fixture id {fid!r}")
        fixtures[fid] = (match.group("schema"), json.loads(match.group("body")))
    return fixtures


def _load_decode_spans_fn():
    """Load real ``decode_spans`` from ``src/testforge/modeling/span_head.py``.

    Uses direct import when PyTorch is present and compiles just the pure-Python
    decoder subset from the AST on CPU-only control boxes without ``torch``.
    """
    try:
        from testforge.modeling.span_head import decode_spans  # type: ignore

        return decode_spans
    except ImportError:
        source = SPAN_HEAD_PY_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(SPAN_HEAD_PY_PATH))
        wanted_funcs = {"_byte_to_char_map", "decode_spans"}
        selected: list[ast.stmt] = []
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "_BPE_MARKERS" for t in node.targets
            ):
                selected.append(node)
            elif isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
                selected.append(node)
        if len(selected) != 3:
            raise AssertionError("Failed to extract _BPE_MARKERS/_byte_to_char_map/decode_spans from span_head.py")
        submod = ast.Module(body=selected, type_ignores=[])
        ns: dict[str, Any] = {"Any": Any, "Mapping": Mapping, "Sequence": Sequence}
        exec(compile(submod, str(SPAN_HEAD_PY_PATH), "exec"), ns)
        return ns["decode_spans"]


def _build_openapi_validator(openapi_doc: dict[str, Any], schema_name: str):
    target_schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$ref": f"#/components/schemas/{schema_name}",
        "components": openapi_doc["components"],
    }
    resource = Resource.from_contents(target_schema)
    registry = Registry().with_resource("", resource)
    return Draft202012Validator(target_schema, registry=registry)


class Her28SpanAdapterContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec_text = SPEC_PATH.read_text(encoding="utf-8")
        cls.index_text = INDEX_PATH.read_text(encoding="utf-8")
        cls.openapi_doc = yaml.safe_load(OPENAPI_PATH.read_text(encoding="utf-8"))
        cls.fixtures = _extract_fixtures(cls.spec_text)
        cls.decode_spans = staticmethod(_load_decode_spans_fn())

    def test_spec_exists_indexed_and_dev_only(self) -> None:
        self.assertTrue(SPEC_PATH.is_file())
        self.assertIn("HER_28_SPAN_AND_ADAPTER_PARITY_SPEC.md", self.index_text)
        self.assertIn("DEV-ONLY / PRE-TRAINING SPEC", self.spec_text)
        self.assertIn("FULL_3_TO_1_READY", self.spec_text)
        self.assertIn("-67%", self.spec_text)
        self.assertIn("$0.80/hr", self.spec_text)

    def test_architecture_parameter_and_vram_math(self) -> None:
        # SpanBilinearHead(H=512, P=192, W=64) parameter count and F32 MiB.
        h, p, w = 512, 192, 64
        span_params = (
            (h * p + p)  # start_proj
            + (h * p + p)  # end_proj
            + (p + 1)  # start_out
            + (p + 1)  # end_out
            + (p * p)  # biaffine
            + w  # width_emb
            + (p * p)  # span_proj (bias=False)
            + (h * p)  # label_proj (bias=False)
            + ((h + 1) + 1)  # present
        )
        self.assertEqual(span_params, 369_988)
        self.assertEqual(f"{(span_params * 4) / (1024 ** 2):.2f}", "1.41")
        self.assertIn("369,988", self.spec_text)
        self.assertIn("1.41 MiB", self.spec_text)

        # EG2 24L text trunk: H=512, I=2048;
        #   20 sliding layers (num_heads=4, num_kv_heads=2, head_dim=256)
        #   4 full-attention layers (num_heads=4, num_kv_heads=1 MQA, head_dim=512)
        sliding_attn = (
            512 * (4 * 256)  # q [1024, 512]
            + 512 * (2 * 256)  # k [512, 512]
            + 512 * (2 * 256)  # v [512, 512]
            + (4 * 256) * 512  # o [512, 1024]
        )
        full_attn = (
            512 * (4 * 512)  # q [2048, 512]
            + 512 * (1 * 512)  # k [512, 512]
            + 512 * (1 * 512)  # v [512, 512]
            + (4 * 512) * 512  # o [512, 2048]
        )
        mlp_layer = 3 * (512 * 2048)
        attn_weights = 20 * sliding_attn + 4 * full_attn
        all7_weights = attn_weights + 24 * mlp_layer
        self.assertEqual(attn_weights, 41_943_040)
        self.assertEqual(all7_weights, 117_440_512)
        self.assertEqual(f"{(attn_weights * 2) / (1024 ** 2):.2f}", "80.00")
        self.assertEqual(f"{(all7_weights * 2) / (1024 ** 2):.2f}", "224.00")

        for r, exp_attn_mib, exp_all7_mib in ((16, "4.00", "9.62"), (32, "8.00", "19.25")):
            s_lora = r * ((512 + 1024) + (512 + 512) + (512 + 512) + (1024 + 512))
            f_lora = r * ((512 + 2048) + (512 + 512) + (512 + 512) + (2048 + 512))
            m_lora = r * ((512 + 2048) + (512 + 2048) + (2048 + 512))
            attn_lora = 20 * s_lora + 4 * f_lora
            all7_lora = attn_lora + 24 * m_lora
            self.assertEqual(f"{(attn_lora * 2) / (1024 ** 2):.2f}", exp_attn_mib)
            self.assertEqual(f"{(all7_lora * 2) / (1024 ** 2):.2f}", exp_all7_mib)
            self.assertIn(f"{exp_attn_mib} MiB", self.spec_text)
            self.assertIn(f"{exp_all7_mib} MiB", self.spec_text)
        self.assertIn("117,440,512", self.spec_text)
        self.assertIn("224.00 MiB", self.spec_text)
        self.assertIn("41,943,040", self.spec_text)
        self.assertIn("80.00 MiB", self.spec_text)

        for required_phrase in (
            "262,144",
            "pad=0, eos=1, bos=2",
            "language_model.layers[-1]",
            "language_model.embedding_projection",
            "HERB_LORA_PREMERGE=true",
            "0.000000",
            ">= 0.98",
            ">= 0.85",
            ">= 0.90",
            ">= 0.78",
        ):
            self.assertIn(required_phrase, self.spec_text)

    def test_fixtures_present_and_validate_against_openapi(self) -> None:
        self.assertEqual(
            set(self.fixtures.keys()),
            {"her28_combined_req", "her28_combined_resp", "her28_span_abstain_resp"},
        )
        req_schema, req_payload = self.fixtures["her28_combined_req"]
        self.assertEqual(req_schema, "SystemOneRequest")
        self.assertEqual(req_payload["adapter"], "router")
        self.assertEqual(req_payload["questions"]["tool_policy"]["adapter"], "guardrail_tool")
        self.assertEqual(req_payload["questions"]["pii_guard"]["type"], "span")
        self.assertEqual(req_payload["questions"]["hallucination_guard"]["mode"], "hallucination")

        # Validate both against parsed OpenAPI schema definitions and Draft 2020-12 validator.
        schemas = self.openapi_doc["components"]["schemas"]
        self.assertEqual(
            schemas["SpanAnswer"]["properties"]["mode"]["enum"],
            ["ner", "pii", "evidence", "hallucination", "custom"],
        )
        self.assertTrue(schemas["Usage"]["additionalProperties"] is False)
        self.assertIn("guardrail_tool", schemas["ModelCapabilities"]["properties"])
        self.assertIn("router", schemas["ModelCapabilities"]["properties"])
        self.assertIn("span", schemas["ModelCapabilities"]["properties"])

        self.assertTrue(
            _HAS_JSONSCHEMA,
            "jsonschema must be installed when running HER-28 OpenAPI contract suite",
        )
        for fid, (schema_name, payload) in self.fixtures.items():
            with self.subTest(fixture=fid, schema=schema_name):
                validator = _build_openapi_validator(self.openapi_doc, schema_name)
                errors = list(validator.iter_errors(payload))
                self.assertEqual(errors, [], f"Schema errors in {fid}: {errors}")

        # Negative wire contract checks: output_tokens, zero-length span, bad threshold.
        resp_validator = _build_openapi_validator(self.openapi_doc, "SystemOneResponse")
        bad_usage = copy.deepcopy(self.fixtures["her28_combined_resp"][1])
        bad_usage["usage"]["output_tokens"] = 1
        self.assertTrue(list(resp_validator.iter_errors(bad_usage)))

        bad_span = copy.deepcopy(self.fixtures["her28_combined_resp"][1])
        bad_span["answers"]["pii_guard"]["spans"][0]["end"] = 0
        self.assertTrue(list(resp_validator.iter_errors(bad_span)))

        req_validator = _build_openapi_validator(self.openapi_doc, "SystemOneRequest")
        bad_thresh = copy.deepcopy(req_payload)
        bad_thresh["questions"]["pii_guard"]["threshold"] = 0.01
        self.assertTrue(list(req_validator.iter_errors(bad_thresh)))

    def test_span_unicode_utf16_and_abstention_invariants(self) -> None:
        _, req_payload = self.fixtures["her28_combined_req"]
        _, resp_payload = self.fixtures["her28_combined_resp"]
        _, abstain_payload = self.fixtures["her28_span_abstain_resp"]
        target_text = req_payload["state"]["claim"]
        expected_len = len(target_text)
        self.assertEqual(expected_len, 67)
        self.assertEqual(resp_payload["usage"], {"input_tokens": 118})
        self.assertNotIn("output_tokens", resp_payload["usage"])

        for qid in ("pii_guard", "hallucination_guard"):
            ans = resp_payload["answers"][qid]
            self.assertEqual(ans["target"], "claim")
            self.assertEqual(ans["target_char_len"], expected_len)
            starts = [s["start"] for s in ans["spans"]]
            self.assertEqual(starts, sorted(starts))
            for sp in ans["spans"]:
                with self.subTest(qid=qid, text=sp["text"]):
                    s0, s1 = sp["start"], sp["end"]
                    self.assertTrue(0 <= s0 < s1 <= expected_len)
                    self.assertEqual(target_text[s0:s1], sp["text"])
                    u0 = len(target_text[:s0].encode("utf-16-le")) // 2
                    u1 = len(target_text[:s1].encode("utf-16-le")) // 2
                    self.assertEqual((u0, u1), (sp["utf16_start"], sp["utf16_end"]))
                    self.assertEqual((u0, u1), (s0 + 1, s1 + 1))

        abstain = abstain_payload["answers"]["pii_guard"]
        self.assertEqual(abstain["target_char_len"], expected_len)
        self.assertEqual(abstain["spans"], [])
        self.assertLess(abstain["present_prob"], 0.1)

    def test_decode_spans_sentencepiece_byte_roundtrip_matches_fixture(self) -> None:
        _, req_payload = self.fixtures["her28_combined_req"]
        _, resp_payload = self.fixtures["her28_combined_resp"]
        claim = req_payload["state"]["claim"]
        raw_bytes = claim.encode("utf-8")

        def byte_range(substring: str, *, include_leading_space: bool = False) -> tuple[int, int]:
            idx = claim.index(substring)
            b0 = len(claim[:idx].encode("utf-8"))
            if include_leading_space:
                b0 -= 1
            b1 = len(claim[: idx + len(substring)].encode("utf-8"))
            return b0, b1

        # Simulate SentencePiece byte spans where leading space is attached to token ("▁Maya", "▁maya.lin", "▁90").
        b_maya = byte_range("Maya Lin", include_leading_space=True)
        b_email = byte_range("maya.lin@acme.io", include_leading_space=True)
        b_days = byte_range("90 days", include_leading_space=True)
        self.assertEqual(raw_bytes[b_maya[0] : b_maya[1]].decode("utf-8"), " Maya Lin")
        self.assertEqual(raw_bytes[b_email[0] : b_email[1]].decode("utf-8"), " maya.lin@acme.io")

        decoded_pii = self.decode_spans(
            claim,
            [
                {
                    "start": b_email[0],
                    "end": b_email[1],
                    "label": "email",
                    "confidence": 0.9942,
                    "label_probabilities": {"email": 0.9942, "person": 0.0058},
                },
                {
                    "start": b_maya[0],
                    "end": b_maya[1],
                    "label": "person",
                    "confidence": 0.9584,
                    "label_probabilities": {"person": 0.9584, "email": 0.0416},
                },
                # Overlapping weaker duplicate must be suppressed by NMS (allow_overlap=False).
                {
                    "start": b_maya[0] + 1,
                    "end": b_maya[0] + 5,
                    "label": "person",
                    "confidence": 0.60,
                },
            ],
            mode="pii",
            target="claim",
            threshold=0.45,
            max_spans=24,
            allow_overlap=False,
            present_prob=0.9914,
            offset_unit="byte",
        )
        self.assertEqual(decoded_pii, resp_payload["answers"]["pii_guard"])

        decoded_halluc = self.decode_spans(
            claim,
            [{"start": b_days[0], "end": b_days[1], "label": "hallucination", "confidence": 0.941}],
            mode="hallucination",
            target="claim",
            threshold=0.5,
            present_prob=0.9688,
            offset_unit="byte",
        )
        self.assertEqual(decoded_halluc, resp_payload["answers"]["hallucination_guard"])

        # ASCII-only target must omit utf16_start/utf16_end per Rust span_head.rs contract.
        ascii_decoded = self.decode_spans(
            "Contact Maya Lin.",
            [{"start": 7, "end": 16, "label": "person", "confidence": 0.95}],
            mode="pii",
            target="claim",
            present_prob=0.95,
            offset_unit="byte",
        )
        self.assertEqual(ascii_decoded["spans"][0]["text"], "Maya Lin")
        self.assertNotIn("utf16_start", ascii_decoded["spans"][0])
        self.assertNotIn("utf16_end", ascii_decoded["spans"][0])

    def test_rust_serve_capability_and_error_parity(self) -> None:
        api_rs = API_RS_PATH.read_text(encoding="utf-8")
        mod_rs = MOD_RS_PATH.read_text(encoding="utf-8")
        span_head_rs = SPAN_HEAD_RS_PATH.read_text(encoding="utf-8")

        for expected_rs in (
            '"router"',
            '"guardrail_tool"',
            'span: !span_registry.is_empty()',
            'router: text_adapters.contains("router")',
            'guardrail_tool: text_adapters.contains("guardrail_tool")',
        ):
            self.assertIn(expected_rs, mod_rs)

        for expected_api in (
            "Requested adapter {name:?} is not loaded. Available adapters: {available:?}",
            "does not support 'span' questions.",
            "Span 'target' is required when 'state' is an object and must resolve to a string value",
        ):
            self.assertIn(expected_api, api_rs)

        for expected_span_rs in (
            'SPAN_MODES: &[&str] = &["ner", "pii", "evidence", "hallucination", "router", "custom"]',
            "HERB_LORA_PREMERGE",
            "floor_char_boundary",
            "ceil_char_boundary",
            "'\\u{2581}'",
        ):
            self.assertIn(expected_span_rs, span_head_rs)

    def test_empirical_router_lora_retirement_justification(self) -> None:
        for snippet in (
            "4336a3e",
            "20.8%",
            "8.3%",
            "87.5%",
            "$1.601",
            "25.0%",
            "false-local-resolve",
            "router` LoRA",
        ):
            self.assertIn(snippet, self.spec_text)


if __name__ == "__main__":
    unittest.main()
