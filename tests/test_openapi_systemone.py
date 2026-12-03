"""Schema, wire-contract, and fixture validation tests for Herb System One OpenAPI 3.1."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from typing import Any

import yaml

try:
    import jsonschema
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource
    from referencing.jsonschema import DRAFT202012
except ImportError:  # pragma: no cover
    jsonschema = None  # type: ignore[assignment]
    Draft202012Validator = None  # type: ignore[assignment]
    Registry = None  # type: ignore[assignment]
    Resource = None  # type: ignore[assignment]
    DRAFT202012 = None  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parents[1]
YAML_PATH = REPO_ROOT / "docs" / "openapi_systemone.yaml"
JSON_PATH = REPO_ROOT / "docs" / "openapi_systemone.json"
API_RS_PATH = REPO_ROOT / "deploy" / "herb_serve_rs" / "src" / "api.rs"
CONFIG_RS_PATH = REPO_ROOT / "deploy" / "herb_serve_rs" / "src" / "config.rs"


def _load_spec() -> dict[str, Any]:
    return yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))


def _make_validator(spec: dict[str, Any], schema_name: str):
    if Draft202012Validator is None or Registry is None or Resource is None or DRAFT202012 is None:
        raise unittest.SkipTest("jsonschema>=4.18 (with referencing) required for JSON Schema validation")
    root_uri = "https://herb.ericlewis.ai/docs/openapi.json"
    registry = Registry().with_resource(
        root_uri, Resource.from_contents(spec, default_specification=DRAFT202012)
    )
    schema = {"$ref": f"{root_uri}#/components/schemas/{schema_name}"}
    return Draft202012Validator(schema, registry=registry)


class OpenApiSystemOneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec = _load_spec()
        cls.json_spec = json.loads(JSON_PATH.read_text(encoding="utf-8"))

    def test_yaml_and_json_are_identical(self) -> None:
        self.assertEqual(self.spec, self.json_spec)
        self.assertEqual(self.spec["openapi"], "3.1.0")
        for path in ("/health", "/v1/models", "/v1/systemone", "/v1/predict"):
            self.assertIn(path, self.spec["paths"])

    def test_rust_source_parity(self) -> None:
        api_rs = API_RS_PATH.read_text(encoding="utf-8")
        config_rs = CONFIG_RS_PATH.read_text(encoding="utf-8")

        # 1. Capabilities & health flags in OpenAPI match ModelCapabilities (config.rs) and health() (api.rs)
        caps_props = set(self.spec["components"]["schemas"]["ModelCapabilities"]["properties"].keys())
        self.assertEqual(caps_props, {"vision", "audio", "box", "span", "router", "guardrail_tool"})
        self.assertIn("pub struct ModelCapabilities", config_rs)
        for field in (
            "pub vision: bool",
            "pub audio: bool",
            "pub box_head: bool",
            "pub span: bool",
            "pub router: bool",
            "pub guardrail_tool: bool",
        ):
            self.assertIn(field, config_rs)
        health_props = set(self.spec["components"]["schemas"]["HealthResponse"]["properties"].keys())
        self.assertTrue({"cuda_graph", "native_fp8", "prefix_kv", "prefix_kv_supported"}.issubset(health_props))
        self.assertIn('"cuda_graph":', api_rs)
        self.assertIn('"native_fp8":', api_rs)
        self.assertIn('"prefix_kv":', api_rs)
        self.assertIn('"prefix_kv_supported":', api_rs)

        health_val = _make_validator(self.spec, "HealthResponse")
        health_val.validate(
            {
                "status": "ok",
                "device": "cuda:0",
                "backend": "rust-candle",
                "model": "herb-150m",
                "capabilities": {
                    "vision": False,
                    "audio": False,
                    "box": False,
                    "span": True,
                    "router": True,
                    "guardrail_tool": True,
                },
                "cuda_graph": True,
                "native_fp8": False,
                "prefix_kv": False,
                "prefix_kv_supported": True,
            }
        )

        # 2. Usage strictly contains input_tokens only (no output_tokens in api.rs or OpenAPI)
        usage_schema = self.spec["components"]["schemas"]["Usage"]
        self.assertEqual(list(usage_schema["properties"].keys()), ["input_tokens"])
        self.assertEqual(usage_schema["required"], ["input_tokens"])
        self.assertFalse(usage_schema.get("additionalProperties", True))
        self.assertIn('"input_tokens": total_input_tokens', api_rs)
        self.assertNotIn('"output_tokens"', api_rs.split("#[cfg(test)]", 1)[0])

        # 3. Server-Timing pattern matches attach_server_timing in api.rs
        pattern = self.spec["components"]["headers"]["ServerTiming"]["schema"]["pattern"]
        sample_header = (
            "parse;dur=0.02, decode;dur=0.01, media_pre;dur=0.00, "
            "media_enc;dur=0.00, queue;dur=0.03, infer;dur=3.47, total;dur=3.61"
        )
        self.assertIsNotNone(re.match(pattern, sample_header))
        for metric in ("parse;dur=", "decode;dur=", "media_pre;dur=", "media_enc;dur=", "queue;dur=", "infer;dur=", "total;dur="):
            self.assertIn(metric, api_rs)

    def test_embedded_openapi_examples_validate(self) -> None:
        req_val = _make_validator(self.spec, "SystemOneRequest")
        resp_val = _make_validator(self.spec, "SystemOneResponse")
        health_val = _make_validator(self.spec, "HealthResponse")
        models_val = _make_validator(self.spec, "ModelsResponse")

        sys1_op = self.spec["paths"]["/v1/systemone"]["post"]
        for name, ex in sys1_op["requestBody"]["content"]["application/json"]["examples"].items():
            with self.subTest(request_example=name):
                req_val.validate(ex["value"])

        for name, ex in sys1_op["responses"]["200"]["content"]["application/json"]["examples"].items():
            with self.subTest(response_example=name):
                resp_val.validate(ex["value"])

        for name, ex in self.spec["paths"]["/health"]["get"]["responses"]["200"]["content"]["application/json"]["examples"].items():
            with self.subTest(health_example=name):
                health_val.validate(ex["value"])

        for name, ex in self.spec["paths"]["/v1/models"]["get"]["responses"]["200"]["content"]["application/json"]["examples"].items():
            with self.subTest(models_example=name):
                models_val.validate(ex["value"])

    def test_valid_real_wire_fixtures(self) -> None:
        req_val = _make_validator(self.spec, "SystemOneRequest")
        resp_val = _make_validator(self.spec, "SystemOneResponse")
        err_val = _make_validator(self.spec, "ErrorResponse")
        val_err_val = _make_validator(self.spec, "ValidationErrorResponse")

        # Request with all 5 primitives, per-question adapter override, noul criteria, and audio+image assets
        full_request = {
            "model": "herb-omni",
            "adapter": "router",
            "assets": {
                "scene_photo": {
                    "type": "image",
                    "format": "png",
                    "data_base64": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
                },
                "clip": {
                    "type": "audio",
                    "sampling_rate": 16000,
                    "array": [0.0, 0.01, -0.01, 0.0],
                },
                "upload_img": {
                    "type": "image",
                    "part": "photo_file",
                },
            },
            "state": {
                "photo": "<scene_photo>",
                "document": "Dr. Maya Lin emailed maya.lin@acme.io regarding invoice INV-418.",
            },
            "questions": {
                "urgent": {
                    "type": "noul",
                    "instructions": "Is immediate action required?",
                    "criteria": {
                        "true": "Escalation or emergency",
                        "false": "Routine request",
                    },
                    "adapter": "router",
                },
                "route": {
                    "type": "choice",
                    "instructions": "Select department.",
                    "criteria": {
                        "billing": {"summary": "Invoices and refunds"},
                        "support": "Technical troubleshooting",
                        "other": None,
                    },
                },
                "severity": {
                    "type": "score",
                    "instructions": "Rate severity.",
                    "criteria": ["Low", "Medium", "High"],
                },
                "object_box": {
                    "type": "box",
                    "instructions": "Locate the bottle in `photo`.",
                },
                "pii": {
                    "type": "span",
                    "mode": "pii",
                    "target": "document",
                    "instructions": "Extract PII spans.",
                    "labels": {"person": "Names", "email": "Emails"},
                    "threshold": 0.45,
                    "max_spans": 16,
                    "allow_overlap": False,
                },
            },
            "high_res": True,
            "max_patches": 512,
        }
        req_val.validate(full_request)

        # Strict /v1/systemone response covering all 5 answer types + UTF-16 offsets + clean usage
        full_response = {
            "model": "herb-150m",
            "answers": {
                "urgent": {"type": "noul", "noul": 0.9123},
                "route": {
                    "type": "choice",
                    "choice": "billing",
                    "confidence": 0.85,
                    "probabilities": {"billing": 0.90, "support": 0.07, "other": 0.03},
                },
                "severity": {
                    "type": "score",
                    "score": 1.65,
                    "confidence": 0.72,
                    "legend": {"0": "Low", "1": "Medium", "2": "High"},
                    "probabilities": {"0": 0.10, "1": 0.15, "2": 0.75},
                },
                "object_box": {
                    "type": "box",
                    "box": {"top": 0.12, "bottom": 0.64, "left": 0.25, "right": 0.58},
                    "confidence": 0.9312,
                },
                "pii": {
                    "type": "span",
                    "mode": "pii",
                    "target": "document",
                    "target_char_len": 64,
                    "present_prob": 0.9816,
                    "spans": [
                        {
                            "text": "maya.lin@acme.io",
                            "start": 21,
                            "end": 37,
                            "label": "email",
                            "confidence": 0.9931,
                            "label_probabilities": {"email": 0.9931, "person": 0.0069},
                        }
                    ],
                },
            },
            "usage": {"input_tokens": 160},
        }
        resp_val.validate(full_response)

        # Error fixtures matching api.rs
        err_val.validate({"detail": 'Requested adapter "foo" is not loaded. Available adapters: ["router"]'})
        val_err_val.validate(
            {
                "detail": [
                    {
                        "loc": ["body", "questions", "pii", "target"],
                        "msg": "Span 'target' is required when 'state' is an object and must resolve to a string value",
                        "type": "value_error",
                    }
                ]
            }
        )

    def test_negative_fixtures_rejected(self) -> None:
        req_val = _make_validator(self.spec, "SystemOneRequest")
        resp_val = _make_validator(self.spec, "SystemOneResponse")

        # 1. Stale output_tokens in response MUST fail
        stale_usage_resp = {
            "model": "herb-150m",
            "answers": {"q": {"type": "noul", "noul": 0.8}},
            "usage": {"input_tokens": 42, "output_tokens": 0},
        }
        with self.assertRaises(jsonschema.ValidationError):
            resp_val.validate(stale_usage_resp)

        # 2. List-style assets MUST fail (must be object map)
        list_assets_req = {
            "model": "herb-omni",
            "assets": [{"type": "image", "data_base64": "AAAA"}],
            "state": "check image",
            "questions": {"q": {"type": "noul", "instructions": "Ok?"}},
        }
        with self.assertRaises(jsonschema.ValidationError):
            req_val.validate(list_assets_req)

        # 3. Invalid noul criteria key MUST fail
        bad_noul_req = {
            "model": "herb-150m",
            "state": "hello",
            "questions": {"q": {"type": "noul", "criteria": {"maybe": "nope"}}},
        }
        with self.assertRaises(jsonschema.ValidationError):
            req_val.validate(bad_noul_req)

        # 4. Empty choice criteria MUST fail
        empty_choice_req = {
            "model": "herb-150m",
            "state": "hello",
            "questions": {"q": {"type": "choice", "criteria": {}}},
        }
        with self.assertRaises(jsonschema.ValidationError):
            req_val.validate(empty_choice_req)

        # 5. Out-of-range span threshold MUST fail
        bad_span_req = {
            "model": "herb-150m",
            "state": "hello",
            "questions": {
                "s": {
                    "type": "span",
                    "mode": "pii",
                    "instructions": "Extract PII",
                    "threshold": 1.2,
                }
            },
        }
        with self.assertRaises(jsonschema.ValidationError):
            req_val.validate(bad_span_req)

        # 6. Score with string score in strict response MUST fail
        bad_score_resp = {
            "model": "herb-150m",
            "answers": {
                "s": {
                    "type": "score",
                    "score": "High",
                    "confidence": 0.9,
                    "legend": {"0": "Low", "1": "High"},
                    "probabilities": {"0": 0.1, "1": 0.9},
                }
            },
            "usage": {"input_tokens": 20},
        }
        with self.assertRaises(jsonschema.ValidationError):
            resp_val.validate(bad_score_resp)

    def test_herb_omni_v3_coverage(self) -> None:
        v3_aliases = {"herb-omni-v3", "herb-omni-v3-latest", "ericlewis/herb-omni-v3"}
        req_model_examples = set(
            self.spec["components"]["schemas"]["SystemOneRequest"]["properties"]["model"]["examples"]
        )
        self.assertTrue(v3_aliases.issubset(req_model_examples))
        self.assertIn("herb-omni", req_model_examples)

        health_model_examples = set(
            self.spec["components"]["schemas"]["HealthResponse"]["properties"]["model"]["examples"]
        )
        self.assertIn("herb-omni-v3", health_model_examples)
        self.assertIn("herb-omni", health_model_examples)

        health_op = self.spec["paths"]["/health"]["get"]
        health_param_examples = set(health_op["parameters"][0]["schema"]["examples"])
        self.assertTrue(v3_aliases.issubset(health_param_examples))
        self.assertIn("herbOmniV3", health_op["responses"]["200"]["content"]["application/json"]["examples"])

        models_ex = self.spec["paths"]["/v1/models"]["get"]["responses"]["200"]["content"]["application/json"]["examples"]["default"]["value"]["models"]
        model_names = {m["name"] for m in models_ex}
        self.assertTrue(v3_aliases.issubset(model_names))
        self.assertIn("herb-omni", model_names)

        sys1_op = self.spec["paths"]["/v1/systemone"]["post"]
        self.assertIn("herbOmniV3CrossRefBox", sys1_op["requestBody"]["content"]["application/json"]["examples"])
        self.assertIn("herbOmniV3CrossRefBoxResponse", sys1_op["responses"]["200"]["content"]["application/json"]["examples"])

    def test_health_response_keys_match_api_rs_exactly(self) -> None:
        api_rs = API_RS_PATH.read_text(encoding="utf-8")
        config_rs = CONFIG_RS_PATH.read_text(encoding="utf-8")

        health_match = re.search(
            r"async fn health\b.*?Json\(serde_json::json!\(\{(?P<body>.*?)\}\)\)",
            api_rs,
            re.DOTALL,
        )
        self.assertIsNotNone(health_match, "Could not locate async fn health() JSON builder in api.rs")
        health_rust_keys = set(re.findall(r'^\s*"([a-z0-9_]+)"\s*:', health_match.group("body"), re.MULTILINE))
        self.assertGreaterEqual(len(health_rust_keys), 9)

        health_schema = self.spec["components"]["schemas"]["HealthResponse"]
        health_props = set(health_schema["properties"].keys())
        health_required = set(health_schema["required"])
        self.assertFalse(health_schema.get("additionalProperties", True))
        self.assertEqual(health_props, health_rust_keys)
        self.assertEqual(health_required, {"status", "device", "backend", "model", "capabilities"})

        # Edge cache header contract matches deploy/cf_proxy/src/worker.js
        cache_enum = set(self.spec["components"]["headers"]["XHerbCache"]["schema"]["enum"])
        self.assertEqual(cache_enum, {"HIT", "MISS", "BYPASS", "PASS", "SKIP"})
        self.assertIn("XHerbCacheKey", self.spec["components"]["headers"])

        caps_match = re.search(
            r"pub struct ModelCapabilities\s*\{(?P<body>.*?)\}",
            config_rs,
            re.DOTALL,
        )
        self.assertIsNotNone(caps_match, "Could not locate pub struct ModelCapabilities in config.rs")
        caps_rust_keys: set[str] = set()
        pending_rename: str | None = None
        for line in caps_match.group("body").splitlines():
            rename_m = re.search(r'#\[serde\(rename\s*=\s*"([^"]+)"\)\]', line)
            if rename_m:
                pending_rename = rename_m.group(1)
                continue
            field_m = re.search(r"\bpub\s+([a-z0-9_]+)\s*:\s*bool\b", line)
            if field_m:
                caps_rust_keys.add(pending_rename or field_m.group(1))
                pending_rename = None

        caps_schema = self.spec["components"]["schemas"]["ModelCapabilities"]
        caps_props = set(caps_schema["properties"].keys())
        caps_required = set(caps_schema["required"])
        self.assertFalse(caps_schema.get("additionalProperties", True))
        self.assertEqual(caps_props, caps_rust_keys)
        self.assertEqual(caps_required, caps_rust_keys)

        # Verify undocumented extra keys are rejected by HealthResponse & ModelCapabilities
        health_val = _make_validator(self.spec, "HealthResponse")
        with self.assertRaises(jsonschema.ValidationError):
            health_val.validate(
                {
                    "status": "ok",
                    "device": "cuda:0",
                    "backend": "rust-candle",
                    "model": "herb-150m",
                    "capabilities": {k: False for k in caps_rust_keys},
                    "cuda_graph": True,
                    "native_fp8": False,
                    "prefix_kv": False,
                    "prefix_kv_supported": True,
                    "undocumented_field": 1,
                }
            )
        with self.assertRaises(jsonschema.ValidationError):
            health_val.validate(
                {
                    "status": "ok",
                    "device": "cuda:0",
                    "backend": "rust-candle",
                    "model": "herb-150m",
                    "capabilities": {**{k: False for k in caps_rust_keys}, "undocumented_cap": True},
                    "cuda_graph": True,
                    "native_fp8": False,
                    "prefix_kv": False,
                    "prefix_kv_supported": True,
                }
            )

    def test_herb_380m_and_truncation_headers_coverage(self) -> None:
        aliases_380m = {"herb-380m", "herb-380m-latest", "ericlewis/herb-380m"}
        req_model_examples = set(
            self.spec["components"]["schemas"]["SystemOneRequest"]["properties"]["model"]["examples"]
        )
        self.assertTrue(aliases_380m.issubset(req_model_examples))

        health_model_examples = set(
            self.spec["components"]["schemas"]["HealthResponse"]["properties"]["model"]["examples"]
        )
        self.assertIn("herb-380m", health_model_examples)

        health_op = self.spec["paths"]["/health"]["get"]
        self.assertTrue(aliases_380m.issubset(set(health_op["parameters"][0]["schema"]["examples"])))
        self.assertIn("herb380m", health_op["responses"]["200"]["content"]["application/json"]["examples"])

        models_ex = self.spec["paths"]["/v1/models"]["get"]["responses"]["200"]["content"]["application/json"]["examples"]["default"]["value"]["models"]
        self.assertTrue(aliases_380m.issubset({m["name"] for m in models_ex}))

        expected_headers = {
            "X-Herb-Truncated": "#/components/headers/XHerbTruncated",
            "X-Herb-Max-Seq-Len": "#/components/headers/XHerbMaxSeqLen",
            "X-Herb-Dropped-State-Tokens": "#/components/headers/XHerbDroppedStateTokens",
        }
        headers_comp = self.spec["components"]["headers"]
        self.assertIn("XHerbTruncated", headers_comp)
        self.assertIn("XHerbMaxSeqLen", headers_comp)
        self.assertIn("XHerbDroppedStateTokens", headers_comp)
        for path_key in ("/v1/systemone", "/v1/predict"):
            resp_headers = self.spec["paths"][path_key]["post"]["responses"]["200"]["headers"]
            for h_name, ref in expected_headers.items():
                self.assertEqual(resp_headers[h_name]["$ref"], ref)


if __name__ == "__main__":
    unittest.main()
