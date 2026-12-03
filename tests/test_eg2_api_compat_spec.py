"""Contract & compatibility validation tests for HER-23 (`docs/EG2_SYSTEMONE_API_COMPATIBILITY_SPEC.md`)."""

from __future__ import annotations

import contextlib
import http.server
import importlib.util
import json
import re
import sys
import threading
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
SPEC_MD_PATH = REPO_ROOT / "docs" / "EG2_SYSTEMONE_API_COMPATIBILITY_SPEC.md"
DOCS_INDEX_PATH = REPO_ROOT / "docs" / "INDEX.md"
OPENAPI_YAML_PATH = REPO_ROOT / "docs" / "openapi_systemone.yaml"
WORKER_JS_PATH = REPO_ROOT / "deploy" / "cf_proxy" / "src" / "worker.js"
CF_CONFIG_PATH = REPO_ROOT / "deploy" / "cf_proxy" / "cloudflare.config.ts"
DEPLOY_PY_PATH = REPO_ROOT / "deploy" / "hf_endpoint" / "deploy.py"
RENDER_RS_PATH = REPO_ROOT / "deploy" / "herb_serve_rs" / "src" / "render.rs"
EG2_PY_PATH = REPO_ROOT / "src" / "testforge" / "modeling" / "herb_embeddinggemma2.py"
SDK_PY_PATH = REPO_ROOT / "deploy" / "enterprise_kit" / "sdk" / "herb_systemone.py"

FIXTURE_BLOCK_RE = re.compile(
    r"<!--\s*contract-fixture:\s*(?P<schema>\w+)\s+id=(?P<id>[a-zA-Z0-9_.-]+)\s*-->\s*```json\s*(?P<body>.*?)\s*```",
    re.DOTALL,
)


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_validator(openapi_spec: dict[str, Any], schema_name: str):
    if Draft202012Validator is None or Registry is None or Resource is None or DRAFT202012 is None:
        raise unittest.SkipTest("jsonschema>=4.18 (with referencing) required for JSON Schema validation")
    root_uri = "https://herb.ericlewis.ai/docs/openapi.json"
    registry = Registry().with_resource(
        root_uri, Resource.from_contents(openapi_spec, default_specification=DRAFT202012)
    )
    return Draft202012Validator({"$ref": f"{root_uri}#/components/schemas/{schema_name}"}, registry=registry)


def _extract_js_string_set(js_text: str, const_name: str) -> set[str]:
    match = re.search(rf"const\s+{re.escape(const_name)}\s*=\s*new\s+Set\(\[(.*?)\]\)", js_text, re.DOTALL)
    if not match:
        raise AssertionError(f"Could not find JS Set {const_name} in {WORKER_JS_PATH}")
    return set(re.findall(r'"([^"]+)"', match.group(1)))


def _extract_contract_fixtures(md_text: str) -> dict[str, tuple[str, dict[str, Any]]]:
    fixtures: dict[str, tuple[str, dict[str, Any]]] = {}
    for m in FIXTURE_BLOCK_RE.finditer(md_text):
        fid = m.group("id")
        schema = m.group("schema")
        data = json.loads(m.group("body"))
        fixtures[fid] = (schema, data)
    return fixtures


class Eg2ApiCompatibilitySpecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.spec_md = SPEC_MD_PATH.read_text(encoding="utf-8")
        cls.docs_index = DOCS_INDEX_PATH.read_text(encoding="utf-8")
        cls.openapi = yaml.safe_load(OPENAPI_YAML_PATH.read_text(encoding="utf-8"))
        cls.worker_js = WORKER_JS_PATH.read_text(encoding="utf-8")
        cls.deploy_py = DEPLOY_PY_PATH.read_text(encoding="utf-8")
        cls.fixtures = _extract_contract_fixtures(cls.spec_md)

    def test_spec_indexed_and_promotion_hold_explicit(self) -> None:
        self.assertIn("EG2_SYSTEMONE_API_COMPATIBILITY_SPEC.md", self.docs_index)
        self.assertIn("RESEARCH / DEV-ONLY — NO PRODUCTION PROMOTION", self.spec_md)
        for gate_id in ("HER-27", "HER-26", "HER-16", "HER-28", ">=299", "<=1%"):
            self.assertIn(gate_id, self.spec_md)
        # Paired box calibration & hidden-abstention discipline must be spelled out.
        for phrase in ("raw_acc50", "gated_acc50", "absent_fp", "Platt", "p=0.50"):
            self.assertIn(phrase, self.spec_md)
        # Ensure L4 COGS math ($2.40/hr -> $0.80/hr, 67% reduction, $1,152/mo saved) is grounded.
        for econ in ("$2.40", "$0.80", "67%", "$1,152"):
            self.assertIn(econ, self.spec_md)

    def test_embedded_fixtures_conform_to_openapi_31_and_zero_output_tokens(self) -> None:
        expected_ids = {
            "eg2_alias_map": "AliasRoutingMap",
            "eg2_health_strict": "HealthResponse",
            "eg2_text_dropin_req": "SystemOneRequest",
            "eg2_text_dropin_resp": "SystemOneResponse",
            "eg2_omni_crossref_req": "SystemOneRequest",
            "eg2_omni_crossref_resp": "SystemOneResponse",
            "eg2_span_target_req": "SystemOneRequest",
            "eg2_span_target_resp": "SystemOneResponse",
        }
        self.assertEqual(set(self.fixtures.keys()), set(expected_ids.keys()))
        for fid, schema_name in expected_ids.items():
            self.assertEqual(self.fixtures[fid][0], schema_name)

        req_val = _make_validator(self.openapi, "SystemOneRequest")
        resp_val = _make_validator(self.openapi, "SystemOneResponse")
        health_val = _make_validator(self.openapi, "HealthResponse")

        health_val.validate(self.fixtures["eg2_health_strict"][1])

        for req_id in ("eg2_text_dropin_req", "eg2_omni_crossref_req", "eg2_span_target_req"):
            with self.subTest(fixture=req_id):
                payload = self.fixtures[req_id][1]
                req_val.validate(payload)

        for resp_id in ("eg2_text_dropin_resp", "eg2_omni_crossref_resp", "eg2_span_target_resp"):
            with self.subTest(fixture=resp_id):
                resp = self.fixtures[resp_id][1]
                resp_val.validate(resp)
                self.assertEqual(list(resp["usage"].keys()), ["input_tokens"])

        # Span fixture must slice exact UTF-8 character offsets of state.claim.
        claim = self.fixtures["eg2_span_target_req"][1]["state"]["claim"]
        span_ans = self.fixtures["eg2_span_target_resp"][1]["answers"]["pii_guard"]
        self.assertEqual(span_ans["target_char_len"], len(claim))
        for sp in span_ans["spans"]:
            self.assertEqual(claim[sp["start"] : sp["end"]], sp["text"])

        # Box fixture must satisfy valid [0,1] box coordinates + confidence range.
        box_ans = self.fixtures["eg2_omni_crossref_resp"][1]["answers"]["target_box"]
        coords = box_ans["box"]
        self.assertTrue(0.0 <= coords["top"] <= coords["bottom"] <= 1.0)
        self.assertTrue(0.0 <= coords["left"] <= coords["right"] <= 1.0)
        self.assertTrue(0.0 <= box_ans["confidence"] <= 1.0)

        # Negative wire-drift checks against strict schemas:
        # 1) Adding output_tokens breaks Usage schema.
        bad_usage = json.loads(json.dumps(self.fixtures["eg2_text_dropin_resp"][1]))
        bad_usage["usage"]["output_tokens"] = 0
        with self.assertRaises(jsonschema.ValidationError):
            resp_val.validate(bad_usage)

        # 2) Adding undeclared `"abstained"` boolean to BoxAnswer breaks strict BoxAnswer schema.
        bad_box = json.loads(json.dumps(self.fixtures["eg2_omni_crossref_resp"][1]))
        bad_box["answers"]["target_box"]["abstained"] = False
        with self.assertRaises(jsonschema.ValidationError):
            resp_val.validate(bad_box)

    def test_alias_map_covers_all_active_fleet_and_worker_aliases(self) -> None:
        alias_map = self.fixtures["eg2_alias_map"][1]
        preserved = set(alias_map["deprecated_public_aliases_preserved"])

        # Cross-check against worker.js active sets.
        expected_worker_aliases: set[str] = {"herb-150m", "herb-latest"}
        for js_set in (
            "OMNI_MODEL_NAMES",
            "OMNI_V3_MODEL_NAMES",
            "VL_MODEL_NAMES",
            "HERB_380M_MODEL_NAMES",
            "DROPIN_ALIAS_NAMES",
        ):
            expected_worker_aliases |= _extract_js_string_set(self.worker_js, js_set)

        # Cross-check against /v1/models examples in OpenAPI.
        models_ex = self.openapi["paths"]["/v1/models"]["get"]["responses"]["200"]["content"][
            "application/json"
        ]["examples"]["default"]["value"]["models"]
        expected_openapi_models = {m["name"] for m in models_ex}

        # Cross-check against DEPLOY_PRESETS HERB_MODEL_ALIASES in deploy/hf_endpoint/deploy.py.
        preset_aliases_match = re.search(r"HERB_MODEL_ALIASES=([^\"]+)", self.deploy_py)
        expected_deploy_aliases = (
            set(preset_aliases_match.group(1).split(",")) if preset_aliases_match else set()
        )

        all_required = expected_worker_aliases | expected_openapi_models | expected_deploy_aliases
        missing = sorted(all_required - preserved)
        self.assertEqual(missing, [], f"Legacy aliases missing from EG2 preservation list: {missing}")

        # Validate that every preserved alias passes SystemOneRequest OpenAPI schema on text/omni calls.
        req_val = _make_validator(self.openapi, "SystemOneRequest")
        base_req = json.loads(json.dumps(self.fixtures["eg2_text_dropin_req"][1]))
        for model_alias in sorted(all_required):
            with self.subTest(alias=model_alias):
                candidate = {**base_req, "model": model_alias}
                req_val.validate(candidate)

    def test_python_enterprise_sdk_parses_unified_eg2_responses_unchanged(self) -> None:
        sdk = _load_module("herb_systemone_her23_test", SDK_PY_PATH)
        text_req = self.fixtures["eg2_text_dropin_req"][1]
        text_resp = self.fixtures["eg2_text_dropin_resp"][1]
        omni_req = self.fixtures["eg2_omni_crossref_req"][1]
        omni_resp = self.fixtures["eg2_omni_crossref_resp"][1]
        span_req = self.fixtures["eg2_span_target_req"][1]
        span_resp = self.fixtures["eg2_span_target_resp"][1]

        response_by_model = {
            "herb-380m": text_resp,
            "herb-omni-v3": omni_resp,
            "herb-150m": span_resp,
        }

        class _MockUnifiedHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                nbytes = int(self.headers.get("Content-Length", "0"))
                req_json = json.loads(self.rfile.read(nbytes).decode("utf-8"))
                body = json.dumps(response_by_model[req_json["model"]]).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header(
                    "Server-Timing",
                    "parse;dur=0.02, decode;dur=0.05, media_pre;dur=0.10, media_enc;dur=1.20, queue;dur=0.02, infer;dur=3.80, total;dur=5.19",
                )
                self.send_header("X-Herb-Truncated", "false")
                self.send_header("X-Herb-Max-Seq-Len", "32768")
                self.send_header("X-Herb-Dropped-State-Tokens", "0")
                self.send_header("X-Herb-Upstream", "herb-eg2-omni")
                self.send_header("X-Herb-Cache", "BYPASS")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockUnifiedHandler)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            client = sdk.SystemOneClient(base_url=f"http://127.0.0.1:{srv.server_address[1]}")

            r_text = client.evaluate(
                model=text_req["model"],
                adapter=text_req["adapter"],
                state=text_req["state"],
                questions=text_req["questions"],
                long_context=True,
                no_cache=True,
            )
            self.assertGreater(r_text.noul("is_outage"), 0.9)
            self.assertEqual(r_text.choice("team"), "auth")
            self.assertAlmostEqual(r_text.score("severity"), 1.94, places=4)
            self.assertFalse(r_text.truncated)
            self.assertEqual(r_text.max_seq_len, 32768)
            self.assertEqual(r_text.dropped_state_tokens, 0)
            self.assertEqual(r_text.upstream, "herb-eg2-omni")
            self.assertEqual(r_text.cache, "BYPASS")
            self.assertEqual(r_text.usage, {"input_tokens": 96})

            r_omni = client.evaluate(
                model=omni_req["model"],
                state=omni_req["state"],
                assets=omni_req["assets"],
                questions=omni_req["questions"],
            )
            self.assertGreater(r_omni.noul("target_present"), 0.9)
            self.assertEqual(r_omni.answers["target_box"]["type"], "box")
            self.assertGreater(r_omni.answers["target_box"]["confidence"], 0.9)

            r_span = client.evaluate(
                model=span_req["model"],
                state=span_req["state"],
                questions=span_req["questions"],
            )
            self.assertEqual([s["text"] for s in r_span.spans("pii_guard")], ["Maya Lin", "maya.lin@acme.io"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_noul_polarity_risk_matches_live_source_truth(self) -> None:
        render_rs = RENDER_RS_PATH.read_text(encoding="utf-8")
        eg2_py = EG2_PY_PATH.read_text(encoding="utf-8")
        self.assertIn('("true".to_string(), Some(t_val))', render_rs)
        self.assertIn('[(low["false"], raw[low["false"]]), (low["true"], raw[low["true"]])]', eg2_py)
        self.assertIn("noul` Binary Polarity Inversion", self.spec_md)

    def test_worker_js_cache_isolation_headers_and_cloudflare_config_rollback(self) -> None:
        cf_cfg = CF_CONFIG_PATH.read_text(encoding="utf-8")

        # 1. Danger-Zone, Cache-Control, and X-Herb-* headers match worker.js CORS + forwarding allowlists
        for hdr in (
            "typesafe-danger-zone-images",
            "typesafe-danger-zone-audio",
            "typesafe-danger-zone-long-context",
            "content-encoding",
            "x-herb-model",
        ):
            self.assertIn(hdr, self.worker_js)
        for expose_hdr in (
            "X-Herb-Cache",
            "X-Herb-Cache-Key",
            "X-Herb-Upstream",
            "X-Herb-Upstream-Ms",
            "X-Herb-Truncated",
            "X-Herb-Max-Seq-Len",
            "X-Herb-Dropped-State-Tokens",
            "Server-Timing",
        ):
            self.assertIn(expose_hdr, self.worker_js)

        # 2. Cache isolation keyPayload hashes CACHE_VERSION + selected.target + Danger-Zone headers + body
        for token in (
            "v: cacheVersion",
            "u: selected.target",
            "p: url.pathname",
            "q: url.search",
            "body: canonicalize(parsed)",
            "__herb_cache/systemone/",
            "__herb_cache/models/",
            'cacheControl.includes("no-store")',
            'cacheLabel: "BYPASS"',
            "forceNoStore: true",
            "rewrittenUpstreamModel",
            "hasMultimodalHeaders",
        ):
            self.assertIn(token, self.worker_js)

        # 3. cloudflare.config.ts defines all 4 upstream bindings, CACHE_VERSION, and aws:us-east-1 placement
        for var_name in (
            "UPSTREAM_URL",
            "OMNI_UPSTREAM_URL",
            "HERB_380M_ENDPOINT_URL",
            "HERB_OMNI_V3_ENDPOINT_URL",
            "CACHE_VERSION",
            "CACHE_TTL_SECONDS",
            "aws:us-east-1",
        ):
            self.assertIn(var_name, cf_cfg)

        # 4. Spec records Evangeline HER-16 HA bounds, HER-28 router gate, and zstd/cache cutover safeguards
        for phrase in (
            "min_replica=2",
            "-33%",
            "hypothetical single-replica GPU compute upper bound",
            "4336a3e",
            "20.8% -> 8.3%",
            "25.0%",
            "OMNI_UPSTREAM_URL",
            "X-Herb-Cache-Key",
        ):
            self.assertIn(phrase, self.spec_md)


if __name__ == "__main__":
    unittest.main()
