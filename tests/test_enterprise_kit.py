"""Verification tests for the Herb Enterprise Self-Host VPC Kit (`deploy/enterprise_kit/`)."""

from __future__ import annotations

import http.server
import importlib.util
import json
import re
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
KIT_DIR = REPO_ROOT / "deploy" / "enterprise_kit"
MAIN_RS = REPO_ROOT / "deploy" / "herb_serve_rs" / "src" / "main.rs"
OPENAPI_JSON = REPO_ROOT / "docs" / "openapi_systemone.json"

# Standard non-herb env vars allowed in docker-compose.yml alongside main.rs Clap env vars.
ALLOWED_NON_CLAP_ENV_VARS = {"HF_HUB_OFFLINE"}


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _parse_clap_env_vars() -> set[str]:
    text = MAIN_RS.read_text(encoding="utf-8")
    return set(re.findall(r'env\s*=\s*"([A-Z0-9_]+)"', text))


def _parse_env_example(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, val = line.partition("=")
        assert sep == "=", f"Malformed .env.example line: {raw_line}"
        values[key.strip()] = val.strip()
    return values


class _MockEnterpriseHerbHandler(http.server.BaseHTTPRequestHandler):
    expected_token = "vpc-test-token"

    def do_GET(self) -> None:  # noqa: N802
        if self.path != "/health":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps(
            {
                "status": "ok",
                "device": "cuda:0",
                "backend": "rust-candle",
                "model": "herb-150m",
                "cuda_graph": True,
                "native_fp8": False,
                "capabilities": {
                    "vision": False,
                    "audio": False,
                    "box": False,
                    "span": True,
                    "router": True,
                    "guardrail_tool": True,
                },
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        auth = self.headers.get("Authorization", "")
        if auth != f"Bearer {self.expected_token}":
            err = json.dumps({"detail": "Invalid or missing Bearer API key."}).encode("utf-8")
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return

        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        answers: dict[str, Any] = {}
        state = payload.get("state", {})

        for qid, q in payload["questions"].items():
            qtype = q["type"]
            if qtype == "noul":
                answers[qid] = {"type": "noul", "noul": 0.96}
            elif qtype == "choice":
                first_key = next(iter(q["criteria"].keys()))
                answers[qid] = {
                    "type": "choice",
                    "choice": first_key,
                    "confidence": 0.94,
                    "probabilities": {first_key: 0.94},
                }
            elif qtype == "score":
                answers[qid] = {
                    "type": "score",
                    "score": 3.8,
                    "confidence": 0.89,
                    "legend": {str(i): str(v) for i, v in enumerate(q["criteria"])},
                    "probabilities": {str(i): (1.0 if i == len(q["criteria"]) - 1 else 0.0) for i in range(len(q["criteria"]))},
                }
            elif qtype == "span":
                target = q.get("target", "")
                target_text = state.get(target, "") if isinstance(state, dict) else str(state)
                snippet = target_text[: min(12, len(target_text))]
                answers[qid] = {
                    "type": "span",
                    "mode": q.get("mode", "custom"),
                    "target": target,
                    "target_char_len": len(target_text),
                    "present_prob": 0.99,
                    "spans": (
                        [
                            {
                                "text": snippet,
                                "start": 0,
                                "end": len(snippet),
                                "label": q.get("mode", "span"),
                                "confidence": 0.95,
                            }
                        ]
                        if snippet
                        else []
                    ),
                }

        body = json.dumps(
            {
                "model": payload["model"],
                "answers": answers,
                "usage": {"input_tokens": 54},
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header(
            "Server-Timing",
            "parse;dur=0.02, decode;dur=0.00, media_pre;dur=0.00, media_enc;dur=0.00, queue;dur=0.03, infer;dur=2.49, total;dur=2.86",
        )
        self.send_header("X-Herb-Truncated", "false")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


@pytest.fixture()
def mock_vpc_server() -> str:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockEnterpriseHerbHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


def test_enterprise_kit_files_exist_and_have_zero_secrets_or_output_tokens() -> None:
    expected = [
        KIT_DIR / "docker-compose.yml",
        KIT_DIR / ".env.example",
        KIT_DIR / "README.md",
        KIT_DIR / "examples" / "quickstart_systemone.py",
        KIT_DIR / "examples" / "custom_lora_workflow.md",
    ]
    secret_patterns = [
        re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
        re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"),
        re.compile(r"\bghp_[A-Za-z0-9]{16,}\b"),
    ]
    for path in expected:
        assert path.exists(), f"Missing enterprise kit deliverable: {path}"
        text = path.read_text(encoding="utf-8")
        assert "output_tokens" not in text, f"Forbidden output_tokens string in {path}"
        for pat in secret_patterns:
            assert pat.search(text) is None, f"Potential secret leaked in {path}"


def test_docker_compose_matches_rust_clap_env_vars_and_env_example() -> None:
    compose_path = KIT_DIR / "docker-compose.yml"
    compose_raw = compose_path.read_text(encoding="utf-8")
    compose = yaml.safe_load(compose_raw)
    clap_envs = _parse_clap_env_vars()
    env_example = _parse_env_example(KIT_DIR / ".env.example")

    services = compose["services"]
    assert {"herb-150m", "herb-380m", "herb-omni-v3", "herb-150m-cpu"} <= set(services.keys())

    # Every variable referenced via ${VAR:-default} in docker-compose.yml must be documented in .env.example
    referenced_vars = set(re.findall(r"\$\{([A-Z0-9_]+)(?::-[^}]*)?\}", compose_raw))
    missing_from_env = referenced_vars - set(env_example.keys())
    assert not missing_from_env, f"Compose vars missing from .env.example: {sorted(missing_from_env)}"

    for svc_name, svc in services.items():
        env_map = svc["environment"]
        for key, val in env_map.items():
            assert key in clap_envs or key in ALLOWED_NON_CLAP_ENV_VARS, (
                f"Service {svc_name} sets unknown herb-serve env var: {key}"
            )
            if key == "HERB_WARMUP":
                assert str(val) not in ("1", "0"), f"HERB_WARMUP must be Clap boolean true/false, got {val!r}"
        # Verify air-gapped read-only model mount is present
        assert any(":/repository:ro" in str(v) for v in svc.get("volumes", [])), (
            f"Service {svc_name} must mount :/repository:ro for air-gapped VPC safety"
        )
        assert "healthcheck" in svc, f"Service {svc_name} missing healthcheck"

    assert env_example["HERB_WARMUP"] == "true"
    assert env_example["HERB_MAX_SEQ_LEN"] == "32768"
    assert env_example["HERB_MAX_BATCH_TOKENS"] == "32768"
    assert env_example["HERB_CUDA_GRAPH"] == "true"
    assert env_example["HERB_NATIVE_FP8_GEMM"] == "false"


def test_quickstart_systemone_runs_against_mock_vpc_and_matches_openapi(mock_vpc_server: str) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    from referencing import Registry, Resource
    from referencing.jsonschema import DRAFT202012

    spec = json.loads(OPENAPI_JSON.read_text(encoding="utf-8"))
    root_uri = "https://herb.ericlewis.ai/docs/openapi.json"
    registry = Registry().with_resource(
        root_uri, Resource.from_contents(spec, default_specification=DRAFT202012)
    )
    req_val = jsonschema.Draft202012Validator(
        {"$ref": f"{root_uri}#/components/schemas/SystemOneRequest"}, registry=registry
    )

    qs = _load_module("enterprise_quickstart", KIT_DIR / "examples" / "quickstart_systemone.py")
    payloads = qs.build_vpc_smoke_payloads(model="herb-150m")
    assert isinstance(payloads, dict) and len(payloads) >= 3
    for name, payload in payloads.items():
        req_val.validate(payload)
        assert payload["model"] == "herb-150m", f"Unexpected model in {name}"

    summary = qs.run_vpc_quickstart(
        base_url=mock_vpc_server,
        api_key=_MockEnterpriseHerbHandler.expected_token,
        model="herb-150m",
    )
    assert summary["health"]["status"] == "ok"
    assert summary["health"]["cuda_graph"] is True
    assert len(summary["checks"]) >= 4
    for case_name, rec in summary["checks"].items():
        assert rec["status"] == 200, f"Unexpected HTTP status in {case_name}"
        assert rec["usage"]["input_tokens"] > 0, f"Missing input_tokens in {case_name}"
        assert set(rec["usage"].keys()) == {"input_tokens"}
        assert rec["server_timing_ms"]["infer"] == pytest.approx(2.49)
        assert rec["x_herb_truncated"] == "false"


def test_custom_lora_workflow_references_real_scripts_and_env_vars() -> None:
    text = (KIT_DIR / "examples" / "custom_lora_workflow.md").read_text(encoding="utf-8")
    assert "train_herb_invariance_o4_distill.py" in text
    assert "--model-path" in text and "--pack-dir" in text and "--out-dir" in text
    assert "--merge-lora-on-export" in text
    assert "HF_MODEL_DIR=/repository" in text
    assert "HERB_MODEL_DIR" not in text
    for env_var in (
        "HERB_ROUTER_ADAPTER_PATH",
        "HERB_GUARDRAIL_TOOL_ADAPTER_PATH",
        "HERB_SPAN_ADAPTERS_DIR",
    ):
        assert env_var in text
        assert env_var in _parse_clap_env_vars()
