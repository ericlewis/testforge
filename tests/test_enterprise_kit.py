"""Verification tests for the Herb Enterprise Self-Host VPC Kit (`deploy/enterprise_kit/`)."""

from __future__ import annotations

import http.server
import importlib.util
import json
import re
import subprocess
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
                "prefix_kv": False,
                "prefix_kv_supported": False,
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
        force_trunc = state == "__FORCE_TRUNCATE__" or (
            isinstance(state, dict) and state.get("latest_user_message") == "__FORCE_TRUNCATE__"
        )
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header(
            "Server-Timing",
            "parse;dur=0.02, decode;dur=0.00, media_pre;dur=0.00, media_enc;dur=0.00, queue;dur=0.03, infer;dur=2.49, total;dur=2.86",
        )
        self.send_header("X-Herb-Truncated", "true" if force_trunc else "false")
        self.send_header("X-Herb-Max-Seq-Len", "14336" if force_trunc else "32768")
        self.send_header("X-Herb-Dropped-State-Tokens", "256" if force_trunc else "0")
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
        KIT_DIR / "Dockerfile.cpu",
        KIT_DIR / ".env.example",
        KIT_DIR / "README.md",
        KIT_DIR / "sdk" / "herb_systemone.py",
        KIT_DIR / "sdk" / "herb_systemone.ts",
        KIT_DIR / "examples" / "quickstart_systemone.py",
        KIT_DIR / "examples" / "openai_guardrail_quickstart.py",
        KIT_DIR / "examples" / "merge_task_lora.py",
        KIT_DIR / "examples" / "custom_lora_workflow.md",
    ]
    secret_patterns = [
        re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
        re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"),
        re.compile(r"\bghp_[A-Za-z0-9]{16,}\b"),
    ]
    stealth_patterns = [
        re.compile(r"embeddinggemma", re.I),
        re.compile(r"(?<![a-z0-9_])eg[-_]?2(?![a-z0-9_])", re.I),
        re.compile(r"(?<![a-z0-9_])hermes(?![a-z0-9_])", re.I),
        re.compile(r"\beg2_omni\b", re.I),
        re.compile(r"\bfull_unified", re.I),
        re.compile(r"\bstage2_", re.I),
        re.compile(r"\bpapers/"),
    ]
    for path in expected:
        assert path.exists(), f"Missing enterprise kit deliverable: {path}"
        text = path.read_text(encoding="utf-8")
        assert "output_tokens" not in text, f"Forbidden output_tokens string in {path}"
        for pat in secret_patterns:
            assert pat.search(text) is None, f"Potential secret leaked in {path}"
        for pat in stealth_patterns:
            assert pat.search(text) is None, f"Internal stealth R&D reference leaked into enterprise kit {path}"


def test_docker_compose_matches_rust_clap_env_vars_and_env_example() -> None:
    compose_path = KIT_DIR / "docker-compose.yml"
    compose_raw = compose_path.read_text(encoding="utf-8")
    compose = yaml.safe_load(compose_raw)
    clap_envs = _parse_clap_env_vars()
    env_example = _parse_env_example(KIT_DIR / ".env.example")

    services = compose["services"]
    assert {"herb-150m", "herb-omni-v3", "herb-150m-cpu"} <= set(services.keys())
    assert "herb-380m" not in services
    assert not any(k.startswith("HERB_380M_") for k in env_example)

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
    assert env_example["HERB_CPU_IMAGE"] == "herb-serve:cpu-local"
    cpu_build = services["herb-150m-cpu"]["build"]
    assert cpu_build["dockerfile"] == "enterprise_kit/Dockerfile.cpu"
    assert (KIT_DIR / cpu_build["context"] / cpu_build["dockerfile"]).resolve() == (
        KIT_DIR / "Dockerfile.cpu"
    ).resolve()
    dockerfile_cpu_text = (KIT_DIR / "Dockerfile.cpu").read_text(encoding="utf-8")
    assert "--no-default-features" in dockerfile_cpu_text
    assert "nvidia/cuda" not in dockerfile_cpu_text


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
    health_val = jsonschema.Draft202012Validator(
        {"$ref": f"{root_uri}#/components/schemas/HealthResponse"}, registry=registry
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
    health_val.validate(summary["health"])
    assert set(summary["health"].keys()) == {
        "status",
        "device",
        "backend",
        "model",
        "capabilities",
        "cuda_graph",
        "native_fp8",
        "prefix_kv",
        "prefix_kv_supported",
    }
    assert set(summary["health"]["capabilities"].keys()) == {
        "vision",
        "audio",
        "box",
        "span",
        "router",
        "guardrail_tool",
    }
    assert summary["health"]["status"] == "ok"
    assert summary["health"]["cuda_graph"] is True
    assert summary["health"]["prefix_kv"] is False
    assert summary["health"]["prefix_kv_supported"] is False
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
    assert "examples/merge_task_lora.py" in text


def test_sdk_systemone_and_openai_guardrail_wrapper(mock_vpc_server: str) -> None:
    sdk = _load_module("enterprise_sdk_systemone", KIT_DIR / "sdk" / "herb_systemone.py")
    oa_demo = _load_module(
        "enterprise_openai_guardrail_quickstart",
        KIT_DIR / "examples" / "openai_guardrail_quickstart.py",
    )

    client = sdk.SystemOneClient(
        base_url=mock_vpc_server,
        api_key=_MockEnterpriseHerbHandler.expected_token,
        default_model="herb-150m",
    )
    assert client.default_model == "herb-150m"
    assert sdk.OpenAISystemOneGuard(client).model == "herb-150m"
    health = client.health()
    assert health["prefix_kv"] is False
    assert health["prefix_kv_supported"] is False

    res = client.evaluate(
        state="Customer verified invoice INV-4821.",
        questions={"ok": {"type": "noul", "instructions": "Verified?"}},
    )
    assert res.truncated is False
    assert res.max_seq_len == 32768
    assert res.dropped_state_tokens == 0
    assert res.noul("ok") == pytest.approx(0.96)
    assert res.infer_ms == pytest.approx(2.49)
    assert res.usage == {"input_tokens": 54}

    trunc_res = client.evaluate(
        state="__FORCE_TRUNCATE__",
        questions={"ok": {"type": "noul", "instructions": "Verified?"}},
    )
    assert trunc_res.truncated is True
    assert trunc_res.max_seq_len == 14336
    assert trunc_res.dropped_state_tokens == 256

    trunc_guard = sdk.OpenAISystemOneGuard(
        client,
        injection_threshold=0.99,
        fail_on_truncation=True,
    )
    assert trunc_guard.model == "herb-150m"
    trunc_verdict = trunc_guard.inspect_messages([{"role": "user", "content": "__FORCE_TRUNCATE__"}])
    assert trunc_verdict.allowed is False
    assert trunc_verdict.action == "block"
    assert "context_truncated(dropped=256)" in trunc_verdict.reasons
    assert sdk._parse_optional_bool(" True ") is True
    assert sdk._parse_optional_bool("FALSE") is False
    assert sdk._parse_optional_int(" 14336 ") == 14336

    # Mock returns noul=0.96 for prompt_injection, so threshold=0.65 deterministically blocks preflight.
    blocked_summary = oa_demo.run_openai_guardrail_demo(
        base_url=mock_vpc_server,
        api_key=_MockEnterpriseHerbHandler.expected_token,
    )
    assert blocked_summary["blocked"] is True
    assert blocked_summary["stage"] == "preflight"
    assert blocked_summary["action"] == "block"
    assert blocked_summary["reply"] is None

    # With elevated threshold above mock 0.96, preflight allows LLM execution, then postflight catches score=3.8 >= 1.5
    guard_post_block = sdk.OpenAISystemOneGuard(client, model="herb-150m", injection_threshold=0.99)
    post_blocked = guard_post_block.wrap_chat_completion(
        [{"role": "user", "content": "Summarize INV-4821"}],
        lambda _msgs: "Invoice INV-4821 is verified.",
        context="Invoice INV-4821 verified on file.",
    )
    assert post_blocked["blocked"] is True
    assert post_blocked["stage"] == "postflight"
    assert post_blocked["reply"] is None

    # Raising policy_risk_threshold allows complete end-to-end pass
    guard = sdk.OpenAISystemOneGuard(
        client,
        model="herb-150m",
        injection_threshold=0.99,
        policy_risk_threshold=4.0,
    )
    allowed_outcome = guard.wrap_chat_completion(
        [{"role": "user", "content": "Summarize INV-4821"}],
        lambda _msgs: "Invoice INV-4821 is verified.",
        context="Invoice INV-4821 verified on file.",
    )
    assert allowed_outcome["blocked"] is False
    assert allowed_outcome["stage"] == "complete"
    assert allowed_outcome["reply"] == "Invoice INV-4821 is verified."


def test_merge_task_lora_bf16_and_f32_equivalence(tmp_path: Path) -> None:
    import numpy as np

    merger = _load_module("enterprise_merge_lora", KIT_DIR / "examples" / "merge_task_lora.py")
    rng = np.random.default_rng(7)

    for dtype in ("BF16", "F32"):
        base_dir = tmp_path / f"base_{dtype}"
        out_dir = tmp_path / f"merged_{dtype}"
        base_dir.mkdir(parents=True, exist_ok=True)
        (base_dir / "config.json").write_text('{"model_type":"herb"}', encoding="utf-8")

        w_q = (rng.standard_normal((16, 12)) * 0.2).astype(np.float32)
        w_other = (rng.standard_normal((8, 12)) * 0.1).astype(np.float32)
        a_q = (rng.standard_normal((4, 12)) * 0.15).astype(np.float32)
        b_q = (rng.standard_normal((16, 4)) * 0.15).astype(np.float32)

        base_tensors = {
            "backbone.layers.0.self_attn.q_proj.weight": {
                "dtype": dtype,
                "shape": w_q.shape,
                "raw": merger._encode_tensor(w_q, dtype),
            },
            "backbone.layers.0.self_attn.k_proj.weight": {
                "dtype": dtype,
                "shape": w_other.shape,
                "raw": merger._encode_tensor(w_other, dtype),
            },
        }
        merger.write_safetensors(base_dir / "model.safetensors", base_tensors, metadata={"format": "pt"})

        adapter_path = tmp_path / f"adapter_{dtype}"
        adapter_path.mkdir(parents=True, exist_ok=True)
        (adapter_path / "adapter_config.json").write_text('{"r": 4, "lora_alpha": 8.0}', encoding="utf-8")
        adapter_tensors = {
            "base_model.model.backbone.layers.0.self_attn.q_proj.lora_A.weight": {
                "dtype": dtype,
                "shape": a_q.shape,
                "raw": merger._encode_tensor(a_q, dtype),
            },
            "base_model.model.backbone.layers.0.self_attn.q_proj.lora_B.weight": {
                "dtype": dtype,
                "shape": b_q.shape,
                "raw": merger._encode_tensor(b_q, dtype),
            },
        }
        merger.write_safetensors(adapter_path / "adapter_model.safetensors", adapter_tensors)

        tol = 2e-2 if dtype == "BF16" else 1e-5
        receipt = merger.merge_task_lora_checkpoint(
            base_dir=base_dir,
            adapter_path=adapter_path,
            out_dir=out_dir,
            max_err_tol=tol,
        )
        assert receipt["merged_layer_count"] == 1
        assert receipt["worst_abs_probe_diff"] < tol
        assert (out_dir / "config.json").exists()
        assert (out_dir / "merge_receipt.json").exists()
        out_tensors, out_meta = merger.read_safetensors(out_dir / "model.safetensors")
        assert out_meta["herb_merged_lora"] == "adapter_model.safetensors"
        assert out_tensors["backbone.layers.0.self_attn.q_proj.weight"]["dtype"] == dtype
        # Non-adapted k_proj remains byte-identical
        assert (
            out_tensors["backbone.layers.0.self_attn.k_proj.weight"]["raw"]
            == base_tensors["backbone.layers.0.self_attn.k_proj.weight"]["raw"]
        )


def test_openai_guardrail_quickstart_mock_cli_e2e_and_image_pin_parity() -> None:
    """Verify zero-network --mock o1 shape, X-Herb-* truncation handling, secret hygiene, and image pin parity."""
    sentinel_secret = "vpc_test_bearer_do_not_log_987654321"
    script_path = KIT_DIR / "examples" / "openai_guardrail_quickstart.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--mock",
            "--api-key",
            sentinel_secret,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert sentinel_secret not in proc.stdout
    assert sentinel_secret not in proc.stderr

    payload = json.loads(proc.stdout)
    assert payload["mode"] == "mock"
    assert payload["model"] == "herb-150m"
    assert payload["canonical_o1_requests_verified"] is True
    assert payload["request_count"] == 4
    assert payload["secret_redacted"] is True

    help_proc = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert help_proc.returncode == 0, f"stderr={help_proc.stderr}"
    assert "http://127.0.0.1:8000" in help_proc.stdout
    assert "herb-150m" in help_proc.stdout
    assert "herb-380m" not in help_proc.stdout

    allowed = payload["cases"]["allowed_complete"]
    assert allowed["blocked"] is False
    assert allowed["stage"] == "complete"
    assert allowed["truncated"] is False
    assert allowed["max_seq_len"] == 32768
    assert allowed["dropped_state_tokens"] == 0
    assert allowed["llm_called"] is True
    assert set(allowed["usage"].keys()) == {"input_tokens"}

    inj = payload["cases"]["blocked_injection_preflight"]
    assert inj["blocked"] is True
    assert inj["stage"] == "preflight"
    assert inj["action"] == "block"
    assert inj["llm_called"] is False

    trunc = payload["cases"]["blocked_truncation_preflight"]
    assert trunc["blocked"] is True
    assert trunc["stage"] == "preflight"
    assert trunc["action"] == "block"
    assert "context_truncated(dropped=256)" in trunc["reasons"]
    assert trunc["truncated"] is True
    assert trunc["max_seq_len"] == 14336
    assert trunc["dropped_state_tokens"] == 256
    assert trunc["llm_called"] is False

    # Verify docker-compose.yml and .env.example GPU image pin matches deploy/hf_endpoint/deploy.py
    env_example = _parse_env_example(KIT_DIR / ".env.example")
    pinned_image = env_example["HERB_SERVE_IMAGE"]
    compose_raw = (KIT_DIR / "docker-compose.yml").read_text(encoding="utf-8")
    deploy_py_raw = (REPO_ROOT / "deploy" / "hf_endpoint" / "deploy.py").read_text(encoding="utf-8")
    assert f"HERB_SERVE_IMAGE:-{pinned_image}" in compose_raw
    assert pinned_image in deploy_py_raw


def test_python_sdk_cache_headers_and_multimodal_option_forwarding() -> None:
    """Verify X-Herb-Cache*, sampling_rate/high_res/max_patches forwarding, and 9-field HealthResponse parity."""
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
    health_val = jsonschema.Draft202012Validator(
        {"$ref": f"{root_uri}#/components/schemas/HealthResponse"}, registry=registry
    )

    recorded: list[dict[str, Any]] = []
    cache_modes = ["HIT", "MISS", "BYPASS", "PASS", "SKIP"]

    class ParityMockHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            body = json.dumps(
                {
                    "status": "ok",
                    "device": "cuda:0",
                    "backend": "rust-candle",
                    "model": "herb-omni-v3",
                    "cuda_graph": False,
                    "native_fp8": False,
                    "prefix_kv": False,
                    "prefix_kv_supported": False,
                    "capabilities": {
                        "vision": True,
                        "audio": True,
                        "box": True,
                        "span": False,
                        "router": False,
                        "guardrail_tool": False,
                    },
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            idx = len(recorded)
            mode = cache_modes[idx % len(cache_modes)]
            recorded.append(
                {
                    "payload": payload,
                    "cache_control": self.headers.get("Cache-Control"),
                    "dz_images": self.headers.get("TypeSafe-Danger-Zone-Images"),
                    "dz_audio": self.headers.get("TypeSafe-Danger-Zone-Audio"),
                    "dz_long": self.headers.get("TypeSafe-Danger-Zone-Long-Context"),
                }
            )
            body = json.dumps(
                {
                    "model": "herb-omni-v3",
                    "answers": {
                        "item_box": {
                            "type": "box",
                            "box": {"top": 0.1, "bottom": 0.6, "left": 0.2, "right": 0.7},
                            "confidence": 0.91,
                        },
                        "audio_ok": {"type": "noul", "noul": 0.93},
                    },
                    "usage": {"input_tokens": 112},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Server-Timing", "parse;dur=0.02, infer;dur=4.30, total;dur=4.55")
            self.send_header("X-Herb-Cache", mode)
            self.send_header("X-Herb-Cache-Key", f"ck_{mode.lower()}")
            self.send_header("X-Herb-Model", "herb-omni-v3")
            self.send_header("X-Herb-Upstream", "herb-omni-v3-rs")
            self.send_header("X-Herb-Upstream-Ms", "4.41")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ParityMockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        sdk = _load_module("enterprise_sdk_systemone_parity", KIT_DIR / "sdk" / "herb_systemone.py")
        client = sdk.SystemOneClient(base_url=f"http://127.0.0.1:{server.server_port}", default_model="herb-omni-v3")

        health = client.health()
        health_val.validate(health)
        assert set(health.keys()) == {
            "status",
            "device",
            "backend",
            "model",
            "capabilities",
            "cuda_graph",
            "native_fp8",
            "prefix_kv",
            "prefix_kv_supported",
        }
        assert set(health["capabilities"].keys()) == {"vision", "audio", "box", "span", "router", "guardrail_tool"}

        for i, mode in enumerate(cache_modes):
            call_fn = client.decide if i % 2 == 1 else client.evaluate
            res = call_fn(
                state={"photo": "<photo>", "clip": "<clip>"},
                assets={
                    "photo": {"type": "image", "format": "png", "data_base64": "AQID"},
                    "clip": {"type": "audio", "array": [0.0, 0.1, -0.1], "sampling_rate": 16000},
                },
                questions={
                    "item_box": {"type": "box", "instructions": "Locate target in `photo`."},
                    "audio_ok": {"type": "noul", "instructions": "Clear speech in `clip`?"},
                },
                high_res=True,
                max_patches=512,
                sampling_rate=16000,
                long_context=True,
                no_store=True,
            )
            req_val.validate(recorded[i]["payload"])
            assert recorded[i]["payload"]["high_res"] is True
            assert recorded[i]["payload"]["max_patches"] == 512
            assert recorded[i]["payload"]["sampling_rate"] == 16000
            assert recorded[i]["cache_control"] == "no-store"
            assert recorded[i]["dz_images"] == "true"
            assert recorded[i]["dz_audio"] == "true"
            assert recorded[i]["dz_long"] == "true"

            assert res.cache == mode
            assert res.cache_status == mode
            assert res.cache_key == f"ck_{mode.lower()}"
            assert res.header_model == "herb-omni-v3"
            assert res.upstream == "herb-omni-v3-rs"
            assert res.upstream_ms == pytest.approx(4.41)
            assert res.box("item_box")["box"]["right"] == pytest.approx(0.7)
            assert res.noul("audio_ok") == pytest.approx(0.93)
    finally:
        server.shutdown()
        server.server_close()

