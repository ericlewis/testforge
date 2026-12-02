"""Tests for examples/ cookbooks and staged HF model cards."""

from __future__ import annotations

import http.server
import importlib.util
import json
import re
import subprocess
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"
MODEL_CARDS_DIR = REPO_ROOT / "docs" / "model_cards"


def _load_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _MockHerbHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        answers: dict[str, Any] = {}
        for qid, q in payload["questions"].items():
            q_type = q["type"]
            if q_type == "noul":
                answers[qid] = {"type": "noul", "noul": 0.91}
            elif q_type == "choice":
                first_key = next(iter(q["criteria"].keys()))
                answers[qid] = {
                    "type": "choice",
                    "choice": first_key,
                    "confidence": 0.9,
                    "probabilities": {first_key: 0.95},
                }
            elif q_type == "box":
                answers[qid] = {
                    "type": "box",
                    "box": {"top": 0.1, "bottom": 0.5, "left": 0.2, "right": 0.8},
                    "confidence": 0.88,
                }
            elif q_type == "span":
                answers[qid] = {
                    "type": "span",
                    "mode": q.get("mode", "custom"),
                    "target": q.get("target", ""),
                    "target_char_len": 10,
                    "present_prob": 0.95,
                    "spans": [
                        {
                            "text": "Alice",
                            "start": 3,
                            "end": 8,
                            "label": "person",
                            "confidence": 0.97,
                        }
                    ],
                }
        resp = json.dumps(
            {
                "model": payload["model"],
                "answers": answers,
                "usage": {"input_tokens": 42},
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header(
            "Server-Timing",
            "parse;dur=0.01, decode;dur=0.00, media_pre;dur=0.00, media_enc;dur=0.00, queue;dur=0.02, infer;dur=3.47, total;dur=3.61",
        )
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


@pytest.fixture()
def mock_server() -> str:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockHerbHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


def test_shell_cookbooks_pass_bash_syntax_check() -> None:
    sh_files = [
        EXAMPLES_DIR / "router_10_signal" / "router.sh",
        EXAMPLES_DIR / "span_pii_hallucination_guard" / "span_guard.sh",
        EXAMPLES_DIR / "multimodal_image_qa_box" / "multimodal_box.sh",
    ]
    for path in sh_files:
        assert path.exists(), f"Missing {path}"
        res = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
        assert res.returncode == 0, f"bash -n failed for {path}: {res.stderr}"
        assert "output_tokens" not in path.read_text(encoding="utf-8")


def test_python_cookbooks_execute_against_mock_server(mock_server: str) -> None:
    router_mod = _load_module(EXAMPLES_DIR / "router_10_signal" / "router.py")
    r_payload = router_mod.build_router_payload("Test prompt")
    assert r_payload["adapter"] == "router"
    assert len(r_payload["questions"]) == 10
    r_resp, r_timing = router_mod.evaluate_router("Test prompt", base_url=mock_server, api_key="k")
    assert "infer;dur=" in r_timing
    assert "output_tokens" not in r_resp["usage"]

    span_mod = _load_module(EXAMPLES_DIR / "span_pii_hallucination_guard" / "span_guard.py")
    s_resp, s_timing = span_mod.run_span_guard(
        "Doc text", "Hi Alice!", base_url=mock_server, api_key="k"
    )
    assert "infer;dur=" in s_timing
    assert span_mod.redact_spans("Hi Alice!", s_resp["answers"]["pii_spans"]["spans"]) == "Hi [PERSON]!"

    mm_mod = _load_module(EXAMPLES_DIR / "multimodal_image_qa_box" / "multimodal_box.py")
    m_payload = mm_mod.build_multimodal_payload()
    assert isinstance(m_payload["assets"], dict)
    assert m_payload["assets"]["scene"]["type"] == "image"
    m_resp, m_timing = mm_mod.evaluate_image(base_url=mock_server, api_key="k")
    assert "infer;dur=" in m_timing
    assert m_resp["answers"]["damage_box"]["type"] == "box"


def test_typescript_cookbooks_exist_and_have_no_output_tokens() -> None:
    ts_files = [
        EXAMPLES_DIR / "router_10_signal" / "router.ts",
        EXAMPLES_DIR / "span_pii_hallucination_guard" / "span_guard.ts",
        EXAMPLES_DIR / "multimodal_image_qa_box" / "multimodal_box.ts",
    ]
    for path in ts_files:
        assert path.exists(), f"Missing {path}"
        text = path.read_text(encoding="utf-8")
        assert "/v1/systemone" in text
        assert "output_tokens" not in text


def test_staged_hf_model_cards_frontmatter_and_contracts() -> None:
    cards = ["herb-150m", "herb-380m", "herb-omni-v3", "herb-omni-fp8", "herb-240m-vl"]
    for name in cards:
        path = MODEL_CARDS_DIR / name / "README.md"
        assert path.exists(), f"Missing model card {path}"
        content = path.read_text(encoding="utf-8")
        assert content.startswith("---\n")
        parts = content.split("---\n", 2)
        meta = yaml.safe_load(parts[1])
        assert meta["license"] == "apache-2.0"
        assert meta["library_name"] == "herb-serve"
        assert "output_tokens" not in content
        for block in re.findall(r"```json\n(.*?)\n```", content, flags=re.DOTALL):
            parsed = json.loads(block)
            assert "input_tokens" in parsed["usage"]
            assert "output_tokens" not in parsed["usage"]


def test_cookbooks_and_model_cards_match_openapi_schema() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    from referencing import Registry, Resource
    from referencing.jsonschema import DRAFT202012

    spec = json.loads((REPO_ROOT / "docs" / "openapi_systemone.json").read_text(encoding="utf-8"))
    root_uri = "https://herb.ericlewis.ai/docs/openapi.json"
    registry = Registry().with_resource(
        root_uri, Resource.from_contents(spec, default_specification=DRAFT202012)
    )
    req_val = jsonschema.Draft202012Validator(
        {"$ref": f"{root_uri}#/components/schemas/SystemOneRequest"}, registry=registry
    )
    resp_val = jsonschema.Draft202012Validator(
        {"$ref": f"{root_uri}#/components/schemas/SystemOneResponse"}, registry=registry
    )

    router_mod = _load_module(EXAMPLES_DIR / "router_10_signal" / "router.py")
    span_mod = _load_module(EXAMPLES_DIR / "span_pii_hallucination_guard" / "span_guard.py")
    mm_mod = _load_module(EXAMPLES_DIR / "multimodal_image_qa_box" / "multimodal_box.py")

    req_val.validate(router_mod.build_router_payload("Test prompt"))
    req_val.validate(span_mod.build_span_guard_payload("Policy text", "Claim text"))
    mm_payload = mm_mod.build_multimodal_payload()
    assert mm_payload["model"] == "herb-omni"
    req_val.validate(mm_payload)

    for name in ("herb-150m", "herb-380m", "herb-omni-v3", "herb-omni-fp8", "herb-240m-vl"):
        content = (MODEL_CARDS_DIR / name / "README.md").read_text(encoding="utf-8")
        for block in re.findall(r"```json\n(.*?)\n```", content, flags=re.DOTALL):
            resp_val.validate(json.loads(block))
