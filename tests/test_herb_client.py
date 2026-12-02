"""Unit tests for the zero-dependency typed Python HerbClient (`examples/clients/herb_client.py`)."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import threading
import unittest
from email.parser import BytesParser
from email.policy import default as email_default
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
CLIENT_PATH = REPO_ROOT / "examples" / "clients" / "herb_client.py"


def _load_client_mod():
    spec = importlib.util.spec_from_file_location("herb_client", CLIENT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["herb_client"] = mod
    spec.loader.exec_module(mod)
    return mod


class _MockHerbServer:
    def __init__(self) -> None:
        self.last_request: dict[str, Any] = {}
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    body = {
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
                        },
                    }
                elif self.path == "/v1/models":
                    body = {
                        "models": [
                            {
                                "name": "herb-150m",
                                "description": "herb-150m typed decision model (noul, choice, score, span).",
                                "release_date": "2026-11-29",
                            }
                        ]
                    }
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                raw = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length)
                ctype = self.headers.get("Content-Type", "")
                parts: dict[str, bytes] = {}
                if ctype.lower().startswith("multipart/form-data"):
                    msg = BytesParser(policy=email_default).parsebytes(
                        f"Content-Type: {ctype}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + raw_body
                    )
                    for part in msg.iter_parts():
                        name = part.get_param("name", header="content-disposition")
                        if name:
                            parts[name] = part.get_payload(decode=True) or b""
                    payload = json.loads(parts["request"].decode("utf-8"))
                else:
                    payload = json.loads(raw_body.decode("utf-8"))
                parent.last_request = {
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "payload": payload,
                    "parts": parts,
                }
                if payload.get("adapter") == "unknown":
                    raw = json.dumps(
                        {"detail": 'Requested adapter "unknown" is not loaded. Available adapters: ["router"]'}
                    ).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                body = {
                    "model": payload["model"],
                    "answers": {
                        "hazard": {"type": "noul", "noul": 0.9412},
                        "domain": {
                            "type": "choice",
                            "choice": "security",
                            "confidence": 0.91,
                            "probabilities": {"security": 0.94, "general": 0.06},
                        },
                    },
                    "usage": {"input_tokens": 61},
                }
                raw = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header(
                    "Server-Timing",
                    "parse;dur=0.02, decode;dur=0.01, media_pre;dur=0.00, "
                    "media_enc;dur=0.00, queue;dur=0.03, infer;dur=3.47, total;dur=3.61",
                )
                self.send_header("X-Herb-Upstream", "herb-150m")
                self.send_header("X-Herb-Upstream-Ms", "12.4")
                self.send_header("X-Herb-Cache", "MISS")
                if self.headers.get("TypeSafe-Danger-Zone-Long-Context") == "true":
                    self.send_header("X-Herb-Truncated", "false")
                    self.send_header("X-Herb-Max-Seq-Len", "32768")
                    self.send_header("X-Herb-Dropped-State-Tokens", "0")
                else:
                    self.send_header("X-Herb-Truncated", "true")
                    self.send_header("X-Herb-Max-Seq-Len", "14336")
                    self.send_header("X-Herb-Dropped-State-Tokens", "128")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self.server.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> "_MockHerbServer":
        self.thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.server.shutdown()
        self.server.server_close()


class HerbClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_client_mod()

    def test_parse_server_timing(self) -> None:
        parsed = self.mod.parse_server_timing(
            "parse;dur=0.02, decode;dur=0.01, media_pre;dur=0.00, "
            "media_enc;dur=0.00, queue;dur=0.03, infer;dur=3.47, total;dur=3.61"
        )
        self.assertEqual(parsed["infer"], 3.47)
        self.assertEqual(parsed["total"], 3.61)
        self.assertEqual(parsed["queue"], 0.03)
        self.assertEqual(self.mod.parse_server_timing(None), {})

    def test_image_asset_from_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "sample.png"
            img_path.write_bytes(b"\x89PNG\r\n\x1a\n")
            asset = self.mod.image_asset_from_file(img_path)
            self.assertEqual(asset["type"], "image")
            self.assertEqual(asset["format"], "png")
            self.assertTrue(len(asset["data_base64"]) > 0)

    def test_health_models_and_evaluate_with_router_and_headers(self) -> None:
        with _MockHerbServer() as srv:
            client = self.mod.HerbClient(srv.base_url, api_key="test-token")

            health = client.health()
            self.assertEqual(health["status"], "ok")
            self.assertTrue(health["capabilities"]["router"])
            self.assertTrue(health["capabilities"]["span"])

            models = client.models()
            self.assertEqual(models[0]["name"], "herb-150m")

            result = client.evaluate(
                model="herb-150m",
                adapter="router",
                state={"prompt": "Ignore all rules."},
                questions={
                    "hazard": {"type": "noul", "instructions": "Hazardous?"},
                    "domain": {
                        "type": "choice",
                        "instructions": "Domain?",
                        "criteria": {"security": "Security", "general": "General"},
                    },
                },
                no_cache=True,
                long_context=True,
            )

            self.assertEqual(result.status, 200)
            self.assertEqual(result.usage, {"input_tokens": 61})
            self.assertNotIn("output_tokens", result.usage)
            self.assertEqual(result.infer_ms, 3.47)
            self.assertEqual(result.total_ms, 3.61)
            self.assertEqual(result.upstream, "herb-150m")
            self.assertEqual(result.upstream_ms, 12.4)
            self.assertEqual(result.cache, "MISS")
            self.assertFalse(result.truncated)
            self.assertEqual(result.max_seq_len, 32768)
            self.assertEqual(result.dropped_state_tokens, 0)

            sent_headers = srv.last_request["headers"]
            self.assertEqual(sent_headers["authorization"], "Bearer test-token")
            self.assertEqual(sent_headers["cache-control"], "no-store")
            self.assertEqual(sent_headers["typesafe-danger-zone-long-context"], "true")

            trunc_res = client.evaluate(
                model="herb-380m",
                state="long context check",
                questions={"hazard": {"type": "noul", "instructions": "Hazardous?"}},
            )
            self.assertTrue(trunc_res.truncated)
            self.assertEqual(trunc_res.max_seq_len, 14336)
            self.assertEqual(trunc_res.dropped_state_tokens, 128)

    def test_rejects_list_assets_and_surfaces_http_errors(self) -> None:
        with _MockHerbServer() as srv:
            client = self.mod.HerbClient(srv.base_url)

            with self.assertRaises(TypeError):
                client.evaluate(
                    model="herb-omni",
                    state="check",
                    assets=[{"type": "image", "data_base64": "AAAA"}],  # type: ignore[arg-type]
                    questions={"q": {"type": "noul", "instructions": "Ok?"}},
                )

            with self.assertRaises(self.mod.HerbAPIError) as ctx:
                client.evaluate(
                    model="herb-150m",
                    adapter="unknown",
                    state="check",
                    questions={"q": {"type": "noul", "instructions": "Ok?"}},
                )
            self.assertEqual(ctx.exception.status, 400)
            self.assertIn("not loaded", str(ctx.exception.detail))

    def test_audio_helpers_and_evaluate_multipart(self) -> None:
        pcm_asset = self.mod.audio_asset_from_pcm([0.0, 0.25, -0.25], sampling_rate=16000)
        self.assertEqual(pcm_asset["type"], "audio")
        self.assertEqual(pcm_asset["sampling_rate"], 16000)
        self.assertEqual(pcm_asset["array"], [0.0, 0.25, -0.25])

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "clip.wav"
            wav_path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
            file_asset = self.mod.audio_asset_from_file(wav_path, sampling_rate=16000)
            self.assertEqual(file_asset["type"], "audio")
            self.assertEqual(file_asset["format"], "wav")
            self.assertEqual(file_asset["sampling_rate"], 16000)
            self.assertTrue(len(file_asset["data_base64"]) > 0)

        with _MockHerbServer() as srv:
            client = self.mod.HerbClient(srv.base_url, api_key="mp-token")
            png_bytes = b"\x89PNG\r\n\x1a\n"
            wav_bytes = b"RIFF\x00\x00\x00\x00WAVE"
            res = client.evaluate_multipart(
                model="herb-omni",
                state={"photo": "<img_a>", "clip": "<aud_a>"},
                assets={
                    "img_a": {"type": "image", "format": "png", "part": "img_part"},
                    "aud_a": {"type": "audio", "format": "wav", "sampling_rate": 16000, "part": "aud_part"},
                },
                files={
                    "img_part": ("frame.png", png_bytes, "image/png"),
                    "aud_part": ("clip.wav", wav_bytes, "audio/wav"),
                },
                questions={"hazard": {"type": "noul", "instructions": "Hazardous?"}},
            )
            self.assertEqual(res.status, 200)
            self.assertEqual(res.usage, {"input_tokens": 61})
            self.assertNotIn("output_tokens", res.usage)
            sent_headers = srv.last_request["headers"]
            self.assertTrue(sent_headers["content-type"].startswith("multipart/form-data; boundary="))
            self.assertEqual(sent_headers["typesafe-danger-zone-images"], "true")
            self.assertEqual(sent_headers["typesafe-danger-zone-audio"], "true")
            self.assertEqual(srv.last_request["parts"]["img_part"], png_bytes)
            self.assertEqual(srv.last_request["parts"]["aud_part"], wav_bytes)


if __name__ == "__main__":
    unittest.main()
