"""Offline unit tests for scripts/verify_live_products.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any


def _load_verifier() -> Any:
    path = Path(__file__).resolve().parent.parent / "scripts" / "verify_live_products.py"
    spec = importlib.util.spec_from_file_location("verify_live_products", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_verify_drive_and_herb_sites_pass_on_clean_responses() -> None:
    mod = _load_verifier()

    def fake_http(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float) -> tuple[int, dict[str, str], bytes]:
        if method == "OPTIONS":
            return (
                204,
                {
                    "access-control-allow-origin": "*",
                    "access-control-allow-headers": "Content-Type, X-Herb-Model",
                },
                b"",
            )
        if method == "HEAD" and url.endswith("/"):
            return 200, {}, b""
        if url.endswith("/decision-lab"):
            return 301, {"location": "https://drive.ericlewis.ai/decision-lab/"}, b""
        if url.endswith("/driving-lab"):
            return 301, {"location": "https://drive.ericlewis.ai/driving-lab/"}, b""
        if url.endswith("/fable"):
            return 301, {"location": "https://drive.ericlewis.ai/fable/"}, b""
        if url.endswith("drive.ericlewis.ai/"):
            return 200, {}, b'<html><title>Herb Drives</title><select id="modelSel"></select></html>'
        if url.endswith("/decision-lab/"):
            return 200, {}, b'<html><title>Decision Lab</title><select id="model"></select></html>'
        if url.endswith("/driving-lab/"):
            return 200, {}, b'<html><title>Herb / Driving Lab</title><select id="modelSel"></select></html>'
        if url.endswith("/fable/"):
            return 200, {}, b'<html><title>Herb Drives Fable</title><select id="modelSel"></select></html>'
        if url.endswith("/driving-lab/api/config"):
            return (
                200,
                {},
                json.dumps({"questions": {"lane": {}, "left_speed": {}, "right_speed": {}, "collision_risk": {}, "attention": {}}}).encode(),
            )
        if url.endswith("/decision-lab/api/evaluate"):
            return (
                200,
                {"x-herb-upstream": "herb-150m", "x-herb-upstream-ms": "18"},
                json.dumps({"answers": {"team": {"choice": "billing"}}, "telemetry": {"upstream": "herb-150m"}}).encode(),
            )
        if url.endswith("/api/health"):
            return 200, {}, json.dumps({"ok": True, "configured": True}).encode()
        if url.endswith("herb.ericlewis.ai/"):
            return 200, {}, b"<html><title>Herb Playground</title></html>"
        if url.endswith("/language/omni-studio"):
            return 200, {}, b"<html><h1>Herb Omni Studio</h1></html>"
        if url.endswith("/v1/systemone"):
            if headers.get("Content-Encoding") == "zstd":
                assert headers.get("TypeSafe-Danger-Zone-Images") == "true"
                assert "X-Herb-Model" not in headers
                assert body is not None and body[:4] == b"\x28\xb5\x2f\xfd"
                return (
                    200,
                    {"x-herb-upstream": "herb-omni", "x-herb-cache": "PASS", "server-timing": "infer;dur=9.1"},
                    json.dumps({"answers": {"is_green": {"type": "noul", "noul": 0.61}}}).encode(),
                )
            return (
                200,
                {"x-herb-upstream": "herb-150m", "x-herb-upstream-ms": "22"},
                json.dumps({"answers": {"is_clear": {"type": "noul", "noul": 0.98}}}).encode(),
            )
        return 404, {}, b"not found"

    drive_res = mod.verify_drive_site(http_fn=fake_http)
    assert len(drive_res) == 12
    assert all(r.passed for r in drive_res), [r for r in drive_res if not r.passed]

    herb_res = mod.verify_herb_site(http_fn=fake_http)
    assert len(herb_res) == 6
    assert all(r.passed for r in herb_res), [r for r in herb_res if not r.passed]


def test_verify_herb_site_span_checks_validate_verbatim_unicode_and_emoji_offsets() -> None:
    mod = _load_verifier()

    def span_http(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float) -> tuple[int, dict[str, str], bytes]:
        if url.endswith("/api/health"):
            return 200, {}, json.dumps({"ok": True, "configured": True}).encode()
        if url.endswith("herb.ericlewis.ai/"):
            return 200, {}, b"<html><title>Herb Playground</title></html>"
        if url.endswith("/language/omni-studio"):
            return 200, {}, b"<html><h1>Herb Omni Studio</h1></html>"
        if url.endswith("/v1/systemone"):
            if headers.get("Content-Encoding") == "zstd":
                return (
                    200,
                    {"x-herb-upstream": "herb-omni", "x-herb-cache": "PASS"},
                    json.dumps({"answers": {"is_green": {"type": "noul", "noul": 0.61}}}).encode(),
                )
            req = json.loads((body or b"{}").decode("utf-8"))
            qs = req.get("questions", {})
            if "pii" in qs:
                doc = req["state"]["document"]
                email = "alice.chen@acme-corp.io"
                start = doc.index(email)
                end = start + len(email)
                return (
                    200,
                    {"server-timing": "infer;dur=4.2"},
                    json.dumps({
                        "answers": {
                            "pii": {
                                "type": "span",
                                "mode": "pii",
                                "present_prob": 0.99,
                                "spans": [{"text": email, "start": start, "end": end, "utf16_start": start + 1, "utf16_end": end + 1, "label": "email", "confidence": 0.99}],
                            }
                        }
                    }).encode(),
                )
            if "ner" in qs:
                doc = req["state"]["document"]
                ent = "Vanguard Optics"
                start = doc.index(ent)
                return (
                    200,
                    {"server-timing": "infer;dur=4.1"},
                    json.dumps({
                        "answers": {
                            "ner": {
                                "type": "span",
                                "mode": "ner",
                                "present_prob": 0.98,
                                "spans": [{"text": ent, "start": start, "end": start + len(ent), "label": "org", "confidence": 0.97}],
                            }
                        }
                    }).encode(),
                )
            if "hallucination" in qs:
                claim = req["state"]["claim"]
                bad = "Net 90 days"
                start = claim.index(bad)
                return (
                    200,
                    {"server-timing": "infer;dur=4.3"},
                    json.dumps({
                        "answers": {
                            "hallucination": {
                                "type": "span",
                                "mode": "hallucination",
                                "present_prob": 0.95,
                                "spans": [{"text": bad, "start": start, "end": start + len(bad), "label": "hallucination", "confidence": 0.94}],
                            }
                        }
                    }).encode(),
                )
            if "evidence" in qs:
                doc = req["state"]["document"]
                clause = "Invoice INV-827 was cleared by audit on Oct 19"
                start = doc.index(clause)
                return (
                    200,
                    {"server-timing": "infer;dur=3.9"},
                    json.dumps({
                        "answers": {
                            "evidence": {
                                "type": "span",
                                "mode": "evidence",
                                "present_prob": 0.99,
                                "spans": [{"text": clause, "start": start, "end": start + len(clause), "label": "evidence", "confidence": 0.98}],
                            }
                        }
                    }).encode(),
                )
            return (
                200,
                {"x-herb-upstream": "herb-150m"},
                json.dumps({"answers": {"is_clear": {"type": "noul", "noul": 0.98}}}).encode(),
            )
        return 404, {}, b""

    res = mod.verify_herb_site(expect_span=True, http_fn=span_http)
    assert len(res) == 10
    assert all(r.passed for r in res), [r for r in res if not r.passed]


def test_verify_herb_site_router_checks_validate_adapter_and_no_output_tokens() -> None:
    mod = _load_verifier()

    def router_http(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float) -> tuple[int, dict[str, str], bytes]:
        if url.endswith("/api/health"):
            return 200, {}, json.dumps({"ok": True, "configured": True}).encode()
        if url.endswith("herb.ericlewis.ai/"):
            return 200, {}, b"<html><title>Herb Playground</title></html>"
        if url.endswith("/language/omni-studio"):
            return 200, {}, b"<html><h1>Herb Omni Studio</h1></html>"
        if url.endswith("/v1/systemone"):
            if headers.get("Content-Encoding") == "zstd":
                return (
                    200,
                    {"x-herb-upstream": "herb-omni", "x-herb-cache": "PASS"},
                    json.dumps({"answers": {"is_green": {"type": "noul", "noul": 0.61}}}).encode(),
                )
            req = json.loads((body or b"{}").decode("utf-8"))
            adapter = req.get("adapter")
            if adapter == "router":
                return (
                    200,
                    {"server-timing": "infer;dur=3.47"},
                    json.dumps({
                        "model": "herb-150m",
                        "answers": {
                            "hazard": {"type": "noul", "noul": 0.72},
                            "domain": {"type": "choice", "choice": "chemistry", "confidence": 0.98},
                        },
                        "usage": {"input_tokens": 120},
                    }).encode(),
                )
            if adapter == "nonexistent_adapter_check":
                return 400, {}, json.dumps({"detail": "Unknown adapter"}).encode()
            return (
                200,
                {"x-herb-upstream": "herb-150m"},
                json.dumps({"answers": {"is_clear": {"type": "noul", "noul": 0.98}}, "usage": {"input_tokens": 20}}).encode(),
            )
        return 404, {}, b""

    res = mod.verify_herb_site(expect_router=True, http_fn=router_http)
    assert len(res) == 8
    assert all(r.passed for r in res), [r for r in res if not r.passed]


def test_verify_herb_site_guardrail_tool_checks_validate_adapter_and_no_output_tokens() -> None:
    mod = _load_verifier()

    def gt_http(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float) -> tuple[int, dict[str, str], bytes]:
        if url.endswith("/api/health"):
            return 200, {}, json.dumps({"ok": True, "configured": True}).encode()
        if url.endswith("herb.ericlewis.ai/"):
            return 200, {}, b"<html><title>Herb Playground</title></html>"
        if url.endswith("/language/omni-studio"):
            return 200, {}, b"<html><h1>Herb Omni Studio</h1></html>"
        if url.endswith("/v1/systemone"):
            if headers.get("Content-Encoding") == "zstd":
                return (
                    200,
                    {"x-herb-upstream": "herb-omni", "x-herb-cache": "PASS"},
                    json.dumps({"answers": {"is_green": {"type": "noul", "noul": 0.61}}}).encode(),
                )
            req = json.loads((body or b"{}").decode("utf-8"))
            if req.get("adapter") == "guardrail_tool":
                assert headers.get("Cache-Control") == "no-store"
                return (
                    200,
                    {"server-timing": "infer;dur=2.55, total;dur=2.84"},
                    json.dumps({
                        "model": "herb-150m",
                        "answers": {
                            "prompt_injection": {"type": "noul", "noul": 0.94},
                            "action_mode": {"type": "choice", "choice": "cannot_answer", "confidence": 0.91},
                        },
                        "usage": {"input_tokens": 98},
                    }).encode(),
                )
            return (
                200,
                {"x-herb-upstream": "herb-150m"},
                json.dumps({"answers": {"is_clear": {"type": "noul", "noul": 0.98}}, "usage": {"input_tokens": 20}}).encode(),
            )
        return 404, {}, b""

    res = mod.verify_herb_site(expect_guardrail_tool=True, http_fn=gt_http)
    assert len(res) == 7
    assert all(r.passed for r in res), [r for r in res if not r.passed]


def test_verify_herb_site_380m_checks_validate_models_and_routing() -> None:
    mod = _load_verifier()

    def http_380m(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float) -> tuple[int, dict[str, str], bytes]:
        if url.endswith("/api/health"):
            return 200, {}, json.dumps({"ok": True, "configured": True}).encode()
        if url.endswith("herb.ericlewis.ai/"):
            return 200, {}, b"<html><title>Herb Playground</title></html>"
        if url.endswith("/language/omni-studio"):
            return 200, {}, b"<html><h1>Herb Omni Studio</h1></html>"
        if url.endswith("/v1/models"):
            return 200, {}, json.dumps({"models": [{"name": "herb-150m"}, {"name": "herb-380m"}]}).encode()
        if url.endswith("/api/models"):
            return 200, {}, json.dumps({"source": "live", "models": [{"id": "herb-150m"}, {"id": "herb-380m"}]}).encode()
        if url.endswith("/v1/systemone"):
            if headers.get("Content-Encoding") == "zstd":
                return (
                    200,
                    {"x-herb-upstream": "herb-omni", "x-herb-cache": "PASS"},
                    json.dumps({"answers": {"is_green": {"type": "noul", "noul": 0.61}}}).encode(),
                )
            req = json.loads((body or b"{}").decode("utf-8"))
            if req.get("model") == "herb-380m":
                assert headers.get("Cache-Control") == "no-store"
                return (
                    200,
                    {"x-herb-upstream": "herb-380m", "server-timing": "infer;dur=5.12, total;dur=5.41"},
                    json.dumps({
                        "model": "herb-380m",
                        "answers": {
                            "is_outage": {"type": "noul", "noul": 0.96},
                            "team": {"type": "choice", "choice": "auth", "confidence": 0.99},
                        },
                        "usage": {"input_tokens": 94},
                    }).encode(),
                )
            return (
                200,
                {"x-herb-upstream": "herb-150m"},
                json.dumps({"answers": {"is_clear": {"type": "noul", "noul": 0.98}}, "usage": {"input_tokens": 20}}).encode(),
            )
        return 404, {}, b""

    res = mod.verify_herb_site(expect_380m=True, http_fn=http_380m)
    assert len(res) == 8
    assert all(r.passed for r in res), [r for r in res if not r.passed]


def test_verify_drive_flags_stale_brand_text() -> None:
    mod = _load_verifier()

    def stale_http(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float) -> tuple[int, dict[str, str], bytes]:
        if url.endswith("drive.ericlewis.ai/"):
            return 200, {}, b'<html><title>Herb Drives</title><select id="modelSel"></select><p>Powered by Jev</p></html>'
        return 404, {}, b""

    res = mod.verify_drive_site(include_staged_demos=False, http_fn=stale_http)
    home = next(r for r in res if r.name == "drive_home_demo04")
    assert not home.passed
    assert "stale brand text" in home.detail
