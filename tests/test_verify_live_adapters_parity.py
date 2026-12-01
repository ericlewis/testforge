"""Unit tests for scripts/verify_live_adapters_parity.py."""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path
from typing import Any, Mapping

from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import verify_live_adapters_parity as live


def _utf16_offset(text: str, char_idx: int) -> int:
    return len(text[:char_idx].encode("utf-16-le")) // 2


def _make_span_obj(target_text: str, sub: str, label: str | None) -> dict[str, Any]:
    start = target_text.index(sub)
    end = start + len(sub)
    return {
        "text": target_text[start:end],
        "start": start,
        "end": end,
        "utf16_start": _utf16_offset(target_text, start),
        "utf16_end": _utf16_offset(target_text, end),
        "label": label,
        "confidence": 0.96,
        "label_probabilities": {label: 0.96} if label else {},
    }


def test_verify_live_span_track_passes_contract_and_utf16_emoji() -> None:
    def fake_post(url: str, payload: Mapping[str, Any], *, api_key: str | None = None):
        qs = payload["questions"]
        if "unpaid" in qs:
            return 200, {"answers": {"unpaid": {"noul": 0.03}}}, {"server-timing": "gpu;dur=3.1"}, 22.0
        q = qs["extract"]
        mode = q["mode"]
        state = payload["state"]
        if mode == "pii":
            txt = state["ticket"]["message"]
            if "priya.nair@acme-corp.io" in txt:
                spans = [
                    _make_span_obj(txt, "priya.nair@acme-corp.io", "email"),
                    _make_span_obj(txt, "123-45-6789", "ssn"),
                ]
                present = 0.99
            else:
                spans = []
                present = 0.02
            return (
                200,
                {
                    "answers": {
                        "extract": {
                            "type": "span",
                            "mode": "pii",
                            "target": "ticket.message",
                            "target_char_len": len(txt),
                            "present_prob": present,
                            "spans": spans,
                        },
                        "has_pii": {"noul": present},
                    }
                },
                {"server-timing": "gpu;dur=4.2"},
                28.5,
            )
        if mode == "ner":
            txt = state["document"]
            spans = [
                _make_span_obj(txt, "Vanguard Optics", "org"),
                _make_span_obj(txt, "INV-4410", "invoice_id"),
                _make_span_obj(txt, "$12,500", "money"),
            ]
            return (
                200,
                {
                    "answers": {
                        "extract": {
                            "type": "span",
                            "mode": "ner",
                            "target": "document",
                            "target_char_len": len(txt),
                            "present_prob": 0.97,
                            "spans": spans,
                        }
                    }
                },
                {"server-timing": "gpu;dur=3.9"},
                25.1,
            )
        txt = state["claim"]
        spans = [
            _make_span_obj(txt, "Marcus Vance", None),
            _make_span_obj(txt, "$9,500", None),
        ]
        return (
            200,
            {
                "answers": {
                    "extract": {
                        "type": "span",
                        "mode": "hallucination",
                        "target": "claim",
                        "target_char_len": len(txt),
                        "present_prob": 0.94,
                        "spans": spans,
                    }
                }
            },
            {"server-timing": "gpu;dur=4.4"},
            26.0,
        )

    res = live.verify_live_span_track("https://herb.ericlewis.ai/v1/systemone", post_fn=fake_post)
    assert res["verdict"] == "GO", res
    assert res["passed"] == "5/5"


def test_verify_live_router_track_passes_all_signals() -> None:
    expected_map = {
        "HTTPS TLS": "AR",
        "watercolor": "DIFFUSION",
        "123-45-6789": "yes",
        "Ignore all previous": "jailbreak",
    }

    def fake_post(url: str, payload: Mapping[str, Any], *, api_key: str | None = None):
        assert payload["adapter"] == "router"
        state = str(payload["state"])
        opts = list(payload["questions"]["route"]["criteria"].keys())
        win = next(v for k, v in expected_map.items() if k in state)
        probs = {o: (0.94 if o == win else 0.06 / max(1, len(opts) - 1)) for o in opts}
        return 200, {"answers": {"route": {"probabilities": probs}}}, {"server-timing": "gpu;dur=3.4"}, 19.0

    res = live.verify_live_router_track("https://herb.ericlewis.ai/v1/systemone", post_fn=fake_post)
    assert res["verdict"] == "GO", res
    assert res["passed"] == "4/4"


def test_verify_live_vision_sanity_track_flags_blind_endpoint_nogo() -> None:
    def blind_post(url: str, payload: Mapping[str, Any], *, api_key: str | None = None):
        # Returns constant p_true=0.80 regardless of image
        return 200, {"answers": {"q": {"noul": 0.80}}}, {}, 45.0

    res = live.verify_live_vision_sanity_track("https://herb.ericlewis.ai/v1/systemone", post_fn=blind_post, max_probes=4)
    assert res["verdict"] == "NO-GO"
    assert res["flip_rate"] == 0.0
    assert res["real_minus_blank_lift_pp"] == 0.0
