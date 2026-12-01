"""Unit tests for scripts/bench_adapters_perf.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_adapters_perf as bap  # noqa: E402


def test_parse_server_timing_and_flatten_floats():
    st = bap.parse_server_timing("parse;dur=0.02, queue;dur=0.05, infer;dur=3.71, total;dur=4.12")
    assert st == {"parse": 0.02, "queue": 0.05, "infer": 3.71, "total": 4.12}
    flat = bap.flatten_floats({"a": {"noul": 0.91, "flag": True}, "b": [{"conf": 0.5}]})
    assert flat == {"a.noul": 0.91, "b[0].conf": 0.5}


def test_verify_span_contract_unicode_utf16_emoji():
    payload = bap.span_payloads("herb-150m")["span_pii"]
    msg = payload["state"]["msg"]
    email = "alice.chen@acme-corp.io"
    s = msg.index(email)
    e = s + len(email)
    u16_s = len(msg[:s].encode("utf-16-le")) // 2
    u16_e = u16_s + len(email.encode("utf-16-le")) // 2
    assert u16_s == s + 1  # 👋 surrogate pair shifts UTF-16 by +1

    ok = bap.verify_span_contract(
        payload,
        {
            "pii": {
                "present_prob": 0.99,
                "spans": [
                    {
                        "text": email,
                        "start": s,
                        "end": e,
                        "utf16_start": u16_s,
                        "utf16_end": u16_e,
                        "label": "email",
                        "confidence": 0.99,
                    }
                ],
            }
        },
    )
    assert ok["contract_violations"] == 0
    assert ok["num_spans"] == 1

    bad = bap.verify_span_contract(
        payload,
        {
            "pii": {
                "present_prob": 0.99,
                "spans": [
                    {
                        "text": email,
                        "start": s,
                        "end": e,
                        "utf16_start": s,  # wrong (forgot surrogate pair)
                        "utf16_end": e,
                    }
                ],
            }
        },
    )
    assert bad["contract_violations"] == 1
