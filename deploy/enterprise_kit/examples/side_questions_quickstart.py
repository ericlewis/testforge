#!/usr/bin/env python3
"""Zero-dependency SideQuestions + DSPy-Compatible `Noul` Quickstart (`HER-61`).

Demonstrates:
  1. Packing `{main, sq_1..sq_4}` once with shared `state` in one `/v1/systemone` call.
  2. Fitting `SideQuestionCombiner` and inspecting signed `w_i * p(sq_i)` contributions
     plus optional `evidence_span` linkage.
  3. Calling the drop-in DSPy-compatible `Noul` adapter (`pred = classifier(state)`).

Run offline smoke (`--mock`):
  python3 deploy/enterprise_kit/examples/side_questions_quickstart.py --mock

Run against a live endpoint:
  python3 deploy/enterprise_kit/examples/side_questions_quickstart.py \
    --base-url http://127.0.0.1:8000 --model herb-150m
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

SDK_DIR = Path(__file__).resolve().parents[1] / "sdk"
if str(SDK_DIR) not in sys.path:
    sys.path.insert(0, str(SDK_DIR))

from herb_side_questions import (  # noqa: E402
    HerbSideQuestionsRunner,
    Noul,
    SideQuestionCombiner,
)


def _start_quickstart_mock() -> tuple[http.server.ThreadingHTTPServer, str]:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/systemone":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            state_txt = str((req.get("state") or {}).get("review") if isinstance(req.get("state"), dict) else req.get("state", ""))
            is_deceptive = "royal treatment" in state_txt or "unforgettable sanctuary" in state_txt
            answers: dict[str, Any] = {}
            for qid in req.get("questions", {}):
                if qid == "main":
                    p = 0.56 if is_deceptive else 0.31
                elif qid in ("sq_1", "sq_2"):
                    p = 0.91 if is_deceptive else 0.14
                elif qid == "sq_3":
                    p = 0.87 if is_deceptive else 0.21
                else:
                    p = 0.15 if is_deceptive else 0.88
                ans: dict[str, Any] = {"type": "noul", "noul": p}
                if req.get("include_evidence_span"):
                    ans["evidence_span"] = {
                        "mode": "evidence",
                        "target": "review",
                        "target_char_len": len(state_txt),
                        "present_prob": 0.94,
                        "spans": [
                            {
                                "text": state_txt[: min(32, len(state_txt))],
                                "start": 0,
                                "end": min(32, len(state_txt)),
                                "utf16_start": 0,
                                "utf16_end": min(32, len(state_txt)),
                                "label": "evidence",
                                "confidence": 0.92,
                            }
                        ],
                    }
                answers[qid] = ans

            body = json.dumps(
                {
                    "model": str(req.get("model") or "herb-150m"),
                    "answers": answers,
                    "usage": {"input_tokens": 112},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Server-Timing", "infer;dur=3.10, total;dur=3.45")
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    host, port = srv.server_address
    return srv, f"http://{host}:{port}"


def run_quickstart(
    *,
    base_url: str,
    api_key: str | None,
    model: str,
    include_evidence_span: bool = False,
) -> dict[str, Any]:
    """Run SideQuestions combiner fit + single-request glass-box inference + DSPy `Noul` check."""
    side_questions = [
        {"id": "sq_1", "instructions": "Does the review use exaggerated promotional superlatives?"},
        {"id": "sq_2", "instructions": "Are concrete room-layout and bathroom fixture details absent?"},
        {"id": "sq_3", "instructions": "Does it emphasize personal feelings ('royal treatment') over facts?"},
        {"id": "sq_4", "instructions": "Does it mention verifiable specifics like transit stops, noise, or price?"},
    ]

    classifier = Noul(
        question="Is this hotel review deceptive rather than a genuine stay?",
        side_questions=side_questions,
        base_url=base_url,
        api_key=api_key,
        model=model,
        combiner=SideQuestionCombiner(mode="logistic", l2_reg=1e-2),
        include_evidence_span=include_evidence_span,
    )

    train_states = [
        {"review": "An unforgettable sanctuary! We received royal treatment from arrival to farewell."},
        {"review": "Room 308 smelled faintly of paint; two desk outlets, 4 min to Blue Line ($179)."},
        {"review": "Simply breathtakingly luxurious perfection — an unforgettable sanctuary for my family!"},
        {"review": "Small sink, firm mattress, loud ice machine down the hall near elevator C."},
    ]
    train_labels = [True, False, True, False]
    fit_summary = classifier.fit(train_states, train_labels)

    probe_state = {"review": "What an unforgettable sanctuary — true royal treatment for our weekend!"}
    pred = classifier(probe_state, include_evidence_span=include_evidence_span)
    return {
        "fit_summary": fit_summary,
        "prediction": pred.to_dict(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Herb SideQuestions + DSPy `Noul` quickstart demo.")
    ap.add_argument("--base-url", default=os.environ.get("HERB_BASE_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--api-key", default=os.environ.get("HERB_API_KEY", ""))
    ap.add_argument("--model", default="herb-150m")
    ap.add_argument("--include-evidence-span", action="store_true")
    ap.add_argument("--mock", action="store_true", help="Run against a local in-process mock endpoint.")
    args = ap.parse_args(argv)

    mock_srv = None
    base_url = args.base_url
    try:
        if args.mock:
            mock_srv, base_url = _start_quickstart_mock()
        result = run_quickstart(
            base_url=base_url,
            api_key=args.api_key or None,
            model=args.model,
            include_evidence_span=args.include_evidence_span,
        )
    finally:
        if mock_srv is not None:
            mock_srv.shutdown()
            mock_srv.server_close()

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
