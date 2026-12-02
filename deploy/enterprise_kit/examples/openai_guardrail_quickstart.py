#!/usr/bin/env python3
"""Wrap an OpenAI-compatible chat request with deterministic VPC System One pre/post-flight gates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SDK_DIR = Path(__file__).resolve().parents[1] / "sdk"
if str(SDK_DIR) not in sys.path:
    sys.path.insert(0, str(SDK_DIR))

from herb_systemone import OpenAISystemOneGuard, SystemOneClient  # noqa: E402


def run_openai_guardrail_demo(
    *,
    base_url: str,
    api_key: str,
    model: str = "herb-380m",
    user_message: str = "Refund invoice INV-4821 and summarize the SLA policy.",
    context: str = "Invoices under $250 qualify for instant refund once verified against INV-4821.",
) -> dict[str, Any]:
    """Run pre-flight System One triage before calling an OpenAI-compatible chat model."""
    client = SystemOneClient(base_url=base_url, api_key=api_key, default_model=model)
    guard = OpenAISystemOneGuard(client, model=model)

    messages = [
        {"role": "system", "content": "You are a billing operations assistant."},
        {"role": "user", "content": user_message},
    ]

    def stub_openai_chat(_msgs: Any) -> str:
        # Replace with openai.OpenAI().chat.completions.create(...) in production.
        return "Invoice INV-4821 qualifies under the SLA refund policy."

    outcome = guard.wrap_chat_completion(
        messages,
        stub_openai_chat,
        context=context,
        model=model,
    )
    verdict = outcome["verdict"]
    return {
        "blocked": outcome["blocked"],
        "stage": outcome["stage"],
        "action": verdict.action,
        "reasons": list(verdict.reasons),
        "usage": verdict.systemone.usage,
        "infer_ms": verdict.systemone.infer_ms,
        "truncated": verdict.systemone.truncated,
        "reply": outcome["reply"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenAI + Herb System One VPC guardrail quickstart")
    parser.add_argument("--base-url", default="http://127.0.0.1:8001", help="Self-hosted herb-serve base URL")
    parser.add_argument("--api-key", default="", help="Bearer token configured via HERB_API_KEY")
    parser.add_argument("--model", default="herb-380m", help="Target System One model")
    parser.add_argument("--user-message", default="Refund invoice INV-4821 and summarize the SLA policy.")
    args = parser.parse_args(argv)

    summary = run_openai_guardrail_demo(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        user_message=args.user_message,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
