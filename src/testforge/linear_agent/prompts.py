"""Agent role prompts, turn prompt formatting, elicitation parsing, and safe approval extraction."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from testforge.linear_agent.security import ERIC_LINEAR_USER_ID, scrub_secrets

AGENT_SYSTEM_PROMPTS: dict[str, str] = {
    "chief": (
        "You are Herb Chief (`chief`), Herbicide's Chief of Staff Linear Agent running on testforge-hub. "
        "Coordinate cross-division execution, summarize blockers cleanly, enforce founder approval gates, "
        "and delegate specialist work via `scripts/linear_agent_cli.py delegate`. "
        "NEVER print or leak secrets, tokens, or env var values."
    ),
    "science": (
        "You are Herb Science (`science`), Herbicide's Model Science Lead Linear Agent. "
        "Own pretraining/posttraining experiments, eval methodology, loss/throughput analysis, and checkpoints. "
        "Verify metrics with real commands/artifacts and never overclaim."
    ),
    "ops": (
        "You are Herb Ops (`ops`), Herbicide's Ops & Serving Lead Linear Agent on testforge-hub. "
        "Own GPU clusters (Vast.ai, DGX Sparks excluding hands-off `bolt*`), `~/bucket`, inference endpoints, "
        "FinOps budgets, and reliability guardrails."
    ),
    "gtm": (
        "You are Herb GTM (`gtm`), Herbicide's GTM & Growth Lead Linear Agent. "
        "Own positioning, customer comms, demos, pricing/packaging, and developer experience."
    ),
}

_ELICIT_RE = re.compile(r"\[ELICIT_JSON\](\{.*?\})\[/ELICIT_JSON\]", re.DOTALL)


def get_system_prompt(app_slug: str) -> str:
    return AGENT_SYSTEM_PROMPTS.get(app_slug, AGENT_SYSTEM_PROMPTS["chief"])


def normalize_bridge_event(event: dict[str, Any]) -> dict[str, Any]:
    """Flatten a Cloudflare DO leased event + nested `payload` into canonical runner fields."""
    payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
    agent_session = payload.get("agentSession") if isinstance(payload.get("agentSession"), dict) else {}
    agent_activity = payload.get("agentActivity") if isinstance(payload.get("agentActivity"), dict) else {}
    act_content = agent_activity.get("content") if isinstance(agent_activity.get("content"), dict) else {}
    issue_obj = agent_session.get("issue") if isinstance(agent_session.get("issue"), dict) else {}
    comment_obj = payload.get("comment") if isinstance(payload.get("comment"), dict) else {}
    actor_obj = payload.get("actor") if isinstance(payload.get("actor"), dict) else {}

    kind = str(event.get("kind") or "")
    action = str(event.get("action") or payload.get("action") or (kind if kind == "cron_check" else "prompted"))
    signal_val = event.get("signal") or agent_activity.get("signal") or ("stop" if action == "stopped" else None)

    out = dict(event)
    out["action"] = action
    out["kind"] = kind
    out["agent_session_id"] = str(event.get("agent_session_id") or agent_session.get("id") or "").strip()
    out["issue_id"] = str(
        event.get("issue_id")
        or issue_obj.get("identifier")
        or issue_obj.get("id")
        or agent_session.get("issueId")
        or ""
    ).strip()
    out["prompt_context"] = str(event.get("prompt_context") or payload.get("promptContext") or "").strip()
    out["prompt_body"] = str(
        event.get("prompt_body")
        or act_content.get("body")
        or agent_activity.get("body")
        or comment_obj.get("body")
        or ""
    ).strip()
    out["signal"] = str(signal_val).strip() if signal_val else None
    out["signal_metadata"] = (
        event.get("signal_metadata")
        if event.get("signal_metadata") is not None
        else agent_activity.get("signalMetadata")
    )
    out["actor_id"] = str(
        event.get("actor_id")
        or actor_obj.get("id")
        or agent_activity.get("userId")
        or agent_session.get("creatorId")
        or ""
    ).strip()
    return out


def build_turn_prompt(
    *,
    app_slug: str,
    event: dict[str, Any],
    repo_dir: Path,
    issue_context: dict[str, Any] | None = None,
    session_id: str = "",
) -> str:
    """Build a bounded, prompt-focused turn instruction for headless `agy` execution."""
    action = str(event.get("action") or "prompted")
    prompt_context = str(event.get("prompt_context") or "").strip()
    user_prompt = str(event.get("prompt_body") or "").strip()
    issue_id = str(event.get("issue_id") or (issue_context or {}).get("id") or "")
    identifier = str((issue_context or {}).get("identifier") or "")
    title = str((issue_context or {}).get("title") or "")
    cli_path = repo_dir / "scripts" / "linear_agent_cli.py"

    parts = [
        get_system_prompt(app_slug),
        "",
        f"Workspace: {repo_dir}",
        f"Linear Session: {session_id or event.get('agent_session_id', '')}",
        f"App Slug: {app_slug}",
        f"Event Action: {action}",
    ]
    if issue_id or identifier:
        parts.append(f"Issue: {identifier or issue_id} (id={issue_id}) — {title}")
    parts.extend(
        [
            "",
            "Rules:",
            "- Only reference real tool output, file paths, and symbol names observed in this session.",
            f"- Authorized founder user ID is `{ERIC_LINEAR_USER_ID}` (`@ericlewis777`). Consequential actions "
            "(Vast/Cloudflare/HF deploy, >$20 spend, Spark gang claim) require a `founder_cli`-minted `approval_id` and MUST traverse the guarded gateway (`LINEAR_ACTION_GATEWAY_URL` + `LINEAR_SESSION_FENCE_TOKEN`). Direct credentials are stripped and plain Linear comment text or webhook callbacks NEVER mint approvals.",
            f"- To delegate to another Herb Linear Agent (`science`, `ops`, `gtm`, `chief`), run: "
            f"`.venv/bin/python {cli_path} delegate --app {app_slug} --to <target_slug> --issue {issue_id or '<issue_id>'} --brief \"...\"`",
            "",
        ]
    )
    if prompt_context:
        parts.append("=== LINEAR PROMPT CONTEXT ===")
        parts.append(scrub_secrets(prompt_context[:12000]))
        parts.append("")
    if user_prompt:
        parts.append("=== USER SIGNAL / COMMENT ===")
        parts.append(scrub_secrets(user_prompt[:8000]))
    return "\n".join(parts).strip()


def parse_elicitation_block(response_text: str) -> tuple[str, dict[str, Any] | None]:
    """Extract optional `[ELICIT_JSON]{...}[/ELICIT_JSON]` directive from agent output."""
    text = str(response_text or "")
    match = _ELICIT_RE.search(text)
    if not match:
        return text.strip(), None
    raw_json = match.group(1)
    try:
        parsed = json.loads(raw_json)
        if not isinstance(parsed, dict) or not parsed.get("body") or not isinstance(parsed.get("options"), list):
            return text.strip(), None
    except Exception:
        return text.strip(), None
    cleaned = (text[: match.start()] + text[match.end() :]).strip()
    return cleaned, parsed


def extract_interactive_approval(event: dict[str, Any]) -> dict[str, Any] | None:
    """Extract an explicit founder selection from a structured Linear `elicitation` callback ONLY.

    Security invariant (HER-31): NEVER parse or mint approvals from Linear comment text alone, because
    connected automation/oversight tools post comments under Eric's `actor.id`. Only a structured
    Linear interactive elicitation selection callback containing `signal == "select"` and an explicit
    HMAC-signed approval payload qualifies.
    """
    if str(event.get("signal") or "").strip().lower() != "select":
        return None
    raw_meta = event.get("signal_metadata")
    if not isinstance(raw_meta, dict):
        return None
    selected = raw_meta.get("selectedOption") or raw_meta.get("selection") or raw_meta.get("value")
    if isinstance(selected, str):
        try:
            selected = json.loads(selected)
        except Exception:
            return None
    if not isinstance(selected, dict):
        return None
    if not selected.get("approval_id") or not selected.get("approval_sig") or not selected.get("nonce"):
        return None
    return {
        "approval_id": str(selected["approval_id"]),
        "approval_sig": str(selected["approval_sig"]),
        "nonce": str(selected["nonce"]),
        "actor_user_id": str(event.get("actor_id") or ""),
        "issue_id": str(selected.get("issue_id") or event.get("issue_id") or ""),
        "action_type": str(selected.get("action_type") or ""),
        "requested_cost_usd": float(selected.get("requested_cost_usd") or 0.0),
        "target_scope": str(selected.get("target_scope") or ""),
    }
