"""Tests for scripts/swarm_hq_bridge.py (ops claims/messages, founder_inbox, CI delta, hands-off & secret filters)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from testforge.box.swarm_hq import FounderInbox


def _load_bridge() -> Any:
    path = Path(__file__).resolve().parent.parent / "scripts" / "swarm_hq_bridge.py"
    spec = importlib.util.spec_from_file_location("swarm_hq_bridge", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_bridge_filters_forbidden_nodes_redacts_secrets_and_deduplicates_across_polls(tmp_path: Path) -> None:
    bridge = _load_bridge()
    ops_dir = tmp_path / "ops"
    (ops_dir / "claims").mkdir(parents=True)
    (ops_dir / "messages").mkdir(parents=True)
    inbox_path = tmp_path / "founder_inbox.jsonl"
    state_file = tmp_path / "bridge_state.json"

    # Normal claim + forbidden bolt claim + forbidden external H100 claim
    (ops_dir / "claims" / "buttercup.json").write_text(
        json.dumps({"node": "buttercup", "owner": "vp-research", "note": "Pilot 1 H1", "updated_at": "2026-12-01T00:50:00Z"}),
        encoding="utf-8",
    )
    (ops_dir / "claims" / "bolt-1.json").write_text(
        json.dumps({"node": "bolt-1", "owner": "teammate", "note": "reserved", "updated_at": "2026-12-01T00:00:00Z"}),
        encoding="utf-8",
    )
    (ops_dir / "claims" / "ext.json").write_text(
        json.dumps({"node": "ext", "owner": "ops", "note": "H100 kfih4amf4z50hf", "updated_at": "2026-12-01T00:00:00Z"}),
        encoding="utf-8",
    )

    # Ops message containing an accidental token-like pattern + spend > threshold
    (ops_dir / "messages" / "20261201T005100Z_1_abcd_ceo.json").write_text(
        json.dumps(
            {
                "timestamp": "2026-12-01T00:51:00Z",
                "from": "ceo",
                "to": "all",
                "msg": "Active Vast burn now $28.88/hr (leaked token hf_ABCDEF1234567890 should be redacted).",
            }
        ),
        encoding="utf-8",
    )

    # Founder inbox pending directive
    FounderInbox(inbox_path).append("Check Omni Studio CI", to="vp-product", priority="high")

    # Mock GitHub Actions CI run
    def fake_ci(repo: str, limit: int) -> list[dict[str, Any]]:
        return [
            {
                "databaseId": 46547610003,
                "workflowName": "Build & Push Herb Playground Image",
                "status": "completed",
                "conclusion": "success",
                "displayTitle": "fix(e2e): align Playwright assertions",
            }
        ]

    posted: list[dict[str, Any]] = []

    # 1. Dry-run emits deltas without posting or writing watermark
    dry = bridge.run_bridge_once(
        ops_dir=ops_dir,
        inbox_path=inbox_path,
        state_file=state_file,
        post_fn=lambda ev: posted.append(ev) or {"ok": True},
        ci_repos=["ericlewis/typesafe-playground"],
        ci_runner=fake_ci,
        burn_alert_usd_hr=25.0,
        dry_run=True,
    )
    assert dry["dry_run"] is True
    assert dry["delta_count"] == 5  # buttercup claim + ops msg + burn alert + founder inbox + CI success
    assert len(posted) == 0
    assert not state_file.exists()

    # Verify strict hands-off filtering & secret redaction
    serialized = json.dumps(dry["events"])
    assert "bolt" not in serialized.lower()
    assert "kfih4amf4z50hf" not in serialized.lower()
    assert "hf_ABCDEF1234567890" not in serialized
    assert "[REDACTED]" in serialized
    assert any("spend-guardrail" in (e.get("tags") or []) for e in dry["events"])
    assert any("founder-inbox" in (e.get("tags") or []) for e in dry["events"])
    assert any("ci" in (e.get("tags") or []) and e.get("severity") == "done" for e in dry["events"])

    # 2. Live run dispatches all 5 deltas & persists watermark
    live = bridge.run_bridge_once(
        ops_dir=ops_dir,
        inbox_path=inbox_path,
        state_file=state_file,
        post_fn=lambda ev: posted.append(ev) or {"ok": True},
        ci_repos=["ericlewis/typesafe-playground"],
        ci_runner=fake_ci,
        burn_alert_usd_hr=25.0,
        dry_run=False,
    )
    assert live["dispatched_count"] == 5
    assert state_file.exists()

    # 3. Second poll with no changes produces 0 deltas
    repeat = bridge.run_bridge_once(
        ops_dir=ops_dir,
        inbox_path=inbox_path,
        state_file=state_file,
        post_fn=lambda ev: posted.append(ev) or {"ok": True},
        ci_repos=["ericlewis/typesafe-playground"],
        ci_runner=fake_ci,
        burn_alert_usd_hr=25.0,
        dry_run=False,
    )
    assert repeat["delta_count"] == 0
    assert len(posted) == 5

    # 4. Releasing buttercup emits a single ops-release delta
    (ops_dir / "claims" / "buttercup.json").unlink()
    released = bridge.run_bridge_once(
        ops_dir=ops_dir,
        inbox_path=inbox_path,
        state_file=state_file,
        post_fn=lambda ev: posted.append(ev) or {"ok": True},
        ci_repos=["ericlewis/typesafe-playground"],
        ci_runner=fake_ci,
        burn_alert_usd_hr=25.0,
        dry_run=False,
    )
    assert released["delta_count"] == 1
    assert "RELEASED" in released["events"][0]["text"]
