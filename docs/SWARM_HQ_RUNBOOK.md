# TestForge Swarm HQ & Live Webhook Alerter Runbook

Swarm HQ (`src/testforge/box/swarm_hq.py`, `src/testforge/box/workbench.py`, `scripts/swarm_hq_cli.py`, `scripts/swarm_hq_bridge.py`) provides a zero-external-dependency live war-room control plane for the 3-tier TestForge Executive Team (`CEO -> 2 SVPs -> 7 VPs -> ICs`), a lock-safe `founder_inbox.jsonl` directive bridge, a 4-channel webhook alerter (Slack, Discord, Telegram, ntfy), and live canonical Herb `/v1/systemone` workflow execution.

---

## 1. Webhook Secrets Configuration (`~/.config/testforge/secrets.env`)

Never commit webhook URLs or bot tokens to Git. Store them outside the repo in `~/.config/testforge/secrets.env` (`chmod 600`) and export them before launching Workbench:

```bash
# ~/.config/testforge/secrets.env (chmod 600)

# 1. Slack Incoming Webhook
export TESTFORGE_WEBHOOK_SLACK_URL="https://hooks.slack.com/services/T.../B.../..."

# 2. Discord Channel Webhook
export TESTFORGE_WEBHOOK_DISCORD_URL="https://discord.com/api/webhooks/.../..."

# 3. Telegram Bot API
export TESTFORGE_TELEGRAM_BOT_TOKEN="123456789:AA..."
export TESTFORGE_TELEGRAM_CHAT_ID="-100..."

# 4. ntfy Push Notifications (ntfy.sh or self-hosted)
export TESTFORGE_NTFY_TOPIC="testforge-ops-<random-suffix>"
# Optional custom host / bearer token:
# export TESTFORGE_NTFY_URL="https://ntfy.example.com/testforge-ops"
# export TESTFORGE_NTFY_TOKEN="tk_..."
```

### Built-in Safety & Secrets Hygiene
- **Zero secret leakage:** `/api/swarm/state` returns only `configured: true/false` and a masked target (e.g., `https://hooks.slack.com/services/•••` or `telegram:chat=•••7890`). Raw tokens and URLs are never logged or serialized.
- **SSRF protection:** Webhook URLs are restricted to `http://`/`https://` and block link-local/cloud metadata (`169.254.169.254`, `metadata.google.internal`) and loopback targets by default.
- **Alert deduplication:** Identical alerts within a 60-second window are deduplicated automatically.
- **Hands-off fleet guardrails:** Both `SwarmHQService` and `swarm_hq_bridge.py` strictly filter reserved `bolt*` nodes and external H100 `kfih4amf4z50hf`.

---

## 2. Launching Workbench + Live Telemetry Bridge

### Option A: Localhost Only (Safest Default)
```bash
# Terminal 1: Source secrets & launch TestForge Workbench (default http://127.0.0.1:8765)
set -a && source ~/.config/testforge/secrets.env && set +a
PYTHONPATH=src .venv/bin/python -c '
from pathlib import Path
from testforge.box.workbench import WorkbenchApp, create_workbench_server
app = WorkbenchApp(Path("workflows"), Path(".testforge_box"))
srv = create_workbench_server(app, host="127.0.0.1", port=8765)
print("Swarm HQ Workbench listening on http://127.0.0.1:8765")
srv.serve_forever()
'

# Terminal 2: Run the Swarm HQ telemetry bridge (one-shot or daemon)
PYTHONPATH=src .venv/bin/python scripts/swarm_hq_bridge.py --once --dry-run
PYTHONPATH=src .venv/bin/python scripts/swarm_hq_bridge.py --interval 15
```

### Option B: 1-Command Tailscale-Reachable Launch (Recommended on `testforge-hub`)
Binds ONLY to the `testforge-hub` Tailscale interface (`100.70.127.107`) with an explicit `allowed_hosts` DNS-rebinding allowlist (never binds `0.0.0.0`), and runs the live `swarm_hq_bridge.py` in parallel:

```bash
set -a && source ~/.config/testforge/secrets.env && set +a
TS_IP=$(tailscale ip -4 2>/dev/null || echo "100.70.127.107")
PYTHONPATH=src .venv/bin/python scripts/swarm_hq_bridge.py \
  --workbench-url "http://${TS_IP}:8765" --interval 15 &
BRIDGE_PID=$!
trap "kill $BRIDGE_PID 2>/dev/null || true" EXIT
PYTHONPATH=src .venv/bin/python -c "
from pathlib import Path
from testforge.box.workbench import WorkbenchApp, create_workbench_server
app = WorkbenchApp(Path('workflows'), Path('.testforge_box'))
srv = create_workbench_server(
    app,
    host='${TS_IP}',
    port=8765,
    allowed_hosts=['localhost', '127.0.0.1', '${TS_IP}', 'testforge-hub'],
)
print('Swarm HQ Workbench listening on http://${TS_IP}:8765')
srv.serve_forever()
"
```

---

## 3. REST API Surface (View 6 Swarm HQ + Live Herb Engine)

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/swarm/state?since=<seq>&agent=<id>&limit=<n>` | Full 3-tier roster, board feed, alerts, masked webhooks, founder inbox, ops claims, and burn summary |
| `GET` | `/api/swarm/inbox?status=pending&to=coordinator` | List `founder_inbox.jsonl` directives |
| `POST` | `/api/swarm/inbox` | Append a Founder directive (`{to, priority, message, tags, notify}`); `high`/`urgent` auto-alerts webhooks |
| `POST` | `/api/swarm/inbox/ack` | Mark a directive `acknowledged` or `resolved` (`{id, status, actor, note}`) |
| `POST` | `/api/swarm/events` | Ingest a structured board/CI/ops event and auto-dispatch alerts on `alert`/`critical`/`done` |
| `POST` | `/api/swarm/test-alert` | Test Slack/Discord/Telegram/ntfy (`dry_run: true` returns formatted previews when unconfigured) |
| `GET` | `/api/herb/models` | List canonical `https://herb.ericlewis.ai/v1/systemone` models |
| `GET` | `/api/herb/presets` | Canonical `/v1/systemone` presets (`support-triage`, `jev-dropin-nested`, `omni-vision-box`, `invoice-matching`, `driving-maneuver`) + copyable curl/Python/JS snippets |
| `POST` | `/api/herb/live` | Execute any Workbench workflow live against `https://herb.ericlewis.ai/v1/systemone` |

---

## 4. CLI Quick Reference (`scripts/swarm_hq_cli.py`)

```bash
# Inspect live roster + ops claims + webhook status
PYTHONPATH=src .venv/bin/python scripts/swarm_hq_cli.py status

# Queue a Founder directive into founder_inbox.jsonl
PYTHONPATH=src .venv/bin/python scripts/swarm_hq_cli.py inbox-add \
  --to coordinator --priority high --msg "Approve Rollup #3 and deploy drive.ericlewis.ai"

# List pending Founder directives & acknowledge one
PYTHONPATH=src .venv/bin/python scripts/swarm_hq_cli.py inbox-list --status pending
PYTHONPATH=src .venv/bin/python scripts/swarm_hq_cli.py inbox-ack \
  --id fdr-... --status acknowledged --actor coordinator --note "Merging now"

# Preview formatted webhook payloads offline (--dry-run)
PYTHONPATH=src .venv/bin/python scripts/swarm_hq_cli.py alert \
  --severity done --title "Herb v1.1.4 Live" --msg "Verified on herb.ericlewis.ai" --dry-run
```
