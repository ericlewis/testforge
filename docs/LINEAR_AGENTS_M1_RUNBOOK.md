# Native Linear Agents (`actor=app`) — Founder M1 Canary Runbook

Concise operator checklist for bootstrapping, validating, running in **M1 dry-action mode**, and rolling back the `herb-linear-agents` Worker (`https://linear-agents.ericlewis.ai`) + Hub Runner (`testforge-hub`).

> **Scope & Safety Default:** `herb-linear-agents` boots in `execution_mode: "legacy_mcp"`, public `GET /health` returns strictly `{"ok": true}`, and the hub runner enforces `HERB_LINEAR_M1_DRY_ACTIONS=1` (`--m1-disable-side-effects`) so real external side effects (`vast_launch`, `cf_deploy`, `hf_deploy`, `spark_claim`) stay disabled throughout M1.

---

## 1. Local Secrets Setup (`chmod 600` — Never Paste Secrets in Chat/Linear)

Generate `HUB_BRIDGE_TOKEN` and `APPROVAL_SIGNING_SECRET` on `testforge-hub` into `~/.config/testforge/secrets.env` (`chmod 600`, zero values printed):

```bash
./scripts/linear_agent_ctl.sh ensure-secrets
chmod 600 ~/.config/testforge/secrets.env
```

Ensure `~/.config/testforge/secrets.env` (never committed) and Cloudflare Worker secrets (`herb-linear-agents`) match:
- Required local keys in `~/.config/testforge/secrets.env`: `HUB_BRIDGE_TOKEN`, `APPROVAL_SIGNING_SECRET`, plus optional `LINEAR_ADMIN_API_KEY` (only if running programmatic bootstrap) and `CLOUDFLARE_API_TOKEN`.
- Never paste `HUB_BRIDGE_TOKEN`, `APPROVAL_SIGNING_SECRET`, `LINEAR_ADMIN_API_KEY`, `client_secret`, or `webhook_secret` into Antigravity threads, Git commits, or Linear comments.

---

## 2. Create the 4 Linear OAuth Apps (`chief`, `science`, `ops`, `gtm`)

### Option A — Official Linear OAuth App Manifest URLs (Recommended 1-Click Admin Flow)

Print pre-populated Linear OAuth Application Manifest URLs for **Herb Chief**, **Herb Science**, **Herb Ops**, and **Herb GTM**:

```bash
.venv/bin/python scripts/bootstrap_linear_agents.py --manifest-urls
```

Open each printed `manifest_url` as a Linear workspace admin and verify:
- Callback URL: `https://linear-agents.ericlewis.ai/oauth/callback/<slug>`
- Webhook URL: `https://linear-agents.ericlewis.ai/webhook/<slug>`
- Webhook resource types: `AgentSessionEvent`, `Comment`, `Issue`
- Scopes: `read`, `write`, `app:assignable`, `app:mentionable`

Store the resulting app credentials as `LINEAR_APP_SECRETS_JSON` in Cloudflare Worker secrets for `herb-linear-agents`.

### Option B — Programmatic Schema Check & Bootstrap

```bash
.venv/bin/python scripts/bootstrap_linear_agents.py --dry-run
.venv/bin/python scripts/bootstrap_linear_agents.py --execute
```

(`--execute` falls back cleanly with manifest URLs if `oauthApplicationCreate` is unavailable on the workspace schema.)

---

## 3. 1-Click Admin OAuth Consent (`/oauth/install/{slug}`)

Install all 4 `actor=app` identities once by opening each URL in a browser as Linear workspace admin:
1. `https://linear-agents.ericlewis.ai/oauth/install/chief`
2. `https://linear-agents.ericlewis.ai/oauth/install/science`
3. `https://linear-agents.ericlewis.ai/oauth/install/ops`
4. `https://linear-agents.ericlewis.ai/oauth/install/gtm`

Tokens are stored encrypted inside `LinearAgentBridgeDO` SQLite and refreshed automatically by the DO alarm before 24h expiry.

---

## 4. Sync Immutable Runner Checkout & Start Service (`M1 Dry Actions = ON`)

Run the privileged hub runner from a read-only (`chmod -R a-w`) checkout strictly disjoint from agent-writable workspaces:

```bash
./scripts/linear_agent_ctl.sh sync-immutable-runner
./scripts/linear_agent_ctl.sh start
```

Verify M1 readiness before flipping `native_canary`:

```bash
.venv/bin/python scripts/verify_linear_agent_m1_readiness.py --check-live
```

Wait until **every** check (`secrets_permissions`, `immutable_runner_disjoint_readonly`, `os_sandbox`, `live_public_health`, `live_hub_auth_fail_closed`) passes.

---

## 5. 5-Point M1 Dry-Action Canary Checklist & `<60s` Rollback

Enable canary strictly for scoped test issues/labels:

```bash
.venv/bin/python scripts/linear_agent_cli.py mode set \
  --execution-mode native_canary \
  --canary-issues HER-31 \
  --canary-label native-agent
```

Confirm all 5 M1 criteria on the scoped canary issue:
1. **Timing & Delivery SLAs:** Webhook persists to Durable Object SQLite before HTTP `200` (`503` on failure), initial `thought` emits in `<10s`, and long turns emit `10m` ephemeral keepalive thoughts.
2. **Deduplication & Concurrency:** Duplicate webhook deliveries execute once; per-`agentSessionId` turns serialize; per-app concurrency never exceeds `2`.
3. **Namespace/Landlock Integrity:** Sandboxed `agy` child cannot read host secrets (`~/.config/testforge/secrets.env`) or modify `~/linear-agent-runner-immutable` / `ActionGatewayServer` / systemd unit files across restart.
4. **Dry-Action Gateway & Founder Approval:** Consequential actions execute zero real side effects (`HERB_LINEAR_M1_DRY_ACTIONS=1`, returning `dry_run: true`) while still failing closed on stale `fence_epoch` or missing single-use `founder_cli` approvals (`scripts/linear_agent_cli.py mint-approval ...`).
5. **Cancellation (`signal: "stop"`):** Linear Stop terminates the child process group immediately and enforces explicit `detach_continue` vs `stop_reap` remote-job policy.

### Instant `<60s` Rollback to `legacy_mcp`

```bash
.venv/bin/python scripts/linear_agent_cli.py mode set --execution-mode legacy_mcp
./scripts/linear_agent_ctl.sh stop
```

Switching `execution_mode` to `legacy_mcp` bumps `fence_epoch`, immediately fences any queued/in-flight events in the Durable Object, runner, and `ActionGatewayServer`, and returns full control to legacy MCP.
