# TestForge Company Ops Dashboard & Real-Time Hive Status API (`hive_status_v1`)

> **Status:** **Active (`Track 3A` + Company Ops Dashboard)**  
> **Server:** `scripts/hive_status_server.py` (zero-dependency Python stdlib `ThreadingHTTPServer`) · **Web UI:** `scripts/ops_dashboard/{index.html,styles.css,app.js}`  
> **Controller & Systemd Unit:** `scripts/ops_dashboard_ctl.sh` · `deploy/systemd/testforge-ops-dashboard.service`  
> **Tests:** `tests/test_hive_status_server.py` · `tests/test_ops_dashboard_ctl.py`  
> **Owners:** `@eng-web`, `@vp-design`, `@vp-serving`, `@vp-docs`, `@svp-devex` (see also [SWARM_HQ_RUNBOOK.md](SWARM_HQ_RUNBOOK.md))

A lightweight, fail-closed, secret-safe HTTP + Server-Sent Events (SSE) mission control server and responsive web dashboard exposing live fleet spend (Vast.ai GPU clusters, Hugging Face Inference Endpoints, GCP Hub, DGX Sparks), cached edge `/health` probes, certified model benchmarks, full non-reserved Spark roster, active training runs, repository `git HEAD`, and Swarm Ops Board headlines for desktop/mobile Safari and native iOS clients using `URLSession.shared.bytes` / `AsyncBytes`.

---

## 1. Security & Secrets Hygiene

- **Fail-Closed Bearer Auth:** `/v1/hive/status` and `/v1/hive/stream` require `Authorization: Bearer <HIVE_STATUS_TOKEN>`, verified via constant-time `hmac.compare_digest`. Missing or invalid credentials return `HTTP 401` with `WWW-Authenticate: Bearer realm="hive-status"`. The server refuses to start without `HIVE_STATUS_TOKEN` (or `--token`) unless `--allow-insecure-local-dev` is explicitly passed on loopback.
- **Zero-Secret Static Web Shell:** Unauthenticated `GET /`, `GET /ops`, and `GET /ops/assets/<filename>` serve **only static shell files** with zero embedded fleet telemetry or tokens, enforcing:
  - `Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'`
  - `X-Content-Type-Options: nosniff`
  - `Cache-Control: no-store`
  - Strict path-traversal protection on `/ops/assets/<filename>` (no `..` or subdirectory escapes).
  - Zero inline `<script>`/`<style>` tags and zero external CDN dependencies.
  - The in-app unlock modal stores the Bearer token **only in `sessionStorage`** (never in URLs or query parameters) and sends it via `Authorization: Bearer <token>` on `fetch('/v1/hive/status')` and streaming `fetch('/v1/hive/stream')`.
- **Recursive Secret Sanitization (`sanitize_payload` + `scrub_text`):** Every JSON response and SSE frame passes through recursive sanitization that strips secret keys (`token`, `secret`, `api_key`, `authorization`, `password`, `env`, etc.) and redacts inline credential patterns (`hf_`, `sk-`, `ghp_`, `github_pat_`, `Bearer `, `VAST_API_KEY=`, `HF_TOKEN=`, `HIVE_STATUS_TOKEN=`). Raw environment variables are never serialized.
- **Zero-Leak Logging & Systemd Hardening:** Default `BaseHTTPRequestHandler.log_message` stderr logging is suppressed so request headers are never echoed to logs. `deploy/systemd/testforge-ops-dashboard.service` loads `HIVE_STATUS_TOKEN` exclusively from `EnvironmentFile=%h/.config/testforge/secrets.env` (`chmod 600`), never passes `--token` on the CLI, and enforces `NoNewPrivileges=true`, `PrivateTmp=true`, and `UMask=0077`.
- **Hands-Off Fleet Guardrails:** Reserved `bolt*` Spark nodes (`bolt`, `bolt-1`, `codex-bolt`) and external production H100 `kfih4amf4z50hf` are strictly filtered out of every collector and roster output.

---

## 2. Web Ops Dashboard (`GET /` & `GET /ops`)

`scripts/hive_status_server.py` serves the responsive Mission Control UI from `scripts/ops_dashboard/`:

| Route | Auth Required | Asset / Behavior |
| :--- | :---: | :--- |
| `GET /` | No (static shell only) | Serves `scripts/ops_dashboard/index.html` (zero live fleet data or tokens embedded). |
| `GET /ops` | No (static shell only) | Serves `scripts/ops_dashboard/index.html` (canonical Ops Dashboard entrypoint). |
| `GET /ops/assets/<filename>` | No (static assets only) | Serves `scripts/ops_dashboard/{styles.css,app.js,...}` with strict CSP & path-traversal guard. |
| `GET /health` | No | Liveness probe returning `{"status": "ok", "service": "hive-status"}` (zero fleet data). |
| `GET /v1/hive/status` | **Bearer required** | Full sanitized `hive_status_v1` JSON snapshot (`Cache-Control: no-store`). |
| `GET /v1/hive/stream` | **Bearer required** | Live SSE stream (`snapshot`, `delta`, `heartbeat`) consumed by both web `ReadableStream` and iOS `AsyncBytes`. |

**Dashboard Sections (`scripts/ops_dashboard/{index.html,styles.css,app.js}`):**
1. **Top Command Bar:** Live SSE status pill (`LIVE` / `RECONNECTING` + heartbeat age), repository `git HEAD` pill, manual Refresh button, and Lock/Logout button (clears `sessionStorage` token).
2. **FinOps & Spend Command Strip:** Total hourly burn (`$/hr`), Steady-State vs. Temporary Training split, Projected Daily / Monthly run-rate, Vast Guardrail utilization bars (`$18/cluster`, `$45` total Vast, `4` max clusters), HF Endpoints burn (`$0.80/hr` per L4 + optimization hints such as retiring legacy `herb-omni` v2.1.1), GCP Hub (`$0.07/hr`), and DGX Sparks (`$0.00/hr`).
3. **Live Production Endpoints & Model Scoreboard:** Status, replicas, hardware, `$/hr`, cached edge `/health` RTT latency (`herb-150m`, `herb-380m`, `herb-omni-v3`, `herb-omni`), and certified benchmark cards (`Herb-380M`, `Herb-150M`, `Herb-Omni v3`).
4. **Compute & GPU Fleet Grid:** Active Vast.ai training clusters + all 7 non-reserved DGX Sparks (`banana`, `bliss`, `blossom`, `breeze` [`resident`], `bubbles`, `bunny`, `buttercup`) + `fat-karen` Mac showing `idle` / `claimed` / `resident`, owner, workload note, and live `15s`-TTL cached GPU utilization `%` & unified VRAM used/total MiB (`SparkGpuCache` async SSH `ConnectTimeout=2` `BatchMode=yes`, `nvidia-smi` + `free -m` GB10 fallback, strictly excluding `bolt*`).
5. **Diagnostics 1 & 2 Scoreboard & Swarm Pod Activity:** Auto-populated status & metrics for Diagnostic 1 (Sealed Invariance & Repeatability) and Diagnostic 2 (1Q vs. 4Q Packing & 32K Needle), plus live Swarm Pod Activity and `~/bucket/ops/BOARD.md` claims & headlines.

---

## 3. Live Serving, Systemd & Tailscale Runbook (`testforge-hub`)

### 3.1 Recommended: Managed Systemd User Service + Tailscale Serve (`scripts/ops_dashboard_ctl.sh`)

`scripts/ops_dashboard_ctl.sh` manages token provisioning (without ever printing the token), unit installation from `deploy/systemd/testforge-ops-dashboard.service`, service lifecycle, and private Tailscale HTTPS publishing:

```bash
# 1. Dry-run first to inspect planned actions (modifies nothing, prints zero secrets)
scripts/ops_dashboard_ctl.sh --dry-run start
scripts/ops_dashboard_ctl.sh --dry-run tailscale-serve

# 2. Ensure HIVE_STATUS_TOKEN exists in ~/.config/testforge/secrets.env (chmod 600, never printed)
scripts/ops_dashboard_ctl.sh ensure-token

# 3. Install & start hardened systemd user service on loopback 127.0.0.1:8787
scripts/ops_dashboard_ctl.sh start
scripts/ops_dashboard_ctl.sh status   # shows systemd status + probes GET /health

# 4. Publish over private Tailscale HTTPS (`tailscale serve --bg --https=8787 http://127.0.0.1:8787`)
scripts/ops_dashboard_ctl.sh tailscale-serve

# Optional: Remove Tailscale HTTPS route or view service logs
scripts/ops_dashboard_ctl.sh logs
scripts/ops_dashboard_ctl.sh tailscale-off
```

**Alternative Tailscale Direct Interface Bind (`100.70.127.107:8787`):**

```bash
scripts/ops_dashboard_ctl.sh --tailscale-bind render-unit
scripts/ops_dashboard_ctl.sh --tailscale-bind install-unit
scripts/ops_dashboard_ctl.sh restart
```

**Optional Future Public Zero-Trust Path (Cloudflare Tunnel + Cloudflare Access `ops.typesafe.ai`):**

```bash
# Prints the complete cloudflared + Cloudflare Access runbook (keeps server bound to 127.0.0.1:8787
# and double-gates access with Cloudflare Zero Trust Identity + HIVE_STATUS_TOKEN)
scripts/ops_dashboard_ctl.sh cf-access-plan
```

### 3.2 Controller Subcommands & Flags (`scripts/ops_dashboard_ctl.sh`)

| Command / Option | Behavior |
| :--- | :--- |
| `ensure-token` | Idempotently generates a 32-byte `HIVE_STATUS_TOKEN` into `~/.config/testforge/secrets.env` (`chmod 600`) without ever printing it. |
| `render-unit` / `install-unit` | Renders or installs `deploy/systemd/testforge-ops-dashboard.service` into `~/.config/systemd/user/` (`NoNewPrivileges=true`, `PrivateTmp=true`, `UMask=0077`). |
| `start` / `stop` / `restart` | Manages the `testforge-ops-dashboard.service` systemd user unit. |
| `status` / `logs` | Shows systemd unit status + unauthenticated `GET /health` probe, or recent `journalctl` output. |
| `tailscale-serve` / `tailscale-off` | Publishes or removes `http://127.0.0.1:8787` on private Tailscale HTTPS (`--https=8787`). |
| `cf-access-plan` | Prints the optional future `cloudflared` + Cloudflare Zero Trust Access (`ops.typesafe.ai`) blueprint. |
| `--tailscale-bind` / `--host <ip>` / `--port <port>` / `--dry-run` | Controls bind address (`127.0.0.1` default or `100.70.127.107`), port (`8787`), and dry-run preview. |

### 3.3 Direct Foreground Launch (`scripts/hive_status_server.py`)

```bash
set -a && source ~/.config/testforge/secrets.env && set +a
.venv/bin/python scripts/hive_status_server.py \
  --host 127.0.0.1 \
  --port 8787 \
  --poll-interval 5.0 \
  --heartbeat-interval 15.0
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--host` | `127.0.0.1` | Bind interface (loopback or Tailscale IP; avoid `0.0.0.0`). |
| `--port` | `8787` | Listening TCP port. |
| `--token` | `$HIVE_STATUS_TOKEN` | Bearer token (prefer `HIVE_STATUS_TOKEN` env var over CLI args). |
| `--poll-interval` | `5.0` | Collector poll interval in seconds for SSE delta detection. |
| `--heartbeat-interval` | `15.0` | Keep-alive SSE `heartbeat` interval in seconds when state is unchanged. |
| `--allow-insecure-local-dev` | `false` | Local loopback development override only; never use on non-loopback binds. |

---

## 4. HTTP & SSE Wire Contract (`hive_status_v1`)

### 4.1 `GET /health` (Unauthenticated)

Returns `200 OK` with zero fleet metadata (safe for liveness probes):

```json
{
  "status": "ok",
  "service": "hive-status"
}
```

### 4.2 `GET /v1/hive/status` (Bearer Required)

Returns a sanitized point-in-time snapshot (`Content-Type: application/json; charset=utf-8`, `Cache-Control: no-store`). All original `hive_status_v1` fields (`fleet_spend`, `sparks.claims`, `active_training_runs`, `board_headlines`) are preserved alongside the backwards-compatible additive Ops Dashboard v1/v2 fields (`spend`, `sparks.roster` with live Spark GPU/VRAM probes, `edge_health`, `benchmarks`, `diagnostics`, `pod_activity`):

```json
{
  "schema_version": "hive_status_v1",
  "timestamp": "2026-12-02T21:31:51Z",
  "git": {
    "branch": "main",
    "head": "be9550001234567890abcdef1234567890abcdef",
    "short_head": "be95500",
    "subject": "docs(openapi): add live herb-omni-v3 and aliases to OpenAPI 3.1 spec and tests"
  },
  "fleet_spend": {
    "vast_dph": 0.0,
    "hf_endpoints_dph": 3.2,
    "total_dph": 3.2,
    "vast_clusters": [],
    "hf_endpoints": [
      {
        "name": "herb-150m-rs",
        "status": "running",
        "model": "ericlewis/herb-150m",
        "accelerator": "gpu",
        "instance_type": "nvidia-l4",
        "instance_size": "x1",
        "min_replica": 1,
        "max_replica": 5,
        "ready_replica": 1,
        "est_dph": 0.8
      }
    ]
  },
  "spend": {
    "gcp_hub_dph": 0.07,
    "sparks_dph": 0.0,
    "vast_dph": 0.0,
    "hf_endpoints_dph": 3.2,
    "steady_state_dph": 3.27,
    "temporary_training_dph": 0.0,
    "total_dph": 3.27,
    "projected_daily_usd": 78.48,
    "projected_monthly_usd": 2354.4,
    "vast_guardrails": {
      "max_cluster_dph": 18.0,
      "max_total_dph": 45.0,
      "max_clusters": 4
    },
    "optimization_hints": [
      {
        "id": "retire-herb-omni-v211",
        "title": "Retire legacy herb-omni v2.1.1 endpoint",
        "savings_dph": 0.8,
        "detail": "herb-omni-v3-rs is live and certified; retiring herb-omni v2.1.1 saves $0.80/hr."
      }
    ]
  },
  "sparks": {
    "active_claims": 1,
    "claims": [
      {
        "node": "bliss",
        "owner": "eng-train",
        "note": "Track 3B Arm B Wave 4.5 Vision LoRA",
        "claimed_at": "2026-12-02T20:56:00Z"
      }
    ],
    "roster": [
      { "node": "banana", "hardware": "DGX Spark GB10", "status": "idle", "owner": "", "note": "", "claimed_at": "", "gpu_util_pct": 0, "vram_used_mb": 4120, "vram_total_mb": 122880, "gpu_checked_at": "2026-12-02T21:53:40Z", "gpu_probe_status": "ok" },
      { "node": "bliss", "hardware": "DGX Spark GB10", "status": "claimed", "owner": "eng-train", "note": "Track 3B Arm B Wave 4.5 Vision LoRA", "claimed_at": "2026-12-02T20:56:00Z", "gpu_util_pct": 94, "vram_used_mb": 26410, "vram_total_mb": 122880, "gpu_checked_at": "2026-12-02T21:53:40Z", "gpu_probe_status": "ok" },
      { "node": "blossom", "hardware": "DGX Spark GB10", "status": "idle", "owner": "", "note": "", "claimed_at": "", "gpu_util_pct": 0, "vram_used_mb": 3980, "vram_total_mb": 122880, "gpu_checked_at": "2026-12-02T21:53:40Z", "gpu_probe_status": "ok" },
      { "node": "breeze", "hardware": "DGX Spark GB10", "status": "resident", "owner": "resident", "note": "", "claimed_at": "", "gpu_util_pct": 12, "vram_used_mb": 41200, "vram_total_mb": 122880, "gpu_checked_at": "2026-12-02T21:53:40Z", "gpu_probe_status": "ok" },
      { "node": "bubbles", "hardware": "DGX Spark GB10", "status": "idle", "owner": "", "note": "", "claimed_at": "", "gpu_util_pct": 0, "vram_used_mb": 4050, "vram_total_mb": 122880, "gpu_checked_at": "2026-12-02T21:53:40Z", "gpu_probe_status": "ok" },
      { "node": "bunny", "hardware": "DGX Spark GB10", "status": "idle", "owner": "", "note": "", "claimed_at": "", "gpu_util_pct": 0, "vram_used_mb": 38900, "vram_total_mb": 122880, "gpu_checked_at": "2026-12-02T21:53:40Z", "gpu_probe_status": "ok" },
      { "node": "buttercup", "hardware": "DGX Spark GB10", "status": "idle", "owner": "", "note": "", "claimed_at": "", "gpu_util_pct": 0, "vram_used_mb": 4210, "vram_total_mb": 122880, "gpu_checked_at": "2026-12-02T21:53:40Z", "gpu_probe_status": "ok" },
      { "node": "fat-karen", "hardware": "Apple Silicon Mac", "status": "idle", "owner": "", "note": "", "claimed_at": "", "gpu_util_pct": null, "vram_used_mb": null, "vram_total_mb": null, "gpu_checked_at": "", "gpu_probe_status": "skipped" }
    ]
  },
  "edge_health": [
    {
      "model": "herb-150m",
      "status": "ok",
      "http_status": 200,
      "rtt_ms": 48.2,
      "backend": "rust-candle",
      "checked_at": "2026-12-02T21:31:45Z"
    },
    {
      "model": "herb-380m",
      "status": "ok",
      "http_status": 200,
      "rtt_ms": 51.0,
      "backend": "rust-candle",
      "checked_at": "2026-12-02T21:31:45Z"
    },
    {
      "model": "herb-omni-v3",
      "status": "ok",
      "http_status": 200,
      "rtt_ms": 59.4,
      "backend": "rust-candle",
      "checked_at": "2026-12-02T21:31:45Z"
    },
    {
      "model": "herb-omni",
      "status": "ok",
      "http_status": 200,
      "rtt_ms": 54.1,
      "backend": "rust-candle",
      "checked_at": "2026-12-02T21:31:45Z"
    }
  ],
  "benchmarks": [
    {
      "name": "Herb-380M",
      "model_id": "ericlewis/herb-380m",
      "di03_o4": 48.64,
      "di03_o1": 47.92,
      "latency_ms": 5.24,
      "notes": "Cluster L v3 Official 140k DI 0.3"
    },
    {
      "name": "Herb-150M",
      "model_id": "ericlewis/herb-150m",
      "di03_o1": 42.94,
      "latency_ms": 2.32,
      "span_evidence_f1": 0.9123,
      "notes": "Wave 7 CUDA Graph L4 + 4/4 span modes + guardrail_tool"
    },
    {
      "name": "Herb-Omni v3",
      "model_id": "ericlewis/herb-omni-v3",
      "sealed150_miou": 0.595,
      "real60_miou": 0.5471,
      "audio_acc": 0.917,
      "vision_demo_lift_pp": 27.3,
      "notes": "Live AWS L4 + CF Edge certified UNCONDITIONAL GO"
    }
  ],
  "diagnostics": {
    "diagnostic_1": {
      "name": "Diagnostic 1: Sealed Invariance & Repeatability",
      "status": "active",
      "owner": "vp-evals / eng-eval",
      "metrics": {}
    },
    "diagnostic_2": {
      "name": "Diagnostic 2: 1Q vs 4Q Packing & 32K Needle",
      "status": "complete",
      "owner": "vp-perf / vp-bench / eng-rust",
      "metrics": { "max_seq_len_observed": 16384 }
    }
  },
  "pod_activity": [
    {
      "pod": "eng-train",
      "owner": "eng-train",
      "spark": "bliss",
      "status": "active",
      "headline": "Track 3B Arm B Wave 4.5 Vision LoRA",
      "updated_at": "2026-12-02T20:56:00Z"
    }
  ],
  "active_training_runs": [
    {
      "source": "spark",
      "id": "bliss",
      "name": "Track 3B Arm B Wave 4.5 Vision LoRA",
      "owner": "eng-train",
      "status": "claimed",
      "hardware": "DGX Spark GB10",
      "dph": 0.0
    }
  ],
  "board_headlines": [
    {
      "timestamp": "2026-12-02T21:08:49Z",
      "from": "vp-evals",
      "to": "all",
      "headline": "UNCONDITIONAL GO for live herb-omni-v3 on AWS L4 + CF Edge (26/26 PASS)"
    }
  ]
}
```

> **Background Caching Behavior:**
> - `EdgeHealthCache` probes `GET https://herb.ericlewis.ai/health?model=<id>` on a non-blocking background thread (`30s` TTL, `2.0s` timeout; `status`: `"ok" | "degraded" | "unreachable" | "unknown"`).
> - `SparkGpuCache` probes non-reserved GB10 Sparks via a non-blocking background `ThreadPoolExecutor` SSH command (`15s` TTL, `ConnectTimeout=2`, `BatchMode=yes`, `nvidia-smi` + `free -m` unified-memory fallback; `gpu_probe_status`: `"ok" | "unreachable" | "excluded" | "pending" | "skipped"`), strictly skipping `bolt*` and non-GB10 `fat-karen`.
> - `diagnostics` auto-reads `~/bucket/eval_harness/eval_invariance_gate_v1/summary.json`, `~/bucket/eval_harness/diagnostic2_*.json`, and `~/bucket/perf/{diag2,diagnostic2,*1q_vs_4q}*.json` when present.

### 4.3 `GET /v1/hive/stream` (Bearer Required · Server-Sent Events)

Response headers:
- `Content-Type: text/event-stream; charset=utf-8`
- `Cache-Control: no-cache`
- `Connection: keep-alive`
- `X-Accel-Buffering: no`

Event types emitted with monotonically increasing `id:`:

| SSE `event:` | Payload | Trigger |
| :--- | :--- | :--- |
| `snapshot` | Full `hive_status_v1` JSON object | Sent immediately upon connection. |
| `delta` | Full updated `hive_status_v1` JSON object | Sent whenever SHA-256 `snapshot_digest` (ignoring volatile `timestamp`) changes between polls. |
| `heartbeat` | `{"timestamp": "<UTC ISO-8601>"}` | Sent every `--heartbeat-interval` seconds while the digest is unchanged. |

Example wire stream:

```text
id: 1
event: snapshot
data: {"schema_version":"hive_status_v1","timestamp":"2026-12-02T21:31:51Z",...}

id: 2
event: heartbeat
data: {"timestamp":"2026-12-02T21:32:06Z"}

id: 3
event: delta
data: {"schema_version":"hive_status_v1","timestamp":"2026-12-02T21:32:11Z",...}
```

### 4.4 Quick `curl` Smoke Test

```bash
# Unauthenticated web shell & security headers
curl -sI http://127.0.0.1:8787/ops

# Authenticated snapshot
curl -sS -H "Authorization: Bearer ${HIVE_STATUS_TOKEN}" \
  http://127.0.0.1:8787/v1/hive/status | jq '{head: .git.short_head, total_dph: .spend.total_dph, sparks: .sparks.active_claims, edge: [.edge_health[] | {model, status, rtt_ms}]}'

# Live SSE stream (-N disables curl buffering)
curl -N -sS -H "Authorization: Bearer ${HIVE_STATUS_TOKEN}" \
  -H "Accept: text/event-stream" \
  http://127.0.0.1:8787/v1/hive/stream
```

---

## 5. iOS Swift Client (`URLSession.shared.bytes` / `AsyncBytes`)

Drop-in Swift 5.9+ (iOS 15+) client using `URLSession.shared.bytes(for:)` and byte-level `AsyncBytes` parsing with zero third-party dependencies:

```swift
import Foundation

// MARK: - hive_status_v1 Wire Models

struct HiveStatusSnapshot: Decodable, Sendable {
    let schemaVersion: String
    let timestamp: String
    let git: GitInfo
    let fleetSpend: FleetSpend
    let spend: SpendSummary?
    let sparks: SparksInfo
    let edgeHealth: [EdgeHealthEntry]?
    let benchmarks: [BenchmarkSummary]?
    let diagnostics: DiagnosticsBoard?
    let podActivity: [PodActivityItem]?
    let activeTrainingRuns: [TrainingRun]
    let boardHeadlines: [BoardHeadline]

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case timestamp
        case git
        case fleetSpend = "fleet_spend"
        case spend
        case sparks
        case edgeHealth = "edge_health"
        case benchmarks
        case diagnostics
        case podActivity = "pod_activity"
        case activeTrainingRuns = "active_training_runs"
        case boardHeadlines = "board_headlines"
    }
}

struct GitInfo: Decodable, Sendable {
    let branch: String
    let head: String
    let shortHead: String
    let subject: String

    enum CodingKeys: String, CodingKey {
        case branch, head, subject
        case shortHead = "short_head"
    }
}

struct FleetSpend: Decodable, Sendable {
    let vastDph: Double
    let hfEndpointsDph: Double
    let totalDph: Double
    let vastClusters: [VastCluster]
    let hfEndpoints: [HFEndpoint]

    enum CodingKeys: String, CodingKey {
        case vastDph = "vast_dph"
        case hfEndpointsDph = "hf_endpoints_dph"
        case totalDph = "total_dph"
        case vastClusters = "vast_clusters"
        case hfEndpoints = "hf_endpoints"
    }
}

struct SpendSummary: Decodable, Sendable {
    let gcpHubDph: Double
    let sparksDph: Double
    let vastDph: Double
    let hfEndpointsDph: Double
    let steadyStateDph: Double
    let temporaryTrainingDph: Double
    let totalDph: Double
    let projectedDailyUsd: Double
    let projectedMonthlyUsd: Double
    let vastGuardrails: VastGuardrails
    let optimizationHints: [OptimizationHint]

    enum CodingKeys: String, CodingKey {
        case gcpHubDph = "gcp_hub_dph"
        case sparksDph = "sparks_dph"
        case vastDph = "vast_dph"
        case hfEndpointsDph = "hf_endpoints_dph"
        case steadyStateDph = "steady_state_dph"
        case temporaryTrainingDph = "temporary_training_dph"
        case totalDph = "total_dph"
        case projectedDailyUsd = "projected_daily_usd"
        case projectedMonthlyUsd = "projected_monthly_usd"
        case vastGuardrails = "vast_guardrails"
        case optimizationHints = "optimization_hints"
    }
}

struct VastGuardrails: Decodable, Sendable {
    let maxClusterDph: Double
    let maxTotalDph: Double
    let maxClusters: Int

    enum CodingKeys: String, CodingKey {
        case maxClusterDph = "max_cluster_dph"
        case maxTotalDph = "max_total_dph"
        case maxClusters = "max_clusters"
    }
}

struct OptimizationHint: Decodable, Sendable, Identifiable {
    let id: String
    let title: String
    let savingsDph: Double
    let detail: String

    enum CodingKeys: String, CodingKey {
        case id, title, detail
        case savingsDph = "savings_dph"
    }
}

struct VastCluster: Decodable, Sendable, Identifiable {
    let id: String
    let label: String
    let status: String
    let gpuName: String
    let numGpus: Int
    let dphTotal: Double

    enum CodingKeys: String, CodingKey {
        case id, label, status
        case gpuName = "gpu_name"
        case numGpus = "num_gpus"
        case dphTotal = "dph_total"
    }
}

struct HFEndpoint: Decodable, Sendable {
    let name: String
    let status: String
    let model: String
    let accelerator: String
    let instanceType: String
    let instanceSize: String
    let minReplica: Int
    let maxReplica: Int
    let readyReplica: Int
    let estDph: Double

    enum CodingKeys: String, CodingKey {
        case name, status, model, accelerator
        case instanceType = "instance_type"
        case instanceSize = "instance_size"
        case minReplica = "min_replica"
        case maxReplica = "max_replica"
        case readyReplica = "ready_replica"
        case estDph = "est_dph"
    }
}

struct SparksInfo: Decodable, Sendable {
    let activeClaims: Int
    let claims: [SparkClaim]
    let roster: [SparkRosterNode]?

    enum CodingKeys: String, CodingKey {
        case activeClaims = "active_claims"
        case claims
        case roster
    }
}

struct SparkClaim: Decodable, Sendable {
    let node: String
    let owner: String
    let note: String
    let claimedAt: String

    enum CodingKeys: String, CodingKey {
        case node, owner, note
        case claimedAt = "claimed_at"
    }
}

struct SparkRosterNode: Decodable, Sendable, Identifiable {
    var id: String { node }
    let node: String
    let hardware: String
    let status: String       // "idle" | "claimed" | "resident"
    let owner: String
    let note: String
    let claimedAt: String
    let gpuUtilPct: Double?
    let vramUsedMb: Int?
    let vramTotalMb: Int?
    let gpuCheckedAt: String?
    let gpuProbeStatus: String? // "ok" | "unreachable" | "excluded" | "pending" | "skipped"

    enum CodingKeys: String, CodingKey {
        case node, hardware, status, owner, note
        case claimedAt = "claimed_at"
        case gpuUtilPct = "gpu_util_pct"
        case vramUsedMb = "vram_used_mb"
        case vramTotalMb = "vram_total_mb"
        case gpuCheckedAt = "gpu_checked_at"
        case gpuProbeStatus = "gpu_probe_status"
    }
}

struct EdgeHealthEntry: Decodable, Sendable, Identifiable {
    var id: String { model }
    let model: String
    let status: String       // "ok" | "degraded" | "unreachable" | "unknown"
    let httpStatus: Int?
    let rttMs: Double?
    let backend: String?
    let checkedAt: String

    enum CodingKeys: String, CodingKey {
        case model, status, backend
        case httpStatus = "http_status"
        case rttMs = "rtt_ms"
        case checkedAt = "checked_at"
    }
}

struct BenchmarkSummary: Decodable, Sendable, Identifiable {
    var id: String { modelId }
    let name: String
    let modelId: String
    let di03O4: Double?
    let di03O1: Double?
    let latencyMs: Double?
    let spanEvidenceF1: Double?
    let sealed150Miou: Double?
    let real60Miou: Double?
    let audioAcc: Double?
    let visionDemoLiftPp: Double?
    let notes: String

    enum CodingKeys: String, CodingKey {
        case name, notes
        case modelId = "model_id"
        case di03O4 = "di03_o4"
        case di03O1 = "di03_o1"
        case latencyMs = "latency_ms"
        case spanEvidenceF1 = "span_evidence_f1"
        case sealed150Miou = "sealed150_miou"
        case real60Miou = "real60_miou"
        case audioAcc = "audio_acc"
        case visionDemoLiftPp = "vision_demo_lift_pp"
    }
}

struct DiagnosticsBoard: Decodable, Sendable {
    let diagnostic1: DiagnosticCard?
    let diagnostic2: DiagnosticCard?

    enum CodingKeys: String, CodingKey {
        case diagnostic1 = "diagnostic_1"
        case diagnostic2 = "diagnostic_2"
    }
}

struct DiagnosticCard: Decodable, Sendable {
    let name: String
    let status: String      // "active" | "complete" | "pending"
    let owner: String
}

struct PodActivityItem: Decodable, Sendable {
    let pod: String
    let owner: String
    let spark: String
    let status: String      // "active" | "update"
    let headline: String
    let updatedAt: String

    enum CodingKeys: String, CodingKey {
        case pod, owner, spark, status, headline
        case updatedAt = "updated_at"
    }
}

struct TrainingRun: Decodable, Sendable, Identifiable {
    let source: String      // "vast" | "spark"
    let id: String
    let name: String
    let status: String
    let hardware: String
    let dph: Double
    let owner: String?
}

struct BoardHeadline: Decodable, Sendable {
    let timestamp: String
    let from: String
    let to: String
    let headline: String
}

struct HiveHeartbeat: Decodable, Sendable {
    let timestamp: String
}

enum HiveStreamEvent: Sendable {
    case snapshot(id: String?, payload: HiveStatusSnapshot)
    case delta(id: String?, payload: HiveStatusSnapshot)
    case heartbeat(id: String?, timestamp: String)
}

// MARK: - Streaming Client (URLSession.bytes / AsyncBytes)

struct HiveStatusClient: Sendable {
    let baseURL: URL          // e.g. URL(string: "https://testforge-hub.<tailnet>.ts.net:8787")!
    let bearerToken: String   // Load from iOS Keychain; never hardcode in source

    func fetchStatus() async throws -> HiveStatusSnapshot {
        var req = URLRequest(url: baseURL.appendingPathComponent("v1/hive/status"))
        req.setValue("Bearer \(bearerToken)", forHTTPHeaderField: "Authorization")
        req.setValue("application/json", forHTTPHeaderField: "Accept")

        let (data, response) = try await URLSession.shared.data(for: req)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            throw URLError(.badServerResponse)
        }
        return try JSONDecoder().decode(HiveStatusSnapshot.self, from: data)
    }

    func streamEvents() -> AsyncThrowingStream<HiveStreamEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    var req = URLRequest(url: baseURL.appendingPathComponent("v1/hive/stream"))
                    req.setValue("Bearer \(bearerToken)", forHTTPHeaderField: "Authorization")
                    req.setValue("text/event-stream", forHTTPHeaderField: "Accept")
                    req.timeoutInterval = .infinity

                    let (bytes, response) = try await URLSession.shared.bytes(for: req)
                    guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
                        throw URLError(.badServerResponse)
                    }

                    let decoder = JSONDecoder()
                    var currentID: String?
                    var currentEvent = "message"
                    var dataLines: [String] = []
                    var lineBuffer: [UInt8] = []
                    lineBuffer.reserveCapacity(512)

                    // Scan raw AsyncBytes by newline so blank SSE frame delimiters ("\n\n") are preserved.
                    for try await byte in bytes {
                        try Task.checkCancellation()
                        if byte == UInt8(ascii: "\r") { continue }
                        if byte != UInt8(ascii: "\n") {
                            lineBuffer.append(byte)
                            continue
                        }

                        let line = String(decoding: lineBuffer, as: UTF8.self)
                        lineBuffer.removeAll(keepingCapacity: true)

                        if line.isEmpty {
                            guard !dataLines.isEmpty else { continue }
                            let jsonData = Data(dataLines.joined(separator: "\n").utf8)
                            switch currentEvent {
                            case "snapshot":
                                let snap = try decoder.decode(HiveStatusSnapshot.self, from: jsonData)
                                continuation.yield(.snapshot(id: currentID, payload: snap))
                            case "delta":
                                let snap = try decoder.decode(HiveStatusSnapshot.self, from: jsonData)
                                continuation.yield(.delta(id: currentID, payload: snap))
                            case "heartbeat":
                                let hb = try decoder.decode(HiveHeartbeat.self, from: jsonData)
                                continuation.yield(.heartbeat(id: currentID, timestamp: hb.timestamp))
                            default:
                                break
                            }
                            currentID = nil
                            currentEvent = "message"
                            dataLines.removeAll(keepingCapacity: true)
                            continue
                        }

                        if line.hasPrefix("id:") {
                            currentID = String(line.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                        } else if line.hasPrefix("event:") {
                            currentEvent = String(line.dropFirst(6)).trimmingCharacters(in: .whitespaces)
                        } else if line.hasPrefix("data:") {
                            dataLines.append(String(line.dropFirst(5)).trimmingCharacters(in: .whitespaces))
                        }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}
```

> **iOS Tip:** `URLSession.AsyncBytes.lines` skips blank lines, so iterating `for try await byte in bytes` preserves the empty `\n\n` SSE frame terminator on iOS 15+. Store `bearerToken` in the iOS Keychain and connect over Tailscale HTTPS (`tailscale serve`) or Cloudflare Zero Trust Access.

---

## 6. Verification

```bash
# Backend + Web Ops Dashboard static route / CSP / secret-sanitization / schema tests
.venv/bin/python -m unittest tests/test_hive_status_server.py tests/test_ops_dashboard_ctl.py -v
uvx --offline --with pytest pytest tests/test_hive_status_server.py tests/test_ops_dashboard_ctl.py -v

# Controller shell syntax check
bash -n scripts/ops_dashboard_ctl.sh

# Zero-drift docs guard
.venv/bin/python scripts/verify_docs_drift.py --strict
```
