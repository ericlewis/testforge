# Real-Time Hive Status & SSE API for iOS (`hive_status_v1`)

> **Status:** **Active (`Track 3A`)** · **Server:** `scripts/hive_status_server.py` (zero-dependency Python stdlib `ThreadingHTTPServer`) · **Tests:** `tests/test_hive_status_server.py`  
> **Owners:** `@eng-web`, `@vp-docs`, `@svp-devex` (see also [SWARM_HQ_RUNBOOK.md](SWARM_HQ_RUNBOOK.md))

A lightweight, fail-closed, secret-safe HTTP + Server-Sent Events (SSE) status API exposing live fleet spend (Vast.ai GPU clusters + Hugging Face Inference Endpoints), active DGX Spark claims, active training runs, repository `git HEAD`, and Swarm Ops Board headlines for native iOS clients using `URLSession.shared.bytes` / `AsyncBytes`.

---

## 1. Security & Secrets Hygiene

- **Fail-Closed Bearer Auth:** Both `/v1/hive/status` and `/v1/hive/stream` require `Authorization: Bearer <HIVE_STATUS_TOKEN>`, verified via constant-time `hmac.compare_digest`. Missing or invalid credentials return `HTTP 401` with `WWW-Authenticate: Bearer realm="hive-status"`. The server refuses to start without `HIVE_STATUS_TOKEN` (or `--token`) unless `--allow-insecure-local-dev` is explicitly passed on loopback.
- **Recursive Secret Sanitization (`sanitize_payload` + `scrub_text`):** Every JSON response and SSE frame passes through recursive sanitization that strips secret keys (`token`, `secret`, `api_key`, `authorization`, `password`, `env`, etc.) and redacts inline credential patterns (`hf_`, `sk-`, `ghp_`, `Bearer `, `VAST_API_KEY=`, `HF_TOKEN=`, `HIVE_STATUS_TOKEN=`). Raw environment variables are never serialized.
- **Zero-Leak Logging:** Default `BaseHTTPRequestHandler.log_message` stderr logging is suppressed so request headers or query strings are never echoed to logs.
- **Hands-Off Fleet Guardrails:** Reserved `bolt*` Spark claims and external production H100 `kfih4amf4z50hf` are strictly filtered out of every collector output.

---

## 2. Launching the Server (`testforge-hub`)

Store `HIVE_STATUS_TOKEN` outside the repository in `~/.config/testforge/secrets.env` (`chmod 600`) — never commit tokens to Git.

```bash
# 1. Generate and store a strong token once (outside git)
# echo 'export HIVE_STATUS_TOKEN="$(openssl rand -hex 32)"' >> ~/.config/testforge/secrets.env
# chmod 600 ~/.config/testforge/secrets.env

# 2. Launch on loopback (default 127.0.0.1:8787)
set -a && source ~/.config/testforge/secrets.env && set +a
.venv/bin/python scripts/hive_status_server.py \
  --host 127.0.0.1 \
  --port 8787 \
  --poll-interval 5.0 \
  --heartbeat-interval 15.0

# 3. Or bind ONLY to the Tailscale interface for private iOS access over Tailscale
TS_IP=$(tailscale ip -4 2>/dev/null || echo "100.70.127.107")
.venv/bin/python scripts/hive_status_server.py \
  --host "${TS_IP}" \
  --port 8787 \
  --poll-interval 5.0 \
  --heartbeat-interval 15.0
```

### CLI Flags (`scripts/hive_status_server.py`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--host` | `127.0.0.1` | Bind interface (use loopback or Tailscale IP; avoid `0.0.0.0`). |
| `--port` | `8787` | Listening TCP port. |
| `--token` | `$HIVE_STATUS_TOKEN` | Bearer token (prefer `HIVE_STATUS_TOKEN` env var over CLI args). |
| `--poll-interval` | `5.0` | Collector poll interval in seconds for SSE delta detection. |
| `--heartbeat-interval` | `15.0` | Keep-alive SSE `heartbeat` interval in seconds when state is unchanged. |
| `--allow-insecure-local-dev` | `false` | Local loopback development override only; never use on non-loopback binds. |

---

## 3. HTTP & SSE Wire Contract (`hive_status_v1`)

### 3.1 `GET /health` (Unauthenticated)

Returns `200 OK` with zero fleet metadata (safe for liveness probes):

```json
{
  "status": "ok",
  "service": "hive-status"
}
```

### 3.2 `GET /v1/hive/status` (Bearer Required)

Returns a sanitized point-in-time snapshot (`Content-Type: application/json; charset=utf-8`, `Cache-Control: no-store`):

```json
{
  "schema_version": "hive_status_v1",
  "timestamp": "2026-12-02T20:57:00+00:00",
  "git": {
    "branch": "main",
    "head": "6f823c901234567890abcdef1234567890abcdef",
    "short_head": "6f823c9",
    "subject": "docs(devrel): log live public ericlewis/herb-omni-v3 HF Hub commit receipts"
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
  "sparks": {
    "active_claims": 1,
    "claims": [
      {
        "node": "buttercup",
        "owner": "vp-research",
        "note": "Wave 4.5 Vision LoRA Arm A",
        "claimed_at": "2026-12-02T20:55:21Z"
      }
    ]
  },
  "active_training_runs": [
    {
      "source": "spark",
      "id": "buttercup",
      "name": "Wave 4.5 Vision LoRA Arm A",
      "owner": "vp-research",
      "status": "claimed",
      "hardware": "DGX Spark GB10",
      "dph": 0.0
    }
  ],
  "board_headlines": [
    {
      "timestamp": "2026-12-02T20:56:03Z",
      "from": "vp-serving",
      "to": "all",
      "headline": "ericlewis/herb-omni-v3-rs LIVE on AWS L4 (16/16 multimodal smoke PASS)"
    }
  ]
}
```

### 3.3 `GET /v1/hive/stream` (Bearer Required · Server-Sent Events)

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
data: {"schema_version":"hive_status_v1","timestamp":"2026-12-02T20:57:00+00:00",...}

id: 2
event: heartbeat
data: {"timestamp":"2026-12-02T20:57:15+00:00"}

id: 3
event: delta
data: {"schema_version":"hive_status_v1","timestamp":"2026-12-02T20:57:20+00:00",...}
```

### 3.4 Quick `curl` Smoke Test

```bash
# Snapshot
curl -sS -H "Authorization: Bearer ${HIVE_STATUS_TOKEN}" \
  http://127.0.0.1:8787/v1/hive/status | jq '{head: .git.short_head, total_dph: .fleet_spend.total_dph, sparks: .sparks.active_claims}'

# Live SSE stream (-N disables curl buffering)
curl -N -sS -H "Authorization: Bearer ${HIVE_STATUS_TOKEN}" \
  -H "Accept: text/event-stream" \
  http://127.0.0.1:8787/v1/hive/stream
```

---

## 4. iOS Swift Client (`URLSession.shared.bytes` / `AsyncBytes`)

Drop-in Swift 5.9+ (iOS 15+) client using `URLSession.shared.bytes(for:)` and `AsyncBytes.lines` with zero third-party dependencies:

```swift
import Foundation

// MARK: - hive_status_v1 Wire Models

struct HiveStatusSnapshot: Decodable, Sendable {
    let schemaVersion: String
    let timestamp: String
    let git: GitInfo
    let fleetSpend: FleetSpend
    let sparks: SparksInfo
    let activeTrainingRuns: [TrainingRun]
    let boardHeadlines: [BoardHeadline]

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case timestamp
        case git
        case fleetSpend = "fleet_spend"
        case sparks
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

    enum CodingKeys: String, CodingKey {
        case activeClaims = "active_claims"
        case claims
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
    let baseURL: URL          // e.g. URL(string: "http://100.70.127.107:8787")!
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

> **iOS Tip:** `URLSession.AsyncBytes.lines` skips blank lines, so iterating `for try await byte in bytes` preserves the empty `\n\n` SSE frame terminator on iOS 15+. Store `bearerToken` in the iOS Keychain and connect over Tailscale HTTPS/private mesh.

---

## 5. Verification

```bash
# Unit tests (Bearer auth, SSE snapshot/delta/heartbeat, secret sanitization, hands-off filters)
.venv/bin/python -m unittest tests/test_hive_status_server.py -v
uvx --offline --with pytest pytest tests/test_hive_status_server.py -v

# Zero-drift docs guard
.venv/bin/python scripts/verify_docs_drift.py --strict
```
