/**
 * Runtime-agnostic core for the `herb-linear-agents` Cloudflare Worker & Durable Object bridge.
 *
 * Keeps all cryptographic verification, SQLite persistence, OAuth lifecycle, WebSocket replay/DLQ,
 * and GraphQL acknowledgment logic decoupled from `cloudflare:workers` so it can be unit-tested
 * exhaustively under `node --test` while running natively on Cloudflare Workers + DO SQLite.
 */

const LINEAR_AUTHORIZE_URL = "https://linear.app/oauth/authorize";
const LINEAR_TOKEN_URL = "https://api.linear.app/oauth/token";
const LINEAR_GRAPHQL_URL = "https://api.linear.app/graphql";
const DEFAULT_ALLOWED_APPS = ["chief", "science", "ops", "gtm"];
const DEFAULT_OAUTH_SCOPES = "read,write,app:assignable,app:mentionable";
const MAX_WEBHOOK_BYTES = 2 * 1024 * 1024;
const OAUTH_REFRESH_BUFFER_MS = 10 * 60 * 1000;
const OAUTH_PROACTIVE_RENEW_MS = 4 * 60 * 60 * 1000;
const OAUTH_STATE_TTL_MS = 10 * 60 * 1000;
const VALID_EXECUTION_MODES = new Set(["legacy_mcp", "native_canary", "native_full"]);

const AGENT_ACTIVITY_CREATE_MUTATION = `
mutation AgentActivityCreate($input: AgentActivityCreateInput!) {
  agentActivityCreate(input: $input) {
    success
    agentActivity {
      id
    }
  }
}
`.trim();

const VIEWER_QUERY = `
query Viewer {
  viewer {
    id
    name
    displayName
    email
    url
  }
  organization {
    id
    name
    urlKey
  }
}
`.trim();

export function jsonLog(level, message, extra = {}) {
  const rec = { level, message, timestamp: new Date().toISOString(), ...extra };
  if (level === "error") {
    console.error(JSON.stringify(rec));
  } else {
    console.log(JSON.stringify(rec));
  }
}

export function jsonResponse(data, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "cache-control": "no-store",
      ...extraHeaders,
    },
  });
}

export function getAllowedApps(env) {
  const raw = String(env?.LINEAR_ALLOWED_APPS || "").trim();
  if (!raw) return [...DEFAULT_ALLOWED_APPS];
  return raw
    .split(",")
    .map((s) => s.trim().toLowerCase())
    .filter(Boolean);
}

/**
 * Resolve per-app OAuth & webhook configuration from Worker secrets/vars without exposing secrets.
 * Supports either `LINEAR_APP_SECRETS_JSON` (`{"chief":{"clientId",...}}`) or individual
 * bindings `LINEAR_CLIENT_ID_<SLUG>`, `LINEAR_CLIENT_SECRET_<SLUG>`, `LINEAR_WEBHOOK_SECRET_<SLUG>`.
 */
export function resolveAppConfig(appSlug, env) {
  const slug = String(appSlug || "").trim().toLowerCase();
  if (!slug || !getAllowedApps(env).includes(slug)) {
    return null;
  }
  let fromJson = {};
  if (env?.LINEAR_APP_SECRETS_JSON) {
    try {
      const parsed =
        typeof env.LINEAR_APP_SECRETS_JSON === "string"
          ? JSON.parse(env.LINEAR_APP_SECRETS_JSON)
          : env.LINEAR_APP_SECRETS_JSON;
      if (parsed && typeof parsed === "object" && parsed[slug]) {
        fromJson = parsed[slug];
      }
    } catch {
      jsonLog("error", "invalid LINEAR_APP_SECRETS_JSON", { app_slug: slug });
    }
  }
  const upper = slug.toUpperCase().replace(/[^A-Z0-9]/g, "_");
  return {
    slug,
    clientId: String(
      fromJson.clientId || fromJson.client_id || env?.[`LINEAR_CLIENT_ID_${upper}`] || "",
    ).trim(),
    clientSecret: String(
      fromJson.clientSecret || fromJson.client_secret || env?.[`LINEAR_CLIENT_SECRET_${upper}`] || "",
    ).trim(),
    webhookSecret: String(
      fromJson.webhookSecret || fromJson.webhook_secret || env?.[`LINEAR_WEBHOOK_SECRET_${upper}`] || "",
    ).trim(),
  };
}

export function hexToBytes(hex) {
  if (typeof hex !== "string" || hex.length === 0 || hex.length % 2 !== 0) {
    return null;
  }
  if (!/^[0-9a-fA-F]+$/.test(hex)) {
    return null;
  }
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i += 1) {
    out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

export function bytesToHex(bytes) {
  const arr = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  let out = "";
  for (let i = 0; i < arr.length; i += 1) {
    out += arr[i].toString(16).padStart(2, "0");
  }
  return out;
}

export function timingSafeEqualBytes(a, b) {
  if (!(a instanceof Uint8Array) || !(b instanceof Uint8Array) || a.length !== b.length) {
    return false;
  }
  let diff = 0;
  for (let i = 0; i < a.length; i += 1) {
    diff |= a[i] ^ b[i];
  }
  return diff === 0;
}

export async function sha256Bytes(text) {
  const encoded = new TextEncoder().encode(String(text || ""));
  const digest = await crypto.subtle.digest("SHA-256", encoded);
  return new Uint8Array(digest);
}

/** Constant-time bearer token verification via fixed-length SHA-256 digests. */
export async function verifyHubBearerAuth(request, env) {
  const expected = String(env?.HUB_BRIDGE_TOKEN || "").trim();
  if (!expected) {
    return { ok: false, status: 503, error: "HUB_BRIDGE_TOKEN is not configured" };
  }
  const auth = request.headers.get("authorization") || "";
  const match = /^Bearer\s+(.+)$/i.exec(auth.trim());
  if (!match) {
    return { ok: false, status: 401, error: "Missing Bearer authorization" };
  }
  const presented = match[1].trim();
  if (!presented) {
    return { ok: false, status: 401, error: "Empty Bearer token" };
  }
  const [expHash, presHash] = await Promise.all([sha256Bytes(expected), sha256Bytes(presented)]);
  if (!timingSafeEqualBytes(expHash, presHash)) {
    return { ok: false, status: 401, error: "Invalid Bearer token" };
  }
  return { ok: true, status: 200 };
}

export async function signLinearBodyHex(secret, rawBytes) {
  const keyBytes = new TextEncoder().encode(secret);
  const key = await crypto.subtle.importKey(
    "raw",
    keyBytes,
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const sigBuf = await crypto.subtle.sign("HMAC", key, rawBytes);
  return bytesToHex(new Uint8Array(sigBuf));
}

export async function verifyLinearSignature(signatureHeader, secret, rawBytes) {
  if (!signatureHeader || !secret) {
    return false;
  }
  const normalized = signatureHeader.trim().replace(/^sha256=/i, "");
  const provided = hexToBytes(normalized);
  if (!provided) {
    return false;
  }
  const expectedHex = await signLinearBodyHex(secret, rawBytes);
  const expected = hexToBytes(expectedHex);
  return timingSafeEqualBytes(provided, expected);
}

export function validateWebhookTimestamp(payload, nowMs = Date.now(), maxAgeMs = 60_000) {
  const ts = Number(payload?.webhookTimestamp);
  if (!Number.isFinite(ts) || ts <= 0) {
    return { ok: false, error: "Missing or invalid webhookTimestamp" };
  }
  if (Math.abs(nowMs - ts) > maxAgeMs) {
    return { ok: false, error: "Webhook timestamp outside 60s replay window" };
  }
  return { ok: true };
}

export async function computeWebhookEventKey(payload, rawBytes) {
  if (payload?.webhookId && String(payload.webhookId).trim()) {
    return `wh:${String(payload.webhookId).trim()}`;
  }
  const sessionId = payload?.agentSession?.id ? String(payload.agentSession.id).trim() : "";
  const promptOrAct =
    payload?.agentActivity?.id ||
    payload?.promptId ||
    payload?.comment?.id ||
    payload?.webhookTimestamp ||
    "";
  if (sessionId && promptOrAct) {
    return `sess:${sessionId}:${String(payload.action || "")}:${String(promptOrAct)}`;
  }
  const digest = await crypto.subtle.digest("SHA-256", rawBytes);
  return `sha256:${bytesToHex(new Uint8Array(digest))}`;
}

export function classifyLinearWebhookKind(payload) {
  if (payload?.type === "AgentSessionEvent") {
    const act = payload?.agentActivity;
    if (act?.signal === "stop" || payload?.action === "stopped") {
      return "stop";
    }
    if (payload?.action === "prompted") {
      return "session_prompted";
    }
    return "session_created";
  }
  return `webhook_${String(payload?.type || "unknown").toLowerCase()}`;
}

export function buildLinearAuthorizeUrl({ clientId, redirectUri, state, scopes }) {
  const u = new URL(LINEAR_AUTHORIZE_URL);
  u.searchParams.set("client_id", clientId);
  u.searchParams.set("redirect_uri", redirectUri);
  u.searchParams.set("response_type", "code");
  u.searchParams.set("scope", scopes || DEFAULT_OAUTH_SCOPES);
  u.searchParams.set("actor", "app");
  u.searchParams.set("state", state);
  return u.toString();
}

export async function exchangeLinearOAuthCode(fetchFn, { clientId, clientSecret, code, redirectUri }) {
  const body = new URLSearchParams({
    grant_type: "authorization_code",
    client_id: clientId,
    client_secret: clientSecret,
    redirect_uri: redirectUri,
    code,
  });
  const resp = await fetchFn(LINEAR_TOKEN_URL, {
    method: "POST",
    headers: { "content-type": "application/x-www-form-urlencoded" },
    body: body.toString(),
  });
  const text = await resp.text();
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new Error(`Linear OAuth token HTTP ${resp.status}: non-JSON response`);
  }
  if (!resp.ok || !parsed?.access_token) {
    throw new Error(
      `Linear OAuth token exchange failed (${resp.status}): ${parsed?.error_description || parsed?.error || "unknown"}`,
    );
  }
  return parsed;
}

export async function refreshLinearOAuthToken(fetchFn, { clientId, clientSecret, refreshToken }) {
  const body = new URLSearchParams({
    grant_type: "refresh_token",
    client_id: clientId,
    client_secret: clientSecret,
    refresh_token: refreshToken,
  });
  const resp = await fetchFn(LINEAR_TOKEN_URL, {
    method: "POST",
    headers: { "content-type": "application/x-www-form-urlencoded" },
    body: body.toString(),
  });
  const text = await resp.text();
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new Error(`Linear OAuth refresh HTTP ${resp.status}: non-JSON response`);
  }
  if (!resp.ok || !parsed?.access_token) {
    const err = new Error(
      `Linear OAuth refresh failed (${resp.status}): ${parsed?.error_description || parsed?.error || "unknown"}`,
    );
    err.status = resp.status;
    err.oauthError = parsed?.error || "";
    throw err;
  }
  return parsed;
}

export async function callLinearGraphQL(fetchFn, accessToken, query, variables = {}) {
  const resp = await fetchFn(LINEAR_GRAPHQL_URL, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      authorization: `Bearer ${accessToken}`,
    },
    body: JSON.stringify({ query, variables }),
  });
  const text = await resp.text();
  let parsed;
  try {
    parsed = JSON.parse(text);
  } catch {
    const err = new Error(`Linear GraphQL HTTP ${resp.status}: non-JSON response`);
    err.status = resp.status;
    throw err;
  }
  if (!resp.ok || (Array.isArray(parsed?.errors) && parsed.errors.length > 0)) {
    const msg = parsed?.errors?.[0]?.message || `HTTP ${resp.status}`;
    const err = new Error(`Linear GraphQL error: ${msg}`);
    err.status = resp.status;
    throw err;
  }
  return parsed.data;
}

/**
 * Durable Object SQLite storage wrapper for queued/in-flight/DLQ webhook events,
 * CSRF OAuth states, OAuth app tokens, and health metrics.
 */
export class LinearBridgeStore {
  constructor(sql) {
    this.sql = sql;
  }

  initSchema() {
    this.sql.exec(`
      CREATE TABLE IF NOT EXISTS events (
        event_id TEXT PRIMARY KEY,
        app_slug TEXT NOT NULL,
        event_key TEXT NOT NULL,
        agent_session_id TEXT,
        issue_id TEXT,
        kind TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        status TEXT NOT NULL,
        attempts INTEGER NOT NULL DEFAULT 0,
        next_attempt_at INTEGER NOT NULL,
        lease_until INTEGER,
        last_error TEXT,
        fence_epoch INTEGER NOT NULL DEFAULT 0,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        UNIQUE(app_slug, event_key)
      );
      CREATE INDEX IF NOT EXISTS idx_events_status_due
        ON events(status, next_attempt_at, lease_until);

      CREATE TABLE IF NOT EXISTS oauth_states (
        state TEXT PRIMARY KEY,
        app_slug TEXT NOT NULL,
        redirect_uri TEXT NOT NULL,
        expires_at INTEGER NOT NULL
      );

      CREATE TABLE IF NOT EXISTS oauth_tokens (
        app_slug TEXT PRIMARY KEY,
        access_token TEXT NOT NULL,
        refresh_token TEXT,
        token_type TEXT,
        scope TEXT,
        expires_at INTEGER NOT NULL,
        viewer_id TEXT,
        viewer_name TEXT,
        organization_id TEXT,
        auth_status TEXT NOT NULL DEFAULT 'ok',
        refresh_error TEXT,
        updated_at INTEGER NOT NULL
      );

      CREATE TABLE IF NOT EXISTS bridge_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
      );
    `);
    for (const stmt of [
      "ALTER TABLE oauth_tokens ADD COLUMN auth_status TEXT NOT NULL DEFAULT 'ok'",
      "ALTER TABLE oauth_tokens ADD COLUMN refresh_error TEXT",
      "ALTER TABLE events ADD COLUMN fence_epoch INTEGER NOT NULL DEFAULT 0",
    ]) {
      try {
        this.sql.exec(stmt);
      } catch {
        // Column already exists on initialized SQLite instances.
      }
    }
  }

  _getMetaStr(key, fallback = "") {
    const rows = this.sql.exec("SELECT value FROM bridge_meta WHERE key = ?", key).toArray();
    if (!rows.length) return fallback;
    return String(rows[0].value ?? fallback);
  }

  _getMetaInt(key, fallback = 0) {
    const rows = this.sql.exec("SELECT value FROM bridge_meta WHERE key = ?", key).toArray();
    if (!rows.length) return fallback;
    const n = Number(rows[0].value);
    return Number.isFinite(n) ? n : fallback;
  }

  _setMeta(key, value) {
    this.sql.exec(
      "INSERT INTO bridge_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
      key,
      String(value),
    );
  }

  getExecutionMode(defaultMode = "legacy_mcp") {
    const mode = this._getMetaStr("execution_mode", defaultMode).trim() || defaultMode;
    let canaryIssues = [];
    try {
      const parsed = JSON.parse(this._getMetaStr("canary_issues", "[]"));
      if (Array.isArray(parsed)) canaryIssues = parsed.map((x) => String(x).trim()).filter(Boolean);
    } catch {
      canaryIssues = [];
    }
    const canaryLabel = this._getMetaStr("canary_label", "native-agent").trim();
    return {
      execution_mode: VALID_EXECUTION_MODES.has(mode) ? mode : "legacy_mcp",
      canary_issues: canaryIssues,
      canary_label: canaryLabel,
      fence_epoch: this._getMetaInt("fence_epoch", 0),
    };
  }

  setExecutionMode({ mode, canaryIssues, canaryLabel } = {}) {
    if (mode !== undefined) {
      const m = String(mode).trim();
      if (!VALID_EXECUTION_MODES.has(m)) {
        throw new Error(`Invalid execution_mode: ${m}`);
      }
      this._setMeta("execution_mode", m);
    }
    if (canaryIssues !== undefined) {
      const cleaned = Array.isArray(canaryIssues)
        ? [...new Set(canaryIssues.map((x) => String(x).trim()).filter(Boolean))]
        : [];
      this._setMeta("canary_issues", JSON.stringify(cleaned));
    }
    if (canaryLabel !== undefined) {
      this._setMeta("canary_label", String(canaryLabel || "").trim());
    }
    const nextEpoch = this._getMetaInt("fence_epoch", 0) + 1;
    this._setMeta("fence_epoch", nextEpoch);
    return this.getExecutionMode();
  }

  shouldAcceptWebhookForMode(payload, defaultMode = "legacy_mcp") {
    const cfg = this.getExecutionMode(defaultMode);
    if (cfg.execution_mode === "legacy_mcp") {
      return { accepted: false, reason: "legacy_mcp", cfg };
    }
    if (cfg.execution_mode === "native_canary") {
      const issue = payload?.agentSession?.issue;
      const ident = String(issue?.identifier || "").trim();
      const id = String(issue?.id || payload?.agentSession?.issueId || "").trim();
      const labels = Array.isArray(issue?.labels)
        ? issue.labels.map((l) => String(l?.name || l || "").trim())
        : [];
      const matchIssue = (ident && cfg.canary_issues.includes(ident)) || (id && cfg.canary_issues.includes(id));
      const matchLabel = Boolean(cfg.canary_label && labels.includes(cfg.canary_label));
      if (!matchIssue && !matchLabel) {
        return { accepted: false, reason: "native_canary_excluded", cfg };
      }
    }
    return { accepted: true, reason: null, cfg };
  }

  enqueueEvent({
    appSlug,
    eventKey,
    agentSessionId = null,
    issueId = null,
    kind,
    payload,
    fenceEpoch = 0,
    nowMs = Date.now(),
  }) {
    const existing = this.sql
      .exec(
        "SELECT event_id, status FROM events WHERE app_slug = ? AND event_key = ?",
        appSlug,
        eventKey,
      )
      .toArray();
    if (existing.length > 0) {
      return {
        accepted: true,
        enqueued: true,
        deduplicated: true,
        event_id: existing[0].event_id,
        status: existing[0].status,
        fence_epoch: fenceEpoch,
      };
    }

    const eventId = crypto.randomUUID();
    const payloadJson = JSON.stringify(payload);
    this.sql.exec(
      `INSERT INTO events (
        event_id, app_slug, event_key, agent_session_id, issue_id,
        kind, payload_json, status, attempts, next_attempt_at,
        lease_until, last_error, fence_epoch, created_at, updated_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, 'queued', 0, ?, NULL, NULL, ?, ?, ?)`,
      eventId,
      appSlug,
      eventKey,
      agentSessionId,
      issueId,
      kind,
      payloadJson,
      nowMs,
      fenceEpoch,
      nowMs,
      nowMs,
    );
    return {
      accepted: true,
      enqueued: true,
      deduplicated: false,
      event_id: eventId,
      status: "queued",
      fence_epoch: fenceEpoch,
    };
  }

  reapExpiredInFlight(nowMs = Date.now(), maxAttempts = 5) {
    const expired = this.sql
      .exec(
        "SELECT event_id, attempts FROM events WHERE status = 'in_flight' AND lease_until IS NOT NULL AND lease_until <= ?",
        nowMs,
      )
      .toArray();

    let deadLettered = 0;
    let requeued = 0;
    for (const row of expired) {
      const attempts = Number(row.attempts || 0);
      if (attempts >= maxAttempts) {
        this.sql.exec(
          "UPDATE events SET status = 'dead_letter', lease_until = NULL, last_error = COALESCE(last_error, 'delivery lease expired (max attempts reached)'), updated_at = ? WHERE event_id = ?",
          nowMs,
          row.event_id,
        );
        deadLettered += 1;
      } else {
        const backoffMs = Math.min(60_000, 1000 * 2 ** Math.min(attempts, 6));
        this.sql.exec(
          "UPDATE events SET status = 'queued', lease_until = NULL, next_attempt_at = ?, updated_at = ? WHERE event_id = ?",
          nowMs + backoffMs,
          nowMs,
          row.event_id,
        );
        requeued += 1;
      }
    }
    return { requeued, deadLettered };
  }

  leaseDueEvents({ limit = 20, leaseMs = 900_000, nowMs = Date.now(), defaultMode = "legacy_mcp" } = {}) {
    const modeCfg = this.getExecutionMode(defaultMode);
    if (modeCfg.execution_mode === "legacy_mcp") {
      return [];
    }
    const due = this.sql
      .exec(
        `SELECT event_id, app_slug, event_key, agent_session_id, issue_id, kind, payload_json, attempts, fence_epoch, created_at
         FROM events
         WHERE status = 'queued' AND next_attempt_at <= ?
         ORDER BY created_at ASC
         LIMIT ?`,
        nowMs,
        limit,
      )
      .toArray();

    const leased = [];
    for (const row of due) {
      const parsedPayload = JSON.parse(row.payload_json);
      if (row.kind !== "cron_check") {
        const check = this.shouldAcceptWebhookForMode(parsedPayload, defaultMode);
        if (!check.accepted) {
          continue;
        }
      }
      const nextAttempts = Number(row.attempts || 0) + 1;
      const leaseUntil = nowMs + leaseMs;
      this.sql.exec(
        "UPDATE events SET status = 'in_flight', attempts = ?, lease_until = ?, updated_at = ? WHERE event_id = ?",
        nextAttempts,
        leaseUntil,
        nowMs,
        row.event_id,
      );
      leased.push({
        event_id: row.event_id,
        app_slug: row.app_slug,
        event_key: row.event_key,
        agent_session_id: row.agent_session_id,
        issue_id: row.issue_id,
        kind: row.kind,
        attempts: nextAttempts,
        fence_epoch: modeCfg.fence_epoch,
        enqueued_fence_epoch: Number(row.fence_epoch || 0),
        lease_until: leaseUntil,
        created_at: row.created_at,
        payload: parsedPayload,
      });
    }
    return leased;
  }

  /** Re-lease expired `in_flight` rows and also pull due `queued` rows on hub reconnect. */
  collectEventsForHubConnect({ limit = 50, leaseMs = 900_000, maxAttempts = 5, nowMs = Date.now() } = {}) {
    // On reconnect, un-acked in_flight items that haven't hit maxAttempts become immediately eligible
    const unacked = this.sql
      .exec("SELECT event_id, attempts FROM events WHERE status = 'in_flight'")
      .toArray();
    for (const row of unacked) {
      const attempts = Number(row.attempts || 0);
      if (attempts >= maxAttempts) {
        this.sql.exec(
          "UPDATE events SET status = 'dead_letter', lease_until = NULL, last_error = COALESCE(last_error, 'max delivery attempts reached on reconnect'), updated_at = ? WHERE event_id = ?",
          nowMs,
          row.event_id,
        );
      } else {
        this.sql.exec(
          "UPDATE events SET status = 'queued', lease_until = NULL, next_attempt_at = ?, updated_at = ? WHERE event_id = ?",
          nowMs,
          nowMs,
          row.event_id,
        );
      }
    }
    return this.leaseDueEvents({ limit, leaseMs, nowMs });
  }

  ackEvent(eventId, nowMs = Date.now()) {
    const existing = this.sql
      .exec("SELECT event_id FROM events WHERE event_id = ?", eventId)
      .toArray();
    if (!existing.length) return { ok: false, found: false };
    this.sql.exec(
      "UPDATE events SET status = 'acked', lease_until = NULL, last_error = NULL, updated_at = ? WHERE event_id = ?",
      nowMs,
      eventId,
    );
    return { ok: true, found: true, status: "acked" };
  }

  failEvent(eventId, errorText = "", { maxAttempts = 5, nowMs = Date.now() } = {}) {
    const rows = this.sql
      .exec("SELECT event_id, attempts FROM events WHERE event_id = ?", eventId)
      .toArray();
    if (!rows.length) return { ok: false, found: false };
    const attempts = Number(rows[0].attempts || 0);
    const err = String(errorText || "hub processing failure").slice(0, 1000);
    if (attempts >= maxAttempts) {
      this.sql.exec(
        "UPDATE events SET status = 'dead_letter', lease_until = NULL, last_error = ?, updated_at = ? WHERE event_id = ?",
        err,
        nowMs,
        eventId,
      );
      return { ok: true, found: true, status: "dead_letter", attempts };
    }
    const backoffMs = Math.min(60_000, 1000 * 2 ** Math.min(attempts, 6));
    this.sql.exec(
      "UPDATE events SET status = 'queued', lease_until = NULL, next_attempt_at = ?, last_error = ?, updated_at = ? WHERE event_id = ?",
      nowMs + backoffMs,
      err,
      nowMs,
      eventId,
    );
    return { ok: true, found: true, status: "queued", attempts, retry_at: nowMs + backoffMs };
  }

  listDeadLetter(limit = 50) {
    return this.sql
      .exec(
        `SELECT event_id, app_slug, event_key, agent_session_id, issue_id, kind, attempts, last_error, created_at, updated_at
         FROM events WHERE status = 'dead_letter' ORDER BY updated_at DESC LIMIT ?`,
        limit,
      )
      .toArray();
  }

  replayDeadLetter({ eventId = null, nowMs = Date.now() } = {}) {
    if (eventId) {
      const rows = this.sql
        .exec("SELECT event_id FROM events WHERE event_id = ? AND status = 'dead_letter'", eventId)
        .toArray();
      if (!rows.length) return { replayed: 0 };
      this.sql.exec(
        "UPDATE events SET status = 'queued', attempts = 0, next_attempt_at = ?, lease_until = NULL, last_error = NULL, updated_at = ? WHERE event_id = ?",
        nowMs,
        nowMs,
        eventId,
      );
      return { replayed: 1 };
    }
    const rows = this.sql.exec("SELECT event_id FROM events WHERE status = 'dead_letter'").toArray();
    for (const r of rows) {
      this.sql.exec(
        "UPDATE events SET status = 'queued', attempts = 0, next_attempt_at = ?, lease_until = NULL, last_error = NULL, updated_at = ? WHERE event_id = ?",
        nowMs,
        nowMs,
        r.event_id,
      );
    }
    return { replayed: rows.length };
  }

  saveOAuthState({ state, appSlug, redirectUri, nowMs = Date.now() }) {
    this.sql.exec("DELETE FROM oauth_states WHERE expires_at <= ?", nowMs);
    this.sql.exec(
      "INSERT INTO oauth_states (state, app_slug, redirect_uri, expires_at) VALUES (?, ?, ?, ?)",
      state,
      appSlug,
      redirectUri,
      nowMs + OAUTH_STATE_TTL_MS,
    );
  }

  consumeOAuthState(state, appSlug, nowMs = Date.now()) {
    const rows = this.sql
      .exec("SELECT state, app_slug, redirect_uri, expires_at FROM oauth_states WHERE state = ?", state)
      .toArray();
    if (!rows.length) return null;
    this.sql.exec("DELETE FROM oauth_states WHERE state = ?", state);
    const row = rows[0];
    if (row.app_slug !== appSlug || Number(row.expires_at) <= nowMs) {
      return null;
    }
    return { redirectUri: row.redirect_uri };
  }

  saveOAuthToken({
    appSlug,
    accessToken,
    refreshToken = null,
    tokenType = "Bearer",
    scope = "",
    expiresInSec = 86400,
    viewerId = null,
    viewerName = null,
    organizationId = null,
    nowMs = Date.now(),
  }) {
    const expiresAt = nowMs + Math.max(60, Number(expiresInSec || 86400)) * 1000;
    this.sql.exec(
      `INSERT INTO oauth_tokens (
        app_slug, access_token, refresh_token, token_type, scope, expires_at,
        viewer_id, viewer_name, organization_id, auth_status, refresh_error, updated_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ok', NULL, ?)
      ON CONFLICT(app_slug) DO UPDATE SET
        access_token = excluded.access_token,
        refresh_token = COALESCE(excluded.refresh_token, oauth_tokens.refresh_token),
        token_type = excluded.token_type,
        scope = excluded.scope,
        expires_at = excluded.expires_at,
        viewer_id = COALESCE(excluded.viewer_id, oauth_tokens.viewer_id),
        viewer_name = COALESCE(excluded.viewer_name, oauth_tokens.viewer_name),
        organization_id = COALESCE(excluded.organization_id, oauth_tokens.organization_id),
        auth_status = 'ok',
        refresh_error = NULL,
        updated_at = excluded.updated_at`,
      appSlug,
      accessToken,
      refreshToken,
      tokenType,
      scope,
      expiresAt,
      viewerId,
      viewerName,
      organizationId,
      nowMs,
    );
    return { expiresAt };
  }

  markOAuthStatus(appSlug, authStatus, refreshError = null, nowMs = Date.now()) {
    this.sql.exec(
      "UPDATE oauth_tokens SET auth_status = ?, refresh_error = ?, updated_at = ? WHERE app_slug = ?",
      authStatus,
      refreshError ? String(refreshError).slice(0, 500) : null,
      nowMs,
      appSlug,
    );
  }

  getOAuthToken(appSlug) {
    const rows = this.sql
      .exec(
        "SELECT app_slug, access_token, refresh_token, token_type, scope, expires_at, viewer_id, viewer_name, organization_id, auth_status, refresh_error, updated_at FROM oauth_tokens WHERE app_slug = ?",
        appSlug,
      )
      .toArray();
    return rows.length ? rows[0] : null;
  }

  listAuthorizedApps() {
    return this.sql
      .exec(
        "SELECT app_slug, viewer_id, viewer_name, organization_id, expires_at, auth_status, refresh_error FROM oauth_tokens ORDER BY app_slug",
      )
      .toArray();
  }

  listTokensDueForRenewal(nowMs = Date.now()) {
    return this.sql
      .exec(
        "SELECT app_slug, access_token, refresh_token, expires_at, auth_status FROM oauth_tokens WHERE refresh_token IS NOT NULL AND auth_status != 'auth_revoked' AND expires_at <= ?",
        nowMs + OAUTH_PROACTIVE_RENEW_MS,
      )
      .toArray();
  }

  recordHubHeartbeat({ activeSessionCount = 0, nowMs = Date.now() } = {}) {
    this._setMeta("last_hub_heartbeat_at", nowMs);
    this._setMeta("active_session_count", Math.max(0, Number(activeSessionCount || 0)));
  }

  incrementCronChecks() {
    const next = this._getMetaInt("cron_checks_total", 0) + 1;
    this._setMeta("cron_checks_total", next);
    return next;
  }

  nextAlarmTimestamp({ includeQueued = false, nowMs = Date.now() } = {}) {
    const candidates = [];
    if (includeQueued) {
      const qRows = this.sql
        .exec("SELECT MIN(next_attempt_at) AS ts FROM events WHERE status = 'queued'")
        .toArray();
      if (qRows.length && qRows[0].ts != null) {
        candidates.push(Number(qRows[0].ts));
      }
    }
    const fRows = this.sql
      .exec("SELECT MIN(lease_until) AS ts FROM events WHERE status = 'in_flight' AND lease_until IS NOT NULL")
      .toArray();
    if (fRows.length && fRows[0].ts != null) {
      candidates.push(Number(fRows[0].ts));
    }
    const tRows = this.sql
      .exec(
        "SELECT MIN(expires_at) - ? AS ts FROM oauth_tokens WHERE refresh_token IS NOT NULL AND auth_status != 'auth_revoked'",
        OAUTH_PROACTIVE_RENEW_MS,
      )
      .toArray();
    if (tRows.length && tRows[0].ts != null) {
      const renewTs = Number(tRows[0].ts);
      // Never tight-loop on a transient refresh error whose renewal deadline is already in the past.
      candidates.push(renewTs <= nowMs ? nowMs + 300_000 : renewTs);
    }
    if (!candidates.length) return null;
    return Math.min(...candidates);
  }

  getStats({ hubConnected = false, nowMs = Date.now(), defaultMode = "legacy_mcp" } = {}) {
    const counts = { queued: 0, in_flight: 0, acked: 0, dead_letter: 0 };
    for (const row of this.sql
      .exec("SELECT status, COUNT(*) AS cnt FROM events GROUP BY status")
      .toArray()) {
      counts[row.status] = Number(row.cnt || 0);
    }
    const lastHb = this._getMetaInt("last_hub_heartbeat_at", 0);
    const apps = this.listAuthorizedApps().map((r) => {
      const exp = Number(r.expires_at);
      let status = String(r.auth_status || "ok");
      if (status !== "auth_revoked" && exp <= nowMs + OAUTH_REFRESH_BUFFER_MS) {
        status = "expiring";
      }
      return {
        app_slug: r.app_slug,
        viewer_id: r.viewer_id || null,
        viewer_name: r.viewer_name || null,
        expires_at: new Date(exp).toISOString(),
        auth_status: status,
        refresh_error: r.refresh_error || null,
      };
    });
    let overallAuthStatus = "unconfigured";
    if (apps.some((a) => a.auth_status === "auth_revoked")) {
      overallAuthStatus = "auth_revoked";
    } else if (apps.some((a) => a.auth_status === "expiring")) {
      overallAuthStatus = "expiring";
    } else if (apps.length > 0) {
      overallAuthStatus = "ok";
    }
    const modeCfg = this.getExecutionMode(defaultMode);
    return {
      queue_depth: counts.queued,
      in_flight_count: counts.in_flight,
      acked_count: counts.acked,
      dead_letter_count: counts.dead_letter,
      active_session_count: this._getMetaInt("active_session_count", 0),
      hub_connected: Boolean(hubConnected),
      last_hub_heartbeat_at: lastHb ? new Date(lastHb).toISOString() : null,
      cron_checks_total: this._getMetaInt("cron_checks_total", 0),
      auth_status: overallAuthStatus,
      execution_mode: modeCfg.execution_mode,
      canary_issues: modeCfg.canary_issues,
      canary_label: modeCfg.canary_label,
      fence_epoch: modeCfg.fence_epoch,
      authorized_apps: apps,
    };
  }
}

/**
 * Durable Object behavioral controller shared by `LinearAgentBridgeDO` and unit tests.
 */
export class LinearBridgeDOController {
  constructor(ctx, env, { fetchFn = fetch, nowFn = () => Date.now() } = {}) {
    this.ctx = ctx;
    this.env = env;
    this.fetchFn = fetchFn;
    this.nowFn = nowFn;
    this.store = new LinearBridgeStore(ctx.storage.sql);
    this._refreshLocks = new Map();
  }

  async init() {
    this.store.initSchema();
  }

  _leaseMs() {
    const v = Number(this.env?.HUB_LEASE_MS || 900_000);
    return Number.isFinite(v) && v >= 5000 ? v : 900_000;
  }

  _maxAttempts() {
    const v = Number(this.env?.MAX_DELIVERY_ATTEMPTS || 5);
    return Number.isFinite(v) && v >= 1 ? v : 5;
  }

  async _scheduleNextAlarm() {
    const now = this.nowFn();
    const hasSockets = this._getOpenSockets().length > 0;
    const modeCfg = this.getExecutionMode();
    const includeQueued = hasSockets && modeCfg.execution_mode !== "legacy_mcp";
    const nextTs = this.store.nextAlarmTimestamp({ includeQueued, nowMs: now });
    if (nextTs != null && typeof this.ctx.storage?.setAlarm === "function") {
      await this.ctx.storage.setAlarm(Math.max(now + 1000, nextTs));
    } else if (nextTs == null && typeof this.ctx.storage?.deleteAlarm === "function") {
      await this.ctx.storage.deleteAlarm();
    }
  }

  _getOpenSockets() {
    if (typeof this.ctx.getWebSockets === "function") {
      return this.ctx.getWebSockets("hub").filter((ws) => ws.readyState === 1 || ws.readyState === undefined);
    }
    return [];
  }

  _pushEventsToHubSockets(events) {
    if (!events.length) return 0;
    const sockets = this._getOpenSockets();
    if (!sockets.length) return 0;
    // Prefer the most recently connected hub socket, falling back on error.
    for (let i = sockets.length - 1; i >= 0; i -= 1) {
      const ws = sockets[i];
      let pushed = 0;
      try {
        for (const ev of events) {
          ws.send(JSON.stringify({ type: "event", event: ev }));
          pushed += 1;
        }
        return pushed;
      } catch (err) {
        jsonLog("error", "ws push failed", {
          error: err instanceof Error ? err.message : String(err),
        });
      }
    }
    return 0;
  }

  _defaultMode() {
    const raw = String(this.env?.DEFAULT_EXECUTION_MODE || "legacy_mcp").trim();
    return VALID_EXECUTION_MODES.has(raw) ? raw : "legacy_mcp";
  }

  getExecutionMode() {
    return this.store.getExecutionMode(this._defaultMode());
  }

  async setExecutionMode(cfg) {
    const updated = this.store.setExecutionMode(cfg);
    for (const ws of this._getOpenSockets()) {
      try {
        ws.send(JSON.stringify({ type: "mode_update", ...updated }));
      } catch {
        // Ignore stale socket send error during fanout.
      }
    }
    return updated;
  }

  async enqueueDurable(input) {
    const now = this.nowFn();
    const defaultMode = this._defaultMode();
    if (input.kind !== "cron_check") {
      const check = this.store.shouldAcceptWebhookForMode(input.payload, defaultMode);
      if (!check.accepted) {
        return {
          accepted: true,
          enqueued: false,
          deduplicated: false,
          skipped_mode: check.reason,
          fence_epoch: check.cfg.fence_epoch,
        };
      }
    }
    const modeCfg = this.store.getExecutionMode(defaultMode);
    const res = this.store.enqueueEvent({
      ...input,
      fenceEpoch: modeCfg.fence_epoch,
      nowMs: now,
    });
    await this._scheduleNextAlarm();
    return res;
  }

  async pushPendingEvents() {
    const now = this.nowFn();
    if (this._getOpenSockets().length > 0) {
      const leased = this.store.leaseDueEvents({
        limit: 10,
        leaseMs: this._leaseMs(),
        nowMs: now,
        defaultMode: this._defaultMode(),
      });
      this._pushEventsToHubSockets(leased);
    }
    await this._scheduleNextAlarm();
  }

  async enqueueAndPush(input) {
    const res = await this.enqueueDurable(input);
    if (res.enqueued && !res.deduplicated) {
      await this.pushPendingEvents();
    }
    return res;
  }

  async pullEvents(limit = 20) {
    const now = this.nowFn();
    this.store.reapExpiredInFlight(now, this._maxAttempts());
    this.store.recordHubHeartbeat({ nowMs: now });
    const events = this.store.leaseDueEvents({
      limit,
      leaseMs: this._leaseMs(),
      nowMs: now,
      defaultMode: this._defaultMode(),
    });
    await this._scheduleNextAlarm();
    return events;
  }

  async ackEvent(eventId) {
    return this.store.ackEvent(eventId, this.nowFn());
  }

  async failEvent(eventId, errorText = "") {
    const res = this.store.failEvent(eventId, errorText, {
      maxAttempts: this._maxAttempts(),
      nowMs: this.nowFn(),
    });
    await this._scheduleNextAlarm();
    return res;
  }

  async getDlq(limit = 50) {
    return this.store.listDeadLetter(limit);
  }

  async replayDlq(eventId = null) {
    const res = this.store.replayDeadLetter({ eventId, nowMs: this.nowFn() });
    if (res.replayed > 0 && this._getOpenSockets().length > 0) {
      const leased = this.store.leaseDueEvents({
        limit: 50,
        leaseMs: this._leaseMs(),
        nowMs: this.nowFn(),
      });
      this._pushEventsToHubSockets(leased);
    }
    await this._scheduleNextAlarm();
    return res;
  }

  async saveOAuthState(state, appSlug, redirectUri) {
    this.store.saveOAuthState({ state, appSlug, redirectUri, nowMs: this.nowFn() });
  }

  async consumeOAuthState(state, appSlug) {
    return this.store.consumeOAuthState(state, appSlug, this.nowFn());
  }

  async saveOAuthToken(params) {
    const saved = this.store.saveOAuthToken({ ...params, nowMs: this.nowFn() });
    await this._scheduleNextAlarm();
    return saved;
  }

  async getFreshOAuthToken(appSlug, { forceRefresh = false } = {}) {
    const row = this.store.getOAuthToken(appSlug);
    if (!row) return null;
    const now = this.nowFn();
    if (!forceRefresh && Number(row.expires_at) > now + OAUTH_REFRESH_BUFFER_MS) {
      return {
        app_slug: row.app_slug,
        access_token: row.access_token,
        expires_at: new Date(Number(row.expires_at)).toISOString(),
        viewer_id: row.viewer_id || null,
        auth_status: row.auth_status || "ok",
        refreshed: false,
      };
    }
    if (!row.refresh_token) {
      return {
        app_slug: row.app_slug,
        access_token: row.access_token,
        expires_at: new Date(Number(row.expires_at)).toISOString(),
        viewer_id: row.viewer_id || null,
        auth_status: Number(row.expires_at) <= now + OAUTH_REFRESH_BUFFER_MS ? "expiring" : row.auth_status || "ok",
        refreshed: false,
      };
    }

    if (!this._refreshLocks.has(appSlug)) {
      const promise = (async () => {
        const cfg = resolveAppConfig(appSlug, this.env);
        if (!cfg || !cfg.clientId || !cfg.clientSecret) {
          throw new Error(`Missing OAuth client credentials for ${appSlug}`);
        }
        try {
          const tok = await refreshLinearOAuthToken(this.fetchFn, {
            clientId: cfg.clientId,
            clientSecret: cfg.clientSecret,
            refreshToken: row.refresh_token,
          });
          const saved = this.store.saveOAuthToken({
            appSlug,
            accessToken: tok.access_token,
            refreshToken: tok.refresh_token || row.refresh_token,
            tokenType: tok.token_type || "Bearer",
            scope: Array.isArray(tok.scope) ? tok.scope.join(",") : String(tok.scope || row.scope || ""),
            expiresInSec: tok.expires_in || 86400,
            nowMs: this.nowFn(),
          });
          await this._scheduleNextAlarm();
          return {
            app_slug: appSlug,
            access_token: tok.access_token,
            expires_at: new Date(saved.expiresAt).toISOString(),
            viewer_id: row.viewer_id || null,
            auth_status: "ok",
            refreshed: true,
          };
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          const oauthErr = String(err?.oauthError || "");
          const isRevoked =
            err?.status === 400 ||
            err?.status === 401 ||
            /invalid_grant|revoked|unauthorized/i.test(`${oauthErr} ${msg}`);
          const nextStatus = isRevoked
            ? "auth_revoked"
            : Number(row.expires_at) <= this.nowFn() + OAUTH_REFRESH_BUFFER_MS
              ? "expiring"
              : row.auth_status || "ok";
          this.store.markOAuthStatus(appSlug, nextStatus, msg, this.nowFn());
          throw err;
        }
      })().finally(() => {
        this._refreshLocks.delete(appSlug);
      });
      this._refreshLocks.set(appSlug, promise);
    }
    return this._refreshLocks.get(appSlug);
  }

  async refreshExpiringOAuthTokens() {
    const now = this.nowFn();
    const due = this.store.listTokensDueForRenewal(now);
    const results = [];
    for (const row of due) {
      try {
        const res = await this.getFreshOAuthToken(row.app_slug, { forceRefresh: true });
        results.push({ app_slug: row.app_slug, ok: true, expires_at: res?.expires_at || null });
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        jsonLog("error", "proactive 24h oauth token renewal failed", {
          app_slug: row.app_slug,
          error: msg,
        });
        results.push({ app_slug: row.app_slug, ok: false, error: msg });
      }
    }
    return results;
  }

  async enqueueCronCheck(scheduledTimeMs) {
    const now = Number(scheduledTimeMs || this.nowFn());
    const bucket = Math.floor(now / 900_000);
    const total = this.store.incrementCronChecks();
    const res = await this.enqueueAndPush({
      appSlug: "ops",
      eventKey: `cron:${bucket}`,
      agentSessionId: null,
      issueId: null,
      kind: "cron_check",
      payload: {
        type: "CronCheck",
        bucket,
        scheduledTime: new Date(now).toISOString(),
      },
    });
    return { ...res, cron_checks_total: total };
  }

  async getHealth() {
    const now = this.nowFn();
    this.store.reapExpiredInFlight(now, this._maxAttempts());
    return this.store.getStats({
      hubConnected: this._getOpenSockets().length > 0,
      nowMs: now,
      defaultMode: this._defaultMode(),
    });
  }

  onHubSocketConnected(ws) {
    const now = this.nowFn();
    const defaultMode = this._defaultMode();
    const modeCfg = this.store.getExecutionMode(defaultMode);
    this.store.recordHubHeartbeat({ nowMs: now });
    const replay =
      modeCfg.execution_mode === "legacy_mcp"
        ? []
        : this.store.collectEventsForHubConnect({
            limit: 50,
            leaseMs: this._leaseMs(),
            maxAttempts: this._maxAttempts(),
            nowMs: now,
          }).filter(
            (ev) =>
              ev.kind === "cron_check" ||
              this.store.shouldAcceptWebhookForMode(ev.payload, defaultMode).accepted,
          );
    ws.send(
      JSON.stringify({
        type: "hello",
        server_time: new Date(now).toISOString(),
        replay_count: replay.length,
        ...modeCfg,
      }),
    );
    for (const ev of replay) {
      ws.send(JSON.stringify({ type: "event", event: ev }));
    }
  }

  async onHubWsMessage(ws, rawMessage) {
    let msg;
    try {
      const str = typeof rawMessage === "string" ? rawMessage : new TextDecoder().decode(rawMessage);
      msg = JSON.parse(str);
    } catch {
      return;
    }
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "ack" && msg.event_id) {
      await this.ackEvent(String(msg.event_id));
      ws.send(JSON.stringify({ type: "ack_ok", event_id: String(msg.event_id) }));
    } else if (msg.type === "fail" && msg.event_id) {
      const res = await this.failEvent(String(msg.event_id), String(msg.error || ""));
      ws.send(JSON.stringify({ type: "fail_ok", event_id: String(msg.event_id), status: res.status }));
    } else if (msg.type === "heartbeat") {
      this.store.recordHubHeartbeat({
        activeSessionCount: msg.active_sessions,
        nowMs: this.nowFn(),
      });
      ws.send(JSON.stringify({ type: "heartbeat_ok", ts: new Date(this.nowFn()).toISOString() }));
    }
  }

  async handleAlarm() {
    const now = this.nowFn();
    const { requeued, deadLettered } = this.store.reapExpiredInFlight(now, this._maxAttempts());
    await this.refreshExpiringOAuthTokens();
    if (this._getOpenSockets().length > 0) {
      const due = this.store.leaseDueEvents({
        limit: 50,
        leaseMs: this._leaseMs(),
        nowMs: now,
        defaultMode: this._defaultMode(),
      });
      this._pushEventsToHubSockets(due);
    }
    if (requeued || deadLettered) {
      jsonLog("info", "do alarm swept in-flight events", { requeued, dead_lettered: deadLettered });
    }
    await this._scheduleNextAlarm();
  }
}

export async function emitImmediateAckThought(fetchFn, doClient, appSlug, payload) {
  if (payload?.type !== "AgentSessionEvent") return;
  const sessionId = payload?.agentSession?.id;
  if (!sessionId) return;
  if (payload?.action === "stopped" || payload?.agentActivity?.signal === "stop") return;

  const bodyText =
    payload.action === "prompted"
      ? "Received follow-up prompt — resuming session on TestForge hub..."
      : "Acknowledged — routing to TestForge agent runner...";
  const vars = {
    input: {
      agentSessionId: sessionId,
      content: {
        type: "thought",
        body: bodyText,
      },
      ephemeral: true,
    },
  };

  try {
    let tok = await doClient.getFreshOAuthToken(appSlug);
    if (!tok?.access_token) {
      jsonLog("info", "skip immediate thought (app not oauth-authorized yet)", {
        app_slug: appSlug,
        session_id: sessionId,
      });
      return;
    }
    try {
      await callLinearGraphQL(fetchFn, tok.access_token, AGENT_ACTIVITY_CREATE_MUTATION, vars);
    } catch (err) {
      if (err?.status === 401) {
        tok = await doClient.getFreshOAuthToken(appSlug, { forceRefresh: true });
        if (!tok?.access_token) throw err;
        await callLinearGraphQL(fetchFn, tok.access_token, AGENT_ACTIVITY_CREATE_MUTATION, vars);
      } else {
        throw err;
      }
    }
    jsonLog("info", "emitted immediate linear ack thought", {
      app_slug: appSlug,
      session_id: sessionId,
    });
  } catch (err) {
    jsonLog("error", "failed emitting immediate linear ack thought", {
      app_slug: appSlug,
      session_id: sessionId,
      error: err instanceof Error ? err.message : String(err),
    });
  }
}

/**
 * Top-level Worker HTTP + cron router.
 */
export async function handleWorkerFetch(request, env, ctx, { doClient, fetchFn = fetch, nowFn = () => Date.now() }) {
  const url = new URL(request.url);
  const path = url.pathname;
  const method = request.method.toUpperCase();

  // 1. Minimal public readiness probe (no internal telemetry or app/mode leakage)
  if (method === "GET" && path === "/health") {
    return jsonResponse({ ok: true });
  }

  // 2. Webhook ingestion: POST /webhook/:appSlug
  const webhookMatch = /^\/webhook\/([a-z0-9_-]+)$/.exec(path);
  if (method === "POST" && webhookMatch) {
    const appSlug = webhookMatch[1];
    const cfg = resolveAppConfig(appSlug, env);
    if (!cfg) {
      return jsonResponse({ error: `Unknown Linear app slug: ${appSlug}` }, 404);
    }
    if (!cfg.webhookSecret) {
      return jsonResponse({ error: `Webhook secret not configured for ${appSlug}` }, 503);
    }

    const contentLength = Number(request.headers.get("content-length") || "0");
    if (contentLength > MAX_WEBHOOK_BYTES) {
      return jsonResponse({ error: "Payload exceeds 2 MiB limit" }, 413);
    }
    const rawBytes = new Uint8Array(await request.arrayBuffer());
    if (rawBytes.byteLength > MAX_WEBHOOK_BYTES) {
      return jsonResponse({ error: "Payload exceeds 2 MiB limit" }, 413);
    }

    const sig = request.headers.get("linear-signature");
    const sigOk = await verifyLinearSignature(sig, cfg.webhookSecret, rawBytes);
    if (!sigOk) {
      return jsonResponse({ error: "Invalid Linear-Signature" }, 401);
    }

    let payload;
    try {
      payload = JSON.parse(new TextDecoder().decode(rawBytes));
    } catch {
      return jsonResponse({ error: "Invalid JSON payload" }, 400);
    }

    const maxAgeMs = Number(env?.WEBHOOK_MAX_AGE_MS || 60_000);
    const tsCheck = validateWebhookTimestamp(payload, nowFn(), maxAgeMs);
    if (!tsCheck.ok) {
      return jsonResponse({ error: tsCheck.error }, 401);
    }

    const eventKey = await computeWebhookEventKey(payload, rawBytes);
    const sessionId = payload?.agentSession?.id ? String(payload.agentSession.id) : null;
    const issueId =
      payload?.agentSession?.issue?.identifier ||
      payload?.agentSession?.issue?.id ||
      payload?.agentSession?.issueId ||
      null;
    const kind = classifyLinearWebhookKind(payload);

    // Commit durably to Durable Object SQLite BEFORE returning HTTP 200 (zero loss window).
    let queued;
    try {
      queued = await doClient.enqueueDurable({
        appSlug,
        eventKey,
        agentSessionId: sessionId,
        issueId,
        kind,
        payload,
      });
    } catch (err) {
      jsonLog("error", "durable enqueue failed", {
        app_slug: appSlug,
        event_key: eventKey,
        error: err instanceof Error ? err.message : String(err),
      });
      return jsonResponse({ error: "Durable enqueue failed" }, 503);
    }

    if (queued?.enqueued && !queued?.deduplicated) {
      ctx.waitUntil(
        (async () => {
          await doClient.pushPendingEvents();
          await emitImmediateAckThought(fetchFn, doClient, appSlug, payload);
        })(),
      );
    }

    return jsonResponse({
      ok: true,
      accepted: true,
      app_slug: appSlug,
      event_key: eventKey,
      event_id: queued?.event_id || null,
      deduplicated: Boolean(queued?.deduplicated),
      enqueued: Boolean(queued?.enqueued),
      skipped_mode: queued?.skipped_mode || null,
      fence_epoch: Number(queued?.fence_epoch || 0),
      kind,
    });
  }

  // 3. OAuth install: GET /oauth/install/:appSlug
  const installMatch = /^\/oauth\/install\/([a-z0-9_-]+)$/.exec(path);
  if (method === "GET" && installMatch) {
    const appSlug = installMatch[1];
    const cfg = resolveAppConfig(appSlug, env);
    if (!cfg) return jsonResponse({ error: `Unknown app slug: ${appSlug}` }, 404);
    if (!cfg.clientId) return jsonResponse({ error: `OAuth client_id missing for ${appSlug}` }, 503);
    const state = bytesToHex(crypto.getRandomValues(new Uint8Array(16)));
    const redirectUri = `${url.origin}/oauth/callback/${appSlug}`;
    await doClient.saveOAuthState(state, appSlug, redirectUri);
    const authUrl = buildLinearAuthorizeUrl({
      clientId: cfg.clientId,
      redirectUri,
      state,
      scopes: env?.LINEAR_OAUTH_SCOPES || DEFAULT_OAUTH_SCOPES,
    });
    return Response.redirect(authUrl, 302);
  }

  // 4. OAuth callback: GET /oauth/callback/:appSlug
  const callbackMatch = /^\/oauth\/callback\/([a-z0-9_-]+)$/.exec(path);
  if (method === "GET" && callbackMatch) {
    const appSlug = callbackMatch[1];
    const cfg = resolveAppConfig(appSlug, env);
    if (!cfg) return jsonResponse({ error: `Unknown app slug: ${appSlug}` }, 404);
    if (!cfg.clientId || !cfg.clientSecret) {
      return jsonResponse({ error: `OAuth client credentials missing for ${appSlug}` }, 503);
    }
    const errParam = url.searchParams.get("error");
    if (errParam) {
      return jsonResponse({ error: errParam, description: url.searchParams.get("error_description") }, 400);
    }
    const code = url.searchParams.get("code") || "";
    const state = url.searchParams.get("state") || "";
    if (!code || !state) {
      return jsonResponse({ error: "Missing OAuth code or state" }, 400);
    }
    const stateInfo = await doClient.consumeOAuthState(state, appSlug);
    if (!stateInfo) {
      return jsonResponse({ error: "Invalid or expired OAuth state" }, 400);
    }
    const tok = await exchangeLinearOAuthCode(fetchFn, {
      clientId: cfg.clientId,
      clientSecret: cfg.clientSecret,
      code,
      redirectUri: stateInfo.redirectUri,
    });
    let viewer = null;
    let organization = null;
    try {
      const gql = await callLinearGraphQL(fetchFn, tok.access_token, VIEWER_QUERY);
      viewer = gql?.viewer || null;
      organization = gql?.organization || null;
    } catch (err) {
      jsonLog("error", "viewer lookup after oauth callback failed", {
        app_slug: appSlug,
        error: err instanceof Error ? err.message : String(err),
      });
    }
    const saved = await doClient.saveOAuthToken({
      appSlug,
      accessToken: tok.access_token,
      refreshToken: tok.refresh_token || null,
      tokenType: tok.token_type || "Bearer",
      scope: Array.isArray(tok.scope) ? tok.scope.join(",") : String(tok.scope || ""),
      expiresInSec: tok.expires_in || 86400,
      viewerId: viewer?.id || null,
      viewerName: viewer?.displayName || viewer?.name || null,
      organizationId: organization?.id || null,
    });
    return jsonResponse({
      ok: true,
      installed: true,
      app_slug: appSlug,
      actor: "app",
      viewer: viewer ? { id: viewer.id, name: viewer.displayName || viewer.name } : null,
      organization: organization ? { id: organization.id, name: organization.name, urlKey: organization.urlKey } : null,
      expires_at: new Date(saved.expiresAt).toISOString(),
    });
  }

  // 5. Authenticated Hub Bridge endpoints (HUB_BRIDGE_TOKEN required)
  if (path.startsWith("/hub/")) {
    const auth = await verifyHubBearerAuth(request, env);
    if (!auth.ok) {
      return jsonResponse({ error: auth.error }, auth.status);
    }

    if (method === "GET" && path === "/hub/health") {
      const stats = await doClient.getHealth();
      const allowed = getAllowedApps(env);
      const appsConfigured = allowed.filter((slug) => {
        const cfg = resolveAppConfig(slug, env);
        return Boolean(cfg && cfg.clientId && cfg.clientSecret && cfg.webhookSecret);
      });
      return jsonResponse({
        ok: true,
        worker: "herb-linear-agents",
        compatibility_date: "2026-12-03",
        allowed_apps: allowed,
        apps_configured: appsConfigured,
        ...stats,
      });
    }
    if (method === "GET" && path === "/hub/stream") {
      return doClient.upgradeHubStream(request);
    }
    if (method === "GET" && path === "/hub/mode") {
      const modeCfg = await doClient.getExecutionMode();
      return jsonResponse({ ok: true, ...modeCfg });
    }
    if (method === "POST" && path === "/hub/mode") {
      const body = await request.json().catch(() => null);
      if (!body || typeof body !== "object") return jsonResponse({ error: "Invalid JSON body" }, 400);
      try {
        const updated = await doClient.setExecutionMode({
          mode: body.execution_mode ?? body.mode,
          canaryIssues: body.canary_issues,
          canaryLabel: body.canary_label,
        });
        return jsonResponse({ ok: true, ...updated });
      } catch (err) {
        return jsonResponse({ error: err instanceof Error ? err.message : String(err) }, 400);
      }
    }
    if (method === "GET" && path === "/hub/pull") {
      const limit = Math.min(100, Math.max(1, Number(url.searchParams.get("limit") || 20)));
      const [events, modeCfg] = await Promise.all([
        doClient.pullEvents(limit),
        doClient.getExecutionMode(),
      ]);
      return jsonResponse({ ok: true, events, ...modeCfg });
    }
    if (method === "POST" && path === "/hub/ack") {
      const body = await request.json().catch(() => null);
      if (!body?.event_id) return jsonResponse({ error: "Missing event_id" }, 400);
      const res = await doClient.ackEvent(String(body.event_id));
      return jsonResponse(res, res.found ? 200 : 404);
    }
    if (method === "POST" && path === "/hub/nack") {
      const body = await request.json().catch(() => null);
      if (!body?.event_id) return jsonResponse({ error: "Missing event_id" }, 400);
      const res = await doClient.failEvent(String(body.event_id), String(body.error || ""));
      return jsonResponse(res, res.found ? 200 : 404);
    }
    if (method === "GET" && path === "/hub/dlq") {
      const limit = Math.min(100, Math.max(1, Number(url.searchParams.get("limit") || 50)));
      const events = await doClient.getDlq(limit);
      return jsonResponse({ ok: true, dead_letter: events });
    }
    if (method === "POST" && path === "/hub/dlq/replay") {
      const body = await request.json().catch(() => ({}));
      const res = await doClient.replayDlq(body?.event_id ? String(body.event_id) : null);
      return jsonResponse({ ok: true, ...res });
    }
    const tokenMatch = /^\/hub\/token\/([a-z0-9_-]+)$/.exec(path);
    if (method === "POST" && tokenMatch) {
      const appSlug = tokenMatch[1];
      if (!getAllowedApps(env).includes(appSlug)) {
        return jsonResponse({ error: `Unknown app slug: ${appSlug}` }, 404);
      }
      const body = await request.json().catch(() => ({}));
      const forceRefresh = url.searchParams.get("force") === "1" || Boolean(body?.force_refresh);
      try {
        const tok = await doClient.getFreshOAuthToken(appSlug, { forceRefresh });
        if (!tok) {
          return jsonResponse({ error: `App ${appSlug} is not authorized yet` }, 404);
        }
        return jsonResponse({ ok: true, ...tok });
      } catch (err) {
        return jsonResponse(
          { error: err instanceof Error ? err.message : String(err), auth_status: "auth_revoked" },
          502,
        );
      }
    }
  }

  return jsonResponse({ error: "Not found" }, 404);
}
