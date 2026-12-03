import assert from "node:assert/strict";
import { webcrypto } from "node:crypto";
import test from "node:test";
import {
  LinearBridgeDOController,
  buildLinearAuthorizeUrl,
  classifyLinearWebhookKind,
  handleWorkerFetch,
  signLinearBodyHex,
  verifyLinearSignature,
} from "./src/bridge_core.js";

if (!globalThis.crypto) {
  globalThis.crypto = webcrypto;
}

/** Minimal SQLite cursor emulator matching Cloudflare DO `ctx.storage.sql.exec()` contract. */
class MockSqlStorage {
  constructor() {
    this.events = new Map();
    this.oauthStates = new Map();
    this.oauthTokens = new Map();
    this.meta = new Map();
  }

  exec(query, ...params) {
    const q = query.replace(/\s+/g, " ").trim();
    const wrap = (rows) => ({ toArray: () => rows });

    if (q.startsWith("CREATE TABLE") || q.includes("CREATE INDEX") || q.startsWith("ALTER TABLE")) {
      return wrap([]);
    }
    if (q.startsWith("SELECT value FROM bridge_meta")) {
      const val = this.meta.get(params[0]);
      return wrap(val !== undefined ? [{ value: val }] : []);
    }
    if (q.startsWith("INSERT INTO bridge_meta")) {
      this.meta.set(params[0], params[1]);
      return wrap([]);
    }
    if (q.startsWith("SELECT event_id, status FROM events WHERE app_slug = ? AND event_key = ?")) {
      for (const row of this.events.values()) {
        if (row.app_slug === params[0] && row.event_key === params[1]) {
          return wrap([{ event_id: row.event_id, status: row.status }]);
        }
      }
      return wrap([]);
    }
    if (q.startsWith("INSERT INTO events")) {
      const [event_id, app_slug, event_key, agent_session_id, issue_id, kind, payload_json, next_attempt_at, fence_epoch, created_at, updated_at] = params;
      for (const row of this.events.values()) {
        if (row.app_slug === app_slug && row.event_key === event_key) {
          throw new Error("UNIQUE constraint failed: events.app_slug, events.event_key");
        }
      }
      this.events.set(event_id, {
        event_id,
        app_slug,
        event_key,
        agent_session_id,
        issue_id,
        kind,
        payload_json,
        status: "queued",
        attempts: 0,
        next_attempt_at,
        lease_until: null,
        last_error: null,
        fence_epoch,
        created_at,
        updated_at,
      });
      return wrap([]);
    }
    if (q.startsWith("SELECT event_id, attempts FROM events WHERE status = 'in_flight' AND lease_until IS NOT NULL AND lease_until <= ?")) {
      const now = params[0];
      const rows = [...this.events.values()]
        .filter((r) => r.status === "in_flight" && r.lease_until !== null && r.lease_until <= now)
        .map((r) => ({ event_id: r.event_id, attempts: r.attempts }));
      return wrap(rows);
    }
    if (q.startsWith("SELECT event_id, attempts FROM events WHERE status = 'in_flight'")) {
      const rows = [...this.events.values()]
        .filter((r) => r.status === "in_flight")
        .map((r) => ({ event_id: r.event_id, attempts: r.attempts }));
      return wrap(rows);
    }
    if (q.startsWith("UPDATE events SET status = 'dead_letter', lease_until = NULL, last_error = COALESCE")) {
      const [updated_at, event_id] = params;
      const r = this.events.get(event_id);
      if (r) {
        r.status = "dead_letter";
        r.lease_until = null;
        r.last_error = r.last_error || "delivery lease expired (max attempts reached)";
        r.updated_at = updated_at;
      }
      return wrap([]);
    }
    if (q.startsWith("UPDATE events SET status = 'dead_letter', lease_until = NULL, last_error = ?")) {
      const [last_error, updated_at, event_id] = params;
      const r = this.events.get(event_id);
      if (r) {
        r.status = "dead_letter";
        r.lease_until = null;
        r.last_error = last_error;
        r.updated_at = updated_at;
      }
      return wrap([]);
    }
    if (q.startsWith("UPDATE events SET status = 'queued', lease_until = NULL, next_attempt_at = ?, last_error = ?")) {
      const [next_attempt_at, last_error, updated_at, event_id] = params;
      const r = this.events.get(event_id);
      if (r) {
        r.status = "queued";
        r.lease_until = null;
        r.next_attempt_at = next_attempt_at;
        r.last_error = last_error;
        r.updated_at = updated_at;
      }
      return wrap([]);
    }
    if (q.startsWith("UPDATE events SET status = 'queued', lease_until = NULL, next_attempt_at = ?, updated_at = ?")) {
      const [next_attempt_at, updated_at, event_id] = params;
      const r = this.events.get(event_id);
      if (r) {
        r.status = "queued";
        r.lease_until = null;
        r.next_attempt_at = next_attempt_at;
        r.updated_at = updated_at;
      }
      return wrap([]);
    }
    if (q.startsWith("SELECT event_id, app_slug, event_key, agent_session_id, issue_id, kind, payload_json, attempts, fence_epoch, created_at FROM events")) {
      const [now, limit] = params;
      const rows = [...this.events.values()]
        .filter((r) => r.status === "queued" && r.next_attempt_at <= now)
        .sort((a, b) => a.created_at - b.created_at)
        .slice(0, limit);
      return wrap(rows);
    }
    if (q.startsWith("UPDATE events SET status = 'in_flight'")) {
      const [attempts, lease_until, updated_at, event_id] = params;
      const r = this.events.get(event_id);
      if (r) {
        r.status = "in_flight";
        r.attempts = attempts;
        r.lease_until = lease_until;
        r.updated_at = updated_at;
      }
      return wrap([]);
    }
    if (q.startsWith("SELECT event_id FROM events WHERE event_id = ? AND status = 'dead_letter'")) {
      const r = this.events.get(params[0]);
      return wrap(r && r.status === "dead_letter" ? [{ event_id: r.event_id }] : []);
    }
    if (q.startsWith("SELECT event_id FROM events WHERE status = 'dead_letter'")) {
      return wrap([...this.events.values()].filter((r) => r.status === "dead_letter").map((r) => ({ event_id: r.event_id })));
    }
    if (q.startsWith("SELECT event_id FROM events WHERE event_id = ?")) {
      const r = this.events.get(params[0]);
      return wrap(r ? [{ event_id: r.event_id }] : []);
    }
    if (q.startsWith("SELECT event_id, attempts FROM events WHERE event_id = ?")) {
      const r = this.events.get(params[0]);
      return wrap(r ? [{ event_id: r.event_id, attempts: r.attempts }] : []);
    }
    if (q.startsWith("UPDATE events SET status = 'acked'")) {
      const [updated_at, event_id] = params;
      const r = this.events.get(event_id);
      if (r) {
        r.status = "acked";
        r.lease_until = null;
        r.last_error = null;
        r.updated_at = updated_at;
      }
      return wrap([]);
    }
    if (q.includes("FROM events WHERE status = 'dead_letter' ORDER BY")) {
      return wrap([...this.events.values()].filter((r) => r.status === "dead_letter").slice(0, params[0]));
    }
    if (q.startsWith("UPDATE events SET status = 'queued', attempts = 0")) {
      const [next_attempt_at, updated_at, event_id] = params;
      const r = this.events.get(event_id);
      if (r) {
        r.status = "queued";
        r.attempts = 0;
        r.next_attempt_at = next_attempt_at;
        r.lease_until = null;
        r.last_error = null;
        r.updated_at = updated_at;
      }
      return wrap([]);
    }
    if (q.startsWith("DELETE FROM oauth_states")) {
      const now = params[0];
      for (const [k, v] of this.oauthStates.entries()) {
        if (v.expires_at <= now) this.oauthStates.delete(k);
      }
      return wrap([]);
    }
    if (q.startsWith("INSERT INTO oauth_states")) {
      const [state, app_slug, redirect_uri, expires_at] = params;
      this.oauthStates.set(state, { state, app_slug, redirect_uri, expires_at });
      return wrap([]);
    }
    if (q.startsWith("SELECT state, app_slug, redirect_uri, expires_at FROM oauth_states")) {
      const row = this.oauthStates.get(params[0]);
      return wrap(row ? [row] : []);
    }
    if (q.startsWith("DELETE FROM oauth_states WHERE state = ?")) {
      this.oauthStates.delete(params[0]);
      return wrap([]);
    }
    if (q.startsWith("INSERT INTO oauth_tokens")) {
      const [app_slug, access_token, refresh_token, token_type, scope, expires_at, viewer_id, viewer_name, organization_id, updated_at] = params;
      const prev = this.oauthTokens.get(app_slug);
      this.oauthTokens.set(app_slug, {
        app_slug,
        access_token,
        refresh_token: refresh_token || prev?.refresh_token || null,
        token_type,
        scope,
        expires_at,
        viewer_id: viewer_id || prev?.viewer_id || null,
        viewer_name: viewer_name || prev?.viewer_name || null,
        organization_id: organization_id || prev?.organization_id || null,
        auth_status: "ok",
        refresh_error: null,
        updated_at,
      });
      return wrap([]);
    }
    if (q.startsWith("UPDATE oauth_tokens SET auth_status = ?")) {
      const [auth_status, refresh_error, updated_at, app_slug] = params;
      const row = this.oauthTokens.get(app_slug);
      if (row) {
        row.auth_status = auth_status;
        row.refresh_error = refresh_error;
        row.updated_at = updated_at;
      }
      return wrap([]);
    }
    if (q.startsWith("SELECT app_slug, access_token, refresh_token, expires_at, auth_status FROM oauth_tokens")) {
      const cutoff = params[0];
      return wrap(
        [...this.oauthTokens.values()].filter(
          (r) => r.refresh_token && r.auth_status !== "auth_revoked" && r.expires_at <= cutoff,
        ),
      );
    }
    if (q.startsWith("SELECT app_slug, access_token")) {
      const row = this.oauthTokens.get(params[0]);
      return wrap(row ? [row] : []);
    }
    if (q.startsWith("SELECT app_slug, viewer_id, viewer_name")) {
      return wrap([...this.oauthTokens.values()]);
    }
    if (q.startsWith("SELECT MIN(next_attempt_at) AS ts FROM events")) {
      let min = null;
      for (const r of this.events.values()) {
        if (r.status === "queued" && (min === null || r.next_attempt_at < min)) min = r.next_attempt_at;
      }
      return wrap([{ ts: min }]);
    }
    if (q.startsWith("SELECT MIN(lease_until) AS ts FROM events")) {
      let min = null;
      for (const r of this.events.values()) {
        if (r.status === "in_flight" && r.lease_until !== null && (min === null || r.lease_until < min)) min = r.lease_until;
      }
      return wrap([{ ts: min }]);
    }
    if (q.startsWith("SELECT MIN(expires_at) - ? AS ts FROM oauth_tokens")) {
      const renewBeforeMs = params[0] || 0;
      let min = null;
      for (const t of this.oauthTokens.values()) {
        if (t.refresh_token && t.auth_status !== "auth_revoked") {
          const ts = t.expires_at - renewBeforeMs;
          if (min === null || ts < min) min = ts;
        }
      }
      return wrap([{ ts: min }]);
    }
    if (q.startsWith("SELECT status, COUNT(*) AS cnt FROM events")) {
      const counts = new Map();
      for (const r of this.events.values()) {
        counts.set(r.status, (counts.get(r.status) || 0) + 1);
      }
      return wrap([...counts.entries()].map(([status, cnt]) => ({ status, cnt })));
    }
    throw new Error(`Unhandled MockSqlStorage query: ${q}`);
  }
}

function makeHarness({ now = 1_700_000_000_000, fetchFn } = {}) {
  let clock = now;
  const sql = new MockSqlStorage();
  const sockets = [];
  const alarms = [];
  const env = {
    LINEAR_ALLOWED_APPS: "chief,science,ops,gtm",
    LINEAR_OAUTH_SCOPES: "read,write,app:assignable,app:mentionable",
    HUB_BRIDGE_TOKEN: "hub-secret-token-xyz",
    HUB_LEASE_MS: "30000",
    MAX_DELIVERY_ATTEMPTS: "3",
    WEBHOOK_MAX_AGE_MS: "60000",
    LINEAR_APP_SECRETS_JSON: JSON.stringify({
      chief: { clientId: "cid-chief", clientSecret: "csec-chief", webhookSecret: "whsec-chief" },
      ops: { clientId: "cid-ops", clientSecret: "csec-ops", webhookSecret: "whsec-ops" },
    }),
  };
  const doCtx = {
    storage: {
      sql,
      setAlarm: async (ts) => alarms.push(ts),
    },
    getWebSockets: () => sockets,
  };
  const doCtrl = new LinearBridgeDOController(doCtx, env, {
    fetchFn: fetchFn || (async () => new Response("{}", { status: 200 })),
    nowFn: () => clock,
  });

  return {
    env,
    sql,
    sockets,
    alarms,
    doCtrl,
    advanceTime: (ms) => {
      clock += ms;
    },
    now: () => clock,
    async init() {
      await doCtrl.init();
    },
    async callWorker(request, doOverrides = {}) {
      const pending = [];
      const ctx = { waitUntil: (p) => pending.push(p) };
      const doClient = {
        enqueueDurable: (i) => doCtrl.enqueueDurable(i),
        pushPendingEvents: () => doCtrl.pushPendingEvents(),
        enqueueAndPush: (i) => doCtrl.enqueueAndPush(i),
        pullEvents: (l) => doCtrl.pullEvents(l),
        ackEvent: (id) => doCtrl.ackEvent(id),
        failEvent: (id, e) => doCtrl.failEvent(id, e),
        getDlq: (l) => doCtrl.getDlq(l),
        replayDlq: (id) => doCtrl.replayDlq(id),
        getExecutionMode: () => doCtrl.getExecutionMode(),
        setExecutionMode: (c) => doCtrl.setExecutionMode(c),
        saveOAuthState: (s, a, r) => doCtrl.saveOAuthState(s, a, r),
        consumeOAuthState: (s, a) => doCtrl.consumeOAuthState(s, a),
        saveOAuthToken: (p) => doCtrl.saveOAuthToken(p),
        getFreshOAuthToken: (a, o) => doCtrl.getFreshOAuthToken(a, o),
        getHealth: () => doCtrl.getHealth(),
        upgradeHubStream: () => new Response("ws-upgraded", { status: 101 }),
        ...doOverrides,
      };
      const resp = await handleWorkerFetch(request, env, ctx, {
        doClient,
        fetchFn: doCtrl.fetchFn,
        nowFn: () => clock,
      });
      await Promise.all(pending);
      return resp;
    },
  };
}

test("verifyLinearSignature enforces HMAC-SHA256 hex digest", async () => {
  const bytes = new TextEncoder().encode('{"hello":"world"}');
  const sig = await signLinearBodyHex("secret-1", bytes);
  assert.equal(await verifyLinearSignature(sig, "secret-1", bytes), true);
  assert.equal(await verifyLinearSignature(sig, "wrong-secret", bytes), false);
  assert.equal(await verifyLinearSignature("deadbeef", "secret-1", bytes), false);
});

test("POST /webhook/:appSlug rejects bad sig / stale timestamp and acks valid event with <1s Linear thought + dedup", async () => {
  const gqlCalls = [];
  const h = makeHarness({
    fetchFn: async (url, init) => {
      gqlCalls.push({ url, headers: init.headers, body: JSON.parse(init.body) });
      return new Response(
        JSON.stringify({ data: { agentActivityCreate: { success: true, agentActivity: { id: "act-1" } } } }),
        { status: 200 },
      );
    },
  });
  await h.init();
  await h.doCtrl.setExecutionMode({ mode: "native_full" });
  await h.doCtrl.saveOAuthToken({
    appSlug: "chief",
    accessToken: "app-token-chief",
    refreshToken: "ref-chief",
    expiresInSec: 3600,
    viewerId: "viewer-chief",
  });

  const payload = {
    type: "AgentSessionEvent",
    action: "created",
    webhookId: "wh-unique-1",
    webhookTimestamp: h.now(),
    agentSession: {
      id: "sess-100",
      issue: { id: "issue-uuid-1", identifier: "HER-31" },
    },
    promptContext: "Investigate CI",
  };
  const raw = JSON.stringify(payload);
  const rawBytes = new TextEncoder().encode(raw);
  const sig = await signLinearBodyHex("whsec-chief", rawBytes);

  // Invalid signature -> 401
  const badSigResp = await h.callWorker(
    new Request("https://linear-agents.ericlewis.ai/webhook/chief", {
      method: "POST",
      headers: { "linear-signature": "00".repeat(32) },
      body: raw,
    }),
  );
  assert.equal(badSigResp.status, 401);

  // Stale timestamp (> 60s) -> 401
  const stalePayload = { ...payload, webhookTimestamp: h.now() - 120_000 };
  const staleRaw = JSON.stringify(stalePayload);
  const staleSig = await signLinearBodyHex("whsec-chief", new TextEncoder().encode(staleRaw));
  const staleResp = await h.callWorker(
    new Request("https://linear-agents.ericlewis.ai/webhook/chief", {
      method: "POST",
      headers: { "linear-signature": staleSig },
      body: staleRaw,
    }),
  );
  assert.equal(staleResp.status, 401);

  // Valid webhook -> 200 + immediate ephemeral thought + 1 queued item
  const okResp = await h.callWorker(
    new Request("https://linear-agents.ericlewis.ai/webhook/chief", {
      method: "POST",
      headers: { "linear-signature": sig },
      body: raw,
    }),
  );
  assert.equal(okResp.status, 200);
  const okJson = await okResp.json();
  assert.equal(okJson.event_key, "wh:wh-unique-1");
  assert.equal(gqlCalls.length, 1);
  assert.equal(gqlCalls[0].headers.authorization, "Bearer app-token-chief");
  assert.equal(gqlCalls[0].body.variables.input.agentSessionId, "sess-100");
  assert.equal(gqlCalls[0].body.variables.input.content.type, "thought");
  assert.equal(gqlCalls[0].body.variables.input.ephemeral, true);

  // Duplicate webhookId -> deduplicated (no duplicate thought, queue depth stays 1)
  const dupResp = await h.callWorker(
    new Request("https://linear-agents.ericlewis.ai/webhook/chief", {
      method: "POST",
      headers: { "linear-signature": sig },
      body: raw,
    }),
  );
  assert.equal(dupResp.status, 200);
  assert.equal(gqlCalls.length, 1);

  const publicHealthResp = await h.callWorker(new Request("https://linear-agents.ericlewis.ai/health"));
  assert.deepEqual(await publicHealthResp.json(), { ok: true });

  const healthResp = await h.callWorker(
    new Request("https://linear-agents.ericlewis.ai/hub/health", {
      headers: { authorization: "Bearer hub-secret-token-xyz" },
    }),
  );
  assert.equal(healthResp.status, 200);
  const health = await healthResp.json();
  assert.equal(health.queue_depth, 1);
  assert.deepEqual(health.apps_configured, ["chief", "ops"]);
});

test("OAuth install builds actor=app authorize URL, callback exchanges & persists token, and hub auto-refreshes", async () => {
  const fetchCalls = [];
  const h = makeHarness({
    fetchFn: async (url, init) => {
      fetchCalls.push({ url, body: init.body });
      if (url.includes("/oauth/token")) {
        if (String(init.body).includes("grant_type=authorization_code")) {
          return new Response(
            JSON.stringify({
              access_token: "initial-app-tok",
              refresh_token: "initial-refresh-tok",
              token_type: "Bearer",
              expires_in: 120,
              scope: "read write app:assignable app:mentionable",
            }),
            { status: 200 },
          );
        }
        return new Response(
          JSON.stringify({
            access_token: "refreshed-app-tok",
            refresh_token: "rotated-refresh-tok",
            token_type: "Bearer",
            expires_in: 7200,
          }),
          { status: 200 },
        );
      }
      return new Response(
        JSON.stringify({
          data: {
            viewer: { id: "app-usr-1", displayName: "Herb Chief", name: "Herb Chief" },
            organization: { id: "org-1", name: "Herbicide", urlKey: "herbicide" },
          },
        }),
        { status: 200 },
      );
    },
  });
  await h.init();

  const url = buildLinearAuthorizeUrl({
    clientId: "cid-chief",
    redirectUri: "https://linear-agents.ericlewis.ai/oauth/callback/chief",
    state: "st1",
  });
  assert.ok(url.includes("actor=app"));
  assert.ok(url.includes("app%3Aassignable"));
  assert.ok(url.includes("app%3Amentionable"));

  const installResp = await h.callWorker(
    new Request("https://linear-agents.ericlewis.ai/oauth/install/chief"),
  );
  assert.equal(installResp.status, 302);
  const loc = new URL(installResp.headers.get("location"));
  assert.equal(loc.searchParams.get("actor"), "app");
  const state = loc.searchParams.get("state");
  assert.ok(state);

  const cbResp = await h.callWorker(
    new Request(`https://linear-agents.ericlewis.ai/oauth/callback/chief?code=code-123&state=${state}`),
  );
  assert.equal(cbResp.status, 200);
  const cbJson = await cbResp.json();
  assert.equal(cbJson.installed, true);
  assert.equal(cbJson.viewer.id, "app-usr-1");

  // Unauthenticated /hub/token fails 401
  const unauthTok = await h.callWorker(
    new Request("https://linear-agents.ericlewis.ai/hub/token/chief", { method: "POST" }),
  );
  assert.equal(unauthTok.status, 401);

  // Authenticated /hub/token triggers automatic refresh when expires_in < 5m buffer
  const tokResp = await h.callWorker(
    new Request("https://linear-agents.ericlewis.ai/hub/token/chief", {
      method: "POST",
      headers: { authorization: "Bearer hub-secret-token-xyz" },
    }),
  );
  assert.equal(tokResp.status, 200);
  const tokJson = await tokResp.json();
  assert.equal(tokJson.access_token, "refreshed-app-tok");
  assert.equal(tokJson.refreshed, true);
});

test("DO replay, exponential backoff, max attempts dead-letter queue, and WS reconnect replay", async () => {
  const sentFrames = [];
  const fakeWs = { readyState: 1, send: (m) => sentFrames.push(JSON.parse(m)) };
  const h = makeHarness();
  await h.init();
  await h.doCtrl.setExecutionMode({ mode: "native_full" });

  const enq = await h.doCtrl.enqueueAndPush({
    appSlug: "ops",
    eventKey: "wh:evt-dlq-1",
    agentSessionId: "sess-dlq",
    issueId: "HER-31",
    kind: "session_created",
    payload: { type: "AgentSessionEvent", action: "created" },
  });
  assert.equal(enq.deduplicated, false);

  // Hub connects -> hello + replay event 1 (attempt 1)
  h.sockets.push(fakeWs);
  h.doCtrl.onHubSocketConnected(fakeWs);
  assert.equal(sentFrames[0].type, "hello");
  assert.equal(sentFrames[1].event.attempts, 1);

  // Lease expires without ack -> alarm re-queues with 2s backoff -> after backoff elapses, alarm pushes attempt 2
  h.advanceTime(35_000);
  await h.doCtrl.handleAlarm();
  assert.equal((await h.doCtrl.getHealth()).queue_depth, 1);
  h.advanceTime(2_500);
  await h.doCtrl.handleAlarm();
  let health = await h.doCtrl.getHealth();
  assert.equal(health.in_flight_count, 1); // immediately pushed to open fakeWs

  // Fail manually on attempt 2 -> re-queued -> advance backoff -> pull attempt 3 -> fail -> dead_letter!
  const evId = enq.event_id;
  await h.doCtrl.failEvent(evId, "worker crash 1");
  h.advanceTime(65_000);
  const pulled = await h.doCtrl.pullEvents(10);
  assert.equal(pulled.length, 1);
  assert.equal(pulled[0].attempts, 3);

  const failRes = await h.doCtrl.failEvent(evId, "worker crash 2");
  assert.equal(failRes.status, "dead_letter");

  const dlqResp = await h.callWorker(
    new Request("https://linear-agents.ericlewis.ai/hub/dlq", {
      headers: { authorization: "Bearer hub-secret-token-xyz" },
    }),
  );
  const dlqJson = await dlqResp.json();
  assert.equal(dlqJson.dead_letter.length, 1);

  const replayResp = await h.callWorker(
    new Request("https://linear-agents.ericlewis.ai/hub/dlq/replay", {
      method: "POST",
      headers: { authorization: "Bearer hub-secret-token-xyz", "content-type": "application/json" },
      body: JSON.stringify({ event_id: evId }),
    }),
  );
  assert.equal((await replayResp.json()).replayed, 1);

  health = await h.doCtrl.getHealth();
  assert.equal(health.dead_letter_count, 0);
  assert.equal(health.in_flight_count, 1); // re-pushed over open WS!

  // Ack via WS resets cleanly
  await h.doCtrl.onHubWsMessage(fakeWs, JSON.stringify({ type: "ack", event_id: evId }));
  health = await h.doCtrl.getHealth();
  assert.equal(health.acked_count, 1);
  assert.equal(health.in_flight_count, 0);
});

test("signal: stop classifies as stop kind and cron trigger deduplicates per 15m bucket", async () => {
  const stopKind = classifyLinearWebhookKind({
    type: "AgentSessionEvent",
    action: "prompted",
    agentActivity: { signal: "stop" },
  });
  assert.equal(stopKind, "stop");

  const h = makeHarness();
  await h.init();
  const c1 = await h.doCtrl.enqueueCronCheck(1_700_000_100_000);
  const c2 = await h.doCtrl.enqueueCronCheck(1_700_000_200_000);
  assert.equal(c1.deduplicated, false);
  assert.equal(c2.deduplicated, true);
  assert.equal((await h.doCtrl.getHealth()).cron_checks_total, 2);
  assert.equal(h.alarms.length, 0);
});

test("POST /webhook returns HTTP 503 when durable DO enqueue fails (Commit-Before-200)", async () => {
  const h = makeHarness();
  await h.init();
  await h.doCtrl.setExecutionMode({ mode: "native_full" });
  const payload = {
    type: "AgentSessionEvent",
    action: "created",
    webhookId: "wh-503-test",
    webhookTimestamp: h.now(),
    agentSession: { id: "sess-503", issue: { identifier: "HER-31" } },
  };
  const raw = JSON.stringify(payload);
  const sig = await signLinearBodyHex("whsec-chief", new TextEncoder().encode(raw));
  const resp = await h.callWorker(
    new Request("https://linear-agents.ericlewis.ai/webhook/chief", {
      method: "POST",
      headers: { "linear-signature": sig },
      body: raw,
    }),
    {
      enqueueDurable: async () => {
        throw new Error("DO SQLite temporarily unavailable");
      },
    },
  );
  assert.equal(resp.status, 503);
  const body = await resp.json();
  assert.match(body.error, /Durable enqueue failed/);
});

test("24h OAuth token alarm proactive renewal and invalid_grant auth_revoked health telemetry", async () => {
  let refreshMode = "success";
  const h = makeHarness({
    fetchFn: async (url) => {
      if (url.includes("/oauth/token")) {
        if (refreshMode === "revoked") {
          return new Response(JSON.stringify({ error: "invalid_grant", error_description: "Token revoked" }), {
            status: 400,
          });
        }
        return new Response(
          JSON.stringify({
            access_token: "proactive-renewed-tok",
            refresh_token: "rotated-ref-2",
            token_type: "Bearer",
            expires_in: 86400,
          }),
          { status: 200 },
        );
      }
      return new Response("{}", { status: 200 });
    },
  });
  await h.init();
  await h.doCtrl.setExecutionMode({ mode: "native_full" });
  await h.doCtrl.saveOAuthToken({
    appSlug: "chief",
    accessToken: "tok-day0",
    refreshToken: "ref-day0",
    expiresInSec: 86400, // 24h
    viewerId: "viewer-chief",
  });
  let health = await h.doCtrl.getHealth();
  assert.equal(health.auth_status, "ok");

  // Advance 20.5 hours (within 4h proactive renewal window) -> alarm renews cleanly
  h.advanceTime(20.5 * 3600 * 1000);
  await h.doCtrl.handleAlarm();
  const tokAfter = await h.doCtrl.getFreshOAuthToken("chief");
  assert.equal(tokAfter.access_token, "proactive-renewed-tok");
  assert.equal(tokAfter.refreshed, false); // freshly renewed inside alarm!
  assert.equal((await h.doCtrl.getHealth()).auth_status, "ok");

  // Now simulate permanent revocation on next forced refresh -> auth_revoked surfaced on /health
  refreshMode = "revoked";
  h.advanceTime(21 * 3600 * 1000);
  await h.doCtrl.handleAlarm();
  health = await h.doCtrl.getHealth();
  assert.equal(health.auth_status, "auth_revoked");
  assert.equal(health.authorized_apps[0].auth_status, "auth_revoked");
});

test("Exclusive execution_mode defaults to legacy_mcp and blocks split-brain drain across native_canary / legacy_mcp transitions", async () => {
  const sentFrames = [];
  const fakeWs = { readyState: 1, send: (m) => sentFrames.push(JSON.parse(m)) };
  const h = makeHarness();
  await h.init();
  h.sockets.push(fakeWs);

  // Default & recovery mode MUST be legacy_mcp (zero native drain before explicit promotion)
  assert.deepEqual(
    await (await h.callWorker(new Request("https://linear-agents.ericlewis.ai/health"))).json(),
    { ok: true },
  );
  const initialHealth = await (
    await h.callWorker(
      new Request("https://linear-agents.ericlewis.ai/hub/health", {
        headers: { authorization: "Bearer hub-secret-token-xyz" },
      }),
    )
  ).json();
  assert.equal(initialHealth.execution_mode, "legacy_mcp");
  assert.equal(initialHealth.fence_epoch, 0);

  const pLegacy = {
    type: "AgentSessionEvent",
    action: "created",
    webhookId: "wh-default-legacy",
    webhookTimestamp: h.now(),
    agentSession: { id: "sess-legacy", issue: { identifier: "HER-31" } },
  };
  const rLegacy = JSON.stringify(pLegacy);
  const sigLegacy = await signLinearBodyHex("whsec-chief", new TextEncoder().encode(rLegacy));
  const resLegacy = await h.callWorker(
    new Request("https://linear-agents.ericlewis.ai/webhook/chief", {
      method: "POST",
      headers: { "linear-signature": sigLegacy },
      body: rLegacy,
    }),
  );
  assert.equal(resLegacy.status, 200);
  const jLegacy = await resLegacy.json();
  assert.equal(jLegacy.enqueued, false);
  assert.equal(jLegacy.skipped_mode, "legacy_mcp");

  // Set mode to native_canary for HER-31 / label native-agent
  const modeResp = await h.callWorker(
    new Request("https://linear-agents.ericlewis.ai/hub/mode", {
      method: "POST",
      headers: { authorization: "Bearer hub-secret-token-xyz", "content-type": "application/json" },
      body: JSON.stringify({ execution_mode: "native_canary", canary_issues: ["HER-31"], canary_label: "native-agent" }),
    }),
  );
  assert.equal(modeResp.status, 200);
  const modeJson = await modeResp.json();
  assert.equal(modeJson.execution_mode, "native_canary");
  assert.equal(modeJson.fence_epoch, 1);

  // Non-canary issue HER-99 is ignored cleanly without enqueueing
  const pOther = {
    type: "AgentSessionEvent",
    action: "created",
    webhookId: "wh-her99",
    webhookTimestamp: h.now(),
    agentSession: { id: "sess-99", issue: { identifier: "HER-99", labels: [] } },
  };
  const rOther = JSON.stringify(pOther);
  const sigOther = await signLinearBodyHex("whsec-chief", new TextEncoder().encode(rOther));
  const resOther = await h.callWorker(
    new Request("https://linear-agents.ericlewis.ai/webhook/chief", {
      method: "POST",
      headers: { "linear-signature": sigOther },
      body: rOther,
    }),
  );
  assert.equal(resOther.status, 200);
  const jOther = await resOther.json();
  assert.equal(jOther.enqueued, false);
  assert.equal(jOther.skipped_mode, "native_canary_excluded");

  // Disconnect WS temporarily, enqueue canary HER-31, then immediately roll back to legacy_mcp
  h.sockets.length = 0;
  const pCanary = {
    type: "AgentSessionEvent",
    action: "created",
    webhookId: "wh-her31",
    webhookTimestamp: h.now(),
    agentSession: { id: "sess-31", issue: { identifier: "HER-31" } },
  };
  const rCanary = JSON.stringify(pCanary);
  const sigCanary = await signLinearBodyHex("whsec-chief", new TextEncoder().encode(rCanary));
  const resCanary = await h.callWorker(
    new Request("https://linear-agents.ericlewis.ai/webhook/chief", {
      method: "POST",
      headers: { "linear-signature": sigCanary },
      body: rCanary,
    }),
  );
  assert.equal((await resCanary.json()).enqueued, true);
  assert.equal((await h.doCtrl.getHealth()).queue_depth, 1);

  // Rollback to legacy_mcp bumps fence_epoch to 2 and prevents queued event from pulling/pushing
  h.sockets.push(fakeWs);
  await h.callWorker(
    new Request("https://linear-agents.ericlewis.ai/hub/mode", {
      method: "POST",
      headers: { authorization: "Bearer hub-secret-token-xyz", "content-type": "application/json" },
      body: JSON.stringify({ execution_mode: "legacy_mcp" }),
    }),
  );
  const pullRes = await h.callWorker(
    new Request("https://linear-agents.ericlewis.ai/hub/pull", {
      headers: { authorization: "Bearer hub-secret-token-xyz" },
    }),
  );
  const pullJson = await pullRes.json();
  assert.equal(pullJson.events.length, 0);
  assert.equal(pullJson.fence_epoch, 2);
  assert.equal(pullJson.execution_mode, "legacy_mcp");
  assert.ok(sentFrames.some((f) => f.type === "mode_update" && f.fence_epoch === 2 && f.execution_mode === "legacy_mcp"));
});


test("Public GET /health leaks only {ok: true} and /hub/health enforces HUB_BRIDGE_TOKEN Bearer auth", async () => {
  const h = makeHarness();
  await h.init();

  await h.callWorker(
    new Request("https://linear-agents.ericlewis.ai/hub/mode", {
      method: "POST",
      headers: { authorization: "Bearer hub-secret-token-xyz", "content-type": "application/json" },
      body: JSON.stringify({ execution_mode: "native_canary", canary_issues: ["HER-31"], canary_label: "native-agent" }),
    }),
  );

  const pubResp = await h.callWorker(new Request("https://linear-agents.ericlewis.ai/health"));
  assert.equal(pubResp.status, 200);
  const pubJson = await pubResp.json();
  assert.deepEqual(pubJson, { ok: true });
  for (const hiddenKey of [
    "allowed_apps",
    "apps_configured",
    "execution_mode",
    "queue_depth",
    "canary_issues",
    "cron_checks_total",
    "authorized_apps",
  ]) {
    assert.equal(Object.hasOwn(pubJson, hiddenKey), false);
  }

  const unauthResp = await h.callWorker(new Request("https://linear-agents.ericlewis.ai/hub/health"));
  assert.equal(unauthResp.status, 401);

  const badAuthResp = await h.callWorker(
    new Request("https://linear-agents.ericlewis.ai/hub/health", {
      headers: { authorization: "Bearer wrong-token" },
    }),
  );
  assert.equal(badAuthResp.status, 401);

  const authedResp = await h.callWorker(
    new Request("https://linear-agents.ericlewis.ai/hub/health", {
      headers: { authorization: "Bearer hub-secret-token-xyz" },
    }),
  );
  assert.equal(authedResp.status, 200);
  const authedJson = await authedResp.json();
  assert.equal(authedJson.execution_mode, "native_canary");
  assert.deepEqual(authedJson.canary_issues, ["HER-31"]);
  assert.deepEqual(authedJson.allowed_apps, ["chief", "science", "ops", "gtm"]);
});
