import { DurableObject } from "cloudflare:workers";
import {
  LinearBridgeDOController,
  handleWorkerFetch,
  jsonLog,
} from "./bridge_core.js";

const BRIDGE_DO_KEY = "global-bridge-v1";

export class LinearAgentBridgeDO extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    this.core = new LinearBridgeDOController(ctx, env);
    ctx.blockConcurrencyWhile(async () => {
      await this.core.init();
    });
  }

  async enqueueDurable(input) {
    return this.core.enqueueDurable(input);
  }

  async pushPendingEvents() {
    return this.core.pushPendingEvents();
  }

  async enqueueAndPush(input) {
    return this.core.enqueueAndPush(input);
  }

  async getExecutionMode() {
    return this.core.getExecutionMode();
  }

  async setExecutionMode(cfg) {
    return this.core.setExecutionMode(cfg);
  }

  async pullEvents(limit) {
    return this.core.pullEvents(limit);
  }

  async ackEvent(eventId) {
    return this.core.ackEvent(eventId);
  }

  async failEvent(eventId, errorText) {
    return this.core.failEvent(eventId, errorText);
  }

  async getDlq(limit) {
    return this.core.getDlq(limit);
  }

  async replayDlq(eventId) {
    return this.core.replayDlq(eventId);
  }

  async saveOAuthState(state, appSlug, redirectUri) {
    return this.core.saveOAuthState(state, appSlug, redirectUri);
  }

  async consumeOAuthState(state, appSlug) {
    return this.core.consumeOAuthState(state, appSlug);
  }

  async saveOAuthToken(params) {
    return this.core.saveOAuthToken(params);
  }

  async getFreshOAuthToken(appSlug, opts) {
    return this.core.getFreshOAuthToken(appSlug, opts);
  }

  async enqueueCronCheck(scheduledTimeMs) {
    return this.core.enqueueCronCheck(scheduledTimeMs);
  }

  async getHealth() {
    return this.core.getHealth();
  }

  async fetch(request) {
    if ((request.headers.get("upgrade") || "").toLowerCase() !== "websocket") {
      return new Response("Expected WebSocket upgrade", { status: 426 });
    }
    const pair = new WebSocketPair();
    const client = pair[0];
    const server = pair[1];
    this.ctx.acceptWebSocket(server, ["hub"]);
    this.core.onHubSocketConnected(server);
    return new Response(null, { status: 101, webSocket: client });
  }

  async webSocketMessage(ws, message) {
    await this.core.onHubWsMessage(ws, message);
  }

  async webSocketClose() {
    jsonLog("info", "hub websocket closed");
  }

  async webSocketError(_ws, error) {
    jsonLog("error", "hub websocket error", {
      error: error instanceof Error ? error.message : String(error),
    });
  }

  async alarm() {
    await this.core.handleAlarm();
  }
}

function getBridgeStub(env) {
  if (typeof env.AGENT_BRIDGE_DO.getByName === "function") {
    return env.AGENT_BRIDGE_DO.getByName(BRIDGE_DO_KEY);
  }
  return env.AGENT_BRIDGE_DO.get(env.AGENT_BRIDGE_DO.idFromName(BRIDGE_DO_KEY));
}

function makeRpcClient(env) {
  const stub = getBridgeStub(env);
  return {
    enqueueDurable: (input) => stub.enqueueDurable(input),
    pushPendingEvents: () => stub.pushPendingEvents(),
    enqueueAndPush: (input) => stub.enqueueAndPush(input),
    pullEvents: (limit) => stub.pullEvents(limit),
    ackEvent: (eventId) => stub.ackEvent(eventId),
    failEvent: (eventId, err) => stub.failEvent(eventId, err),
    getDlq: (limit) => stub.getDlq(limit),
    replayDlq: (eventId) => stub.replayDlq(eventId),
    getExecutionMode: () => stub.getExecutionMode(),
    setExecutionMode: (cfg) => stub.setExecutionMode(cfg),
    saveOAuthState: (s, slug, redir) => stub.saveOAuthState(s, slug, redir),
    consumeOAuthState: (s, slug) => stub.consumeOAuthState(s, slug),
    saveOAuthToken: (p) => stub.saveOAuthToken(p),
    getFreshOAuthToken: (slug, opts) => stub.getFreshOAuthToken(slug, opts),
    getHealth: () => stub.getHealth(),
    upgradeHubStream: (request) => stub.fetch(request),
  };
}

export default {
  async fetch(request, env, ctx) {
    return handleWorkerFetch(request, env, ctx, { doClient: makeRpcClient(env) });
  },

  async scheduled(event, env, ctx) {
    const stub = getBridgeStub(env);
    ctx.waitUntil(stub.enqueueCronCheck(event.scheduledTime || Date.now()));
  },
};
