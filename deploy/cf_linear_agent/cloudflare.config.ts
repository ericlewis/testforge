// Configuration for the Cloudflare Worker + Durable Object (`herb-linear-agents`).
export default {
  name: "herb-linear-agents",
  main: "src/worker.js",
  compatibility_date: "2026-12-03",
  compatibility_flags: ["nodejs_compat"],
  routes: [
    {
      pattern: "linear-agents.ericlewis.ai",
      custom_domain: true,
    },
  ],
  durable_objects: {
    bindings: [
      {
        name: "AGENT_BRIDGE_DO",
        class_name: "LinearAgentBridgeDO",
      },
    ],
  },
  migrations: [
    {
      tag: "v1",
      new_sqlite_classes: ["LinearAgentBridgeDO"],
    },
  ],
  triggers: {
    crons: ["*/15 * * * *"],
  },
  observability: {
    enabled: true,
    logs: {
      enabled: true,
    },
    traces: {
      enabled: true,
    },
  },
  vars: {
    DEFAULT_EXECUTION_MODE: "legacy_mcp",
    LINEAR_ALLOWED_APPS: "chief,science,ops,gtm",
    LINEAR_OAUTH_SCOPES: "read,write,app:assignable,app:mentionable",
    HUB_LEASE_MS: "900000",
    MAX_DELIVERY_ATTEMPTS: "5",
    WEBHOOK_MAX_AGE_MS: "60000",
  },
};
