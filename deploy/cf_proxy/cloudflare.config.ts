// Reference configuration for the Cloudflare CLI (`cf`).
export default {
  name: "herb-proxy",
  main: "src/worker.js",
  compatibility_date: "2026-11-30",
  compatibility_flags: ["nodejs_compat"],
  placement: {
    mode: "targeted",
    region: "aws:us-east-1",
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
    UPSTREAM_URL: "https://6b0c764581550df2d53e491b.endpoints.huggingface.cloud",
    OMNI_UPSTREAM_URL: "https://6b0ce5d8938ee8479c2356b9.endpoints.huggingface.cloud",
    VL_UPSTREAM_URL: "https://6b0ce5e8938ee8479c2356bc.endpoints.huggingface.cloud",
    CACHE_VERSION: "herb-multi-999b8f3-ce89d53-7a7707f",
    CACHE_TTL_SECONDS: "86400",
  },
};
