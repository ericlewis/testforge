// Reference configuration for the Cloudflare CLI (`cf`).
export default {
  name: "herb-proxy",
  main: "src/worker.js",
  compatibility_date: "2026-11-29",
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
    CACHE_VERSION: "herb-150m-999b8f3-fef99e1",
    CACHE_TTL_SECONDS: "86400",
  },
};
