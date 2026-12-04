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
    OMNI_UPSTREAM_URL: "https://6b1085b2daa94b9ec16133a0.endpoints.huggingface.cloud",
    // herb-380m delisted 2026-12-04: leave HERB_380M_ENDPOINT_URL empty for soft-alias to herb-150m
    // (or set HERB_380M_DELIST_MODE: "410" to fail closed with HTTP 410 Gone).
    HERB_380M_ENDPOINT_URL: "",
    HERB_380M_DELIST_MODE: "alias_150m",
    HERB_OMNI_V3_ENDPOINT_URL: "https://6b1085b2daa94b9ec16133a0.endpoints.huggingface.cloud",
    CACHE_VERSION: "herb-multi-d045139-33590c4-ec64f90-b016597-delist380m",
    CACHE_TTL_SECONDS: "86400",
  },
};
