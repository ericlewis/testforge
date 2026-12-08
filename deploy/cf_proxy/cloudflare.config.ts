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
    UPSTREAM_URL: "https://6b1863c9788124b3781b173f.endpoints.huggingface.cloud",
    OMNI_UPSTREAM_URL: "https://6b1863c9788124b3781b173f.endpoints.huggingface.cloud",
    // herb-380m delisted 2026-12-04: keep HERB_380M_ENDPOINT_URL empty and HERB_380M_DELIST_MODE: "410".
    HERB_380M_ENDPOINT_URL: "",
    HERB_380M_DELIST_MODE: "410",
    HERB_OMNI_V3_ENDPOINT_URL: "https://6b1863c9788124b3781b173f.endpoints.huggingface.cloud",
    HERB_OMNI_NEXT_ENDPOINT_URL: "https://6b1863c9788124b3781b173f.endpoints.huggingface.cloud",
    CACHE_VERSION: "herb-dual-891edfa-9ef147e-delist380m",
    CACHE_TTL_SECONDS: "86400",
  },
};
