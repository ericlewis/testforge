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
    HERB_380M_ENDPOINT_URL: "https://6b0f67b377a347334142cc2f.endpoints.huggingface.cloud",
    HERB_OMNI_V3_ENDPOINT_URL: "https://6b1085b2daa94b9ec16133a0.endpoints.huggingface.cloud",
    CACHE_VERSION: "herb-multi-33590c4-ec64f90-a598544-herb380m-b016597-omniv3cut",
    CACHE_TTL_SECONDS: "86400",
  },
};
