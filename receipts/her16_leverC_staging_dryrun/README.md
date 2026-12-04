# HER-16 Lever C End-to-End Local Staging Dry-Run Receipt

- **Timestamp (UTC):** `2026-12-04T16:24:49.498Z`
- **Live Prod Deploy:** `false` (local Node HTTP wrapper around `deploy/cf_proxy/src/worker.js`)
- **Primary Text Upstream:** `http://127.0.0.1:46353` (`herb-150m`)
- **Multimodal Omni Upstream:** `http://bunny.tail6b82b4.ts.net:8090` (`herb-omni`)

## Functional & Parity Checks

| Check | Result | Target / Notes |
| :--- | :--- | :--- |
| `upstreams_and_proxy_health` | PASS | `{"name":"upstreams_and_proxy_health","ok":true,"primary_health":{"backend":"rust-candle","capabilities":{"audio":false,"box":false,"guardrail_tool":false,"router":false,"span":false,"vision":false},"cuda_graph":true,"device":"cuda:0","model":"herb-150m","native_fp8":false,"prefix_kv":false,"prefix_kv_supported":true,"status":"ok"},"omni_health":{"backend":"rust-candle","capabilities":{"audio":true,"box":true,"guardrail_tool":false,"router":false,"span":false,"vision":true},"cuda_graph":true,"device":"cuda:0","model":"herb-omni","native_fp8":false,"prefix_kv":false,"prefix_kv_supported":false,"status":"ok"},"proxy_health_target":"herb-150m","advertised_models_sample":["herb-150m","herb-hybrid","herb-auto","herb-hybrid-fast","herb-omni"]}` |
| `pure_text_hybrid_and_header_rewrite` | PASS | `{"name":"pure_text_hybrid_and_header_rewrite","ok":true,"runs":[{"alias":"herb-hybrid","status_miss":200,"status_hit":200,"cache_miss":"MISS","cache_hit":"HIT","routed_target":"herb-150m","route_reason":"pure_text_payload","upstream_model":"herb-150m"},{"alias":"herb-auto","status_miss":200,"status_hit":200,"cache_miss":"MISS","cache_hit":"HIT","routed_target":"herb-150m","route_reason":"pure_text_payload","upstream_model":"herb-150m"},{"alias":"herb-hybrid-fast","status_miss":200,"status_hit":200,"cache_miss":"MISS","cache_hit":"HIT","routed_target":"herb-150m","route_reason":"pure_text_payload","upstream_model":"herb-150m"}],"direct_decide":{"status":200,"routed_target":"herb-150m","upstream_model":"herb-150m"}}` |
| `multimodal_image_box_audio_multipart_dz` | PASS | `{"name":"multimodal_image_box_audio_multipart_dz","ok":true,"image_box":{"status":200,"target":"herb-omni","box":{"box":{"bottom":0.7837745547294617,"left":0.266504168510437,"right":0.739721953868866,"top":0.2545086145401001},"confidence":0.01331614051014185,"type":"box"}},"audio":{"status":200,"target":"herb-omni","answer":{"noul":0.6013682821299726,"type":"noul"}},"multipart":{"status":200,"target":"herb-omni","box":{"box":{"bottom":0.7783541083335876,"left":0.3416561782360077,"right":0.7326861023902893,"top":0.2750724256038666},"confidence":0.007119250949472189,"type":"box"}},"danger_zone_audio":{"status":200,"target":"herb-omni","reason":"multimodal_payload"}}` |
| `above_512kib_parity` | PASS | `{"name":"above_512kib_parity","ok":true,"payload_bytes_approx":630000,"big_text":{"status":200,"cache":"PASS","target":"herb-150m","truncated":"true"},"big_omni_jev_alias_rewrite":{"status":200,"cache":"PASS","target":"herb-omni","upstream_model":"herb-omni"}}` |
| `fail_closed_boundaries` | PASS | `{"name":"fail_closed_boundaries","ok":true,"unknown_model_status":400,"compressed_hybrid_status":415}` |

## End-to-End Proxy Latency (`warmup=3`, `n=15`)

| Workload | Routed Target | Proxy p50 (ms) | Proxy p95 (ms) | Proxy min (ms) | Upstream p50 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `text_hybrid_3q` | `herb-150m` | 8.37 | 8.8 | 7.23 | 5 |
| `text_hybrid_11q_same_state` | `herb-150m` | 11.99 | 12.77 | 11.87 | 10 |
| `text_hybrid_600k` | `herb-150m` | 221.51 | 223.33 | 217.87 | 213 |
| `image_box_hybrid` | `herb-omni` | 44.51 | 44.71 | 43.32 | 42 |
| `audio_hybrid` | `herb-omni` | 12.84 | 12.93 | 12.48 | 10 |
| `multipart_image_box_hybrid` | `herb-omni` | 45.71 | 46.39 | 44.94 | 42 |

## `HERB_OMNI_NEXT_ENDPOINT_URL` Catalog Compatibility Probe

- Routed Target: `herb-omni-next`, Upstream Status: `400`, Detail: `Unknown model "herb-omni-next". Available models: ["herb-150m", "herb-380m", "herb-latest", "herb-omni", "herb-omni-340m", "herb-omni-latest", "herb-omni-v3", "jev", "jev-latest"]`
