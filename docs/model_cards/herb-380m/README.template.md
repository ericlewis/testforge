---
language:
  - en
license: apache-2.0
library_name: herb-serve
pipeline_tag: text-classification
base_model:
  - dmis-lab/UltraBERT-380M
tags:
  - herb
  - system-one
  - decision-model
  - typed-decisions
  - ultrabert
  - fp8
---

# Herb-380M (`ericlewis/herb-380m` — Day-Zero Launch Template)

> **Staged Locally (Pre-Launch Template — DO NOT PUSH TO HF HUB UNTIL CLUSTER J `GO` & FOUNDER SIGN-OFF):**  
> Hardware serving numbers (`5.24 ms` BF16 / `5.29 ms` FP8 on GB10) and Cluster H (`45.45` Official DI `0.3`) receipts below are verified. Final Cluster J (`Herb-380M v2`) slots marked `PENDING_CLUSTER_J_OFFICIAL_DI03` must be filled strictly from `@vp-evals` / `@vp-bench` receipts before publication.

> **Flagship System One Decision Model — `2.54×` more parameters than `Herb-150M` at `+0.20 ms` latency overhead (`5.24 ms` GB10 BF16 / `5.29 ms` FP8) and zero output tokens.**

**Herb-380M** (`380.8M` parameters, `768.2 MB` BF16 / `442.2 MB` FP8, `32K` context, Apache-2.0) scales the `Herb` System One decision architecture onto [`dmis-lab/UltraBERT-380M`](https://huggingface.co/dmis-lab/UltraBERT-380M) (`L=24` layers, `H=1024`, `I=3072`, `8` heads, `head_dim=128`) with a `width=512` `PortableHybridSetAttentionHead` (`sab_heads=8`, `sab_ffn=1024`, `scalar_mix_stride=4`). Because `Herb-380M` shares the exact same `L=24` depth as `Herb-150M`, it adds only **`+0.20 ms` (`+4.0%`)** on GB10 while fitting in **`~1.0 GiB` VRAM** (`4.2%` of a single NVIDIA L4).

- **Interactive API Docs & Live Explorer:** [`https://herb.ericlewis.ai/docs`](https://herb.ericlewis.ai/docs) ([OpenAPI 3.1](https://herb.ericlewis.ai/docs/openapi.json))
- **Quantized Companion (Day-Zero Certified):** `ericlewis/herb-380m-fp8` (`442.2 MB` total, `-43.2%` backbone vs BF16, `31.57 dB` SNR, `<= 0.0274` max abs diff vs PyTorch)
- **Production Revision:** `PENDING_CLUSTER_J_HF_REVISION`

---

## 3-Line Quickstart (`POST /v1/systemone`)

```python
import json, os, urllib.request
req = urllib.request.Request("https://herb.ericlewis.ai/v1/systemone", data=json.dumps({"model": "herb-380m", "state": {"claim": "Invoice INV-824 was paid on Oct 16.", "source": "Invoice INV-824 was approved on Oct 16; payment pending."}, "questions": {"supported": {"type": "noul", "instructions": "Is the claim fully supported by the source?"}}}).encode(), headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('HERB_API_KEY', '')}"})
print(json.loads(urllib.request.urlopen(req).read())["answers"])
```

---

## Verified Benchmarks

### 1. Official Decision Index 0.3 (`apolinario/decision-index`, `140,178` scoreable rows)

| Configuration | Public DI 0.3 (`o1`) | Raw | Breadth | Status |
| :--- | :---: | :---: | :---: | :--- |
| `ericlewis/herb-150m` (`v1.1.4` `6bff1d3c`, baseline) | `42.94` | `57.20` | `38.56` | Live (`nvidia-l4`) |
| `Herb-380M` Cluster H (`soup_ch_380m_noul_repaired`, `o1`) | **`45.45`** (`+2.51`) | `58.94` | `42.14` | Verified (`eval_harness/herb380m_cluster_h_repaired_di03_o1/scores.json`) |
| `Herb-380M v2` Cluster J (`o1`) | `PENDING_CLUSTER_J_OFFICIAL_DI03` | `PENDING_CLUSTER_J_RAW` | `PENDING_CLUSTER_J_BREADTH` | Pending `@vp-evals` / `@vp-bench` |
| `Herb-380M v2` Cluster J (`o4`) | `PENDING_CLUSTER_J_OFFICIAL_DI03_O4` | `PENDING_CLUSTER_J_RAW_O4` | `PENDING_CLUSTER_J_BREADTH_O4` | Pending `@vp-evals` / `@vp-bench` |

- **Cluster H Verified Area Gains vs `Herb-150M` (`v1.1.4`):** `knowledge` `14.18 -> 19.92` (`+5.74`), `tools` `61.71 -> 66.96` (`+5.25`), `arts` `31.31 -> 35.46` (`+4.15`).
- **Cluster J `grade_v115` (`6/6` Release Gate):** `PENDING_CLUSTER_J_GRADE_V115`.

### 2. Day-Zero Rust/Candle Serving & FP8 Certification (`herb-serve`, `verdict: "GO"`)

Verified on NVIDIA GB10 (`bubbles`, `--features cuda,flash-attn`, `n=20`, `scripts/certify_herb380m_rust.py`, zero NaNs, `0` generated tokens):

| Precision | Total Size | Peak VRAM | Cold Start | PyTorch Max Abs Diff | GB10 `1q_noul` p50 (p95) | GB10 `3q_mixed` / `10q_short` p50 | Live L4 `1q_noul` p50 |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **BF16** | `768.2 MB` | `1,010 MiB` (`4.2%` L4) | `1.25 s` | `0.006633` (`<= 0.01`) | **`5.24 ms`** (`5.76 ms`, `172.99 QPS`) | `6.99 ms` / `12.62 ms` | `PENDING_CLUSTER_J_LIVE_L4_BF16` |
| **W8A16 FP8** (`31.57 dB` SNR) | **`442.2 MB`** | `1,042 MiB` (`4.3%` L4) | `1.50 s` | `0.027448` (`<= 0.05`) | **`5.29 ms`** (`6.07 ms`, `167.45 QPS`) | `6.91 ms` / `12.82 ms` | `PENDING_CLUSTER_J_LIVE_L4_FP8` |
| **FP32** (parity ref) | `1,536 MB` | — | `1.02 s` | **`2.09e-06`** (`<= 1e-5`) | — | — | — |

---

## Architecture & Specifications

| Component | Specification |
| :--- | :--- |
| **License** | Apache-2.0 (matching `dmis-lab/UltraBERT-380M`) |
| **Backbone** | `dmis-lab/UltraBERT-380M` (`24` layers, `hidden_size = 1024`, `intermediate_size = 3072`, `8` heads, `head_dim = 128`, `vocab_size = 49152`, alternating local/global attention up to `32,768` context) |
| **Decision Head** | `PortableHybridSetAttentionHead` (`width = 512`, `sab_heads = 8`, `sab_ffn = 1024`, `scalar_mix_stride = 4` (`n_sel = 6`), scalar `rank_gate []`, FP32) |
| **Serving Runtime** | `herb-serve` (Rust/Candle + FlashAttention-2 `hdim128` sliding-window + shape-agnostic FP8 LUT dequant) |
| **Weight Footprint** | `768.2 MB` BF16 (`755.1 MB` backbone + `13.2 MB` head) / `442.2 MB` FP8 (`-43.2%` backbone), `~1.01–1.04 GiB` serving VRAM |

---

## Response Contract

Every `POST /v1/systemone` response emits `Server-Timing` (`parse`, `decode`, `queue`, `infer`, `total`) and `usage` with `input_tokens` only (zero generated tokens):

```json
{
  "model": "herb-380m",
  "answers": {
    "supported": {
      "type": "noul",
      "noul": 0.04
    }
  },
  "usage": { "input_tokens": 58 }
}
```
