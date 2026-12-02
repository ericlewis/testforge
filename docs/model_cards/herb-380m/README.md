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
  - decision-index
---

# Herb-380M (`ericlewis/herb-380m` `v1.0.0` · Cluster L `soup_h380_v3_top3_wise95`)

> **Flagship System One Decision Model — `47.92` (`o1`) / `48.64` (`o4`) Official 140k Decision Index `0.3` (`+5.70` over `Herb-150M`), `4.34 ms` live AWS L4 BF16 CUDA-Graph serving (`1,010 MiB` VRAM), and zero generated tokens.**

**Herb-380M** (`380.8M` parameters, `768.3 MB` BF16, `32K` context, Apache-2.0) scales the `Herb` System One decision architecture onto [`dmis-lab/UltraBERT-380M`](https://huggingface.co/dmis-lab/UltraBERT-380M) (`L=24` layers, `H=1024`, `I=3072`, `8` heads, `head_dim=128`) with a `width=512` `PortableHybridSetAttentionHead` (`sab_heads=8`, `sab_ffn=1024`, `scalar_mix_stride=4`, scalar `rank_gate []`). Because `Herb-380M` shares the exact same `24`-layer depth as `Herb-150M`, it adds only **`+0.20 ms` (`+4.0%`)** over `Herb-150M` on GB10 while fitting in **`1,010 MiB` VRAM** (`4.2%` of a single NVIDIA L4).

- **Interactive API Docs & Live Explorer:** [`https://herb.ericlewis.ai/docs`](https://herb.ericlewis.ai/docs) ([OpenAPI 3.1](https://herb.ericlewis.ai/docs/openapi.json))
- **Deployment Tier:** Additive flagship reasoning tier (`model: "herb-380m"`, BF16 CUDA Graph `HERB_CUDA_GRAPH=true`, `HERB_NATIVE_FP8_GEMM=false`), running alongside [`ericlewis/herb-150m`](https://huggingface.co/ericlewis/herb-150m) (`v1.1.4`, `<2.5 ms` routing & `span_*` extraction).
- **Verified Weight Provenance (`soup_h380_v3_top3_wise95`, `0` `eval_firewall_v1` violations across `561,562` training rows):**
  - `model.safetensors` (`755,098,592` B): `sha256:9c02978ecdc885785d235a1877ce7434fdf01f1794357d41c8242c401e7844cd`
  - `joint_head.safetensors` (`13,155,756` B): `sha256:4bf874693cfa55adcdbaf2662cf4a07c8b4ad8ec4c58580627cbd29f7e0aa30e`

---

## 3-Line Quickstart (`POST /v1/systemone`)

```python
import json, os, urllib.request
req = urllib.request.Request("https://herb.ericlewis.ai/v1/systemone", data=json.dumps({"model": "herb-380m", "state": {"claim": "Invoice INV-824 was paid on Oct 16.", "source": "Invoice INV-824 was approved on Oct 16; payment pending."}, "questions": {"supported": {"type": "noul", "instructions": "Is the claim fully supported by the source?"}}}).encode(), headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('HERB_API_KEY', '')}"})
print(json.loads(urllib.request.urlopen(req).read())["answers"])
```

---

## Verified Benchmarks

### 1. Official Decision Index 0.3 (`apolinario/decision-index`, `140,620` requests: `140,603 ok / 17 unsupported / 0 errors`)

| Configuration | Public DI 0.3 | Raw | Breadth | `arcC` | `nli4ct` | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `ericlewis/herb-150m` (`v1.1.4`, `o1`) | `42.94` | `57.20` | `38.56` | — | — | Live `<2.5 ms` L4 routing & span tier |
| `Herb-380M` Cluster H (`soup_ch_380m_noul_repaired`, `o1`) | `45.45` | `58.94` | `42.14` | — | — | Prior `380M` record (`+2.51` vs `150M`) |
| **`ericlewis/herb-380m` (`soup_h380_v3_top3_wise95`, `o1`)** | **`47.92`** | **`61.26`** | **`44.48`** | `42.42` | `35.76` | **`+4.98`** vs `v1.1.4` (`260.4s` on 8× PRO 6000) |
| **`ericlewis/herb-380m` (`soup_h380_v3_top3_wise95`, `o4`)** | **`48.64`** | **`61.77`** | **`45.17`** | **`44.24`** | `35.08` | **`+5.70`** vs `v1.1.4` (`+3.19` vs Cluster H) |

### 2. Independent Release-Gate & Transfer Certification (`grade_v115`, `5/6` Gates PASS)

Certified independently on GPU (`herb_380m_v3_wise95_grade_20261202.json`):

| Evaluation Suite | `Herb-150M` (`v1.1.4`) | **`Herb-380M` (`wise95`)** | Delta / Result |
| :--- | :---: | :---: | :--- |
| **`paired_transfer`** | `38.33%` | **`78.33%`** | **`+40.00 pp`** (PASS) |
| **`repair_triage`** | — | **`98.33%`** | `100.00%` decisive pairs (PASS) |
| **`invoice_matching`** | `66.25%` | **`77.50%`** | **`+11.25 pp`** (PASS) |
| **`other_sink_demo01_sealed` (`o1` / `o2`)** | `22.22%` / `16.67%` FP | **`100.00%` / `100.00%`** | **`0.00%` Other-FP** (PASS) |
| **`H2` Disjoint Holdout (`n=1,200`, `4/4` positive)** | `66.58%` | **`82.33%` macro** | **`+15.75 pp`** (`pyexec +26.0`, `causal_clinical +21.0`, `real_causal +8.67`, `arts_math +7.33` pp) |
| **`ex418` 4-Phrasing Calibration** | `unpaid = 0.2127` | **`unpaid = 0.0021`** | `101×` cleaner (`paid 0.9999`, `not_paid 0.0002`, `outstanding 0.0085`) |
| **`v11_val` (`150M`-replacement bar `85.8%`)** | `86.01%` | `84.57%` | **`-1.44 pp`** *(Honest scope note below)* |

> **Honest Scope Disclosure (`grade_v115` `5/6`):** `Herb-380M` (`v1.0.0`) delivers massive gains on broad reasoning (`+5.70` DI `0.3` `o4`), `paired_transfer` (`+40.00 pp`), `H2` disjoint holdouts (`+15.75 pp`), and zero-FP `other_sink` (`100%`), while sitting `-1.44 pp` below `Herb-150M` (`v1.1.4`) on `v11_val` (`84.57%` vs `86.01%`). Accordingly, `ericlewis/herb-380m` is deployed as an **additive flagship tier** alongside `ericlewis/herb-150m` (`v1.1.4`) rather than replacing `herb-150m`.

### 3. Wave 7 Rust/Candle Serving & Parity Certification (`herb-serve`)

Certified live on AWS NVIDIA L4 (`ericlewis/herb-380m-rs`, `rust-sha-fc4b598`, `HERB_CUDA_GRAPH=true`, `HERB_NATIVE_FP8_GEMM=false`, `11/11` smoke PASS, `0` generated tokens) and independently via `scripts/certify_herb380m_rust.py` (`herb_380m_v3_wise95_rust_cert_20261202.json`, NVIDIA GB10 `--features cuda,flash-attn`, zero NaNs):

- **Live AWS NVIDIA L4 (`warm x10`, `Server-Timing`):** `noul_1q` **`4.34 ms`** infer (`p95 4.35 ms`, `total 4.72 ms`) · `choice_1q` **`4.34 ms`** (`p95 4.36 ms`, `total 4.68 ms`) · `score_1q` **`4.36 ms`** (`p95 4.36 ms`, `total 4.70 ms`) · `mixed_2q` **`5.46 ms`** (`p95 5.55 ms`, `total 6.02 ms`).
- **Independent Live AWS L4 Parity Audit (`27` HTTPS probes vs PyTorch):** `ex418` 4-phrasing **`max_abs_diff = 0.000878`** (`< 0.001`), `other_sink_demo01_sealed` **`100.00%` (`22/22`, `0` Other-FP, `nll = 0.0024`)**, `0/27` errors, `0` NaNs.

| Precision | Total Size | Peak VRAM | Cold Start | PyTorch Max Abs Diff | Live AWS L4 `1q` p50 | GB10 `1q_noul` p50 (p95) | Prod Status |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | :--- |
| **BF16 CUDA Graph** (`HERB_CUDA_GRAPH=true`) | `768.3 MB` | **`1,010 MiB`** (`4.2%` L4) | `1.25 s` | **`0.005919`** (`<= 0.01`, `0.000000` graph diff) | **`4.34–4.36 ms`** (`total 4.68–4.72 ms`) | `5.24 ms` (`5.81 ms`, `169.2 QPS`) | **Production Live (`herb-380m-rs`)** |
| **FP32** (reference parity) | `1,536 MB` | — | `1.03 s` | **`8.80e-07`** (`<= 1e-5`) | — | — | Parity reference |
| **W8A16 FP8** (`31.574 dB` mean / `31.537 dB` min SNR) | `442.2 MB` | `1,042 MiB` | `1.75 s` | `0.0552` (`> 0.05` tol) | — | `5.41 ms` (`6.23 ms`) | Deferred (`HERB_NATIVE_FP8_GEMM=false` in prod) |

---

## Architecture & Specifications

| Component | Specification |
| :--- | :--- |
| **License** | Apache-2.0 (matching `dmis-lab/UltraBERT-380M`) |
| **Backbone** | `dmis-lab/UltraBERT-380M` (`24` layers, `hidden_size = 1024`, `intermediate_size = 3072`, `8` heads, `head_dim = 128`, `vocab_size = 49152`, alternating local/global attention up to `32,768` context) |
| **Decision Head** | `PortableHybridSetAttentionHead` (`width = 512`, `sab_heads = 8`, `sab_ffn = 1024`, `scalar_mix_stride = 4`, scalar `rank_gate []`, FP32) |
| **Serving Runtime** | `herb-serve` Wave 7 (Rust/Candle + FlashAttention-2 `hdim128` sliding-window + BF16 CUDA Graph capture) |
| **Weight Footprint** | `768.3 MB` BF16 (`755.1 MB` backbone + `13.2 MB` head), `1,010 MiB` serving VRAM |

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
