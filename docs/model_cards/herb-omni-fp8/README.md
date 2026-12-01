---
language:
  - en
license: apache-2.0
library_name: herb-serve
pipeline_tag: any-to-any
base_model: ericlewis/herb-omni
tags:
  - system-one
  - multimodal
  - vision
  - audio
  - bounding-box
  - fp8
  - siglip2
  - dasheng
---

# Herb-Omni-FP8 (`ericlewis/herb-omni-fp8` `v2.1.1`)

**Herb-Omni-FP8** (`343.4M` parameters, W8A16 FP8 quantized, `556.8 MiB` on disk, `0.84 GiB` peak VRAM) is a unified **Text + Vision + Audio** System One Decision Model combining Herb-150M (`v1.1.3`) with SigLIP2-NaFlex vision, Dasheng audio, and `SpatialBoxHead v2` for normalized `[0, 1]` 2D bounding-box localization via `POST /v1/systemone`.

> **Staged Locally:** This model card is staged for Founder sign-off.

---

## 3-Line Quickstart

*(On `https://herb.ericlewis.ai`, `"model": "herb-omni"` is backed by `ericlewis/herb-omni-fp8` `v2.1.1` on NVIDIA L4.)*

```python
import json, os, urllib.request
req = urllib.request.Request("https://herb.ericlewis.ai/v1/systemone", data=json.dumps({"model": "herb-omni", "state": {"photo": "<scene>"}, "assets": {"scene": {"type": "image", "format": "png", "data_base64": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="}}, "questions": {"box": {"type": "box", "instructions": "Locate the primary object in `photo`."}}}).encode(), headers={"Content-Type": "application/json", "TypeSafe-Danger-Zone-Images": "true", "Authorization": f"Bearer {os.environ['HERB_API_KEY']}"})
print(json.loads(urllib.request.urlopen(req).read())["answers"])
```

---

## Verified Benchmarks

### 1. Multimodal Calibration Cross-Grade (`v2.1` → `v2.1.1`, `mm_v211_ood_crossgrade.json`)

Source: `docs/EXTERNAL_BENCHMARK_SCORECARD.md` & `docs/HERB_PROVENANCE.md`.

| Variant | Benchmark | `v2.1` Prod ECE | `v2.1.1` Staged ECE | ECE Reduction |
| :--- | :--- | :---: | :---: | :---: |
| `omni_fp8` | `mmstar_ood_vision_choice` | 0.1224 | **0.0842** | **1.45×** |
| `omni_fp8` | `adb_v0_full_audio` (`n=1,989`) | 0.3126 | **0.1524** | **2.05×** |
| `omni_bf16` | `mmstar_ood_vision_choice` | 0.1224 | **0.0800** | **1.53×** |
| `omni_bf16` | `adb_v0_full_audio` (`n=1,989`) | 0.3220 | **0.1604** | **2.01×** |

### 2. Core Multimodal & Quantization Fidelity (`ericlewis/herb-omni-fp8` `v2.1.1`)

Source: `docs/HERB_PROVENANCE.md` & `docs/HERB_PERF_REPORT.md`.

- **Audio Accuracy:** **92.09%** (`-0.12pp` vs BF16 `92.21%`).
- **BF16 Reference (`ericlewis/herb-omni` `v2.1.1`):** DI `o1` **42.29**, True AV **80.53%**, VL `@256` **55.85%** (4,270-row zero-shortcut panel), Box **65.07%** RefCOCO / **93.08%** Synth.
- **FP8 Weight Parity:** `556.8 MiB` (`ready = 2.53s` vs `9.23s` BF16), `|Δ| <= 0.0036` across quantized prefixes, `0.84 GiB` peak VRAM.
- **Pre-Decode `MediaContextCache` (`omni_fp8`):** MISS `total = 39.23ms` → HIT **`total = 9.61ms` (`4.08×` faster end-to-end)** with `media_pre = 0.00ms` and `media_enc = 0.00ms`.
- **Live Production L4 Wave 6a+6b (`rust-sha-cc2b598`, `n=15`, `640×480` PNG, `no-store`):**
  - Source: `~/bucket/perf/live_wave6_box_20261201/live_l4_omni_fp8_wave6_cc2b598.json` (`usage: {"input_tokens": N}`, zero decode tokens).
  - **`box_1q_warm`:** **`5.98ms`** p50 / `6.45ms` p95 (`total 7.11ms`, **`3.64×`** faster than Wave 3b `21.79ms`).
  - **`box_4q_warm` (4 simultaneous boxes):** **`11.97ms`** p50 / `12.15ms` p95 (`total 13.15ms`, **`7.02×`** vs Wave 2 `84.03ms`, `+1.99ms`/box).
  - **`img_qa_1q_warm` (`noul`):** **`7.22ms`** p50 / `7.89ms` p95 (`total 8.73ms`).
  - **`box_1q_cold_miss`:** `media_pre 3.24ms`, `media_enc 2.41ms`, `infer 8.12ms`, **`total 15.11ms`** p50 / `15.21ms` p95.

---

## Response Contract

```json
{
  "model": "herb-omni",
  "answers": {
    "box": {
      "type": "box",
      "box": { "top": 0.18, "bottom": 0.72, "left": 0.24, "right": 0.61 },
      "confidence": 0.91
    }
  },
  "usage": { "input_tokens": 131 }
}
```
