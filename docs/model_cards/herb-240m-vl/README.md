---
language:
  - en
license: apache-2.0
library_name: herb-serve
pipeline_tag: image-text-to-text
tags:
  - system-one
  - vision-language
  - bounding-box
  - grounding
  - siglip2
  - calibrated
---

# Herb-240M-VL (`ericlewis/herb-240m-vl` `v2.1.1`)

**Herb-240M-VL** (`251.5M` parameters) is a calibrated **Vision-Language System One Decision Model** pairing Herb-150M (`v1.1.3`) with SigLIP2-NaFlex, `VisionCrossAttnBridge`, and `SpatialBoxHead v2` for zero-hallucination typed visual QA (`noul`, `choice`, `score`) and `[0, 1]` 2D bounding-box localization (`box`) via `POST /v1/systemone`.

> **Staged Locally:** This model card is staged for Founder sign-off.

---

## 3-Line Quickstart

```python
import json, os, urllib.request
req = urllib.request.Request("https://herb.ericlewis.ai/v1/systemone", data=json.dumps({"model": "herb-240m-vl", "state": {"photo": "<scene>"}, "assets": {"scene": {"type": "image", "format": "png", "data_base64": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="}}, "questions": {"has_defect": {"type": "noul", "instructions": "Does `photo` show a visible defect?"}}}).encode(), headers={"Content-Type": "application/json", "TypeSafe-Danger-Zone-Images": "true", "Authorization": f"Bearer {os.environ['HERB_API_KEY']}"})
print(json.loads(urllib.request.urlopen(req).read())["answers"])
```

---

## Verified Benchmarks

### 1. OOD Vision Calibration Cross-Grade (`v2.1` → `v2.1.1`, `mm_v211_ood_crossgrade.json`)

Source: `docs/EXTERNAL_BENCHMARK_SCORECARD.md` & `docs/HERB_PROVENANCE.md`.

| Variant | Benchmark | `v2.1` Prod ECE | `v2.1.1` Staged ECE | ECE Reduction |
| :--- | :--- | :---: | :---: | :---: |
| `vl_bf16` | `mmstar_ood_vision_choice` | 0.0930 | **0.0505** | **1.84×** |
| `vl_fp8` | `mmstar_ood_vision_choice` | 0.0951 | **0.0585** | **1.62×** |

### 2. Text, Vision & Spatial Grounding (`ericlewis/herb-240m-vl` `v2.1.1`)

Source: `docs/HERB_PROVENANCE.md`.

- **Decision Index 0.3 (`o1`):** **42.94** (preserves Herb-150M text reasoning).
- **Zero-Shortcut Vision (`@256`, 4,270-row `verify_vl_v21_release.json`):** **53.61%** (`+17.90pp` vs blank-image control; `vl_fp8`: **53.37%**, `-0.24pp`, `0.72 GiB` peak VRAM).
- **`MME` `noul` ECE:** **0.0622**.
- **2D Grounding (`SpatialBoxHead v2`):** **62.93%** RefCOCO / **91.22%** Synth *(Note: `1.3%` zero-shot ScreenSpot — not intended for zero-shot GUI element grounding).*

---

## Response Contract

```json
{
  "model": "herb-240m-vl",
  "answers": {
    "has_defect": { "type": "noul", "noul": 0.94 }
  },
  "usage": { "input_tokens": 112 }
}
```
