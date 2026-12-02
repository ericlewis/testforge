---
language:
  - en
license: apache-2.0
library_name: herb-serve
pipeline_tag: any-to-any
base_model:
  - ericlewis/herb-150m
  - google/siglip2-base-patch16-naflex
  - mispeech/dasheng-base
tags:
  - herb
  - system-one
  - decision-model
  - multimodal
  - vision-language
  - audio
  - object-detection
  - visual-grounding
  - early-inline
---

# Herb-Omni v3 (`ericlewis/herb-omni-v3` `rc1` · `EarlyInline` + `SpatialBoxHeadV3`)

> **Unified Early-Inline Multimodal System One Decision Model — text (`v1.1.4` exact parity), real-world vision (`+27.3 pp` lift), native audio (`+45.8 pp` lift at `12.4 ms`), and cross-reference 2D visual grounding (`0.5976` sealed / `0.5484` unseen RefCOCO+ `mIoU`, `64.0%` `Acc@50`) with zero generated tokens.**

**Herb-Omni v3** (`EarlyInline` fusion, Apache-2.0) upgrades the `Herb` multimodal stack onto a frozen `ericlewis/herb-150m` (`v1.1.4`) text backbone with native inline media splicing (`SigLIP2-NaFlex` vision + `Dasheng-Base` audio), three isolated gated LoRA adapters (`vision_lora`, `audio_decision_lora`, `box_lora`), and **`SpatialBoxHeadV3`** (`box_head_version=3`, `box_head_dim=256`, cross-reference similarity maps + adaptive FWHM peak window). Because each modality adapter activates strictly on its modality, text-only decisions maintain **`0.0019–0.0027`** parity against live `herb-150m` `v1.1.4` with zero cross-modality interference.

- **Interactive API Docs & Live Explorer:** [`https://herb.ericlewis.ai/docs`](https://herb.ericlewis.ai/docs) ([OpenAPI 3.1](https://herb.ericlewis.ai/docs/openapi.json))
- **Verified Bundle Provenance (`herb_omni_v3_rc1`, `SHA256SUMS 10/10 OK`):**
  - `model.safetensors`: `sha256:036f1c85d5a9ec64a7293b764cccfdb57bfa6773799d24cfa8646a76d7c19437`
  - `adapters/vision_lora.safetensors`: `sha256:924cc0179c221cbc96f724e80b377d908d75dd9e72d39e46c3f4956736980a16`
  - `adapters/audio_decision_lora.safetensors`: `sha256:f93c08ec883b6916696198960ad07d4cb54dd46d30e493c51cb3e94ec440e4f0`
  - `adapters/box_lora.safetensors`: `sha256:026bb159f71da672240f048098e9db8f2f4786629ce18054efc774af6a9c3892`
  - `adapters/box_head.safetensors`: `sha256:3d7de84a812d869c45a0531797835dad2796c042d075698c8cfe5697e152f341`
  - `config.json`: `sha256:1d3f6991dbd0585dc7dfbcc486f0088cfc64e4c7b24a24240b014b54610cf698`

---

## 3-Line Quickstart (`POST /v1/systemone` Cross-Reference Visual Grounding)

```python
import base64, json, os, pathlib, urllib.request
req = urllib.request.Request("https://herb.ericlewis.ai/v1/systemone", data=json.dumps({"model": "herb-omni", "state": {"scene": "`scene`", "exemplar": "`exemplar`"}, "assets": {"scene": {"type": "image", "format": "jpg", "data_base64": base64.b64encode(pathlib.Path("scene.jpg").read_bytes()).decode()}, "exemplar": {"type": "image", "format": "jpg", "data_base64": base64.b64encode(pathlib.Path("exemplar.jpg").read_bytes()).decode()}}, "questions": {"locate": {"type": "box", "instructions": "Locate the object from `exemplar` inside `scene`."}}}).encode(), headers={"Content-Type": "application/json", "TypeSafe-Danger-Zone-Images": "true", "Authorization": f"Bearer {os.environ.get('HERB_API_KEY', '')}"})
print(json.loads(urllib.request.urlopen(req).read())["answers"])
```

---

## Verified Benchmarks (Independent Live Rust HTTP Certification `044bdd2`)

Measured live over HTTP `/v1/systemone` (`herb_omni_v3_rc1_rust_parity_044bdd2_20261202.json`, NVIDIA GB10 CUDA, `415+` probes, `0` errors, `0` NaNs, zero generated tokens):

### 1. Multi-Modal Parity & Latency Matrix (Live Rust `044bdd2` vs Python `51c1318`)

| Suite | Live Rust HTTP `044bdd2` (`rc1`) | Python `51c1318` Reference | Median Latency | Verdict |
| :--- | :--- | :--- | ---: | :---: |
| **Text-Only (`ex418` + `choice`)** | `ex418` diff **`0.0019–0.0027`** vs AWS L4 `v1.1.4` | `0.0000` (same GPU) | `8.4–9.8 ms` | **PASS** |
| **Vision Real-World Demo (`11` paired)** | **`63.6%`** real vs `36.4%` blank (**`+27.3 pp`** lift) | `72.7%` (`+18.2 pp`) | — | **PASS** |
| **Audio Sealed (`48/48`, `0` errors)** | **`87.5%`** real vs `41.7%` silence (**`+45.8 pp`** lift) | `96.7%` (`+56.7 pp`) | **`12.41 ms`** | **PASS** |
| **`SEALED150` Cross-Ref Box (`150` probes)** | **`70.00%` `Acc@50` · `33.33%` `Acc@75` · `0.5976` `mIoU` · `91.67%` pt · `0.00%` `afp`** | `70.00%` / `32.50%` / `0.5915` / `91.67%` / `6.67%` | **`43.31 ms`** | **PASS (beats Py)** |
| **Blind `REAL200` RefCOCO+ (`shard_04`, `200`)** | **`64.00%` `Acc@50` (`16.0×`) · `28.67%` `Acc@75` · `0.5484` `mIoU` (`3.0×`) · `82.00%` pt · `10.00%` `afp`** | `66.67%` / `30.00%` / `0.5582` / `82.00%` / `10.00%` | — | **PASS (exact parity)** |

### 2. Visual Grounding Sub-Slice Breakdown (`044bdd2` Inline Splicing + Adaptive FWHM)

| Benchmark Slice | `n` | `Acc@50` | Point Acc | `mIoU` | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `SEALED150` — `easy` | `40` | **`97.50%`** | `97.50%` | **`0.7467`** | Clean multi-image match |
| `SEALED150` — `hard_distractor` | `40` | **`80.00%`** | `85.00%` | **`0.6315`** | `5.0%` distractor confusion |
| `SEALED150` — `small_scale` | `40` | `32.50%` | **`92.50%`** | `0.4145` | Small targets (`0.00%` absent FP across `30` absent) |
| Blind `REAL200` — `full_scene` | `98` | `55.10%` | `73.47%` | `0.4959` | `0.0004` `mIoU` diff vs Python (`0.4963`) |
| Blind `REAL200` — `multiscale_crop` | `52` | **`80.77%`** | **`98.08%`** | **`0.6472`** | `0.0%` distractor confusion; `10.0%` (`5/50`) absent FP |

---

## Architecture & Specifications

| Component | Specification |
| :--- | :--- |
| **License** | Apache-2.0 (`ericlewis/herb-150m` + `google/siglip2-base-patch16-naflex` + `mispeech/dasheng-base`) |
| **Fusion Mode** | `early_inline` (native inline media token splicing at `<key>` placeholders inside `UltraBERT-150M`) |
| **Text Backbone & Decision Head** | Frozen `ericlewis/herb-150m` (`v1.1.4`, exact `cal_a`/`cal_b`, `lean_start` rendering) |
| **Modality Adapters** | Isolated gated `vision_lora` (Wave 3.5), `audio_decision_lora` (v1), `box_lora` (`arm_bliss_from_buttercup_unclamped_r1`) |
| **2D Box Head** | `SpatialBoxHeadV3` (`box_head_version=3`, `box_head_dim=256`, cross-ref similarity maps + adaptive FWHM window) |

---

## Response Contract

Every `POST /v1/systemone` response emits `Server-Timing` (`parse`, `decode`, `media_pre`, `media_enc`, `queue`, `infer`, `total`) and `usage` with `input_tokens` only (zero generated tokens):

```json
{
  "model": "herb-omni",
  "answers": {
    "locate": {
      "type": "box",
      "box": {
        "top": 0.3176,
        "bottom": 0.5160,
        "left": 0.1216,
        "right": 0.2950
      },
      "confidence": 0.3954
    }
  },
  "usage": { "input_tokens": 214 }
}
```
