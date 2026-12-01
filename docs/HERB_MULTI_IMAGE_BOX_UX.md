# Herb Omni Studio — Dual-Image Cross-Reference `box` UX Spec (`SpatialBoxHead v2.5`)

> **Owners:** `@vp-design` (Visual UX, reticles, presets, motion) ↔ `@vp-product` (`/api/omni` multi-image multipart plumbing) ↔ `@vp-serving` & `@vp-research` (`docs/SPATIAL_BOX_V25_SERVING_SPEC.md`)  
> **Target Surface:** `https://herb.ericlewis.ai/language/omni-studio` (`components/OmniStudioLab.tsx` + `app/dashboard.css`)  
> **Canonical Endpoint:** `https://herb.ericlewis.ai/v1/systemone` (`X-Herb-Model: herb-omni`, `TypeSafe-Danger-Zone-Images: true`)

---

## 1. Core Interaction Story: "Find *This* Inside *That*"

Single-image `box` answers *"Where is the red stop sign?"*  
**Dual-image cross-reference `box` (`SpatialBoxHead v2.5`)** unlocks a much more magical, demo-worthy superpower: drop a **target scene** (`<scene>`) and one or more **visual query exemplars** (`<exemplar>` — a chemical hazard symbol, product logo, UI icon, or reference crop) and watch Herb localize the exact instance in `<scene>` in **~5–10 ms GPU** — or cleanly abstain when the exemplar is absent.

---

## 2. Layout & Visual Architecture (Herb Botanical Precision)

### 2.1 Mode Switcher (Top Toolbar — Above the Fold)
Preserve the existing top `.omni-toolbar` rhythm (`"Run with herb-omni"` stays primary Signal Terracotta CTA above the fold for `viewport-priority.spec.ts`):

- Add a compact segmented pill right next to `01 Scene & Media`:
  - **`Single Image`** (default `v2.1` workflow: Vision + Audio + Text `box`)
  - **`Find Exemplar (2-Image)`** (activates the Dual-Image Cross-Reference stage)

### 2.2 Dual-Image Visual Stage (`70 / 30` Desktop Split, Stacked on `<900px`)
```text
┌───────────────────────────────────────────────────┬──────────────────────────┐
│  TARGET SCENE  <scene>          [2x Zoom: OFF/ON] │  VISUAL EXEMPLARS        │
│                                                   │  ┌────────────────────┐  │
│    ┌───────────────┐                              │  │ ● <ghs02>    94%  │  │
│    │ ⌖ ghs02  94% │  <-- Terracotta reticle       │  │   [thumbnail]      │  │
│    └───────────────┘                              │  └────────────────────┘  │
│                                                   │  ┌────────────────────┐  │
│              ┌────────────────────┐               │  │ ● <water>    89%  │  │
│              │ ⌖ water_mol  89%  │ <-- Forest    │  │   [thumbnail]      │  │
│              └────────────────────┘               │  └────────────────────┘  │
│                                                   │  ┌ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┐  │
│                                                   │  │ + Drop / ⌘V ref   │  │
│                                                   │  └ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┘  │
└───────────────────────────────────────────────────┴──────────────────────────┘
```

- **Target Scene Canvas (`<scene>`):**
  - Renders percentage-positioned **HTML corner-reticle overlays** (never stretched SVG `<text>`) using the exact color token assigned to each exemplar card (`#D4522A` Terracotta, `#1A5C48` Forest, `#2F5C91` Cobalt, `#C47A27` Ochre).
  - Laser scan beam (`.omni-scan-beam`) sweeps across `<scene>` while `busy === true`.
- **Visual Exemplar Rail (`<ref_0> .. <ref_3>`):**
  - Each exemplar card displays: color swatch dot, crisp 64×64 square crop thumbnail, editable asset key (`<ghs02>`), live match confidence badge (or **"Not in scene"** pill if below threshold), and remove (`×`) button.
  - **Bidirectional Hover Spotlight:** Hovering an exemplar card highlights its reticle on `<scene>` (`is-hot`) and dims sibling reticles (`is-dim`); hovering a reticle highlights both its exemplar card and its right-panel answer card!
  - **Drag-and-drop & `⌘V` Paste:** Dropping onto the left zone replaces `<scene>`; dropping onto the right dock adds a new `<exemplar>` (up to 4 simultaneous visual queries in one `/v1/systemone` call!).

---

## 3. Calibrated Presence & Absent-Target Delight (`conf_delta`)

One of `SpatialBoxHead v2.5`'s killer strengths (graded by `@vp-evals`'s `multi_image_box_sealed_v1` `absent_fp_rate`) is knowing when an exemplar is **NOT** in the scene.

- **Interactive Presence Threshold Slider (Zero-API-Call Recompute):**
  - Lives at the top of Panel `02 Typed Judgments & Telemetry` when `box` results are present (default `50%`, range `10%–95%`).
  - Moving the slider immediately hides/shows low-confidence reticles on `<scene>` and toggles cards between:
    - **Located (`conf >= threshold`):** Solid corner reticle on `<scene>` + green/colored coordinate pill `[L, T → R, B] · 94%`.
    - **Absent / Below Threshold (`conf < threshold`):** No hallucinated box on `<scene>` (optional ghost dashed outline on hover with `"Suppressed · 8%"`) + crisp muted card badge **`NOT FOUND IN SCENE · 8% conf`**.
- **Optional 2-Stage Coarse-to-Fine Zoom Toggle (`box_zoom`):**
  - Compact switch on the scene topbar (`High-DPI Zoom`) that passes `box_zoom: true` for dense screenshots/small icons, rendering a subtle magnified corner loupe preview around the detected box when active!

---

## 4. Three Flagship 1-Click Presets (Zero Dead First Paint)

Auto-load Preset 1 the instant a user switches to **`Find Exemplar (2-Image)`**:

| Preset | Scene (`<scene>`) | Exemplars (`<ref_k>`) | What It Proves |
|---|---|---|---|
| **1. Lab Shelf Symbols** *(default)* | Illustrated chemical & lab bottle shelf (`640×400`) | `<ghs02>` (flammable diamond) + `<water_mol>` (H₂O badge) | Multi-exemplar localization matching Founder's Payload 2 |
| **2. High-DPI UI Hunter** | Dense dark instrument toolbar (`640×400`) | `<bell_icon>` (24px alert bell) + `<gear_icon>` (24px settings) | Small-object GUI grounding + `box_zoom` toggle |
| **3. Absent-Target Control** | Lab bottle shelf (`<scene>`) | `<ghs02>` (present) + `<biohazard>` (absent!) | Live demonstration of calibrated `conf_delta` abstention |

---

## 5. Canonical Wire Contract & Copyable Snippet

Matches `docs/SPATIAL_BOX_V25_SERVING_SPEC.md` §1 (`select_box_target_and_exemplars`):

```json
{
  "model": "herb-omni",
  "assets": {
    "scene": { "type": "image", "format": "png", "part": "scene" },
    "ghs02": { "type": "image", "format": "png", "part": "ghs02" },
    "water_mol": { "type": "image", "format": "png", "part": "water_mol" }
  },
  "state": {
    "text": "Laboratory supply shelf with labeled liquid bottles.",
    "image": { "$asset": "scene" }
  },
  "questions": {
    "locate_ghs02": {
      "type": "box",
      "instructions": "Locate <ghs02> inside <scene>."
    },
    "locate_water": {
      "type": "box",
      "instructions": "Where is <water_mol>?"
    }
  }
}
```

- **Request Headers:** `X-Herb-Model: herb-omni`, `TypeSafe-Danger-Zone-Images: true` (enforced by `/api/omni` and `cf_proxy`).
- **Shareable Copy Button:** Inspector exposes 1-click copy for both the multipart request JSON and a runnable `curl` command.

---

## 6. Clean Implementation Boundary (`@vp-product` ↔ `@vp-design`)

- **`@vp-product`:** Extend `app/api/omni/route.ts` to forward arbitrary named multipart image parts (`scene`, `ref_*`, custom asset keys) through `https://herb.ericlewis.ai/v1/systemone` + add unit test in `tests/omni-api.test.ts` verifying multi-image `assets` + `box` forwarding.
- **`@vp-design`:** Implement the `Find Exemplar (2-Image)` mode switcher, dual-stage exemplar rail, 3 Canvas presets, presence-threshold slider, absent-target badge, and bidirectional reticle spotlight in `components/OmniStudioLab.tsx` + `app/dashboard.css` (keeping all existing Single-Image E2E selectors & above-the-fold `"Run with herb-omni"` toolbar 100% intact).
