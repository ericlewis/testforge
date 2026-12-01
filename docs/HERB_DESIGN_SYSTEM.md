# Herb Visual Identity & Design System ("Botanical Precision")

> Canonical brand, color, typography, motion, and component craft specification across all TestForge & Herb surfaces:
> - **Herb Playground** (`https://herb.ericlewis.ai/` — `ericlewis/typesafe-playground`)
> - **Herb Drives & Decision Labs** (`https://drive.ericlewis.ai/` — `~/playgrounds/herb-drive/`)
> - **TestForge Workbench** (`src/testforge/box/ui_template.py`)
> - **Future Swarm HQ UI**

---

## 1. Brand Thesis: Botanical Precision

Herb is **System One intelligence**: small, fast (`~5ms` GPU), calibrated, typed, and inspectable.
The interface should feel like a **precision field instrument printed on warm architectural paper** — never generic purple/pink SaaS, never cluttered prompt-chatboxes, and never leftover TypeSafe magenta (`#ad267e` / `#e74cbc`).

- **Voice:** Crisp, editorial, transparent, confident. *"Small judgments. Clear decisions."* *"Herb chooses. Code carries it out."*
- **Two Harmonized Registers (One Family):**
  1. **Editorial Paper (Light)** — default for `herb.ericlewis.ai` (light mode) and `drive.ericlewis.ai` (Astra 3D, Decision Lab, Driving Lab). Warm stone ground, deep botanical ink, Herb Forest primary, Signal Terracotta kinetic accents.
  2. **Instrument Obsidian (Dark)** — default for `TestForge Workbench`, `Fable HUD`, and `herb.ericlewis.ai` (dark mode). Deep botanical obsidian ground, translucent glass hairlines, Luminous Emerald and Signal Coral telemetry.

---

## 2. Canonical Brand Mark (`h.`)

Replace TypeSafe's isometric hot-pink cube (`mark.jpg`) and `demo01`'s `T` favicon across all surfaces with a single crisp vector monogram:

```svg
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40" fill="none">
  <rect width="40" height="40" rx="10" fill="#1A5C48"/>
  <path d="M12.5 10.5V29.5M12.5 20.5C12.5 16.9 15.1 14.5 18.6 14.5C22.1 14.5 24.5 16.9 24.5 20.8V29.5"
        stroke="#FCFBF7" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="30" cy="27.5" r="2.6" fill="#CBEB86"/>
</svg>
```

- **Light register badge:** Forest `#1A5C48` square (`rx=10`), Warm White `#FCFBF7` `h` stroke, Botanical Lime `#CBEB86` period dot.
- **Kinetic/Driving variant:** Terracotta `#D4522A` badge with `#FCFBF7` `h.` mark when signaling live motion (`Herb Drives 3D`).
- **Dark instrument badge:** Deep Emerald `#133B2E` with `#3CD08C` border glow and `#CBEB86` dot.

---

## 3. Canonical Color Tokens

### 3.1 Light Register (Editorial Paper)

| Token | Value | Role |
|---|---|---|
| `--herb-bg` | `#F5F4EE` | Warm stone page ground |
| `--herb-panel` | `#FCFBF7` | Elevated cards, inputs, drawers |
| `--herb-soft` | `#ECECE3` | Subtle recessed wells, code blocks, table headers |
| `--herb-sidebar` | `#EFEFE7` | Persistent navigation rail |
| `--herb-ink` | `#1F2D27` | Primary body & headline ink (AA/AAA on stone) |
| `--herb-muted` | `#5E6D64` | Secondary copy, eyebrows, timestamps |
| `--herb-line` | `#DCE0D5` | 1px structural borders & hairlines |
| `--herb-forest` | `#1A5C48` | Primary brand accent, links, active nav |
| `--herb-forest-soft` | `#E5F1EC` | Active surface tint, selected pills |
| `--herb-terracotta` | `#D4522A` | Primary kinetic CTA ("Start driving", "Run with herb-omni"), focus ring |
| `--herb-terracotta-soft` | `#F9E8E1` | Warm highlight chip / alert surface |
| `--herb-lime` | `#CBEB86` | Accent dot & dark-card contrast highlights |

### 3.2 Dark Register (Instrument Obsidian)

| Token | Value | Role |
|---|---|---|
| `--herb-bg-dark` | `#0B0F0D` | Botanical obsidian ground |
| `--herb-panel-dark` | `#121916` | Elevated instrument card |
| `--herb-soft-dark` | `#1A231F` | Recessed wells, inputs, hover pills |
| `--herb-sidebar-dark` | `#0E1411` | Navigation rail |
| `--herb-ink-dark` | `#EEF4F0` | Primary text |
| `--herb-muted-dark` | `#8EA398` | Secondary labels & metadata |
| `--herb-line-dark` | `rgba(214, 234, 222, 0.12)` | Crisp instrument hairlines |
| `--herb-emerald-dark` | `#3CD08C` | Primary luminous accent & healthy telemetry |
| `--herb-coral-dark` | `#F26A41` | Kinetic CTA & highlight focus |
| `--herb-lime-dark` | `#CBEB86` | High-contrast metric callout |
| `--herb-sky-dark` | `#5AC8FA` | Eval / calibration / telemetry accent |

### 3.3 Semantic Primitive Palette (Universal Across All Products)

Every Herb UI uses identical visual coding for the four System One primitives so users build instant muscle memory from `herb.ericlewis.ai` to `drive.ericlewis.ai` to Workbench:

| Primitive | Light Foreground / Surface | Dark Foreground / Surface | Visual Representation |
|---|---|---|---|
| `NOUL` | `#1D6B52` / `#E6F4EE` | `#4CE0A0` / `rgba(76, 224, 160, 0.14)` | Calibrated probability meter (`0–100%`) with 50% uncertainty tick |
| `CHOICE` | `#2F5C91` / `#E8F0FA` | `#6EB4FF` / `rgba(110, 180, 255, 0.14)` | Ranked horizontal probability bars (winner highlighted) |
| `SCORE` | `#A86318` / `#FBF0E2` | `#FFB347` / `rgba(255, 179, 71, 0.14)` | Segmented level gauge + normalized score readout |
| `BOX` | `#C44520` / `#FCECE6` | `#FF7A52` / `rgba(255, 122, 82, 0.16)` | Corner-reticle bounding overlay + non-stretched label pill + hover spotlight |

---

## 4. Typography & Rhythm

- **Display / Editorial Headlines:** `Instrument Serif`, `Georgia`, `'Times New Roman', serif` (or crisp tight-tracked sans `-0.03em` in dense workspaces) for expressive hero moments (*"Instinct, in motion."*, *"Small model. Many possibilities."*).
- **UI Sans:** `Inter`, `-apple-system`, `BlinkMacSystemFont`, `'Segoe UI', sans-serif`.
- **Telemetry / Coordinates / Latency / JSON:** `ui-monospace`, `'SFMono-Regular'`, `Menlo`, `Consolas`, `monospace` with **`font-variant-numeric: tabular-nums`** on every live counter (`ms`, `km/h`, `%`, `tokens`, `DI 0.3`).
- **Minimum Touch & Focus Accessibility:** `min-height: 32px` on interactive pills/buttons, `2px solid var(--accent)` focus rings with `3px` offset, `@media (prefers-reduced-motion: reduce)` honored everywhere.

---

## 5. Motion, Telemetry & "Fun / Shareable" Polish Standards

1. **Zero Dead First Paint:** Interactive labs (`OmniStudioLab`, `Decision Lab`, `Herb Drives`) MUST greet the visitor with a vivid, ready-to-run default state — never a blank dashed empty box.
2. **Living Telemetry:** Edge headers (`X-Herb-Upstream`, `X-Herb-Upstream-Ms`, `X-Herb-Cache`, `Server-Timing`) render as a crisp monospaced telemetry pill with a pulsing live emerald dot (distinguishing `HIT` edge cache vs live GPU execution).
3. **Bidirectional Visual Grounding (`box`):** Never render stretched `<text>` inside `preserveAspectRatio="none"` SVGs. Render percentage-positioned HTML reticles with corner brackets, crisp high-contrast pill badges, staggered reveal animation, and hover-sync between boxes and answer cards.
4. **Unified Herb App Switcher:** Every product topbar exposes clean, responsive navigation pills across **Playground**, **Omni Studio**, **Drives 3D**, and **Decision Lab** (never disappearing below `1250px` or relying on unstyled underlined inline links).
5. **Shareable Runs:** Driving sims and multimodal labs support instant 1-click **"Share run"** link copying (preserving `seed`, `traffic`, `model`, or preset in URL params) with tactile toast confirmation.
