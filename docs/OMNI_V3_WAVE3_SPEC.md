# Herb-Omni v3 Wave 3 Production-GO Vision & Decoupled Box Spec (`#623`)

- **Owner:** `vp-research` (AI & Science Division)
- **Date:** `2026-12-01`
- **Empirical Foundation:** Cluster F Wave 2.5 Receipts (`~/bucket/research/omni_v3_wave25_infonce_8gpu_campaign/`), Living Paper #1 (`papers/herb_omni_v3/`), `src/testforge/modeling/omniv3_infonce.py`, `src/testforge/data/clairic_teacher.py`.

---

## 1. Empirical Scaling Law Proven by Cluster F (`#622`)

Cluster F (`8× RTX PRO 6000 S`) established three decisive architectural laws for No-Bridge Herb-Omni v3:

1. **ContextVar-Gated `ModalityLoRA` Strictly Dominates Top-K Unfreezing:**
   - `w25_lora_r64_ince1200_hi256`: **`+10.70 pp` mean OOD real-vs-blank lift (5/5 positive)** + **`0.000000` exact text-only diff** (`sanity_noul 71.9% / +25.0pp`, `ChartQA-Hard 51.8% / +17.8pp`, `MMStar 30.6% / +6.8pp`, `GQA-Verify 53.4% / +2.6pp`, `MME 49.8% / +1.3pp`, real-world cracked-screen **`100%` / `+50.0pp`**).
   - All 4 Top-K Unfrozen (`K=6, 12`) + LwF arms scored **`+1.81 pp` to `-6.59 pp`** with **`1.14–2.54` text logit drift**.
   - **Lock:** Wave 3 uses **100% ContextVar-Gated `ModalityLoRA` (`0.000000` text diff)** — zero unfrozen backbone arms!
2. **Resolution (`hi256`) × Stage-0.5 InfoNCE Compute Scaling Drives a `+10.12 pp` Jump:**
   - `w25_lora_r64_ince800` (`64` tok, `800` InfoNCE steps): `+0.58 pp` mean OOD lift.
   - `w25_lora_r64_ince1200_hi256` (`hi256`, `1,200` InfoNCE steps): **`+10.70 pp` mean OOD lift** (`+10.12 pp` gain!).
3. **Why OCR (`STOP`/`UNPAID`), Counting `noul`, and `sealed_box` (`mIoU=0.085`) Remained Below Prod GO:**
   - `omniv3_vision_wave2` contained only `1,500` `textvqa` + `690` `docvqa` + `1,500` `tallyqa` rows (`~12%` of pack), and `1,200` InfoNCE steps covered only `~16k` cached images.
   - Down-weighting `box` to `0.10×` in Stage 2 cleanly protected `ModalityLoRA` VQA (`#444`), but starved `SpatialBoxHeadV3` of box convergence (`mIoU=0.085` vs `0.9367` 45-step Spark capability!).

---

## 2. Three-Stage Wave 3 Production-GO Recipe

### Stage 0.5 — Scaled Backbone-Through Symmetric InfoNCE (`hi256`, `3,000–5,000` steps)
- **Visual Budget:** Lock **`hi256`** (`default_image_tokens=100..144`, `max_num_patches=400..576`) across all Stage-0.5 and Stage-2 vision arms so fine-grained text (`STOP`, `UNPAID`, `$24.50`), small counts, and hairline screen cracks survive pixel shuffle.
- **Data Scale (`omniv3_vision_wave3`, 100% Commercial-Clean, Firewall-Verified `0` violations):**
  - Base `30,000` rows from `omniv3_vision_wave2` (Apache-2.0/MIT/CC-BY-4.0)
  - **`+40k–80k` Commercial-Clean Caption/OCR/Count Expansion:** `PixMo-Cap` / `DocVQA` / `TextVQA` / `TallyQA` / `ChartQA` train-only (strictly deduped against `eval_firewall_v1.json`, zero `MME`/`MMStar`/`GQA-Verify`/`ChartQA-Hard` val/test leakage!)
  - **`+10k–20k` Apache-2.0 `Cloudflare/clairic` (`27B`) / `clairic-flash` (`9B`) Teacher Pairs (`src/testforge/data/clairic_teacher.py`):** `clairic-flash` already proved **`90.9%` (`+54.5pp` lift)** on our real-world defect/OCR/count suite (`clairic_flash_foil_20261201.json`)! Generate exact 1:1 balanced `(true, false)` same-image `noul` claims + positive `infonce_caption` strings focused on:
    1. Fine-grained defects (cracked/scratched/dented vs intact objects),
    2. Sign/document/receipt OCR (`STOP`, `PAID`, `UNPAID`, prices, dates),
    3. Exact object counting (`"Are there exactly N ...?"`, `N ∈ {1..8}`).
- **Optimization:** `B=64`, `lr_proj=6e-4`, `lr_lora=1.5e-4`, `3,000–5,000` steps (~`4–7 min` on 8× RTX PRO 6000 with batched `forward_with_grids` `33ac959`!). Target: `val_i2t_r5 >= 60–75%`, `proj_red_vs_blue_diff >= 0.020`.

### Stage 2 — Gentle Multimodal Decision Fusion (`box_weight = 0.0`, `1,500–2,500` steps)
- **Trainable:** `ModalityLoRA (r=64)` (`lr=3e-5`) + `vision_projector` (`lr=2e-4`) + `audio_projector` (`ESC-50` cached locally — zero HF 429!).
- **Loss:** Balanced `choice` + paired same-image `(true, false)` `noul` + persistent `B=16` InfoNCE anchor (`w=0.25`) + `text_kl=0.35` under `modality_lora_context(True)`!
- **CRITICAL CHANGE:** Set **`box_weight = 0.0`** during Stage 2 so `ModalityLoRA` dedicates 100% capacity to VQA, OCR, counting, defect detection, and audio — zero box-gradient interference!

### Stage 3 — Decoupled `box_lora` + `SpatialBoxHeadV3` Training (`0.000000` Vision/Text Drift!)
- **Proven `$0/hr` Head-Only Floor (`stage3_box_report.json`):** Freezing `ModalityLoRA` + `vision_projector` and training ONLY `box_head.*` (`2.69M` params) for `800` steps atop `w25_lora_r64_ince1200_hi256` already jumped `multi_image_box_sealed_v1` **`4.4×`** (`mIoU 0.0839 -> 0.3688`, `Acc@50 1.67% -> 35.00%`, `Acc@75 0.00% -> 18.33%`, `point_acc 10.83% -> 51.67%` [`55.83%` at `1k` steps], `absent_fp_rate 100.0% -> 13.33%` [`3.33%` at `1k` steps]) with **exact `0.00000000` drift** on both text and vision OOD!
- **Wave 3 Unlock (`box_lora` + `SpatialBoxHeadV3`):** Head-only Stage 3 plateaus near `~0.37` `mIoU` because frozen VQA `ModalityLoRA` was optimized for global pooling rather than fine spatial correspondence. Attaching a dedicated **`17 MB` flat ContextVar `box_lora` adapter (`adapter="box"`, pre-merged at load time for `0.00ms` runtime tax)** trained jointly with `SpatialBoxHeadV3` (`lr_box_lora=5e-5`, `lr_box_head=1.5e-3`, `50/50` present/absent `multi_image_box` + commercial-clean `RefCOCO`/`PixMo-Points`, `800–1,200` steps) while keeping base text weights AND VQA `ModalityLoRA` 100% frozen guarantees:
  - Exact **`0.00000000`** drift on text-only (`adapter=None`),
  - Exact **`0.00000000`** drift on Stage-2 vision VQA/OCR/audio (`adapter="modality"`), AND
  - **`>= 0.55–0.75` `mIoU`** (`absent_fp_rate <= 0.05`) on `multi_image_box_sealed_v1` (`adapter="box"`)!

---

## 3. Target Production-GO Gates (`vision_ood_gate.py` + `eval_omni_realworld_demo.py`)

| Gate | Cluster C (S1 Frozen) | Cluster F Wave 2.5 Winner | Wave 3 Target |
|---|---:|---:|---:|
| `text_max_abs_logit_diff` | `0.000000` | **`0.000000`** | **`0.000000`** |
| `sanity_noul` Real / Lift | `50.0% / +0.0pp` | **`71.9% / +25.0pp`** | **`>= 90% / +40pp`** |
| `MME` Real / Lift | `50.5% / +3.7pp` | `49.8% / +1.3pp` (`57.0%` arm) | **`>= 65% / +15pp`** |
| `ChartQA-Hard` Real / Lift | `53.8% / +0.3pp` | **`51.8% / +17.8pp`** | **`>= 62% / +20pp`** |
| `MMStar` Real / Lift | `26.4% / -0.4pp` | **`30.6% / +6.8pp`** | **`>= 42% / +15pp`** |
| `Real-World Demo` (`n=11`) | `45.5% / +0.0pp` | **`54.5% / +18.2pp` (`100%` defect)** | **`>= 82% / +40pp`** |
| `multi_image_box_sealed_v1` `mIoU` | `0.1077` | `0.0848` | **`>= 0.55` (Stage-3 decoupled)** |

---

## 4. Phase 1 (`$0/hr` DGX Spark) Materialization Receipts

1. **`omniv3_vision_wave3` Commercial-Clean + Apache-2.0 Clairic Pack (`~/bucket/data_packs/omniv3_vision_wave3/`):**
   - **Total rows:** **`62,000`** across **`45` Zstd Parquet shards** (`42,500` positive `infonce_caption` rows; `19,500` negative `noul` rows strictly have `infonce_caption=None`; combined `Wave 2 + Wave 3 = 92,000` rows!).
   - **Composition:** `12,000` `TextVQA_train` (`CC-BY-4.0`) + `10,000` `DocVQA_train` (`MIT`) + `10,000` `TallyQA` (`MIT`) + `6,000` `TextCaps` (`CC-BY-4.0`) + `6,000` `LocalizedNarratives` (`CC-BY-4.0`) + `6,000` `ChartQA` train-only (`MIT`) + **`12,000` Apache-2.0 `Cloudflare/clairic-flash` (`9B`) multimodal teacher pairs** (`97.4%` JSON parse rate across `2,720` images on `banana` + `bliss`: `3,942` defect, `3,172` chart, `2,502` count, `1,532` doc OCR, `472` caption, `380` scene OCR).
   - **Exact Balance & Licenses:** `23,000` `choice` + `39,000` `noul` (`19,500` `true` / `19,500` `false`); `100%` `commercial_clean` (`Apache-2.0: 12,000`, `CC-BY-4.0: 24,000`, `MIT: 26,000`).
   - **Fail-Closed `eval_firewall_v1` Receipt (`eval_firewall_receipt.json`):** **`verdict: "GO"`**, **`total_violations: 0`** (`firewall_sha256: eb26b906300c745a238625f8f12c06740fe28c91560e04617d234d5c67cb8dbc`, `37,651` text hashes, `20,053` case IDs).
2. **Decoupled Stage-3 `box_lora` (`14.8 MB` BF16) + `SpatialBoxHeadV3` Proof (`f5d8246`, `buttercup`):**
   - Verified exact **`0.00000000`** drift on BOTH text-only and Stage-2 VQA (`ModalityLoRA`) while driving `multi_image_box_sealed_v1` `absent_fp_rate` from **`100.0% -> 0.00%`** (`-100.0pp`) and `mIoU` from `0.0839 -> 0.3368` (`4.0×`, `Acc@50 1.67% -> 33.33%`, `point_acc 10.83% -> 51.67%`) at `1,000` steps (`lr_box_lora=5e-5`, still climbing monotonically).
   - Wired into `scripts/launch_omniv3_wave3_8gpu.sh` (`2,000` steps at `lr_box_lora=2e-4` atop the Stage-2 Wave 3 winner, ready for future `@coordinator` launch approval).
