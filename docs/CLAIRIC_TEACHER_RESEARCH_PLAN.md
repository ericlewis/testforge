# Cloudflare/clairic (27B / 9B, Apache-2.0) Teacher & Foil Research Plan (`#437`)

- **Owner:** `vp-research` (AI & Science Division)
- **Date:** `2026-12-01`
- **Adapter Code:** [clairic_teacher.py](../src/testforge/data/clairic_teacher.py) (`tests/test_clairic_teacher.py`)

---

## 1. Strategic Opportunity

Cloudflare open-sourced two **100% Apache-2.0** (`commercial_clean`) System One extraction models:
- **`Cloudflare/clairic`** (`Qwen3.8-27B`, multimodal `image-text-to-text`, `xgrammar`-constrained structured extraction)
- **`Cloudflare/clairic-flash`** (`Qwen3.5-9B`, multimodal `image-text-to-text`, fast generative extractor)

They serve **two complementary roles** for TestForge:
1. **Benchmark Foil (`@vp-evals` / `@vp-bench` / `@vp-devrel`):** Empirical latency, VRAM, and cost-per-1M-requests contrast between `0`-output-token bidirectional encoders (`Herb-150M` at **`3.47–10.8ms`**, `0` output tokens) vs `9B–27B` autoregressive `xgrammar` extractors.
2. **Apache-2.0 `commercial_clean` Multimodal & Verbatim-Span Teacher (`@vp-research` / `@vp-training`):** High-precision structured supervision for our two highest-headroom frontiers:
   - **`span_evidence` Exact-F1 Unlock** (lifting `span_evidence` from `1.0000` AUROC / `0.0000` Exact F1 -> **`>= 0.80` Exact F1** while preserving `0%` absent FP and `0.00000000` base diff), and
   - **`Herb-Omni v3` Wave 3 Real-World Multimodal Defect/OCR/Count Pack** (exact paired `(true, false)` `noul` claims + rich positive `infonce_caption` strings for Stage-0.5 Backbone-Through Symmetric InfoNCE!).

---

## 2. Teacher Pipeline 1 — `span_evidence` Verbatim Quote Distillation (`Cloudflare/clairic` 27B)

### Root Cause of `span_evidence` v3 (`1.0000` AUROC, `0.0000` Exact F1)
Our `span_lora_v1` `span_pii` (`1.0000` F1), `span_ner` (`0.8667` F1), and `span_hallucination` (`0.7838` F1) adapters are already live in production (`10.8ms`, `5/5` GO). Only `span_evidence` lagged on Exact F1 because existing QA datasets (e.g., `QASPER` / `CUAD`) mix full paragraphs with loose answer strings rather than tight, verbatim, single-sentence evidence quotes.

### Remedy (`convert_clairic_evidence_record`)
1. Run `Cloudflare/clairic` (`27B`, Apache-2.0) with strict `xgrammar` JSON schema `{"supported": bool, "quotes": [{"label": "evidence", "text": str}]}` over permissive Apache-2.0/MIT/CC-BY technical, policy, and RAG documents (strictly firewall-checked against `eval_firewall_v1.json`).
2. **Strict Anti-Paraphrase Verbatim Gate (`locate_verbatim_span`):** Every `supported=true` quote MUST match verbatim in the source text (producing exact Unicode-scalar `start`/`end` + UTF-16 `utf16_start`/`utf16_end` offsets matching Candle Rust `herb_serve_rs`); any paraphrased/hallucinated teacher quote is **automatically rejected**.
3. Enforce a balanced `30–40%` `supported=false` absent slice (`spans: []`) so `span_evidence` keeps its `1.0000` AUROC and `0.0%` absent FP rate while gaining crisp sentence-boundary Exact F1!

---

## 3. Teacher Pipeline 2 — `omniv3_vision_wave3` Defect/OCR/Count Contrastive Pack (`Cloudflare/clairic` 27B)

### Why `clairic-27B` Fits Backbone-Through Symmetric InfoNCE (`e032387`) Perfectly
Our `$0/hr` `buttercup` Wave 2.5 ablations proved that **Stage-0.5 Backbone-Through Symmetric InfoNCE** breaks No-Bridge vision blindness (`+11.0pp` unseen real-vs-blank lift, `81.25%` `sanity_noul`), and performs best when given **dense, visually grounded captions + exact same-image `(true, false)` contrastive `noul` pairs**:

1. Prompt `Cloudflare/clairic` (`27B`, Apache-2.0) on commercial-clean real-world images (product defects, cracked screens, receipts/OCR, counting scenes) to emit:
   ```json
   {
     "positive_claim": "The smartphone screen has diagonal shatter cracks across the upper glass.",
     "negative_claim": "The smartphone screen is completely intact with no visible cracks.",
     "caption": "Close-up photo of a smartphone with spiderweb cracks across the upper glass."
   }
   ```
2. `convert_clairic_vision_noul_pair` converts every image into:
   - Exact **1:1 balanced** `(true, false)` same-image `noul` pair (eliminating text-prior shortcuts by construction!),
   - Clean positive `infonce_caption` **attached ONLY to the `true` row** (`infonce_caption=None` on `false` rows so negative claims can never poison Stage-0.5 InfoNCE!).
3. Every emitted row carries `license: "Apache-2.0"`, `license_tier: "commercial_clean"` and passes `eval_firewall_v1.json` before inclusion in `omniv3_vision_wave3` / `typed_decisions_master_v2`.
