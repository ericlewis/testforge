# 01 — Hugging Face Model Compatibility & Earned Defaults

TestForge converts most suitable pretrained Hugging Face text backbones into calibrated, order-invariant typed decision models (`noul`, `choice`, `score` — corresponding to Jev 1.13's three text primitives; multimodal `box`/image primitives require dedicated data, runtime, and acceptance suites before being promised).

---

## 1. Earned Architecture Defaults (Evidence-First)

Before adding head complexity or exotic losses, hold to three empirically earned defaults:

1. **Visibility & Token Budget First (`Sev` finding):** On Banking77, increasing the option-token budget from `256 → 512` doubled base Laya's zero-shot accuracy (`15.8% → 31.2%`). Every forward pass and release scorecard MUST log **Visibility Accounting** (exact state span coverage and whether any option text was truncated).
2. **Compact `CosineSpanHead` as Default (`Small Heads, Strong Decisions v3`, arXiv:2611.15592v3):** Holding Qwen3-0.6B, training sources, and protocol fixed, five readouts all landed in `81.3%–82.0%` in-domain accuracy, and the compact cosine head matched the 27M joint head at ~half the inference latency. Keep `CosineSpanHead` (with zero-WD scale!) as the default; evaluate `HybridSetAttentionHead` (ScalarMix + Attentive Pool + score-gated rank emb + 1-layer SAB + RMSNorm-gated linear readout) as a targeted experimental challenger specifically on ordinal or high-$K$ contrast failures.
3. **Declare the Release Objective — No Single "Best Model" Badge:** In matched 2M-row unseen-development comparisons on UltraBERT-150M, **bare `dmis-lab/UltraBERT-150M`** beat `ericlewis/ultrabert-150m-reranker` on unseen-dev EMA selection (`0.10198` vs. `0.08446`), while the reranker led on Tern and synthetic splits. Publish tradeoffs across populations instead of hiding them under one headline score.

---

## 2. Universal HF Model Family Matrix

| Family | Representative HF Checkpoints | Context | Pos Encoding | Sequence Mode | Default Head | Enc LR / LLRD / WD |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| **Hybrid Local-Global RoPE Encoders** | `dmis-lab/UltraBERT-150M` (bare unseen-dev winner), `UltraBERT-380M`, `ultrabert-150m-reranker`, `UltraBERT-Embed-150M`, `ModernBERT-base/large`, `ettin-encoder-*` | 8K–32K | Dual-$\theta$ RoPE | `tree` (logical local window) | `cosine` default (`hybrid_sab` challenger) | UltraBERT: `1.2e-5` / `0.94` / `0.10`<br>ModernBERT: `2.5e-5` / `0.95` / `0.05` |
| **Full-Attention RoPE Encoders** | `NeoBERT`, `EuroBERT-210m`, `nomic-bert-2048`, `gte-modernbert` | 2K–32K | RoPE | `tree` | `cosine` / `hybrid_sab` | `2.0e-5` / `0.95` / `0.05` |
| **Relative-Bias / Abs-Pos Encoders** | `deberta-v3-base/large`, `roberta-large`, `xlm-roberta-large`, `bge-m3`, `bge-reranker-v2-m3` | 512–8K | Relative bias / abs pos | `tree` (4D SDPA mask + shared logical pos) | `cosine` / `hybrid_sab` | `2.0e-5` / `0.92` / `0.01` |
| **Causal Decoders (0.5B–8B)** | `Qwen3-0.6B/4B`, `Qwen3.5-2B/4B`, `Llama-3.2-1B/3B`, `Gemma-3/4-1B/4B`, `SmolLM3-3B`, `Phi-4-mini`, `EXAONE-4.0-1.2B` | 8K–128K | RoPE (Gemma/Mistral sliding window) | `tree_causal` (KV-cacheable State) or `lm_head` | `cosine` / `hybrid_sab` or `lm_head` | `1.0e-5` full / `1.0e-4` LoRA |
| **Large Causal Decoders / Teachers (14B–35B+)** | `JuneoAI/Laplace-1-Atlas` (27B Apache-2.0), `Qwen3-30B-A3B`, `Qwen3.5-27B` | 32K–128K | RoPE | `lm_head` / CoT-SC teacher | `lm_head` | LoRA `1.0e-4` |

---

## 3. Sequence Topology, Precision & Compatibility Contracts

- **Prefix-Tree Shared Logical RoPE (`sequence="tree"` / `"tree_causal"`):** Places every sibling option at identical logical offset `|S| + |Q_i|` and masks sibling-to-sibling attention → **0.0% choice option-order flip rate** by construction and exact backbone-pass option slicing. Keep `allow_state_to_single_q=False` by default so single-question and multi-question requests produce identical State encodings.
- **FP32 Master Weights Under BF16 Autocast (UltraBERT):** Mandatory per UltraBERT-JEV Section 5.3; keep head pooling, SAB, proper losses, IPS weights, and L-BFGS calibration strictly FP32/FP64.
- **Verify Custom RoPE & FlexAttention Fallback:** Always verify non-monotonic shared `position_ids` on `trust_remote_code` models; fall back automatically to 4D SDPA on CPU/MPS/DeBERTa.
- **Do Not Retrofit Looped Depth:** Confirmed low-ROI on non-looped pretrained backbones (LEV, arXiv:2610.20951).
- **Backward Checkpoint Compatibility:** Gate sequence format behind `decision_config["sequence"]` (`"tree"`, `"tree_causal"`, `"lm_head"`, `"sequential"`).
