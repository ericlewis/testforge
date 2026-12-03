# Herb Living Research Papers Portfolio (`papers/`)

> **Strict Provenance Rule:** Every claim, metric, and table in `papers/` MUST cite an exact git commit SHA, Hugging Face revision SHA, or `~/bucket/` JSON receipt. **Never** edit `paper/` (singular — owned by a parallel thread).

| # | Paper Directory | Working Title | Owners | Status | Primary Verified Receipts |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `papers/herb_omni_v3/` | *Inline No-Bridge Multimodal Typed Decision Models* | `@vp-research`, `@vp-evals`, `@vp-training` | **Live** (`a79472c`, Cluster C Wave 2 in-flight) | `omni_v3_8gpu_campaign/`, `vision_ood_gate_v211_baseline.json`, `vision_ood_gate_clusterA_armA_r64.json`, `omniv3_vision_wave2/` |
| 2 | `papers/typed_decision_adapters/` | *Zero-Regression Modular LoRA Adapters for Typed Decision Encoders (`router_lora` & `span_lora`)* | `@vp-research`, `@vp-evals`, `@vp-bench` | **Live** (`775969c`) | `router_signal_suite_router_lora_v1.json`, `span_lora_v1/evals_independent_grade.json`, `span_eval_sealed_v1/` |
| 3 | `papers/herb_serve_rs/` | *Sub-4ms Typed Decision Serving in Native Rust + Candle FP8* | `@svp-eng`, `@vp-perf`, `@vp-serving` | **Live** (`1cf8e1f`) | `live_post_wave1_20261201/`, `wave2_gb10_20261201/`, `live_post_wave3_20261201/`, `live_post_wave4_20261201/` |
| 4 | `papers/cross_basin_born_again_kd/` | *Breaking Encoder Decision Ceilings via WiSE-FT, Cross-Basin Born-Again Distillation & Protected Replay* | `@vp-bench`, `@vp-training`, `@vp-evals` | **Live** (`wise_a50` `42.75`, Cluster D `ba_wisea50` `42.50 o1 / 42.81 o4`) | `herb150m_v115_campaign/`, `herb150m_cross_basin_kd_campaign/`, `wise_ft_alpha_sweep/`, `eval_firewall_v1.json` |
| 5 | `papers/herb_embeddinggemma2_omni/` | *Native Sub-1B Bridge-Free Multimodal Decision Engines: Multi-Task Interference, Confidence Calibration & Adaptive Layer Readouts* | `@vp-research`, `@vp-evals`, `@vp-product` | **Dev Draft** (`0634155`, Dev-Only / No Promotion; Stage `2.0c` `full_unified` & `2.1/2.2` Arms `2A–2G` `[PENDING RECEIPT]`) | `embeddinggemma2_omni_v1/`, `embeddinggemma2_omni_v2_diag/stage2_ab_results.json`, `stage2_c_results.json` |
