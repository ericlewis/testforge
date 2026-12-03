# Herb Living Research Papers Portfolio (`papers/`)

> **Strict Provenance Rule:** Every claim, metric, and table in `papers/` MUST cite an exact git commit SHA, Hugging Face revision SHA, or `~/bucket/` JSON receipt. **Never** edit `paper/` (singular — owned by a parallel thread).

| # | Paper Directory | Working Title | Owners | Status | Primary Verified Receipts |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `papers/herb_omni_v3/` | *Inline No-Bridge Multimodal Typed Decision Models* | `@vp-research`, `@vp-evals`, `@vp-training` | **Live** (`51c1318` / `044bdd2`, `SEALED150` `70.00%` @ `0.00%` FP) | `omni_v3_8gpu_campaign/`, `vision_ood_gate_v211_baseline.json`, `vision_ood_gate_clusterA_armA_r64.json`, `omniv3_vision_wave2/`, `box_adaptive_51c1318_qa_cert_20261202.json`, `herb_omni_v3_rc1_rust_parity_044bdd2_20261202.json` |
| 2 | `papers/typed_decision_adapters/` | *Zero-Regression Modular LoRA Adapters for Typed Decision Encoders (`router_lora` & `span_lora`)* | `@vp-research`, `@vp-evals`, `@vp-bench` | **Live** (`775969c`, `c6db22f`) | `router_signal_suite_router_lora_v1.json`, `router_signal_suite_router_lora_v2.json`, `span_lora_v1/evals_independent_grade.json`, `span_eval_sealed_v1/` |
| 3 | `papers/herb_serve_rs/` | *Sub-4ms Typed Decision Serving in Native Rust + Candle FP8* | `@svp-eng`, `@vp-perf`, `@vp-serving` | **Live** (`1cf8e1f`) | `live_post_wave1_20261201/`, `wave2_gb10_20261201/`, `live_post_wave3_20261201/`, `live_post_wave4_20261201/` |
| 4 | `papers/cross_basin_born_again_kd/` | *Breaking Encoder Decision Ceilings via WiSE-FT, Cross-Basin Born-Again Distillation & Protected Replay* | `@vp-bench`, `@vp-training`, `@vp-evals` | **Live** (`wise_a50` `42.75`, Cluster H `45.45 o1`, Cluster L `47.92 o1 / 48.64 o4`) | `herb150m_v115_campaign/`, `herb150m_cross_basin_kd_campaign/`, `wise_ft_alpha_sweep/`, `eval_firewall_v1.json`, `herb380m_cluster_h_repaired_di03_o1/scores.json`, `herb_380m_v3_campaign/` |
