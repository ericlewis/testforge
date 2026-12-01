# Herb Living Research Papers Portfolio (`papers/`)

> **Strict Provenance Rule:** Every claim, metric, and table in `papers/` MUST cite an exact git commit SHA, Hugging Face revision SHA, or `~/bucket/` JSON receipt. **Never** edit `paper/` (singular — owned by a parallel thread).

| # | Paper Directory | Working Title | Owners | Status | Primary Verified Receipts |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `papers/herb_omni_v3/` | *Inline No-Bridge Multimodal Typed Decision Models* | `@vp-research`, `@vp-evals`, `@vp-training` | Active (Wave 2 Cluster C running) | `omni_v3_8gpu_campaign/`, `vision_ood_gate_v211_baseline.json`, `vision_ood_gate_clusterA_armA_r64.json`, `omniv3_vision_wave2/` |
| 2 | `papers/typed_decision_adapters/` | *Zero-Regression Modular LoRA Adapters for Typed Decision Encoders (`router_lora` & `span_lora`)* | `@vp-bench`, `@vp-research`, `@vp-evals` | **Draft v0.1 Live** (`main.tex`) | `router_signal_suite_v114.json`, `router_signal_suite_router_lora_v1.json`, `span_lora_v1/evals_independent_grade.json`, `span_eval_sealed_v1/` |
| 3 | `papers/herb_serve_rs/` | *Sub-4ms Typed Decision Serving in Native Rust + Candle FP8* | `@svp-eng`, `@vp-perf`, `@vp-serving` | Queued | `live_post_wave1_20261201/`, `wave2_gb10_20261201/`, `live_post_wave3_20261201/` |
| 4 | `papers/cross_basin_born_again_kd/` | *Breaking Encoder Decision Ceilings via WiSE-FT, Cross-Basin Born-Again Distillation & Protected Replay* | `@vp-training`, `@vp-evals`, `@vp-bench` | Queued (Cluster C `wise_a50` DI 0.3 + Cluster D) | `herb150m_v115_campaign/`, `wise_ft_alpha_sweep/`, `eval_firewall_v1.json` |
