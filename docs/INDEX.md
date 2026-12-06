# TestForge & Herb Documentation Index

> **Canonical Entrypoint** for all specifications, architecture docs, API contracts, design tokens, research roadmaps, and living research papers in TestForge.  
> **Live API Docs:** [`https://herb.ericlewis.ai/docs`](https://herb.ericlewis.ai/docs) · **OpenAPI & Examples:** `docs/openapi_systemone.yaml` · `examples/`  
> **Zero-Drift Guard:** Run `python3 scripts/verify_docs_drift.py` (CI / pre-commit) to validate wire-contract parity against [`deploy/herb_serve_rs/src/api.rs`](../deploy/herb_serve_rs/src/api.rs).

---

## 1. Core Architecture, Product Specs & Mission

| Document | Owner(s) | Status | Summary |
| :--- | :--- | :--- | :--- |
| [INDEX.md](INDEX.md) | `@vp-docs` | **Active** | Canonical categorized index of `docs/`, `papers/`, live docs, and drift guard. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | `@svp-eng`, `@vp-research` | **Active** | System overview and architectural boundaries for TypeSafe-in-a-Box & the HF Decision Forge. |
| [SPEC.md](SPEC.md) | `@vp-product`, `@svp-eng` | **Active** | Operating specification, Step One benchmark gate (`42.75/100`), and Behavior + Use receipts. |
| [IMPLEMENTATION.md](IMPLEMENTATION.md) | `@svp-eng` | **Active** | Five-package delivery plan, engineering decisions, and release gate implementation. |
| [MISSION.md](MISSION.md) | `@coordinator`, `@vp-research` | **Active** | Project thesis, empirical proof summary, and chronological milestone audit. |
| [CORRECTNESS_HANDOFF.md](CORRECTNESS_HANDOFF.md) | `@svp-eng` | **Historical / Handoff** | Prior correctness handoff notes for training admission, quant export, and torch masks. |
| [FOUNDER_MERGE_DIGEST_20261203.md](FOUNDER_MERGE_DIGEST_20261203.md) | `@vp-product`, `@vp-ops` | **Review Packet** | Executive PR review & conflict-free merge sequence across all 37 verified reviewable branches (`ops/*`, `model-science/*`, `gtm/*`), 37-branch dry-run proof (`343 passed`, `36/36` Node, `5/5` hardened papers, E2E middleware->readout pipe, `0` OpSec), and Founder gates. |

---

## 2. Serving, Wire Contracts & Performance

| Document | Owner(s) | Status | Summary |
| :--- | :--- | :--- | :--- |
| [HERB_SPAN_API_CONTRACT.md](HERB_SPAN_API_CONTRACT.md) | `@vp-product`, `@vp-serving`, `@vp-research`, `@vp-design` | **Draft v1.0** | `/v1/systemone` 5th primitive `"type": "span"` API, offset safety, and UX contract. |
| [EG2_SYSTEMONE_API_COMPATIBILITY_SPEC.md](EG2_SYSTEMONE_API_COMPATIBILITY_SPEC.md) | `@vp-docs`, `@vp-serving`, `@vp-devrel` | **Research / Dev-Only (No Promotion)** | `HER-23` unified sub-1B Omni (`google/embeddinggemma-2`, `744M`) `/v1/systemone` zero-breakage API compatibility, alias map, Stage `2.0a` paired `box` calibration contract, breaking-change risks (`noul` polarity, `span`/`router` parity, `prefix_kv`), and `3 -> 1` AWS L4 COGS rollout/rollback plan (`$2.40/hr -> $0.80/hr`). |
| [HER_28_SPAN_AND_ADAPTER_PARITY_SPEC.md](HER_28_SPAN_AND_ADAPTER_PARITY_SPEC.md) | `@vp-docs`, `@vp-research`, `@vp-serving` | **Dev-Only Pre-Train (`HER-28`)** | `span` (`pii`/`ner`/`evidence`/`hallucination`) + `router`/`guardrail_tool` LoRA parity architecture (`H=512` `TaskLoRA` + `SpanBilinearHead`), SentencePiece offset alignment, L4 VRAM trade-offs, and `herb-150m-rs` retirement gate. |
| [HERB_FLIP_EXPLAINER_API_SPEC.md](HERB_FLIP_EXPLAINER_API_SPEC.md) | `@vp-docs`, `@vp-research`, `@vp-serving`, `@vp-product` | **Contract Lock v1.0 (`HER-57`/`58`/`59`)** | Locked 3-Level Faithful Flip Explainer & Evidence Attribution spec: Level 1 `diagnostic` site nomination (`layer_logit_trace`, `token_deltas`, `Δmask_logits`) + `causal_verification` replay schema (`observed_input_edit \| model_sensitivity_verified \| cause_unverified`, sham+semantic gate prerequisite before `HER-58`), Level 2 single-pass `include_evidence_span` + `POST /v1/systemone/explain_flip` + `invariance_guard`, and Level 3 `narrate_flip(receipt, llm_fn)` Python/TS SDK & middleware contract. |
| [SPATIAL_BOX_V25_SERVING_SPEC.md](SPATIAL_BOX_V25_SERVING_SPEC.md) | `@vp-research`, `@vp-serving`, `@vp-evals` | **Active** | `SpatialBoxHead v2.5` multi-image cross-reference & zoom serving contract in `herb-serve`. |
| [HER_16_EG2_CANDLE_SERVING_SPEC.md](HER_16_EG2_CANDLE_SERVING_SPEC.md) | `@vp-ops`, `@vp-serving`, `@vp-research` | **Dev-Only Spec** | `HER-16` `Herb-EmbeddingGemma2` Candle Rust tensor map, `deploy/herb_serve_rs` gap audit, and single-L4 VRAM/latency budget (no prod rollout). |
| [HERB_PRO_V2_SERVING_ARCHITECTURE.md](HERB_PRO_V2_SERVING_ARCHITECTURE.md) | `@vp-ops`, `@vp-serving`, `@vp-research` | **Spec Ready (B200 Validation Gated)** | `Herb-Pro v2` (`Qwen4-35B-A3B`) BF16/FP8/INT4 + Engram VRAM budget, `forward_batched_prefix_fork` (`chunk_size=64`) latency/`$/1M` COGS model, and Founder-gated `$15.51` (`$20` hard cap) phased B200 validation budget. |
| [HERB_380M_DELISTING_RUNBOOK.md](HERB_380M_DELISTING_RUNBOOK.md) | `@vp-serving`, `@vp-ops`, `@vp-docs` | **Ready (Founder Sign-Off)** | `Herb-380M` zero-breakage delisting runbook: `cf_proxy` soft-alias / `410 Gone` cutover, `herb-380m-rs` L4 teardown (`~$0.80/hr` = `~$584/mo`), and `ericlewis/herb-380m` repo disposition. |
| [HERB_380M_LAUNCH_GUIDE.md](HERB_380M_LAUNCH_GUIDE.md) | `@vp-docs`, `@svp-devex`, `@vp-serving` | **Superseded / Delisting (`2026-12-04`)** | Historical `Herb-380M` launch runbook & `2026-12-02` receipts (superseded by [HERB_380M_DELISTING_RUNBOOK.md](HERB_380M_DELISTING_RUNBOOK.md)). |
| [HERB_PERF_REPORT.md](HERB_PERF_REPORT.md) | `@vp-perf` | **Active** | `herb-serve` Rust/Candle inference performance report (delayed-ACK fix, FP8, GB10/L4). |
| [HERB_T4_VS_L4_COGS_ANALYSIS.md](HERB_T4_VS_L4_COGS_ANALYSIS.md) | `@vp-perf` | **Active** | NVIDIA T4 (`sm_75`) vs L4 (`sm_89`) FP8/BF16 COGS and cold-start fleet tiering analysis. |
| [SWARM_HQ_RUNBOOK.md](SWARM_HQ_RUNBOOK.md) | `@vp-ops`, `@svp-eng` | **Active** | Swarm HQ war-room control plane, `founder_inbox.jsonl` bridge, and webhook alerter runbook. |
| [LINEAR_AGENTS_M1_RUNBOOK.md](LINEAR_AGENTS_M1_RUNBOOK.md) | `@vp-ops`, `@svp-eng` | **Pre-Canary (`legacy_mcp`)** | Founder M1 dry-action canary runbook, OAuth manifest bootstrap, immutable runner setup, and `<60s` rollback (`HER-31`). |
| [HIVE_STATUS_IOS.md](HIVE_STATUS_IOS.md) | `@eng-web`, `@vp-design`, `@vp-serving`, `@vp-docs`, `@svp-devex` | **Active** | Company Web Ops Dashboard (`GET /`, `GET /ops`), enriched `hive_status_v1` JSON + SSE API, systemd/Tailscale runbook (`scripts/ops_dashboard_ctl.sh`), and iOS Swift `AsyncBytes` client. |
| [HERB_SIDE_QUESTIONS_KIT.md](HERB_SIDE_QUESTIONS_KIT.md) | `@vp-product`, `@vp-research`, `@vp-docs` | **Active (`HER-61`)** | `HerbSideQuestionsRunner`, zero-dep regularized Glass-Box `SideQuestionCombiner` (`w_i * p(sq_i)` + optional `evidence_span`), DSPy-compatible `Noul` adapter (`{py,mjs,d.ts}`), quickstart, and `1q` vs `1+10q` `bench_side_questions.py` harness. |

---

## 3. Model Architecture, Data & Provenance

| Document | Owner(s) | Status | Summary |
| :--- | :--- | :--- | :--- |
| [HERB_OMNI_V3_NO_BRIDGE_SPEC.md](HERB_OMNI_V3_NO_BRIDGE_SPEC.md) | `@vp-research`, `@vp-serving`, `@vp-training` | **Implemented** | Herb-Omni v3 early-fusion ("No-Bridge") multimodal architecture and serving spec. |
| [HERB_150M_GE2_GRAFT_SPEC.md](HERB_150M_GE2_GRAFT_SPEC.md) | `@vp-serving`, `@vp-research`, `@vp-training` | **Dev-Only Spec (`HER-69`)** | Unified single-checkpoint `Herb-150M v1.1.4 + EG2` (`gemma4_vision`/`gemma4_audio` + `ModalityLoRA` + `SpatialBoxHeadV3`) graft architecture, `0.000000` pure-text bit-invariance, 2-stage training & System One gates, and Rust `config.rs` contract. |
| [OMNI_V3_WAVE3_SPEC.md](OMNI_V3_WAVE3_SPEC.md) | `@vp-research`, `@vp-training` | **Active** | Wave 3 Production-GO vision recipe (`3k–5k` InfoNCE `hi256`, `clairic` KD, decoupled Stage-3 `SpatialBoxHeadV3`). |
| [HERB_380M_SPEC.md](HERB_380M_SPEC.md) | `@vp-research` | **Active** | Herb-380M architecture, Vela3-Fast weight surgery, and super-teacher specification. |
| [FROM_SCRATCH_PRETRAIN_RFC.md](FROM_SCRATCH_PRETRAIN_RFC.md) | `@svp-pretrain`, `@vp-data`, `@vp-pretrain`, `@vp-scaling` | **RFC Ready** | From-scratch System One foundation encoder RFC (`50M/150M/380M/500M`), firewall-cleared 3-stage mixture, `$0/hr` Spark proofs, and `$250/$1k/$5k` Vast tiers. |
| [HERB_TRAINING_COMPRESSION_RECIPE_V1.md](HERB_TRAINING_COMPRESSION_RECIPE_V1.md) | `@vp-research`, `@vp-training`, `@vp-evals`, `@vp-docs` | **Canonical v1.0 (`HER-60`)** | Backbone-agnostic 6-stage training-cycle & data-pipeline compression recipe ([herb_compression_v1.yaml](../configs/recipes/herb_compression_v1.yaml)): data streamlining + Cross-Basin Born-Again KD (`Pass A`/`Pass B`), WiSE-FT souping on `cert_suite_v2`, non-sharpening 6-param calibration (`cal_a[1] >= 0.0`), English-primary `DI 0.3` + one-shot confirm gate, `HER-30` frozen-activation downstream heads, and FinOps guardrails. |
| [QWEN4_50K_KD_RECIPES.md](QWEN4_50K_KD_RECIPES.md) | `@vp-training`, `@vp-research`, `@vp-evals` | **Validated Wave 1 Prep** | Compatibility audit and offline Wave 1 distillation recipes ([qwen4_50k_kd_wave1.yaml](../configs/recipes/qwen4_50k_kd_wave1.yaml)) bridging `qwen4_35b_a3b_50k` Parquets into `herb-150m` (High-K/Reasoning + `fixed-1k` parity gate) and `EG2-Omni` (`arm_2g_modulewise` VQA + multi-image KD with `text_cal_keep_mm_unscaled`). |
| [TYPED_DECISIONS_MASTER_V1.md](TYPED_DECISIONS_MASTER_V1.md) | `@vp-data`, `@vp-training` | **Active** | `typed_decisions_master_v1` manifest-driven 13-key unified datapack architecture. |
| [HERB_PROVENANCE.md](HERB_PROVENANCE.md) | `@vp-research`, `@vp-docs` | **Active** | Complete Herb model family provenance graph from foundations and Tern waves to v1.1.x & Omni. |
| [V115_RESEARCH_ROADMAP.md](V115_RESEARCH_ROADMAP.md) | `@vp-research` | **Active** | Herb-150M v1.1.5 & frontier multimodal research roadmap (DI 0.3 ceiling & KD plans). |
| [JEV_PUBLIC_RESEARCH_AND_HERB_PLAN.md](research/JEV_PUBLIC_RESEARCH_AND_HERB_PLAN.md) | `@vp-research`, `@svp-eng` | **Archive (2026-12-02)** | Public-source research archive on TypeSafe Jev architecture and TestForge serving/invariance action plan. |

---

## 4. Audits, Benchmarks & Submissions

| Document | Owner(s) | Status | Summary |
| :--- | :--- | :--- | :--- |
| [VELA3_ULTRAVBERT_AUDIT.md](VELA3_ULTRAVBERT_AUDIT.md) | `@vp-research` (`ic-vela-audit`) | **Complete** | Forensic engineering audit of `UltraVBERT`, `vela3-fast-vision`, and `vela3-fast`. |
| [ROUTER_SIGNAL_SUITE_AUDIT.md](ROUTER_SIGNAL_SUITE_AUDIT.md) | `@vp-data`, `@vp-evals` | **Complete** | Per-source license audit, schema analysis, and zero-leakage eval blueprint for `router-signal-suite`. |
| [EXTERNAL_BENCHMARK_SCORECARD.md](EXTERNAL_BENCHMARK_SCORECARD.md) | `@vp-evals`, `@vp-bench` | **Auto-Rendered** | Auto-rendered benchmark scorecard from `~/bucket/` JSON receipts (`scripts/render_benchmark_scorecard.py`). |
| [COMPETITIVE_WAR_ROOM_SCORECARD_20261205.md](COMPETITIVE_WAR_ROOM_SCORECARD_20261205.md) | `@vp-docs`, `@vp-evals`, `@vp-product` | **Complete (`2026-12-06` Updated)** | Final war-room scorecard + `2026-12-06` follow-on tranche (`#81`–`#84`, all **`HOLD_DO_NOT_PROMOTE`**): `HER-64` (`~$576/mo` saved), `HER-67` (`43.05` `10k_snap` -> `42.91` `25K wise_a080`, `sealed_gate` `3/10` hold), `HER-68` (VQA KD hold), `HER-69` (`v2` `1,690`-tensor `0.0` text diff + MM hold), `HER-70` (Run 2 `900/900` converged, `ACOS 0.7906`, `DI 31.53` / `Retrieval -8.52 pp` hold), competitor baselines, 6 invariants, and settled `$0.00/hr` Vast ledger (`$21.6270` Dec 6 tranche, `$239.4058 -> $193.3531` total). |
| [receipts/herb_150m_ge2_graft_eval_v1.md](receipts/herb_150m_ge2_graft_eval_v1.md) | `@vp-serving`, `@vp-evals` | **Receipt (`#63`)** | Single-checkpoint H100 evaluation receipt (`herb_150m_ge2_graft_v2`): `0.0` pure-text diff (`7,649` Qs), `94.00%` gated `multi_image_box_cert_v2`, `83.75%` gated `real_box_cert_v2` (`26/320` FP), `71.25%` `audio_decision_sealed_v1`, and open `28.12%` `realworld_multimodal_v2` VQA gap. |
| [receipts/herb_150m_ge2_graft_eval_v2.md](receipts/herb_150m_ge2_graft_eval_v2.md) | `@vp-serving`, `@vp-evals` | **Receipt (`#82`, `HOLD`)** | Remediated `mm_head` + split-receipt-verified H100 run (`64342976`, `$2.4640`): `Structural Pass: True` (`0.0` diff across `1,000/1,000` `fixed-1k` rows / `7,739` Qs), `Photo Provenance: VERIFIED`, `EG2 Processor: verified_nonempty_asset_manifest`, `HOLD_DO_NOT_PROMOTE` on MM panels. |
| [VERIFIED_DECISION_RELIABILITY_REPORT.md](VERIFIED_DECISION_RELIABILITY_REPORT.md) | `@vp-product`, `@vp-docs`, `@svp-devex` | **Active** | Verified reliability receipts (`0/1,500` live repeatability, Workflow Replay v1, `0.000017` cross-Q isolation, `32K` fix, sealed Diag 1 baseline & Track 1A Brier/invariance ladder). |
| [EXTERNAL_WORKFLOW_PILOT_PROTOCOL.md](EXTERNAL_WORKFLOW_PILOT_PROTOCOL.md) | `@vp-product` | **Prep Ready (`HER-32`)** | Pre-registered External Workflow Pilot protocol, deterministic code baseline, scoped `149`-family Use denominator rules, and isolated shadow prep receipts (founder-gated). |
| [PARTNER_PILOT_INTAKE_GUIDE.md](PARTNER_PILOT_INTAKE_GUIDE.md) | `@vp-product` | **Internal Draft (`HER-32`)** | Design-partner onboarding guide for `.csv`/`.jsonl` intake schema, zero-PII & `permission_scope` admission, Behavior vs Use receipts, and the `149`-family `<2%` 95% UCB bar. |
| [DECISION_INDEX_SUBMISSION_PACKET.md](DECISION_INDEX_SUBMISSION_PACKET.md) | `@vp-bench`, `@vp-evals` | **Turnkey / Gated** | Turnkey Decision Index 0.3 / 0.4 leaderboard submission packet for `ericlewis/herb-150m`. |

---

## 5. Design System & UX

| Document | Owner(s) | Status | Summary |
| :--- | :--- | :--- | :--- |
| [HERB_DESIGN_SYSTEM.md](HERB_DESIGN_SYSTEM.md) | `@vp-design` | **Active** | "Botanical Precision" visual identity, color, typography, motion, and component specification. |
| [herb-tokens.css](herb-tokens.css) | `@vp-design` | **Active** | Canonical CSS custom properties shared across Playground, Drives, Workbench, and Swarm HQ. |
| [HERB_MULTI_IMAGE_BOX_UX.md](HERB_MULTI_IMAGE_BOX_UX.md) | `@vp-design`, `@vp-product` | **Active** | Dual-image cross-reference `box` UX spec (`SpatialBoxHead v2.5`) for Omni Studio. |

---

## 6. Developer Experience, OpenAPI, Cookbooks & Model Cards (Division 3)

| Artifact | Owner(s) | Status | Summary |
| :--- | :--- | :--- | :--- |
| Live Interactive Docs (`https://herb.ericlewis.ai/docs`) | `@vp-docs`, `@vp-design` | **Active** | Interactive `/docs` portal, Run Live Explorer (`Server-Timing` + `input_tokens`-only), and `/docs/openapi.json`. |
| `docs/openapi_systemone.yaml` & `docs/openapi_systemone.json` | `@vp-devrel` | **Active** | Canonical OpenAPI 3.1.0 specification matching `deploy/herb_serve_rs/src/api.rs` bit-for-bit (`4` paths, `32` schemas). |
| `docs/SYSTEM_ONE_VS_GENERATIVE_EXTRACTORS.md` | `@vp-devrel`, `@vp-evals`, `@vp-bench` | **Active** | Latency, VRAM, and COGS comparison of zero-output-token System One vs 9B–27B autoregressive extractors (`Cloudflare/clairic-flash`). |
| `docs/model_cards/herb-150m/README.md` | `@vp-devrel` | **Published (Live)** | Receipt-backed Hugging Face model card for `ericlewis/herb-150m` (`42.94` DI 0.3, Wave 7 `2.32–3.72 ms` L4, `router` + `span_*`). |
| `docs/model_cards/herb-380m/README.md` | `@vp-devrel` | **Published (Live)** | Receipt-backed Hugging Face model card for `ericlewis/herb-380m` (`47.92 o1 / 48.64 o4` DI `0.3`, `4.34 ms` live AWS L4, rev `a5985448`). |
| `docs/model_cards/herb-380m/README.template.md` | `@vp-devrel` | **Staged (Template)** | Pre-launch Hugging Face model card staging template for `ericlewis/herb-380m` (gated pre-launch snapshot). |
| `docs/model_cards/herb-omni-v3/README.md` | `@vp-devrel` | **Published (Live)** | Receipt-backed Hugging Face model card for `ericlewis/herb-omni-v3` (`70.00%` `SEALED150` / `64.00%` blind `REAL200`, `044bdd2` live Rust cert, rev `ec64f901`). |
| `docs/model_cards/herb-omni-fp8/README.md` | `@vp-devrel` | **Staged (Local)** | Receipt-backed Hugging Face model card for `ericlewis/herb-omni-fp8` (vision, audio, `box`, backticks). |
| `docs/model_cards/herb-240m-vl/README.md` | `@vp-devrel` | **Staged (Local)** | Receipt-backed Hugging Face model card for `ericlewis/herb-240m-vl` (vision-language OOD ECE). |
| `docs/model_cards/PUBLISH_CHECKLIST.md` | `@vp-devrel` | **Staged (Gated)** | Founder HF Hub release packet with SHA-256 inventory, receipts, and dry-run `hf upload` commands. |
| `examples/` (`clients/`, `middleware/`, `benchmark_systemone_latency.py`, `pilot_shadow_prep.py`, `efficiency_frontier_harness.py`, `agent_call_reduction_eval.py`, `router_10_signal/`, `span_pii_hallucination_guard/`, `multimodal_image_qa_box/`) | `@vp-devrel`, `@eng-devrel`, `@vp-product` | **Active** | Zero-dependency Python/TS clients, drop-in LangGraph / Python ASGI / TS Edge / Cloudflare AI Gateway middleware, live latency & `o1` efficiency frontier harnesses, isolated shadow pilot prep, agent call-reduction eval, and runnable cookbooks. |
| `docs/CLAIRIC_TEACHER_RESEARCH_PLAN.md` | `@vp-research` | **Active** | Apache-2.0 `Cloudflare/clairic` teacher distillation plan for verbatim span & contrastive vision pairs. |

---

## 7. Living Research Papers (`papers/`)

All living research papers follow the strict provenance rule in [`papers/INDEX.md`](../papers/INDEX.md) (every claim cites an exact git SHA, HF revision SHA, or `~/bucket/` JSON receipt).

| # | Paper Directory | Working Title | Owners | Status |
| :---: | :--- | :--- | :--- | :--- |
| 1 | [`papers/herb_omni_v3/`](../papers/herb_omni_v3/main.tex) | *Inline No-Bridge Multimodal Typed Decision Models* | `@vp-research`, `@vp-evals`, `@vp-training` | **Live** (`51c1318` / `044bdd2`) |
| 2 | [`papers/typed_decision_adapters/`](../papers/typed_decision_adapters/main.tex) | *Zero-Regression Modular LoRA Adapters for Typed Decision Encoders (`router_lora` & `span_lora`)* | `@vp-research`, `@vp-evals`, `@vp-bench` | **Live** (`775969c`, `c6db22f`) |
| 3 | [`papers/herb_serve_rs/`](../papers/herb_serve_rs/main.tex) | *Sub-4ms Typed Decision Serving in Native Rust + Candle FP8* | `@svp-eng`, `@vp-perf`, `@vp-serving` | **Live** (`1cf8e1f`) |
| 4 | [`papers/cross_basin_born_again_kd/`](../papers/cross_basin_born_again_kd/main.tex) | *Breaking Encoder Decision Ceilings via WiSE-FT, Cross-Basin Born-Again Distillation & Protected Replay* | `@vp-bench`, `@vp-training`, `@vp-evals` | **Live** (`wise_a50` `42.75`, Cluster L `47.92 o1 / 48.64 o4`) |
| 5 | [`papers/herb_embeddinggemma2_omni/`](../papers/herb_embeddinggemma2_omni/main.tex) | *Native Sub-1B Bridge-Free Multimodal Decision Engines: Multi-Task Interference, Confidence Calibration & Adaptive Layer Readouts* | `@vp-research`, `@vp-evals`, `@vp-product` | **Dev Draft** (`0634155`, `abcad68`, `e7f3f8b`, `e73d7c2`, `900c5db`, `1cc0cfd`, `0546590`, `128f23d`, `fc45498`, `1e1d285`, `6dbae92`, Dev-Only / No Promotion) |
