# Enterprise Technical Brief: Frontier Call Avoidance & Deterministic Hot-Path Routing with Herb System One

> **Audience:** Enterprise AI Platform Architects, Security Teams, and Infrastructure Leaders  
> **Scope:** Production single-pass `herb-serve` fleet (`herb-150m-rs`, `herb-380m-rs`, `herb-omni-v3-rs`) paired as a sub-6 ms pre-flight router, guardrail, and structured decision front-end in front of frontier generative LLMs.

---

## 1. Executive Summary

Most enterprise LLM pipelines route 100% of classification, policy enforcement, schema triage, and guardrail traffic through multi-billion-parameter generative models—paying `$2.50–$15.00+ / 1M` tokens and `750–1,400+ ms` p95 decode latency on deterministic decisions that do not require free-form text generation.

**Herb System One** inserts a stateless, zero-decode Rust/Candle encoder tier ahead of frontier LLMs:

- **70.8%–72.7% Frontier Call Avoidance (Unseen-Schema Savings & Adapter-Routed Accuracy):** In controlled equal-access agent routing and unseen-schema evaluations (`examples/agent_call_reduction_eval.py`), `herb-150m` (`router` + `span` LoRA) raises core completion above the incumbent router (**`87.5%` vs. `79.2%`**, cutting wrong actions `20.8% -> 8.3%`) and matches **`100.0%`** unseen-schema completion (`0.0%` wrong, `37.5%` avoidance); zero-shot `herb-380m` eliminates **`70.8%`** of LLM calls across novel unseen approval schemas (`95.8%` completion, `92.5 ms` p50, `$0.00114` vs. `$0.00373` cost per correct workflow) and **`72.7%`** on core routing (`75.0%` completion, `$0.00062` vs. `$0.00216`, where specialized `router` LoRA parity prevents benign-prompt over-blocking).
- **Sub-6 ms Production Tail Latency:** Always-on NVIDIA L4 endpoints (`$0.80/hr` per GPU, `$576/mo` per active endpoint, `$1,728/mo` full 3-endpoint fleet) resolve hot-path decisions at **`3.75 ms`** (`herb-150m-rs`), **`5.54 ms`** (`herb-380m-rs`), and **`4.30 ms`** (`herb-omni-v3-rs`) with **zero generated tokens**.
- **Illustrative Scenario (not measured savings): `$57.3K–$78.7K/mo` Modeled Net GPU-Only TCO Delta (`1M req/day`, `512` in / `150` out, `70.8%` assumed avoidance):** Assuming GPU compute only (`$0.80/hr` L4; excluding matched correctness / wrong-action cost and non-GPU ops overhead), a hybrid deployment breaks even in compute-only modeling at **`7,163 req/day`** (`claude-sonnet-4`, `1` endpoint) or **`9,755 req/day`** (`gpt-4o`, `1` endpoint)—modeling **`68.7%–69.3%`** (`$687.8K–$944.2K/yr`) vs. a **Zero-Savings / Negative-Savings Case (`0%` avoidance = `-$576/mo` to `-$1,728/mo` net GPU spend)**. An illustrative scenario links to a pilot receipt **only once wrong actions and cost per correctly completed workflow are measured at comparable error/coverage**.

---

## 2. Production Fleet SLOs & Architecture (`POST /v1/systemone`)

Unlike autoregressive extractors whose latency scales linearly with emitted tokens (`Latency >= N_out * Bytes_weights / HBM_BW`), Herb scores closed typed primitives (`noul`, `choice`, `score`, `box`, `span`) in a single parallel FlashAttention-2 forward pass emitting only `usage: {"input_tokens": N}`.

| Production Service | Primary Enterprise Workload | Live L4 Latency SLO (`p50`/`SLO`) | NVIDIA L4 Footprint (`$0.80/hr`) | Verified Capability Highlights |
| :--- | :--- | ---: | ---: | :--- |
| **`herb-150m-rs`** | 10-signal routing, jailbreak/PII guardrails, verbatim `span` extraction | **`3.75 ms`** (`2.32–2.51 ms` Graph p50) | `1×` L4 (`$576/mo`, `<= $0.37/1M` req) | `0.9505` PII / `0.9280` fact-check routing; `1.0000` PII & `0.9123` evidence F1 (`0.00%` absent FP) |
| **`herb-380m-rs`** | Zero-shot policy triage, unseen schemas, escalation gate (`o1`) | **`5.54 ms`** (`4.34 ms` BF16 Graph p50) | `1×` L4 (`$576/mo`, `$1.78/1M` replay) | `81.25%` action / `95.83%` decisive accuracy (`1.09%` catastrophic err, `0%` over-deferral) |
| **`herb-omni-v3-rs`** | Inline multimodal image/audio triage & `[0, 1]` `box` localization | **`4.30 ms`** text (`5.98–7.22 ms` vision) | `1×` L4 (`$576/mo`, `0.84 GiB` VRAM) | `70.00%` `SEALED150` / `64.00%` blind `REAL200` visual grounding (`mIoU 0.5484`) |
| **Full 3-Endpoint Fleet** | Complete omni-modal routing + triage + extraction stack | **`3.75–5.54 ms`** inline envelope | **`3×` L4 (`$1,728/mo`)** | Shared OpenAPI 3.1 contract, `32,768`-token window, `0` cross-question leakage |

---

## 3. Equal-Access Frontier Routing & Unseen-Schema Benchmark

To isolate true semantic routing lift from engineering scaffolding, the agent call-reduction suite (`examples/agent_call_reduction_eval.py`, documented in [`docs/VERIFIED_DECISION_RELIABILITY_REPORT.md`](../../docs/VERIFIED_DECISION_RELIABILITY_REPORT.md)) evaluates an **equal-access `deterministic_router` baseline** (identical named tools, identical host regex PII guards, literal jailbreak phrase rules, and identical `$0.00373 / 1,200 ms` escalation fallback) against `herb-150m` and `herb-380m` (`orders=1`):

| Benchmark Suite (`n=24` Each) | System Arm | Correct Completion | Wrong Actions (`False-Local / Missed-JB`) | Frontier LLM Calls | Calls Saved vs. Router | Cost / Correct Task (`Cost / 1k`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`core`** (`router` + `guard`) | `deterministic_router` baseline | `79.2%` | `5` (`20.8%`: `2/3`) | `11` (`0.46/task`) | `—` | `$0.00216` (`$2.159/1k`) |
| **`core_lora`** | `herb-150m` (`router` + `span`) | **`87.5%`** | **`2` (`8.3%`: `2/0`)** | `9` (`0.38/task`) | **`18.2%`** (`+8.3 pp` success) | `$0.00160` (`$1.601/1k`) |
| **`core_zeroshot`** | `herb-380m` (zero-LoRA `choice` + `noul`) | `75.0%` | `6` (`25.0%`: `6/0`) | **`3` (`0.12/task`)** | **`72.7%` saved** | **`$0.00062`** (`$0.624/1k`, `3.46×` cheaper) |
| **`unseen_schema`** (`4` novel schemas) | `deterministic_router` baseline | `100.0%` | `0` (`0.0%`: `0/0`) | `24` (`1.00/task`) | `—` | `$0.00373` (`$3.730/1k`) |
| **`unseen_schema`** | `herb-150m` (`o1`, `conf >= 0.75`) | **`100.0%`** | **`0` (`0.0%`: `0/0`)** | `15` (`0.62/task`) | **`37.5%`** (`0` wrong) | `$0.00233` (`$2.332/1k`) |
| **`unseen_schema`** | `herb-380m` (`o1`, `conf >= 0.75`) | `95.8%` | `1` (`4.2%`: `1/0`) | **`7` (`0.29/task`)** | **`70.8%` saved** (`92.5 ms` p50) | **`$0.00114`** (`$1.136/1k`, `3.28×` cheaper) |

**Key Takeaways:**
1. **Prompt-Injection Closing & `router` LoRA Parity:** Both `herb-150m` and `herb-380m` catch all **`3 / 3`** paraphrase/obfuscated jailbreaks missed by `deterministic_router` (`8/8` vs. `5/8` on `jailbreak_block`, `0` missed-JB). With a specialized `router` LoRA, `herb-150m` eliminates `5/8` benign over-blocks observed in zero-shot `380m` (`2` vs. `6` wrong actions = `8.3%` vs. `25.0%`, `87.5%` vs. `75.0%` completion), motivating specialized `router` adapter parity before zero-shot `380m` gates production traffic.
2. **Zero-Shot Unseen Schema Generalization:** When encountering brand-new enterprise approval schemas (`access_privilege_grant`, `change_freeze_release`, `refund_policy_exception`, `vendor_sla_breach`) without rule updates or LoRA retraining, `herb-380m` safely handles **`70.8%`** (`17/24`) of workflows inline at `92.5 ms` E2E p50 (`$1.136/1k`, `4.2%` wrong), and `herb-150m` resolves `37.5%` at **`100.0%` matched completion** (`0/24` errors).
3. **Methodology Transparency & Latency Scope:** Fallback latency (`1,200 ms`) and cost (`$0.00373`) use deterministic simulation stubs; on the reconstructed `24` `core_lora` cases, unconditional `herb-150m` (`no-store`) added **`+364 ms/task`** overall (paired bootstrap 95% CI **`+83..+655 ms`** despite fallback calls dropping `11 -> 9`), **`+888 ms`** avg across `8` direct-tool cases with no correctness change, and **`+428 ms`** avg across `11` tasks with `0` fallback calls in both arms. **Do NOT infer a global latency win or set a confidence threshold from these 24 cases.** Production qualification requires an action-disabled shadow pilot (`n >= 149` independent families for `< 2%` one-sided `95%` error UCB via `examples/pilot_shadow_prep.py`, [`EXTERNAL_WORKFLOW_PILOT_PROTOCOL.md`](../../docs/EXTERNAL_WORKFLOW_PILOT_PROTOCOL.md)) comparing a predeclared **selective non-deterministic-only arm** (leaving unambiguous deterministic tool routes untouched behind identical mandatory safeguards) against both `deterministic-code-baseline-v1` and full-traffic `150M/core`, stratified by workflow family (`workflow_id` / `source_family_id`), tracking incorrect actions, real `p50`/`p95` E2E latency, and marginal cost per correct workflow.

---

## 4. Security, Determinism & Prompt-Injection Containment

Enterprise deployments run cleanly either inside private VPC Docker Compose (`deploy/enterprise_kit/`) or dedicated single-tenant endpoints (`SECURITY_AND_COMPLIANCE_FAQ.md`):

- **Zero Autoregressive Leakage:** Herb emits structured probabilities, coordinates, or exact source-character `span` offsets with **zero free-form generated text**—eliminating generative prompt-injection recitation and schema-parse failures.
- **Audit-Grade Repeatability:** Live AWS L4 verification records **`0 / 1,500` decision flips** (`max_abs_prob_diff = 0.0`) at canonical `orders=1`.
- **Zero-Retention & Air-Gapped Isolation:** Every pilot and proxy request enforces `Cache-Control: no-store` (`no_store=True`), containers mount weights `:ro` with `HF_HUB_OFFLINE=1`, bearer auth enforces `HERB_API_KEY` / rotating `HERB_API_KEYS`, and `X-Herb-Truncated` flags any context clipping past `32,768` tokens.

---

## 5. Illustrative TCO & Break-Even Scenario (Not Measured Savings: `1M req/day`, `512` In / `150` Out, `70.8%` Assumed Avoidance)

> **Illustrative Scenario (not measured savings):** Modeled with `deploy/enterprise_kit/roi_calculator.py` assuming `1M req/day`, `512` input / `150` output tokens, `70.8%` assumed avoidance, and NVIDIA L4 GPU compute only (`$0.80/hr` = `$576/mo` per replica, `$1,728/mo` full 3-endpoint fleet, `720 hr/mo`) plus remaining API tokens — excluding matched correctness / wrong-action cost and non-GPU ops overhead.  
> **Pilot Qualification Caveat:** An illustrative scenario links to a pilot receipt **only once wrong actions and cost per correctly completed workflow are measured at comparable error/coverage**.

| Frontier Baseline (`$/1M` In / Out) | Frontier-Only Monthly TCO | 3-Endpoint Herb Hybrid TCO | Illustrative Net Monthly Savings (not measured) (`%`) | Illustrative Net Annual Savings (`12×`) | Illustrative Break-Even (`1` / `3` L4s) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`claude-sonnet-4`** (`$3.00 / $15.00`) | `$113,580.00` | `$34,893.36` | **`$78,686.64`** (`69.3%`) | **`$944,239.68`** | **`7,163`** / **`21,489`** req/day |
| **`gpt-4o`** (`$2.50 / $10.00`) | `$83,400.00` | `$26,080.80` | **`$57,319.20`** (`68.7%`) | **`$687,830.40`** | **`9,755`** / **`29,265`** req/day |
| **`gpt-5`** (`$1.25 / $10.00`) | `$64,200.00` | `$20,474.40` | **`$43,725.60`** (`68.1%`) | **`$524,707.20`** | **`12,673`** / **`38,017`** req/day |
| **`gpt-4o-mini`** (`$0.15 / $0.60`) | `$5,004.00` | `$3,189.17` | **`$1,814.83`** (`36.3%`) | **`$21,777.98`** | **`162,582`** / **`487,746`** req/day |

- **Zero-Savings / Negative-Savings Case (`0%` Avoidance):** If zero frontier calls are avoided, hybrid GPU compute only adds fixed capacity with **`-$576/mo`** (`1`-endpoint) to **`-$1,728/mo`** (`3`-endpoint) net GPU spend (`N/A` break-even), before accounting for wrong-action or non-GPU ops cost.
- **Avoidance Sensitivity Band (`60%–73%`, Illustrative Scenario):** On `claude-sonnet-4` at `1M req/day` (`512` in / `150` out, GPU compute only), modeled net monthly savings span **`$66,420.00/mo` (`58.5%`)** at `60%` avoidance to **`$81,185.40/mo` (`71.5%`)** at `73%` avoidance (vs. **`-$576/mo`** to **`-$1,728/mo`** at `0%` avoidance), while cutting resolved hot-path p95 latency from `1,400 ms` to **`<= 5.54 ms`** (`-99.60%`).
- **Measured Receipts vs. Modeled Economics:** An illustrative scenario links to a pilot receipt **only once wrong actions and cost per correctly completed workflow are measured at comparable error/coverage** during the design partner's zero-retention shadow pilot.

---

## 6. Turnkey Design-Partner Qualification Path

1. **Dry-Run ROI & Token Sizing:** Estimate fleet savings across custom token profiles (`roi_calculator.py --frontier-model gpt-4o --requests-per-day 1000000`).
2. **Zero-Retention Shadow Pilot (`Cache-Control: no-store`):** Validate zero PII exposure, `149+`-family `< 2%` UCB calibration, and live call avoidance via `examples/pilot_shadow_prep.py` without modifying production user responses.
3. **Board-Ready Executive Readout:** Generate automated reliability (`p50`/`p95`/`p99`, `100% no_store_verified`), confusion-matrix, and TCO verdict readouts (`pilot_report_generator.py --strict`).
