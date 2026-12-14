# Herb-R 150M (`herb_r_150m_v1`)

Single-encoder-pass, zero-token recurrent decision model (`Herb-R`) certified on Official `apolinario/decision-index --edition 0.3` (140,178 canonical rows).

## Headline Certified Metrics

| Metric | Value |
|---|---:|
| Official DI 0.3 (140,178 rows) | **49.17** (raw `62.21`, breadth `46.13`) |
| Requests / Coverage / Errors | `140178` completed / `1.000` coverage / `0` errors |
| Parameters | `157,551,377` (`157.55M <= 160M`) |
| Generated Tokens | `0` |
| Latency (`seq_len=254`, `bs=1`, `bfloat16`, RTX 5090 CUDA Graph) | `p50 = 2.45 ms`, `p95 = 2.462 ms` (eager `p50 = 20.462 ms`) |
| Calibration (`fixed-3k`, `zero_bias=True`) | `ECE = 0.0482`, `Brier = 0.2093` (`calib.json`: `{"choice": {"T": 0.95}, "noul": {"T": 2.8, "b": 0.0}}`) |
| Sealed `OOD-NewDomains-v1` (2,000 rows) | **`64.4%`** (`ECE = 0.2581`) |

## Transparent Lineage & Comparisons

- **Architecture:** `Herb-R` (`UltraBERT` 24-layer encoder + `T=2` recurrent candidate-conditioned evidence refinement head, with `HerbRotaryEmbedding` FP32/autocast-off phase fix).
- **Weights Initialization & Training:** Initialized from Apache-2.0 `vllm-sr/vela3.1-pico-150m` (`47.17` Official 140k) and distilled/trained with `vela3.1-pico-380m` (`50.51`), `vela3.1-fast` (`51.12`), `GLiDE-9B` (`51.10`), and pure-gold CE; final release checkpoint `soup_18_final_3way` averages `0.40 * stage18/arm18_c2_glide_gold/step_400 + 0.35 * stage17/arm17_c2_pico380_warm (49.10) + 0.25 * stage16/arm16_50plus/step_1200 (48.97)`.
- **Pure-Herb Ablation (No Vela Init/Teachers):** `H0` (`Herb-150M v2` Stage-8) = `42.99` Official 140k; Pure-Herb `Herb-R T=2` (`Arm A`, `soup_arm_a_h3_5050`) = `43.66` (`fixed-3k`), `45.85%` (`OOD-NewDomains-v1`).
- **Baseline Comparison (Official DI 0.3):** `ericlewis/herb-150m v1.1.4` = `42.94`; `vllm-sr/vela3.1-pico-150m` = `47.17`; **`herb_r_150m_v1` = `49.17`** (`+2.00` over `vela3.1-pico-150m`, `+6.23` over `herb-150m v1.1.4`).
- **Contamination Audit:** `toxic_after == 0` (`v41_causal_cladder` & `stage13_cladder_prob` globally excluded); zero post-audit eval collisions.

## Official DI 0.3 Area Breakdown

| Area | Skill | Raw | Coverage | Benchmarks |
|---|---:|---:|---:|---:|
| Knowledge & Reasoning (`knowledge`) | 23.31 | 40.78 | 1.000 | 11 |
| Language Understanding (`language`) | 47.36 | 63.62 | 1.000 | 9 |
| Retrieval & Classification (`retrieval`) | 63.69 | 71.99 | 1.000 | 6 |
| Tools & Automation (`tools`) | 74.31 | 77.49 | 1.000 | 5 |
| Arts & Human Taste (`arts`) | 45.62 | 66.46 | 1.000 | 6 |

## Sealed `OOD-NewDomains-v1` Breakdown

- `sealed_access_control_rbac`: `90.40%`
- `sealed_clinical_triage_protocol`: `34.40%`
- `sealed_contract_clause_precedence`: `50.80%`
- `sealed_supply_chain_routing`: `82.00%`

## All Evaluated Benchmarks (Official 140,178-Row DI 0.3)

| ID | Dataset | Skill | Raw | Coverage | In Index | Requests | Errors |
|---:|---|---:|---:|---:|---|---:|---:|
| 1 | BFCL | 86.13 | 89.73 | 1.000 | True | 1694 | 0 |
| 2 | ToolRet | 50.08 | 56.78 | 1.000 | True | 685 | 0 |
| 3 | API-Bank | 70.50 | 71.06 | 1.000 | True | 508 | 0 |
| 4 | BANKING77 | 90.66 | 90.78 | 1.000 | True | 3080 | 0 |
| 5 | CLINC150+OOS | 94.37 | 94.40 | 1.000 | True | 5500 | 0 |
| 6 | RouterBench | 45.70 | 76.84 | 1.000 | False | 10000 | 0 |
| 9 | Home appliance simulator | 85.23 | 85.23 | 1.000 | True | 88 | 0 |
| 10 | SGD/SGD-X | 0.00 | 26.47 | 1.000 | False | 2500 | 0 |
| 11 | ContractNLI | 66.80 | 77.04 | 1.000 | True | 123 | 0 |
| 12 | ANLI | 28.10 | 52.00 | 1.000 | True | 3200 | 0 |
| 20 | BPoMP | 80.27 | 90.13 | 1.000 | True | 5000 | 0 |
| 21 | Humicroedit | 26.41 | 63.20 | 1.000 | True | 2628 | 0 |
| 22 | POP909-CL | 82.24 | 82.38 | 1.000 | True | 2000 | 0 |
| 23 | cfcolor | 7.49 | 53.74 | 1.000 | True | 5000 | 0 |
| 24 | MMLU | 18.92 | 39.19 | 1.000 | False | 14033 | 0 |
| 25 | GPQA Diamond | 10.20 | 32.65 | 1.000 | True | 196 | 0 |
| 26 | ARC-Easy | 56.83 | 67.63 | 1.000 | False | 2376 | 0 |
| 27 | ARC-Challenge | 34.22 | 50.68 | 1.000 | False | 1172 | 0 |
| 28 | WinoGrande | 35.76 | 67.88 | 1.000 | True | 1267 | 0 |
| 29 | HellaSwag | 51.13 | 63.35 | 1.000 | True | 10042 | 0 |
| 30 | GSM8K | 4.27 | 20.92 | 1.000 | True | 2638 | 0 |
| 31 | ChessBench | 12.28 | 19.46 | 1.000 | True | 5000 | 0 |
| 32 | MuSR | 31.72 | 57.05 | 1.000 | True | 752 | 0 |
| 33 | SATA-Bench | 18.14 | 19.21 | 1.000 | True | 1650 | 0 |
| 34 | SimpleBench | 4.00 | 20.00 | 1.000 | False | 10 | 0 |
| 36 | BRIGHT | 20.30 | 29.55 | 1.000 | True | 220 | 0 |
| 37 | Amazon ESCI | 34.38 | 47.68 | 1.000 | True | 5000 | 0 |
| 38 | ACOS | 44.95 | 46.66 | 1.000 | True | 1565 | 0 |
| 39 | FinEntity | 69.69 | 79.39 | 1.000 | True | 979 | 0 |
| 40 | iSarcasmEval | 21.73 | 39.16 | 1.000 | True | 4600 | 0 |
| 41 | VAST | 62.58 | 75.06 | 1.000 | True | 3006 | 0 |
| 42 | NLI4CT | 38.95 | 68.62 | 1.000 | True | 5500 | 0 |
| 43 | CRUXEval | 0.00 | 31.05 | 1.000 | True | 570 | 0 |
| 44 | CLadder | 64.84 | 82.42 | 1.000 | True | 5000 | 0 |
| 45 | HLE | 1.62 | 17.76 | 1.000 | True | 501 | 0 |
| 50 | Habermas Machine | 32.72 | 53.64 | 1.000 | True | 1676 | 0 |
| 56 | PhishNChips phishing decisions | 74.10 | 87.05 | 1.000 | True | 2000 | 0 |
| 57 | MMLU-Pro | 15.44 | 24.82 | 1.000 | True | 12032 | 0 |
| 58 | BBH fixed-option tasks | 60.73 | 72.91 | 1.000 | True | 5507 | 0 |
| 59 | RAGTruth response-level hallucination | 45.45 | 73.69 | 1.000 | True | 2700 | 0 |
| 61 | HoVer claim verification | 65.50 | 82.75 | 1.000 | True | 4000 | 0 |
| 62 | When2Call MCQ | 77.99 | 83.49 | 1.000 | True | 3652 | 0 |
| 64 | New Yorker caption matching | 44.60 | 55.68 | 1.000 | True | 528 | 0 |
