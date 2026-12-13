# Certified H0 (`Herb-150M v2`) Official 140,178-Row Decision Index 0.3 Scorecard

| Model | DI 0.3 | Raw Index | Breadth | Knowledge (25.8%) | Language (25.8%) | Retrieval (20.0%) | Tools (18.3%) | Arts (10.0%) | Completed / Status | Latency Med (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| ericlewis/herb-150m (v1.1.4) | **42.94** | 57.20 | 38.56 | 14.18 | 45.41 | 65.55 | 61.71 | 31.31 | 140,178 (`{'ok': 140178}`) | 46.3 |
| Herb-150M v2 H0 (RAW) | **42.99** | 57.83 | 37.95 | 11.64 | 44.09 | 61.91 | 66.59 | 40.21 | 140,178 (`{'ok': 140178}`) | 24.2 |
| Herb-150M v2 H0 (CALIB b=-0.4) | **42.36** | 57.51 | 37.33 | 11.48 | 41.80 | 61.92 | 66.62 | 40.15 | 140,178 (`{'ok': 140178}`) | 25.5 |

## Root Causes Identified from H0 Official 140k Diff
1. **RAGTruth bias threshold bug (`calib.json` `noul.b = -0.4`):** Shifting `noul` log-odds by `-0.4` dropped `CID 59 RAGTruth` F1 skill from `0.3662` (`RAW`) to `0.1512` (`CALIB`), costing `-0.63` full DI (`42.99 -> 42.36`). Fix: pure temperature scaling only (`b = 0.0`).
2. **Flat single-pool bottleneck:** Single mean pool over state + zero cross-attention hurts multi-hop / long-context / counterfactual benchmarks (`MuSR -0.163`, `HoVer -0.107`, `PhishNChips -0.088`, `API-Bank -0.090`).
3. **Knowledge & Arts headroom:** `HLE (0.000)`, `CRUXEval (0.000)`, `GPQA Diamond (0.000)`, `GSM8K (0.052)`, `CLadder (0.076)`, `ChessBench (0.109)`, `MMLU-Pro (0.113)`, `SATA-Bench (0.130)`, `BBH (0.362)` explain >18 points of remaining weighted headroom to `50+`.

## Full 37-Benchmark Breakdown

| CID | Area | Dataset | N | v1.1.4 | H0 RAW | H0 CALIB | Delta RAW vs v1.1.4 | Raw Acc/F1 | MaxDI+ Headroom |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 36 | retrieval | BRIGHT | 220 | 0.2050 | 0.1802 | 0.1808 | -0.0248 | 0.2753 | 2.73 |
| 45 | knowledge | HLE | 501 | 0.0000 | 0.0000 | 0.0000 | +0.0000 | 0.1138 | 2.35 |
| 43 | knowledge | CRUXEval | 570 | 0.0000 | 0.0000 | 0.0000 | +0.0000 | 0.3246 | 2.35 |
| 25 | knowledge | GPQA Diamond | 196 | 0.0816 | 0.0000 | 0.0000 | -0.0816 | 0.2449 | 2.35 |
| 37 | retrieval | Amazon ESCI | 5,000 | 0.3793 | 0.3206 | 0.3210 | -0.0587 | 0.4583 | 2.26 |
| 12 | language | ANLI | 3,200 | 0.2594 | 0.2151 | 0.2172 | -0.0443 | 0.4760 | 2.25 |
| 30 | knowledge | GSM8K | 2,638 | 0.0072 | 0.0519 | 0.0524 | +0.0447 | 0.2153 | 2.22 |
| 42 | language | NLI4CT | 5,500 | 0.1961 | 0.2245 | 0.2241 | +0.0284 | 0.6014 | 2.22 |
| 44 | knowledge | CLadder | 5,000 | 0.1012 | 0.0760 | 0.0752 | -0.0252 | 0.5380 | 2.17 |
| 32 | knowledge | MuSR | 752 | 0.2431 | 0.0803 | 0.0591 | -0.1628 | 0.4215 | 2.16 |
| 31 | knowledge | ChessBench | 5,000 | 0.1550 | 0.1093 | 0.1102 | -0.0457 | 0.1822 | 2.09 |
| 57 | knowledge | MMLU-Pro | 12,032 | 0.1013 | 0.1125 | 0.1129 | +0.0112 | 0.2109 | 2.08 |
| 40 | language | iSarcasmEval | 4,600 | 0.3426 | 0.2750 | 0.2732 | -0.0676 | 0.4364 | 2.08 |
| 33 | knowledge | SATA-Bench | 1,650 | 0.1089 | 0.1304 | 0.1310 | +0.0215 | 0.1418 | 2.04 |
| 59 | language | RAGTruth response-level hallucination | 2,700 | 0.3062 | 0.3662 | 0.1512 | +0.0600 | 0.6943 | 1.82 |
| 2 | tools | ToolRet | 685 | 0.5314 | 0.5302 | 0.5303 | -0.0012 | 0.5932 | 1.72 |
| 38 | language | ACOS | 1,565 | 0.4720 | 0.4336 | 0.4350 | -0.0384 | 0.4512 | 1.62 |
| 28 | knowledge | WinoGrande | 1,267 | 0.3480 | 0.3164 | 0.3180 | -0.0316 | 0.6582 | 1.60 |
| 23 | arts | cfcolor | 5,000 | 0.1454 | 0.0844 | 0.0816 | -0.0610 | 0.5422 | 1.53 |
| 58 | knowledge | BBH fixed-option tasks | 5,507 | 0.3738 | 0.3622 | 0.3603 | -0.0116 | 0.5600 | 1.50 |
| 29 | language | HellaSwag | 10,042 | 0.5584 | 0.4832 | 0.4837 | -0.0752 | 0.6124 | 1.48 |
| 3 | tools | API-Bank | 508 | 0.6971 | 0.6068 | 0.6087 | -0.0903 | 0.6142 | 1.44 |
| 61 | retrieval | HoVer claim verification | 4,000 | 0.6820 | 0.5746 | 0.5766 | -0.1074 | 0.7873 | 1.42 |
| 9 | tools | Home appliance simulator | 88 | 0.1591 | 0.6364 | 0.6364 | +0.4773 | 0.6364 | 1.33 |
| 21 | arts | Humicroedit | 2,628 | 0.3097 | 0.2808 | 0.2801 | -0.0289 | 0.6404 | 1.20 |
| 62 | tools | When2Call MCQ | 3,652 | 0.7700 | 0.6893 | 0.6889 | -0.0807 | 0.7670 | 1.14 |
| 41 | language | VAST | 3,006 | 0.6394 | 0.6136 | 0.6141 | -0.0258 | 0.7424 | 1.11 |
| 50 | arts | Habermas Machine | 1,676 | 0.1696 | 0.3514 | 0.3488 | +0.1818 | 0.5531 | 1.08 |
| 39 | language | FinEntity | 979 | 0.6661 | 0.6898 | 0.6904 | +0.0237 | 0.7891 | 0.89 |
| 64 | arts | New Yorker caption matching | 528 | 0.4957 | 0.4697 | 0.4721 | -0.0260 | 0.5758 | 0.88 |
| 11 | language | ContractNLI | 123 | 0.6650 | 0.7035 | 0.7000 | +0.0385 | 0.7950 | 0.85 |
| 56 | retrieval | PhishNChips phishing decisions | 2,000 | 0.8530 | 0.7650 | 0.7620 | -0.0880 | 0.8825 | 0.78 |
| 20 | arts | BPoMP | 5,000 | 0.5951 | 0.5442 | 0.5447 | -0.0509 | 0.7721 | 0.76 |
| 1 | tools | BFCL | 1,694 | 0.8629 | 0.8430 | 0.8430 | -0.0199 | 0.8837 | 0.57 |
| 22 | arts | POP909-CL | 2,000 | 0.1633 | 0.6823 | 0.6817 | +0.5190 | 0.6848 | 0.53 |
| 4 | retrieval | BANKING77 | 3,080 | 0.9096 | 0.8936 | 0.8941 | -0.0160 | 0.8950 | 0.35 |
| 5 | retrieval | CLINC150+OOS | 5,500 | 0.8954 | 0.9477 | 0.9479 | +0.0523 | 0.9480 | 0.17 |
