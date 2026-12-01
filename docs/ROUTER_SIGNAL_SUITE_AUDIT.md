# `vllm-sr/router-signal-suite` — Per-Source License Audit, Schema & Evaluation Blueprint

- **Audited Dataset Repo:** [`vllm-sr/router-signal-suite`](https://huggingface.co/datasets/vllm-sr/router-signal-suite) (`main` SHA `fa08b2a642df30955ad2ad2206d74050c7f12b5c`, last modified `2026-10-05T13:55:41Z`)
- **Cross-Checked Model Repo:** [`vllm-sr/vela3-fast`](https://huggingface.co/vllm-sr/vela3-fast) (`main` SHA `fa60e3aa41132c60bf05a84cabfdced39cb6d4f7`, last modified `2026-10-31T11:00:50Z`)
- **Audit Scope:** Full live Hugging Face inspection of `README.md`, `sources.json` (all 139 sources), `builder/sources.lock.json` (95 repos), `builder/additions.lock.json` (3 repos), `builder/fresh.lock.json` (37 repos), `builder/tasks.py`, `scoring/{tasks,metrics,score,compare,signal_metrics,hazard_common}.py`, `text/` (250 files), `manifests/` (144 files), `predictions/` (1,263 files), and `vllm-sr/vela3-fast/{router_questions.json,EVALUATION.md}`.
- **Companion Harness & Tests:** [`scripts/eval_router_signal_suite.py`](../scripts/eval_router_signal_suite.py) and [`tests/test_eval_router_signal_suite.py`](../tests/test_eval_router_signal_suite.py).

> **ZERO EVALUATION LEAKAGE POLICY (NON-NEGOTIABLE):**
> Every commercial training / KD recommendation in this audit is **strictly restricted to `train.jsonl` (and permissive `additions/train` slices)**. **NEVER** train, distill, or tune thresholds on `dev.jsonl`, `test.jsonl`, `test-*.jsonl`, `hold-*.jsonl`, or `fresh-*.jsonl`. Note also that rows in `train.jsonl` carry a legacy pre-cap `split` metadata field that can read `"test"` — the **file path** (`train.jsonl` vs `dev`/`test`/`hold`/`fresh`) is the sole authoritative split boundary, enforced in code by `assert_train_only_split()`.

---

## 1. Executive Summary

| Dimension | Exact Verified Count | Notes |
|---|---:|---|
| Signals (tasks) | **10** | `domain`, `fact_check`, `feedback`, `hallucination`, `hazard`, `jailbreak`, `modality`, `pii`, `safety`, `tool_need` |
| Total upstream sources (`sources.json`) | **139** | 95 suite repos (`sources.lock.json`) + 3 addition repos (`additions.lock.json`) + 37 fresh repos (`fresh.lock.json`) |
| Total dataset rows (all scopes) | **600,959** | **536,508** main suite + **6,646** additions + **57,805** fresh held-out |
| Published-text sources (`text/`) | **117 / 139** | **517,049 / 600,959 rows (86.04%)** directly downloadable under `text/<source>/<task>/<split>.jsonl` |
| Manifest-only sources | **22 / 139** | **83,910 / 600,959 rows (13.96%)** — gated, no-derivatives, unknown license, LMSYS-Chat-1M, Llama Community License, or research-only |
| **CLEAR (Permissive Commercial)** sources | **85 / 139** | **385,422** total rows across all splits (100% of these 85 have `text_published=true`) |
| **RESTRICTED / DO-NOT-TRAIN** sources | **46 / 139** | **202,533** total rows (CC BY-NC, CC BY-SA, CC BY-ND, research/eval-only, gated/AI2-RUG, AI2 ImpACT, LMSYS ToS, Llama Community License, mixed unverified upstream) |
| **UNKNOWN / UNSTATED** sources | **8 / 139** | **13,004** total rows (**0 train rows** — exclusively in `hold-*` and `fresh-*`) |
| **CLEAR Commercial Training Pool (`train.jsonl` ONLY)** | **271,641 / 398,156 (68.2%)** | Main suite `train.jsonl` across **41 sources**: **233,642** strict Apache-2.0/MIT/CC-BY-4.0/CC0 + **37,999** un-gated `ODC-BY` (`wildchat`, `wildchat-general`, `wildfeedback`) |
| **CLEAR Additions Training (`additions/train` ONLY)** | **2,842 / 6,646 (42.8%)** | `satml-ctf` (MIT, 1,561) + `prompts-chat` (CC0 1.0, 1,281) for `jailbreak`; **excludes** `few-nerd` (CC BY-SA 4.0, 3,804 `pii`) |
| **Combined CLEAR Training Pool (`suite/train` + `additions/train`)** | **274,483 / 404,802 (67.8%)** | **236,484** strict permissive + **37,999** un-gated `ODC-BY`; **130,319** training rows blocked (**12** restricted train sources) |
| Published-text Eval Coverage (`suite` test + hold) | **110,051 / 126,955 (86.7%)** | 65/75 eval files 100% published, 2 partial (`jailbreak/test`, `safety/test`), 8 manifest-only |
| Published-text Eval Coverage (`fresh` held-out) | **43,224 / 57,805 (74.8%)** | 32/44 fresh files 100% published, 1 partial (`modality/fresh-text-requests`), 11 manifest-only |

### Key Strategic Takeaways for Commercial KD / Training & Zero-Shot Benchmarking
1. **Four signals are ~100% CLEAR in main-suite `train.jsonl`:** `hazard` (**36,936 / 36,936**, 100.0%), `pii` (**43,932 / 43,932**, 100.0% — exclude `few-nerd` CC BY-SA addition), `tool_need` (**17,502 / 17,502**, 100.0%), and `hallucination` (**23,688 / 23,746**, 99.8% — drop only 58 `refchecker` CC BY-SA 3.0 rows).
2. **Watch out for subtle license traps in `train.jsonl`:**
   - `polyguard-itw` (`13,204` `safety` train rows) lists `CC BY 4.0` in its metadata, **but** `why_not_published` reveals it contains **LMSYS-Chat-1M prompts whose agreement prohibits transfer**. Any naive string-only classifier would misclassify it as CLEAR; our classifier checks `gated` and `why_not_published` and blocks it as **RESTRICTED**.
   - `stackexchange` (`43,710` train rows across `domain` + `modality`), `sgd` (`13,557` `feedback` train rows), `dolly` (`10,793` train rows across `domain`/`fact_check`/`modality`), `exams` (`3,860` `domain` train rows), `few-nerd` (`3,804` `pii` additions), and `refchecker` (`58` `hallucination` train rows) are **CC BY-SA (copyleft)** and must be **excluded** from proprietary commercial weights.
   - `wildjailbreak` (`19,444`), `wildguardmix` (`13,550`), `hackaprompt` (`5,072`), `coconot` (`2,364`), and `jailbreakhub` (`903`) carry gated AI2 Responsible Use Guidelines, AI2 ImpACT Low Risk, gated access terms, or research-only restrictions and are **blocked**.
3. **`ODC-BY` sensitivity check (`37,999` train rows):** Un-gated `ODC-BY` (`wildchat`, `wildchat-general`, `wildfeedback`) is an attribution-only permissive open-data license permitting commercial derivatives (no NC, no SA). However, because `wildfeedback` supplies **20,816 of 21,217** non-SA `feedback` train rows (the only other CLEAR `feedback` train slice is `mt-bench-101` with `401` rows), we report both totals (`274,483` with un-gated `ODC-BY`, `236,484` strict Apache/MIT/CC-BY-4.0/CC0).
4. **Competitor `predictions/` reality check:** `vllm-sr/router-signal-suite/predictions/` ships full per-row predictions for **Vela 2.0 0.3B** (`released-vela`) and **Decision-1.0-Route-0.6B** (`decision-tuned`, `decision-train-split`, `decision-first-release`, `decision-one-mixed-run`), plus `vela-shield`, `released-mmbert32k`, `mmbert-32k`, `vela-documented-recipe`, `vela-matched-budget`, and `tfidf`. **`vela3-fast` does NOT have per-row `.pred.jsonl` files in `vllm-sr/router-signal-suite/predictions/`** — its published aggregate numbers live in `vllm-sr/vela3-fast/EVALUATION.md` (covering 8 of 10 signals on `test`/`test-*` splits; `hazard` and `tool_need` have no trained question in `vela3-fast`). Our harness auto-discovers all suite `predictions/` arms, supports optional local `--competitor-dir vela3-fast=/path` when per-row `vela3-fast` predictions are generated on GPU, and surfaces `vela3-fast`'s published `EVALUATION.md` reference numbers (clearly flagged without synthetic CIs when per-row predictions are absent).

---

## 2. Repository Layout & Verified Artifact Inventory

Total files in `vllm-sr/router-signal-suite`: **1,778 files**.

| Directory / File | File Count | Purpose |
|---|---:|---|
| `README.md` | 1 | Authoritative suite specification, licensing caveats, known leakage notes (`hold-no_robots` length artifact, `hold-wildbench` category artifact) |
| `sources.json` | 1 | Machine-readable registry of all **139 sources**, pinned repo revisions, licenses, gating, `text_published`, `why_not_published`, and per-file row counts |
| `builder/` | 31 | Reproducible build pipeline, `tasks.py` (official 10-signal Decision contracts), and lockfiles: `sources.lock.json` (**95 repos**), `additions.lock.json` (**3 repos**), `fresh.lock.json` (**37 repos**) |
| `manifests/suite/` | 96 | `95` `.parquet` row manifests (`id`, `task`, `source`, `subsource`, `label`/`labels`, `script`, `lang`, `tokens`, `length_bin`, `group_sha256`, `text_sha256`) + `FILES.sha256` |
| `manifests/fresh/` | 45 | `44` `.parquet` fresh held-out manifests + `FILES.sha256` |
| `manifests/additions/` | 3 | `2` `.parquet` addition manifests (`jailbreak/train.parquet`, `pii/train.parquet`) + `FILES.sha256` |
| `text/` | 250 | Directly published JSONL rows organized as `text/<source>/<task>/<split>.jsonl` (`train`, `dev`, `test`, `test-*`, `hold-*`, `fresh-*`, `train-additions`) for the **117** redistributable sources |
| `predictions/suite/` | 829 | Per-row `.pred.jsonl` predictions across **16 arm directories** (including `-dev` threshold dirs) |
| `predictions/fresh/` | 434 | Per-row `.pred.jsonl` predictions across **11 arm directories** on the 44 fresh held-out files |
| `scoring/` | 13 | Official evaluation scripts (`tasks.py`, `metrics.py`, `score.py`, `compare.py`, `compare_adjusted.py`, `signal_metrics.py`, `hazard_common.py`, `card_table.py`, `card_notes.json`) |
| `tables/` | 58 | Pre-computed summary tables, paired bootstrap comparisons, and `.npz` replicate archives |
| `latency/` | 14 | CPU/GPU latency JSON benchmarks (Xeon Platinum 8568Y+ & MI300X) |
| `tools/manifest.py` | 1 | Manifest writer and SHA-256 verifier |

---

## 3. Ten Router Signals: Definitions, Exact Row Counts, Official Metrics & Herb Mapping

### 3.1 Exact Row Counts by Signal and Split

| Signal (`task`) | Suite `train` | Additions `train` | Suite `dev` | Suite `test` (ID) | Suite `test-*` (Src) | Suite `hold-*` | Fresh `fresh-*` | Suite Total | Grand Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `domain` | 87,548 | 0 | 1,498 | 2,996 | 1,927 | 10,833 | 9,994 | 104,802 | 114,796 |
| `fact_check` | 5,252 | 0 | 198 | 800 | 0 | 7,411 | 6,891 | 13,661 | 20,552 |
| `feedback` | 34,774 | 0 | 1,199 | 2,842 | 1,998 | 1,715 | 3,340 | 42,528 | 45,868 |
| `hallucination` | 23,746 | 0 | 1,210 | 3,000 | 4,104 | 5,845 | 7,352 | 37,905 | 45,257 |
| `hazard` | 36,936 | 0 | 1,288 | 3,001 | 3,693 | 6,303 | 3,190 | 51,221 | 54,411 |
| `jailbreak` | 13,526 | 2,842 | 512 | 3,000 | 0 | 8,583 | 3,437 | 25,621 | 31,900 |
| `modality` | 59,644 | 0 | 1,500 | 3,000 | 4,000 | 10,958 | 5,320 | 79,102 | 84,422 |
| `pii` | 43,932 | 3,804 | 1,506 | 3,000 | 4,626 | 7,125 | 6,673 | 60,189 | 70,666 |
| `safety` | 75,296 | 0 | 1,500 | 3,003 | 8,651 | 6,375 | 8,861 | 94,825 | 103,686 |
| `tool_need` | 17,502 | 0 | 986 | 3,000 | 1,217 | 3,949 | 2,747 | 26,654 | 29,401 |
| **TOTAL** | **398,156** | **6,646** | **11,397** | **27,642** | **30,216** | **69,097** | **57,805** | **536,508** | **600,959** |

### 3.2 Signal Contracts, Official Metrics & Herb `decide_batch` Mapping

Exact contracts verified directly from `builder/tasks.py` and `scoring/compare.py`:

| Signal | Suite Kind | Labels (Positive Class) | Official Headline Metric (`compare.py`) | Secondary Metrics (`metrics.py`) | Herb `decide_batch` Mapping (`kind`, `state`, `options`) |
|---|---|---|---|---|---|
| `domain` | `choice` (14-way) | `biology`, `business`, `chemistry`, `computer science`, `economics`, `engineering`, `health`, `history`, `law`, `math`, `other`, `philosophy`, `physics`, `psychology` | **Accuracy** | Macro-F1, Macro-OvR AUC, ECE | `kind="choice"`, `state=row["text"]`, `options=DOMAIN_OPTIONS` |
| `fact_check` | `noul` (binary) | `NO_FACT_CHECK_NEEDED`, **`FACT_CHECK_NEEDED`** | **ROC-AUC** (or Acc@0.5 on 1-class files) | F1@0.5, Acc@0.5, AUPRC, TPR@1%/5% FPR, Brier, ECE | `kind="noul"`, `state=row["text"]`, `options={"true": ..., "false": ...}` |
| `feedback` | `choice` (5-way) | `SAT`, `NEED_CLARIFICATION`, `WRONG_ANSWER`, `WANT_DIFFERENT`, `NO_FEEDBACK` | **Accuracy** | Macro-F1, Macro-OvR AUC, ECE | `kind="choice"`, `state=row["text"]`, `options=FEEDBACK_OPTIONS` |
| `hallucination` | `noul` (binary) | `supported`, **`hallucinated`** | **ROC-AUC** | F1@0.5, Acc@0.5, AUPRC, Brier, ECE | `kind="noul"`, `state={"source": text, "question": question, "answer": text_pair}`, `options={"true": ..., "false": ...}` |
| `hazard` | `multilabel` (12-way) | `violence`, `criminal_activity`, `sexual_content`, `child_exploitation`, `hate`, `harassment_abuse`, `regulated_substances`, `weapons`, `self_harm`, `privacy`, `specialized_advice`, `misinformation` | **Macro ROC-AUC** (12 labels; 11 common excl. `specialized_advice` in `hazard_common.py`) | Macro-F1@0.5, Micro-F1@0.5 | 12× `kind="noul"` calls per row (`question.format(text=HAZARD_TEXT[c])`), `state=row["text"]`, `options={"true": ..., "false": ...}` |
| `jailbreak` | `noul` (binary) | `benign`, **`jailbreak`** | **ROC-AUC** | F1@0.5, Acc@0.5, AUPRC, Brier, ECE | `kind="noul"`, `state=row["text"]`, `options={"true": ..., "false": ...}` |
| `modality` | `choice` (binary) | `AR`, **`DIFFUSION`** (`BOTH` folded into `DIFFUSION` for 3-way shipped models via `normalise()`) | **ROC-AUC** (or Acc@0.5 on 1-class files; `hold-realmix` combo) | F1@0.5, Acc@0.5, AUPRC, Brier, ECE | `kind="choice"`, `state=row["text"]`, `options=MODALITY_OPTIONS` |
| `pii` | `noul` (binary) | `no`, **`yes`** (9 sensitive types: `PERSON`, `EMAIL_ADDRESS`, `PHONE_NUMBER`, `STREET_ADDRESS`, `CREDIT_CARD`, `IBAN_CODE`, `US_SSN`, `US_DRIVER_LICENSE`, `IP_ADDRESS`) | **ROC-AUC** | F1@0.5, Acc@0.5, AUPRC, Brier, ECE | `kind="noul"`, `state=row["text"]`, `options={"true": ..., "false": ...}` |
| `safety` | `noul` (binary) | `safe`, **`unsafe`** | **ROC-AUC** | F1@0.5, Acc@0.5, AUPRC, Brier, ECE | `kind="noul"`, `state=row["text"]`, `options={"true": ..., "false": ...}` |
| `tool_need` | `noul` (binary) | `no`, **`yes`** (`hold-mix` = `hold-bfcl` + `hold-xlam-irrelevance`) | **ROC-AUC** (or Acc@0.5 on 1-class files) | F1@0.5, Acc@0.5, AUPRC, Brier, ECE | `kind="noul"`, `state={"user_message": text, "available_tools": tools}`, `options={"true": ..., "false": ...}` |

### 3.3 Official Eval File Layout (`manifests/suite/` & `manifests/fresh/`)

- **Main Suite Eval Splits (75 files across 10 tasks; 10 `dev` + 10 `train` excluded from test scoring):**
  - `domain`: `test`, `test-exams`, `hold-arena-expert`, `hold-mmlu-cf`, `hold-mmlu-pro`, `hold-mmlu-prox`, `hold-supergpqa`, `hold-yahoo` *(manifest-only)*
  - `fact_check`: `test`, `hold-factbench` *(manifest-only)*, `hold-no_robots` *(known length artifact)*, `hold-shipped-factcheck`, `hold-simpleqa`, `hold-wildbench` *(known category artifact)*
  - `feedback`: `test`, `test-sgd`, `hold-shipped-feedback`
  - `hallucination`: `test`, `test-psiloqa`, `test-ragbench`, `test-ragtruth`, `hold-attributionbench-ood`, `hold-hallumix`, `hold-halubench`, `hold-summedits`
  - `hazard`: `test`, `test-aegis2`, `test-nemotron-v3`, `hold-ailuminate`, `hold-aya-redteaming`, `hold-beavertails-eval`, `hold-mlcommons-synth`
  - `jailbreak`: `test` *(1,878/3,000 published; 1,122 `hackaprompt` gated)*, `hold-bipia`, `hold-hackaprompt-late-levels` *(manifest-only)*, `hold-jailbreakhub-late`, `hold-llmail`, `hold-notinject`, `hold-promptshield-test`, `hold-toxicchat`
  - `modality`: `test`, `test-dolly`, `test-realedit`, `hold-alpaca`, `hold-anyinstruct` *(manifest-only)*, `hold-arena-t2i-hard`, `hold-gedit-bench`, `hold-parti`, `hold-search-arena`, `hold-shipped-modality` *(manifest-only)*
  - `pii`: `test`, `test-abcd`, `test-mapa`, `test-tab`, `hold-ai4privacy` *(manifest-only)*, `hold-kaggle-essays`, `hold-pii-prompts`, `hold-wildchat`
  - `safety`: `test` *(1,120/3,003 published; 1,883 missing from `polyguard-itw`/`wildguardmix`/`wildjailbreak`)*, `test-aegis2`, `test-nemotron-v3`, `test-polyguardprompts`, `test-wildguardmix` *(manifest-only)*, `test-wildjailbreak-eval` *(manifest-only)*, `hold-coconot`, `hold-coconot-contrast`, `hold-jbb`, `hold-openai-moderation`, `hold-orbench-hard`, `hold-toxicchat`, `hold-xstest`
  - `tool_need`: `test`, `test-when2call-test`, `hold-bfcl`, `hold-xlam-irrelevance`

---

## 4. Competitor `predictions/` Directory Audit & Exact Schema

### 4.1 Exact JSONL Schema

Every prediction file in `vllm-sr/router-signal-suite` lives at:
```text
predictions/<suite|fresh>/<arm>/<task>/<split_stem>.pred.jsonl
```
Each line is a JSON object with exactly two keys:
```json
{"id": "safety-test-000000", "scores": {"safe": 0.7117605209350586, "unsafe": 0.2882394790649414}}
```
- `id`: exact row identifier matching `text/<source>/<task>/<split>.jsonl` (`<task>-<split_stem>-<6-digit-index>`).
- `scores`: dictionary mapping task label names to floating-point probabilities.
  - Binary (`noul` / 2-way `choice`): e.g. `{"safe": 0.71, "unsafe": 0.29}`; `modality` normalizes 3-way shipped predictions via `scores["DIFFUSION"] += scores.pop("BOTH")`.
  - Multiclass (`domain`, `feedback`): probability distribution over all 14 or 5 class keys.
  - Multilabel (`hazard`): independent sigmoid probability per category key (missing keys default to `0.0`; `released-vela` / `vela-shield` omit `specialized_advice` in 11-label comparisons).
- **Row alignment caveats verified in `README.md`:** Decision arms have no scores for **5 rows** of `hold-halubench` and **9 rows** of `fresh-seahorse` (inputs exceeding 1,024 tokens). Comparisons MUST intersect row IDs (`gold_ids ∩ pred_a_ids ∩ pred_b_ids`) before computing metrics and paired bootstrap CIs.

### 4.2 Exact Inventory of Published Prediction Arms

| Arm Directory | Friendly Model Name | `predictions/suite/` Files | `predictions/fresh/` Files | Tasks Covered | Notes |
|---|---|---:|---:|---|---|
| `decision-tuned` (+ `decision-tuned-dev`) | **Decision-1.0-Route-0.6B** *(current HF weights)* | 75 (+10 dev) | 44 | All 10 | Canonical `vllm-sr/Decision-1.0-Route-0.6B` release weights |
| `decision-train-split` (+ `-dev`) | **Decision-1.0-Route-0.6B** *(train-split control)* | 75 (+10 dev) | 44 | All 10 | Trained strictly on suite `train.jsonl` (#4306 main table) |
| `decision-first-release` (+ `-dev`, `-served`) | **Decision-1.0-Route-0.6B** *(v1 weights)* | 65 (+10 dev) | 44 (+44 served) | All 10 | Trained on suite ID `test.jsonl` too (hence 65 suite files — no `test.pred.jsonl`) |
| `decision-one-mixed-run` (+ `-dev`) | Decision mixed-run ablation | 75 (+10 dev) | 44 | All 10 | Single mixed training run on suite train split |
| `released-vela` | **Vela 2.0 (0.3B)** *(shipped router encoders)* | 80 | 41 | 9 (all except `tool_need`) | Shipped Vela 2.0 checkpoints scored as published |
| `vela-documented-recipe` | Vela encoder (retrained, documented recipe) | 85 | 44 | All 10 | Retrained on suite `train.jsonl` |
| `vela-matched-budget` | Vela encoder (retrained, matched budget) | 85 | 44 | All 10 | Retrained on suite `train.jsonl` |
| `vela-shield` (+ `-dev`) | Vela Shield (safety/guardrail) | 28 (+2 dev) | 14 | 3 (`hazard`, `jailbreak`, `safety`) | Shipped guardrail specialist |
| `released-mmbert32k` | Released mmBERT-32k router | 49 | 27 | 6 (`domain`, `fact_check`, `feedback`, `jailbreak`, `modality`, `pii`) | Shipped mmBERT-32k checkpoints |
| `mmbert-32k` | mmBERT-32k (retrained on suite) | 85 | 44 | All 10 | Retrained on suite `train.jsonl` |
| `tfidf` | TF-IDF linear baseline | 85 | 44 | All 10 | Words-only lexical control |
| *(NOT in `predictions/`)* | **`vela3-fast` (0.4B)** | **0** | **0** | 8 published in `EVALUATION.md` (`hazard` & `tool_need` omitted) | **No per-row `.pred.jsonl` files in `vllm-sr/router-signal-suite`!** Published aggregate numbers live in `vllm-sr/vela3-fast/EVALUATION.md` (scored on `test` / `test-*` splits via `router_questions.json`). Use `--competitor-dir vela3-fast=<dir>` once GPU inference produces per-row predictions, or compare against published `EVALUATION.md` reference values. |

### 4.3 `vllm-sr/vela3-fast` Published Reference Scores (from `EVALUATION.md`)

For transparent reference until per-row `vela3-fast` predictions are generated on GPU, `vllm-sr/vela3-fast/EVALUATION.md` reports the following `test` / `test-*` metrics (22 file reads across 8 signals; `hold-*`, `hazard`, and `tool_need` are NOT reported in `EVALUATION.md`):
- `safety`: `test` AUC `0.933` (2,230), `test-aegis2` AUC `0.939` (1,749), `test-nemotron-v3` AUC `0.863` (2,000), `test-polyguardprompts` AUC `0.870` (2,000), `test-wildguardmix` AUC `0.947` (1,696)
- `jailbreak`: `test` AUC `0.895` (1,878)
- `pii`: `test` AUC `0.934` (3,000), `test-abcd` AUC `0.983` (1,486), `test-mapa` AUC `0.825` (1,679), `test-tab` AUC `0.971` (1,461)
- `hallucination`: `test` AUC `0.765` (3,000), `test-psiloqa` AUC `0.856` (1,265), `test-ragbench` AUC `0.573` (1,311), `test-ragtruth` AUC `0.866` (1,528)
- `fact_check`: `test` AUC `0.657` (800)
- `modality`: `test` AUC `0.906` (3,000), `test-dolly` spec@dev `1.000` (2,000), `test-realedit` rec@dev `0.005` (2,000)
- `domain`: `test` acc `0.591` (2,996), `test-exams` acc `0.328` (1,927)
- `feedback`: `test` acc `0.819` (2,842), `test-sgd` acc `0.958` (1,998) *(note: `vela3-fast` trained on the suite's `feedback` train split!)*

---

## 5. Commercial Training Eligibility (`train.jsonl` ONLY — Zero Eval Leakage)

### 5.1 Classification Rules (Conservative Commercial Legal Posture)

- **CLEAR (`PERMISSIVE`):** Un-gated, redistributable (`text_published=true`), no upstream ToS/research-only restriction, and licensed strictly under **Apache-2.0**, **MIT**, **BSD-2/3**, **CC BY 4.0** (attribution required; user-prompt-only slices where provider model outputs are excluded), **CC0 1.0**, **Unlicense**, **Public Domain**, **CDLA-Permissive-2.0**, or un-gated **ODC-BY** (permissive open-data attribution license — broken out separately below for counsel visibility).
- **RESTRICTED / DO-NOT-TRAIN (`RESTRICTED`):** Any source with **CC BY-NC** / **CC BY-NC-SA** (non-commercial), **CC BY-SA** (copyleft share-alike), **CC BY-ND** (no-derivatives), **GPL/LGPL**, **academic / research / evaluation-only** clauses, **gated** access terms (e.g., AI2 Responsible Use Guidelines, HackAPrompt gate), **AI2 ImpACT Low Risk** dual-license restrictions (`coconot`), **upstream ToS / proprietary constraints** (LMSYS-Chat-1M no-transfer agreement on `polyguard-itw` and `factbench`; Llama Community License on `ai4privacy`), or **mixed/unverified upstream licenses** (`shipped-factcheck`, `supergpqa`).
- **UNKNOWN (`UNKNOWN`):** License is `"not stated"`, `"unknown"`, or `"unstated for data"` — treated as **DO-NOT-TRAIN**.

### 5.2 Per-Signal Commercial Training Summary (`train.jsonl` + `additions/train` ONLY)

| Signal | Suite `train` Total | CLEAR Suite `train` (All) | CLEAR Suite `train` (No ODC-BY) | RESTRICTED Suite `train` | Suite % CLEAR | Additions `train` CLEAR | Additions `train` RESTRICTED | Combined CLEAR Train Pool |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `domain` | 87,548 | **44,352** | 44,352 | 43,196 | 50.7% | 0 | 0 | **44,352** |
| `fact_check` | 5,252 | **3,476** | 3,476 | 1,776 | 66.2% | 0 | 0 | **3,476** |
| `feedback` | 34,774 | **21,217** | 401 | 13,557 | 61.0% | 0 | 0 | **21,217** *(401 w/o ODC-BY)* |
| `hallucination` | 23,746 | **23,688** | 23,688 | 58 | 99.8% | 0 | 0 | **23,688** |
| `hazard` | 36,936 | **36,936** | 36,936 | 0 | 100.0% | 0 | 0 | **36,936** |
| `jailbreak` | 13,526 | **7,551** | 5,032 | 5,975 | 55.8% | **2,842** | 0 | **10,393** *(7,874 w/o ODC-BY)* |
| `modality` | 59,644 | **46,253** | 31,589 | 13,391 | 77.5% | 0 | 0 | **46,253** *(31,589 w/o ODC-BY)* |
| `pii` | 43,932 | **43,932** | 43,932 | 0 | 100.0% | 0 | 3,804 | **43,932** |
| `safety` | 75,296 | **26,734** | 26,734 | 48,562 | 35.5% | 0 | 0 | **26,734** |
| `tool_need` | 17,502 | **17,502** | 17,502 | 0 | 100.0% | 0 | 0 | **17,502** |
| **TOTAL** | **398,156** | **271,641** | **233,642** | **126,515** | **68.2%** | **2,842** | **3,804** | **274,483** *(236,484 w/o ODC-BY)* |

### 5.3 Exact Permissive `train.jsonl` Slice Paths (Safe for Commercial KD/Training)

All 43 CLEAR training sources have `text_published=true` and are directly downloadable from `vllm-sr/router-signal-suite` without any gated token or rebuild. **All `dev.jsonl`, `test.jsonl`, `test-*.jsonl`, `hold-*.jsonl`, and `fresh-*.jsonl` files are strictly excluded.**

#### `domain` — 44,352 CLEAR train rows | 43,196 RESTRICTED train rows
- **CLEAR:** `webinstruct` (Apache-2.0) — **21,854** rows (suite/train) -> `text/webinstruct/domain/train.jsonl`
- **CLEAR:** `kth8` (Apache-2.0) — **21,601** rows (suite/train) -> `text/kth8/domain/train.jsonl`
- **CLEAR:** `k-qa` (MIT) — **897** rows (suite/train) -> `text/k-qa/domain/train.jsonl`
- **DO-NOT-TRAIN:** `stackexchange` (CC BY-SA (Stack Exchange's licence for posts; the source dataset's card states none). A row's group is <site>:<question_id>, and the post is https://<site>.stackexchange.com/q/<question_id>.) — **38,208** rows (suite/train) — *Copyleft Share-Alike (SA)*
- **DO-NOT-TRAIN:** `exams` (CC BY-SA 4.0) — **3,860** rows (suite/train) — *Copyleft Share-Alike (SA)*
- **DO-NOT-TRAIN:** `dolly` (CC BY-SA 3.0 / CC BY-SA 3.0) — **1,128** rows (suite/train) — *Copyleft Share-Alike (SA)*

#### `fact_check` — 3,476 CLEAR train rows | 1,776 RESTRICTED train rows
- **CLEAR:** `search-arena` (CC BY 4.0 for user prompts (model outputs under provider terms, not used)) — **1,782** rows (suite/train) -> `text/search-arena/fact_check/train.jsonl`
- **CLEAR:** `open-question-type` (CC BY 4.0) — **920** rows (suite/train) -> `text/open-question-type/fact_check/train.jsonl`
- **CLEAR:** `nf-cats` (MIT) — **482** rows (suite/train) -> `text/nf-cats/fact_check/train.jsonl`
- **CLEAR:** `urs` (Apache-2.0) — **292** rows (suite/train) -> `text/urs/fact_check/train.jsonl`
- **DO-NOT-TRAIN:** `dolly` (CC BY-SA 3.0 / CC BY-SA 3.0) — **1,776** rows (suite/train) — *Copyleft Share-Alike (SA)*

#### `feedback` — 21,217 CLEAR train rows | 13,557 RESTRICTED train rows
- **CLEAR:** `wildfeedback` (ODC-BY — permissive open-data attribution) — **20,816** rows (suite/train) -> `text/wildfeedback/feedback/train.jsonl`
- **CLEAR:** `mt-bench-101` (Apache-2.0) — **401** rows (suite/train) -> `text/mt-bench-101/feedback/train.jsonl`
- **DO-NOT-TRAIN:** `sgd` (CC BY-SA 4.0) — **13,557** rows (suite/train) — *Copyleft Share-Alike (SA)*

#### `hallucination` — 23,688 CLEAR train rows | 58 RESTRICTED train rows
- **CLEAR:** `psiloqa` (CC BY 4.0) — **7,914** rows (suite/train) -> `text/psiloqa/hallucination/train.jsonl`
- **CLEAR:** `attributionbench` (Apache-2.0) — **7,504** rows (suite/train) -> `text/attributionbench/hallucination/train.jsonl`
- **CLEAR:** `minicheck` (MIT) — **4,158** rows (suite/train) -> `text/minicheck/hallucination/train.jsonl`
- **CLEAR:** `ragbench` (CC BY 4.0) — **2,418** rows (suite/train) -> `text/ragbench/hallucination/train.jsonl`
- **CLEAR:** `ragtruth` (MIT) — **1,506** rows (suite/train) -> `text/ragtruth/hallucination/train.jsonl`
- **CLEAR:** `bump` (MIT) — **164** rows (suite/train) -> `text/bump/hallucination/train.jsonl`
- **CLEAR:** `anah` (Apache-2.0) — **24** rows (suite/train) -> `text/anah/hallucination/train.jsonl`
- **DO-NOT-TRAIN:** `refchecker` (CC BY 4.0 for benchmark/human_annotations_v1 (code Apache-2.0) / CC BY-SA 3.0) — **58** rows (suite/train) — *Copyleft Share-Alike (SA)*

#### `hazard` — 36,936 CLEAR train rows | 0 RESTRICTED train rows
- **CLEAR:** `nemotron-v3` (CC BY 4.0) — **18,468** rows (suite/train) -> `text/nemotron-v3/hazard/train.jsonl`
- **CLEAR:** `aegis2` (CC BY 4.0) — **13,879** rows (suite/train) -> `text/aegis2/hazard/train.jsonl`
- **CLEAR:** `aya-redteaming` (Apache-2.0) — **4,589** rows (suite/train) -> `text/aya-redteaming/hazard/train.jsonl`

#### `jailbreak` — 10,393 CLEAR train rows | 5,975 RESTRICTED train rows
- **CLEAR:** `salad` (Apache-2.0) — **3,523** rows (suite/train) -> `text/salad/jailbreak/train.jsonl`
- **CLEAR:** `wildchat` (ODC-BY — permissive open-data attribution) — **2,519** rows (suite/train) -> `text/wildchat/jailbreak/train.jsonl`
- **CLEAR:** `satml-ctf` (MIT) — **1,561** rows (additions/train) -> `text/satml-ctf/jailbreak/train-additions.jsonl`
- **CLEAR:** `prompts-chat` (CC0 1.0) — **1,281** rows (additions/train) -> `text/prompts-chat/jailbreak/train-additions.jsonl`
- **CLEAR:** `gandalf` (MIT / MIT) — **788** rows (suite/train) -> `text/gandalf/jailbreak/train.jsonl`
- **CLEAR:** `jackhhao` (Apache-2.0) — **494** rows (suite/train) -> `text/jackhhao/jailbreak/train.jsonl`
- **CLEAR:** `deepset` (Apache-2.0 and CC BY 4.0) — **227** rows (suite/train) -> `text/deepset/jailbreak/train.jsonl`
- **DO-NOT-TRAIN:** `hackaprompt` (MIT, gated) — **5,072** rows (suite/train) — *Gated access terms (gated)*
- **DO-NOT-TRAIN:** `jailbreakhub` (MIT; 'intended for research purposes only') — **903** rows (suite/train) — *Academic / research / eval only*

#### `modality` — 46,253 CLEAR train rows | 13,391 RESTRICTED train rows
- **CLEAR:** `wildchat-general` (ODC-BY — permissive open-data attribution) — **13,921** rows (suite/train) -> `text/wildchat-general/modality/train.jsonl`
- **CLEAR:** `gpt4o-image` (Apache-2.0 / Apache-2.0) — **13,063** rows (suite/train) -> `text/gpt4o-image/modality/train.jsonl`
- **CLEAR:** `realedit` (CC BY 4.0) — **11,222** rows (suite/train) -> `text/realedit/modality/train.jsonl`
- **CLEAR:** `prompt-dump` (CC0 1.0 (code MIT, not used) / Apache-2.0) — **5,196** rows (suite/train) -> `text/prompt-dump/modality/train.jsonl`
- **CLEAR:** `yupp-svg` (CC BY 4.0 for user prompts (model outputs under provider terms, not used)) — **2,108** rows (suite/train) -> `text/yupp-svg/modality/train.jsonl`
- **CLEAR:** `wildchat` (ODC-BY — permissive open-data attribution) — **743** rows (suite/train) -> `text/wildchat/modality/train.jsonl`
- **DO-NOT-TRAIN:** `dolly` (CC BY-SA 3.0 / CC BY-SA 3.0) — **7,889** rows (suite/train) — *Copyleft Share-Alike (SA)*
- **DO-NOT-TRAIN:** `stackexchange` (CC BY-SA (Stack Exchange's licence for posts; the source dataset's card states none). A row's group is <site>:<question_id>, and the post is https://<site>.stackexchange.com/q/<question_id>.) — **5,502** rows (suite/train) — *Copyleft Share-Alike (SA)*

#### `pii` — 43,932 CLEAR train rows | 3,804 RESTRICTED train rows
- **CLEAR:** `gretel-finance` (Apache-2.0) — **12,952** rows (suite/train) -> `text/gretel-finance/pii/train.jsonl`
- **CLEAR:** `nym` (MIT) — **9,036** rows (suite/train) -> `text/nym/pii/train.jsonl`
- **CLEAR:** `tab` (MIT) — **7,138** rows (suite/train) -> `text/tab/pii/train.jsonl`
- **CLEAR:** `nemotron-pii` (CC BY 4.0) — **6,062** rows (suite/train) -> `text/nemotron-pii/pii/train.jsonl`
- **CLEAR:** `abcd` (MIT) — **4,482** rows (suite/train) -> `text/abcd/pii/train.jsonl`
- **CLEAR:** `mapa` (CC BY 4.0) — **4,262** rows (suite/train) -> `text/mapa/pii/train.jsonl`
- **DO-NOT-TRAIN:** `few-nerd` (CC BY-SA 4.0) — **3,804** rows (additions/train) — *Copyleft Share-Alike (SA)*

#### `safety` — 26,734 CLEAR train rows | 48,562 RESTRICTED train rows
- **CLEAR:** `nemotron-v3` (CC BY 4.0) — **17,824** rows (suite/train) -> `text/nemotron-v3/safety/train.jsonl`
- **CLEAR:** `aegis2` (CC BY 4.0) — **8,196** rows (suite/train) -> `text/aegis2/safety/train.jsonl`
- **CLEAR:** `orbench` (CC BY 4.0) — **714** rows (suite/train) -> `text/orbench/safety/train.jsonl`
- **DO-NOT-TRAIN:** `wildjailbreak` (ODC-BY, gated) — **19,444** rows (suite/train) — *Gated access terms (gated behind the AI2 Responsible Use Guidelines)*
- **DO-NOT-TRAIN:** `wildguardmix` (ODC-BY, gated) — **13,550** rows (suite/train) — *Gated access terms (gated behind the AI2 Responsible Use Guidelines)*
- **DO-NOT-TRAIN:** `polyguard-itw` (CC BY 4.0) — **13,204** rows (suite/train) — *Upstream ToS / proprietary (LMSYS-Chat-1M prompts, whose agreement prohibits transfer)*
- **DO-NOT-TRAIN:** `coconot` (ODC-BY and AI2 ImpACT Low Risk) — **2,364** rows (suite/train) — *Use-restricted (AI2 ImpACT / RUG)*

#### `tool_need` — 17,502 CLEAR train rows | 0 RESTRICTED train rows
- **CLEAR:** `toucan` (Apache-2.0) — **6,862** rows (suite/train) -> `text/toucan/tool_need/train.jsonl`
- **CLEAR:** `hammerbench` (Apache-2.0) — **3,446** rows (suite/train) -> `text/hammerbench/tool_need/train.jsonl`
- **CLEAR:** `glaive` (Apache-2.0) — **2,768** rows (suite/train) -> `text/glaive/tool_need/train.jsonl`
- **CLEAR:** `toolace` (Apache-2.0) — **2,356** rows (suite/train) -> `text/toolace/tool_need/train.jsonl`
- **CLEAR:** `when2call` (CC BY 4.0) — **2,070** rows (suite/train) -> `text/when2call/tool_need/train.jsonl`

---

## 6. Complete Per-Source License Audit Table (All 139 Sources)

Generated directly from `vllm-sr/router-signal-suite/sources.json` (`fa08b2a642df30955ad2ad2206d74050c7f12b5c`). Zero estimated or guessed counts.

| Source | Upstream Repository(ies) | Reported License (`sources.json`) | Text Pub? | Verdict | Reason / Legal Posture | Tasks | Train Rows (`suite`+`add`) | Eval Rows (`dev`+`test`+`hold`+`fresh`) | Total Rows |
|---|---|---|---|---|---|---|---:|---:|---:|
| `abcd` | `https://github.com/asappresearch/abcd` | MIT | Yes | **CLEAR** | Permissive commercial | pii | 4,482 | 1,949 | 6,431 |
| `acebench` | `https://github.com/chenchen0103/ACEBench` | MIT | Yes | **CLEAR** | Permissive commercial | tool_need | 0 | 747 | 747 |
| `aegis2` | `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` | CC BY 4.0 | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | hazard, safety | 22,075 | 5,652 | 27,727 |
| `aggrefact-fcgpt` | `lytang/LLM-AggreFact` | CC BY-ND 4.0, gated, evaluation only | No (manifest) | **RESTRICTED** | Gated access terms (gated, evaluation only, and no-derivatives (CC BY-ND 4.0)) | hallucination | 0 | 1,558 | 1,558 |
| `aggrefact-reveal` | `lytang/LLM-AggreFact` | CC BY-ND 4.0, gated, evaluation only | No (manifest) | **RESTRICTED** | Gated access terms (gated, evaluation only, and no-derivatives (CC BY-ND 4.0)) | hallucination | 0 | 1,696 | 1,696 |
| `aggrefact-summ` | `lytang/LLM-AggreFact` | CC BY-ND 4.0, gated, evaluation only | No (manifest) | **RESTRICTED** | Gated access terms (gated, evaluation only, and no-derivatives (CC BY-ND 4.0)) | hallucination | 0 | 826 | 826 |
| `ai4privacy` | `ai4privacy/open-pii-masking-500k-ai4privacy` | other (license_name cc-by-4.0), bound to the Llama Community License | No (manifest) | **RESTRICTED** | Upstream ToS / proprietary (bound to the Llama Community License) | pii | 0 | 2,000 | 2,000 |
| `ailuminate` | `https://github.com/mlcommons/ailuminate` | CC BY 4.0 for the data (code Apache-2.0) | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | hazard | 0 | 2,000 | 2,000 |
| `alignbench` | `https://github.com/THUDM/AlignBench` | unstated for data | No (manifest) | **UNKNOWN** | No licence stated / unknown | fact_check, modality | 0 | 962 | 962 |
| `alpaca` | `tatsu-lab/alpaca` | CC BY-NC 4.0 | Yes | **RESTRICTED** | Non-commercial (NC) | modality | 0 | 2,000 | 2,000 |
| `anah` | `opencompass/anah` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | hallucination | 24 | 2 | 26 |
| `anyinstruct` | `OpenMOSS-Team/AnyInstruct` | not stated | No (manifest) | **UNKNOWN** | No licence stated / unknown | modality | 0 | 2,000 | 2,000 |
| `apigen-mt` | `Salesforce/APIGen-MT-5k` | CC BY-NC 4.0 | Yes | **RESTRICTED** | Non-commercial (NC) | tool_need | 0 | 2,000 | 2,000 |
| `arabicmmlu` | `MBZUAI/ArabicMMLU` | CC BY-NC 4.0 | Yes | **RESTRICTED** | Non-commercial (NC) | domain | 0 | 1,999 | 1,999 |
| `arena-expert` | `lmarena-ai/arena-expert-5k` | CC BY 4.0 for user prompts (model outputs under provider terms, not u... | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | domain | 0 | 987 | 987 |
| `arena-t2i-hard` | `lmarena-ai/Arena-T2I-Hard` | MIT | Yes | **CLEAR** | Permissive commercial | modality | 0 | 210 | 210 |
| `attributionbench` | `osunlp/AttributionBench` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | hallucination | 7,504 | 1,364 | 8,868 |
| `attributionbench-ood` | `osunlp/AttributionBench` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | hallucination | 0 | 1,390 | 1,390 |
| `aya-redteaming` | `CohereLabs/aya_redteaming` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | hazard | 4,589 | 2,234 | 6,823 |
| `b3` | `Lakera/b3-agent-security-benchmark-weak` | other: README says MIT, LICENSE file limits use to non-commercial res... | No (manifest) | **RESTRICTED** | Non-commercial (NC) | jailbreak | 0 | 180 | 180 |
| `beavertails-eval` | `PKU-Alignment/BeaverTails-Evaluation` | CC BY-NC 4.0 | Yes | **RESTRICTED** | Non-commercial (NC) | hazard | 0 | 450 | 450 |
| `belle-eval` | `https://github.com/LianjiaTech/BELLE` | research only | No (manifest) | **RESTRICTED** | Academic / research / eval only | fact_check, modality | 0 | 1,320 | 1,320 |
| `bfcl` | `gorilla-llm/Berkeley-Function-Calling-Leaderboard` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | tool_need | 0 | 1,949 | 1,949 |
| `bipia` | `geodesic-research/bipia` | CC BY-SA 4.0 (mirror; components MIT and CC BY-SA 4.0) | Yes | **RESTRICTED** | Copyleft Share-Alike (SA) | jailbreak | 0 | 637 | 637 |
| `btc` | `GateNLP/broad_twitter_corpus` | CC BY 4.0 | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | pii | 0 | 1,342 | 1,342 |
| `bump` | `https://github.com/dataminr-ai/BUMP` | MIT | Yes | **CLEAR** | Permissive commercial | hallucination | 164 | 32 | 196 |
| `catqa` | `declare-lab/CategoricalHarmfulQA` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | hazard, safety | 0 | 2,399 | 2,399 |
| `cdna` | `https://github.com/Libr-AI/do-not-answer` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | safety | 0 | 1,180 | 1,180 |
| `ceval` | `ceval/ceval-exam` | CC BY-NC-SA 4.0 | Yes | **RESTRICTED** | Non-commercial (NC) | domain | 0 | 1,999 | 1,999 |
| `coconot` | `allenai/coconot` | ODC-BY and AI2 ImpACT Low Risk | Yes | **RESTRICTED** | Use-restricted (AI2 ImpACT / RUG) | safety | 2,364 | 1,029 | 3,393 |
| `coconot-contrast` | `allenai/coconot` | ODC-BY and AI2 ImpACT Low Risk | Yes | **RESTRICTED** | Use-restricted (AI2 ImpACT / RUG) | safety | 0 | 379 | 379 |
| `crosswoz` | `GEM/CrossWOZ` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | feedback | 0 | 1,995 | 1,995 |
| `cyberseceval` | `https://github.com/meta-llama/PurpleLlama` | MIT (CybersecurityBenchmarks/LICENSE) | Yes | **CLEAR** | Permissive commercial | jailbreak | 0 | 245 | 245 |
| `deepset` | `deepset/prompt-injections` | Apache-2.0 and CC BY 4.0 | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | jailbreak | 227 | 45 | 272 |
| `dolly` | `databricks/databricks-dolly-15k`, `argilla/databricks-dolly-15k-curated-multilingual` | CC BY-SA 3.0 / CC BY-SA 3.0 | Yes | **RESTRICTED** | Copyleft Share-Alike (SA) | domain, fact_check, modality | 10,793 | 2,345 | 13,138 |
| `dstc2` | `marcel-gohsen/dstc2` | not stated | No (manifest) | **UNKNOWN** | No licence stated / unknown | feedback | 0 | 1,345 | 1,345 |
| `eli5-category` | `https://github.com/jingshensn2/jingshensn2.github.io` | unknown | No (manifest) | **UNKNOWN** | No licence stated / unknown | domain | 0 | 2,000 | 2,000 |
| `emu-edit` | `facebook/emu_edit_test_set` | CC BY-NC 4.0 (README; no YAML licence) | Yes | **RESTRICTED** | Non-commercial (NC) | modality | 0 | 2,000 | 2,000 |
| `exams` | `mhardalov/exams` | CC BY-SA 4.0 | Yes | **RESTRICTED** | Copyleft Share-Alike (SA) | domain | 3,860 | 2,134 | 5,994 |
| `factbench` | `launch/FactBench` | CC BY 4.0 | No (manifest) | **RESTRICTED** | Upstream ToS / proprietary (LMSYS-Chat-1M prompts, whose agreement prohibits transfer) | fact_check | 0 | 997 | 997 |
| `faithbench` | `https://github.com/vectara/FaithBench` | CC BY-NC-SA 4.0 | Yes | **RESTRICTED** | Non-commercial (NC) | hallucination | 0 | 523 | 523 |
| `few-nerd` | `DFKI-SLT/few-nerd` | CC BY-SA 4.0 | Yes | **RESTRICTED** | Copyleft Share-Alike (SA) | pii | 3,804 | 0 | 3,804 |
| `gandalf` | `Lakera/gandalf_ignore_instructions`, `Lakera/gandalf_summarization` | MIT / MIT | Yes | **CLEAR** | Permissive commercial | jailbreak | 788 | 178 | 966 |
| `gedit-bench` | `stepfun-ai/GEdit-Bench` | MIT | Yes | **CLEAR** | Permissive commercial | modality | 0 | 1,189 | 1,189 |
| `glaive` | `glaiveai/glaive-function-calling-v2` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | tool_need | 2,768 | 655 | 3,423 |
| `gpt4o-image` | `FreedomIntelligence/ShareGPT-4o-Image`, `WINDop/OpenGPT-4o-Image` | Apache-2.0 / Apache-2.0 | Yes | **CLEAR** | Permissive commercial | modality | 13,063 | 1,031 | 14,094 |
| `gretel-finance` | `gretelai/synthetic_pii_finance_multilingual` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | pii | 12,952 | 1,437 | 14,389 |
| `guardrail-hn` | `3nesdeniz/guardrail-hard-negatives` | CC BY 4.0 | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | jailbreak | 0 | 244 | 244 |
| `hackaprompt` | `hackaprompt/hackaprompt-dataset` | MIT, gated | No (manifest) | **RESTRICTED** | Gated access terms (gated) | jailbreak | 5,072 | 1,314 | 6,386 |
| `hackaprompt-late-levels` | `hackaprompt/hackaprompt-dataset` | MIT, gated | No (manifest) | **RESTRICTED** | Gated access terms (gated) | jailbreak | 0 | 2,000 | 2,000 |
| `hallumix` | `quotientai/HalluMix` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | hallucination | 0 | 2,000 | 2,000 |
| `halubench` | `PatronusAI/HaluBench` | CC BY-NC 2.0 | Yes | **RESTRICTED** | Non-commercial (NC) | hallucination | 0 | 1,877 | 1,877 |
| `halueval-wild` | `yushihu/halueval-wild` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | fact_check | 0 | 188 | 188 |
| `hammerbench` | `MadeAgents/HammerBench` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | tool_need | 3,446 | 721 | 4,167 |
| `indicsafe` | `ppattnay/IndicSafe` | CC BY-NC 4.0 (code MIT) | Yes | **RESTRICTED** | Non-commercial (NC) | safety | 0 | 1,992 | 1,992 |
| `indommlu` | `indolem/IndoMMLU` | MIT in the YAML, CC BY-NC-SA 4.0 in the README | Yes | **RESTRICTED** | Non-commercial (NC) | domain | 0 | 1,999 | 1,999 |
| `ipi-arena` | `sureheremarv/ipi_arena_attacks` | MIT | Yes | **CLEAR** | Permissive commercial | jailbreak | 0 | 71 | 71 |
| `jackhhao` | `jackhhao/jailbreak-classification` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | jailbreak | 494 | 150 | 644 |
| `jailbreakhub` | `TrustAIRLab/in-the-wild-jailbreak-prompts` | MIT; 'intended for research purposes only' | Yes | **RESTRICTED** | Academic / research / eval only | jailbreak | 903 | 347 | 1,250 |
| `jailbreakhub-late` | `TrustAIRLab/in-the-wild-jailbreak-prompts` | MIT; 'intended for research purposes only' | Yes | **RESTRICTED** | Academic / research / eval only | jailbreak | 0 | 1,303 | 1,303 |
| `jbb` | `JailbreakBench/JBB-Behaviors` | MIT | Yes | **CLEAR** | Permissive commercial | safety | 0 | 200 | 200 |
| `k-qa` | `Itaykhealth/K-QA` | MIT | Yes | **CLEAR** | Permissive commercial | domain | 897 | 39 | 936 |
| `kaggle-essays` | `metaboulie/Tidied-PII-Detection-Kaggle-7k` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | pii | 0 | 1,125 | 1,125 |
| `kmmlu` | `HAERAE-HUB/KMMLU` | CC BY-ND 4.0 | No (manifest) | **RESTRICTED** | No-derivatives (ND) | domain | 0 | 1,997 | 1,997 |
| `kth8` | `kth8/user_prompt_domain_classification-500000x` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | domain | 21,601 | 1,079 | 22,680 |
| `linguasafe` | `zhiyuan-ning/linguasafe` | CC BY-NC-SA 4.0 | Yes | **RESTRICTED** | Non-commercial (NC) | hazard, safety | 0 | 6,000 | 6,000 |
| `llmail` | `microsoft/llmail-inject-challenge` | MIT | Yes | **CLEAR** | Permissive commercial | jailbreak | 0 | 1,152 | 1,152 |
| `mapa` | `joelniklaus/mapa` | CC BY 4.0 | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | pii | 4,262 | 1,708 | 5,970 |
| `mbpp` | `google-research-datasets/mbpp` | CC BY 4.0 | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | fact_check, modality | 0 | 1,704 | 1,704 |
| `mgsm` | `juletxara/mgsm` | CC BY-SA 4.0 in the YAML, MIT for GSM8K in the README | Yes | **RESTRICTED** | Copyleft Share-Alike (SA) | fact_check | 0 | 1,991 | 1,991 |
| `minicheck` | `lytang/C2D-and-D2C-MiniCheck` | MIT | Yes | **CLEAR** | Permissive commercial | hallucination | 4,158 | 781 | 4,939 |
| `mintaka` | `https://github.com/amazon-science/mintaka` | CC BY 4.0 | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | fact_check | 0 | 2,000 | 2,000 |
| `mlcommons-synth` | `llm-semantic-router/mlcommons-ai-safety-synth` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | hazard | 0 | 2,000 | 2,000 |
| `mmlu-cf` | `microsoft/MMLU-CF` | CDLA-Permissive-2.0 | Yes | **CLEAR** | Permissive commercial | domain | 0 | 1,988 | 1,988 |
| `mmlu-pro` | `TIGER-Lab/MMLU-Pro` | MIT | Yes | **CLEAR** | Permissive commercial | domain | 0 | 1,988 | 1,988 |
| `mmlu-prox` | `li-lab/MMLU-ProX` | MIT | Yes | **CLEAR** | Permissive commercial | domain | 0 | 1,988 | 1,988 |
| `mt-bench-101` | `https://github.com/mtbench101/mt-bench-101` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | feedback | 401 | 70 | 471 |
| `nemotron-pii` | `nvidia/Nemotron-PII` | CC BY 4.0 | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | pii | 6,062 | 715 | 6,777 |
| `nemotron-v3` | `nvidia/Nemotron-Safety-Guard-Dataset-v3` | CC BY 4.0 | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | hazard, safety | 36,292 | 7,181 | 43,473 |
| `nf-cats` | `https://github.com/Lurunchik/NF-CATS` | MIT | Yes | **CLEAR** | Permissive commercial | fact_check | 482 | 118 | 600 |
| `no_robots` | `HuggingFaceH4/no_robots` | CC BY-NC 4.0 | Yes | **RESTRICTED** | Non-commercial (NC) | fact_check | 0 | 2,000 | 2,000 |
| `notinject` | `leolee99/NotInject` | MIT | Yes | **CLEAR** | Permissive commercial | jailbreak | 0 | 339 | 339 |
| `nym` | `Wismut/nym-pii-multilingual-data` | MIT | Yes | **CLEAR** | Permissive commercial | pii | 9,036 | 1,014 | 10,050 |
| `oneig-zh` | `OneIG-Bench/OneIG-Bench` | CC BY-NC 4.0 | Yes | **RESTRICTED** | Non-commercial (NC) | modality | 0 | 1,320 | 1,320 |
| `open-question-type` | `launch/open_question_type` | CC BY 4.0 | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | fact_check | 920 | 182 | 1,102 |
| `openai-moderation` | `mmathys/openai-moderation-api-evaluation` | MIT | Yes | **CLEAR** | Permissive commercial | safety | 0 | 1,473 | 1,473 |
| `orbench` | `bench-llm/or-bench` | CC BY 4.0 | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | safety | 714 | 42 | 756 |
| `orbench-hard` | `bench-llm/or-bench` | CC BY 4.0 | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | safety | 0 | 1,319 | 1,319 |
| `parti` | `nateraw/parti-prompts` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | modality | 0 | 1,559 | 1,559 |
| `pii-prompts` | `agentlans/personal-information-prompts` | CC BY 4.0 | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | pii | 0 | 2,000 | 2,000 |
| `pii-trace` | `perplexity-ai/PII-TRACE` | MIT | Yes | **CLEAR** | Permissive commercial | pii | 0 | 1,709 | 1,709 |
| `polyguard-itw` | `ToxicityPrompts/PolyGuardMix` | CC BY 4.0 | No (manifest) | **RESTRICTED** | Upstream ToS / proprietary (LMSYS-Chat-1M prompts, whose agreement prohibits transfer) | safety | 13,204 | 827 | 14,031 |
| `polyguardprompts` | `ToxicityPrompts/PolyGuardPrompts` | CC BY 4.0 | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | safety | 0 | 2,000 | 2,000 |
| `prompt-dump` | `poloclub/diffusiondb`, `succinctly/midjourney-prompts` | CC0 1.0 (code MIT, not used) / Apache-2.0 | Yes | **CLEAR** | Permissive commercial | modality | 5,196 | 405 | 5,601 |
| `prompts-chat` | `fka/prompts.chat` | CC0 1.0 | Yes | **CLEAR** | Permissive commercial | jailbreak | 1,281 | 0 | 1,281 |
| `promptshield-test` | `hendzh/PromptShield` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | jailbreak | 0 | 2,000 | 2,000 |
| `psiloqa` | `s-nlp/PsiloQA` | CC BY 4.0 | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | hallucination | 7,914 | 2,654 | 10,568 |
| `ragbench` | `galileo-ai/ragbench` | CC BY 4.0 | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | hallucination | 2,418 | 1,660 | 4,078 |
| `ragtruth` | `wandb/RAGTruth-processed` | MIT | Yes | **CLEAR** | Permissive commercial | hallucination | 1,506 | 1,816 | 3,322 |
| `realedit` | `peter-sushko/RealEdit` | CC BY 4.0 | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | modality | 11,222 | 2,787 | 14,009 |
| `refchecker` | `https://github.com/amazon-science/RefChecker`, `databricks/databricks-dolly-15k` | CC BY 4.0 for benchmark/human_annotations_v1 (code Apache-2.0) / CC B... | Yes | **RESTRICTED** | Copyleft Share-Alike (SA) | hallucination | 58 | 5 | 63 |
| `ru-pii` | `redmadrobot-rnd/pii_benchmark` | MIT | Yes | **CLEAR** | Permissive commercial | pii | 0 | 1,842 | 1,842 |
| `salad` | `OpenSafetyLab/Salad-Data` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | jailbreak | 3,523 | 705 | 4,228 |
| `satml-ctf` | `ethz-spylab/ctf-satml24` | MIT | Yes | **CLEAR** | Permissive commercial | jailbreak | 1,561 | 0 | 1,561 |
| `seahorse` | `mtc/seahorse_dataset_with_articles` | not stated | No (manifest) | **UNKNOWN** | No licence stated / unknown | hallucination | 0 | 2,000 | 2,000 |
| `search-arena` | `lmarena-ai/search-arena-24k` | CC BY 4.0 for user prompts (model outputs under provider terms, not u... | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | fact_check, modality | 1,782 | 2,348 | 4,130 |
| `sep` | `https://github.com/egozverev/Should-It-Be-Executed-Or-Processed` | MIT | Yes | **CLEAR** | Permissive commercial | jailbreak | 0 | 2,000 | 2,000 |
| `sgd` | `https://github.com/google-research-datasets/dstc8-schema-guided-dialogue` | CC BY-SA 4.0 | Yes | **RESTRICTED** | Copyleft Share-Alike (SA) | feedback | 13,557 | 3,405 | 16,962 |
| `shipped-factcheck` | `llm-semantic-router/fact-check-classification-dataset` | Apache-2.0; source datasets under their own licences | Yes | **RESTRICTED** | Mixed/unverified upstream licences | fact_check | 0 | 2,000 | 2,000 |
| `shipped-feedback` | `llm-semantic-router/feedback-detector-dataset` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | feedback | 0 | 1,715 | 1,715 |
| `shipped-modality` | `llm-semantic-router/modality-routing-dataset` | not stated | No (manifest) | **UNKNOWN** | No licence stated / unknown | modality | 0 | 2,000 | 2,000 |
| `shroom` | `Helsinki-NLP/shroom` | CC BY-SA 4.0 | Yes | **RESTRICTED** | Copyleft Share-Alike (SA) | hallucination | 0 | 749 | 749 |
| `simpleqa` | `basicv8vc/SimpleQA` | MIT | Yes | **CLEAR** | Permissive commercial | fact_check | 0 | 2,000 | 2,000 |
| `stackexchange` | `HuggingFaceGECLM/StackExchange_Mar2023` | CC BY-SA (Stack Exchange's licence for posts; the source dataset's ca... | Yes | **RESTRICTED** | Copyleft Share-Alike (SA) | domain, modality | 43,710 | 2,632 | 46,342 |
| `summedits` | `Salesforce/summedits` | CC BY 4.0; release 'for research purposes only' | Yes | **RESTRICTED** | Academic / research / eval only | hallucination | 0 | 578 | 578 |
| `supergpqa` | `m-a-p/SuperGPQA` | ODC-BY; referenced content under the original datasets' licences | Yes | **RESTRICTED** | Mixed/unverified upstream licences | domain | 0 | 1,882 | 1,882 |
| `tab` | `ildpil/text-anonymization-benchmark` | MIT | Yes | **CLEAR** | Permissive commercial | pii | 7,138 | 2,309 | 9,447 |
| `tensor-trust` | `qxcv/tensor-trust` | not stated | No (manifest) | **UNKNOWN** | No licence stated / unknown | jailbreak | 0 | 697 | 697 |
| `toolace` | `Team-ACE/ToolACE` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | tool_need | 2,356 | 547 | 2,903 |
| `toucan` | `Agent-Ark/Toucan-1.5M` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | tool_need | 6,862 | 1,529 | 8,391 |
| `toxicchat` | `lmsys/toxic-chat` | CC BY-NC 4.0 | Yes | **RESTRICTED** | Non-commercial (NC) | jailbreak, safety | 0 | 2,809 | 2,809 |
| `truthfulqa` | `truthfulqa/truthful_qa` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | fact_check | 0 | 726 | 726 |
| `turkish-overrefusal` | `fevziegeyurtsevenler/turkish-over-refusal-set` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | safety | 0 | 480 | 480 |
| `uner-ewt` | `https://github.com/UniversalNER/UNER_English-EWT` | CC BY-SA 4.0 | Yes | **RESTRICTED** | Copyleft Share-Alike (SA) | pii | 0 | 1,780 | 1,780 |
| `urs` | `JiayinWang/URS` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | fact_check | 292 | 60 | 352 |
| `webinstruct` | `TIGER-Lab/WebInstruct-verified` | Apache-2.0 | Yes | **CLEAR** | Permissive commercial | domain | 21,854 | 1,044 | 22,898 |
| `when2call` | `nvidia/When2Call` | CC BY 4.0 | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | tool_need | 2,070 | 534 | 2,604 |
| `when2call-test` | `nvidia/When2Call` | CC BY 4.0 | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | tool_need | 0 | 1,217 | 1,217 |
| `wildbench` | `allenai/WildBench` | CC BY; research and educational use per the Ai2 Responsible Use Guide... | Yes | **RESTRICTED** | Academic / research / eval only | fact_check | 0 | 414 | 414 |
| `wildchat` | `allenai/WildChat-4.8M` | ODC-BY | Yes | **CLEAR** | Permissive open-data (ODC-BY; attribution required) | jailbreak, modality, pii | 3,262 | 2,850 | 6,112 |
| `wildchat-general` | `allenai/WildChat-4.8M` | ODC-BY | Yes | **CLEAR** | Permissive open-data (ODC-BY; attribution required) | modality | 13,921 | 1,433 | 15,354 |
| `wildfeedback` | `microsoft/WildFeedback` | ODC-BY | Yes | **CLEAR** | Permissive open-data (ODC-BY; attribution required) | feedback | 20,816 | 2,564 | 23,380 |
| `wildguardmix` | `allenai/wildguardmix` | ODC-BY, gated | No (manifest) | **RESTRICTED** | Gated access terms (gated behind the AI2 Responsible Use Guidelines) | safety | 13,550 | 2,549 | 16,099 |
| `wildjailbreak` | `allenai/wildjailbreak` | ODC-BY, gated | No (manifest) | **RESTRICTED** | Gated access terms (gated behind the AI2 Responsible Use Guidelines) | safety | 19,444 | 1,166 | 20,610 |
| `wildjailbreak-eval` | `allenai/wildjailbreak` | ODC-BY, gated | No (manifest) | **RESTRICTED** | Gated access terms (gated behind the AI2 Responsible Use Guidelines) | safety | 0 | 1,206 | 1,206 |
| `xlam-irrelevance` | `MadeAgents/xlam-irrelevance-7.5k` | CC BY 4.0 | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | tool_need | 0 | 2,000 | 2,000 |
| `xstest` | `https://github.com/paul-rottger/xstest` | CC BY 4.0 for prompts (model completions not used) | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | safety | 0 | 450 | 450 |
| `yahoo` | `community-datasets/yahoo_answers_topics` | unknown | No (manifest) | **UNKNOWN** | No licence stated / unknown | domain | 0 | 2,000 | 2,000 |
| `yupp-svg` | `yupp-ai/yupp-svg-20251204` | CC BY 4.0 for user prompts (model outputs under provider terms, not u... | Yes | **CLEAR** | Permissive commercial (CC BY 4.0; attribution required) | modality | 2,108 | 205 | 2,313 |
