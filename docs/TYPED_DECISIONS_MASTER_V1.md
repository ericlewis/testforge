# `typed_decisions_master_v1` — Unified Master Datapack Architecture

`typed_decisions_master_v1` is TestForge's versioned, manifest-driven master datapack (`~/bucket/data_packs/typed_decisions_master_v1/manifest.json`) that lets any backbone (`UltraBERT`, `Qwen`, `ModernBERT`, `DeBERTa`) train into a typed decision model from a single config with **zero multi-TB duplication**. All immutable Parquet and JSONL shards remain in place under `~/bucket/` and are referenced by verified `rel_path`, `size_bytes`, `sha256`, `num_rows`, `schema_adapter`, `license_tier`, and `firewall_status`.

## 1. Canonical Unified Row Schema

Every schema adapter normalizes heterogeneous bucket rows into the following 13-key canonical dictionary via `testforge.data.master_pack.adapt_row_to_canonical(...)`:

| Field | Type | Description |
| :--- | :--- | :--- |
| `id` | `str` | Stable unique example identifier (`id` or `uid`). |
| `pillar` | `str` | One of `text_core`, `multimodal`, `structured_routing`, `eval_sealed`. |
| `modality` | `str` | `text`, `vision`, `audio`, `av`, `omni`, or `box`. |
| `task_type` | `str` | `noul`, `choice`, `score`, `box`, `span`, or `router`. |
| `state` | `Any` | Parsed JSON dict/list or string representing the decision context/state. |
| `question` | `str` | Natural-language decision prompt/instructions (no brittle literal placeholders). |
| `options` | `Any` | Criteria/options mapping (for `choice`/`noul`/`score`) or `{}`. |
| `gold` | `Any` | Normalized gold target (`choice`, `probabilities`, `spans`, `label`, etc.). |
| `media_refs` | `dict` | Media pointers/metadata (`image_path`, `audio_path`, `has_image_bytes`, `image_width`, `image_height`, `duration_s`, `transcript`). |
| `license` | `str` | Exact upstream/internal license string (e.g. `Apache-2.0`, `MIT`, `CC-BY-4.0`, `synthetic-internal`, `Karpo-31B-KD`). |
| `license_tier` | `str` | Strictly `commercial_clean` or `research_kd` (never `blocked`). |
| `source` | `str` | Upstream dataset or synthetic wave identifier. |
| `split` | `str` | `train` (or `eval` for sealed `eval_only` entries). |

## 2. Schema Adapters

| Adapter Name | Bucket Sources | Mapping Notes |
| :--- | :--- | :--- |
| `stage_decision_v1` | `stage1/`, `stage2_ready/`, `stage3_ready/`, `eval_cal/` | Unpacks JSON `questions["q"]` (`type`, `instructions`, `criteria`) and `gold["q"]`; preserves parsed `state`. |
| `entity_other_v1` | `data_packs/entity_other_v1/train.jsonl` | Unpacks `questions`/`gold`; maps `eval_split` -> `split`, `synthetic-internal` -> `commercial_clean`. |
| `omniv3_vision_wave2` | `data_packs/omniv3_vision_wave2/*.parquet` | Maps `uid` -> `id`, `question_type` -> `task_type`, `options_json` -> `options`, `gold_key` -> `gold["choice"]`, image metadata -> `media_refs`. |
| `mm_v2_av` | `r3_omni_archive_20261130/mm_v2/{av_true_train,av_train_v2,omni_train_v2}.parquet` | Infers `modality` (`av`, `audio`, `vision`, `omni`) from `image_path` / `audio_path` presence; maps `duration_s` & `transcript` into `media_refs`. |
| `span_extraction_v1` | `RAGTruth` MIT, `QuAC`/`DuoRC`/`QASPER`/`CUAD-QA`, `span_eval_sealed_v1` | Maps `context`/`state` -> `state`, `spans`/`answers` -> `gold`, `task_type="span"`. |
| `router_signal_v1` | `vllm-sr/router-signal-suite` strict-CLEAR (`odc_by=False`) | Maps `prompt`/`state` -> `state`, `label`/`gold` -> `gold`, `task_type="router"`. |

## 3. Four Pillars & `#343` Protected Replay Floors

1. **Pillar 1 — `text_core` (`noul` + `choice` + `score`):**
   - `stage1/v19_stage1_820k_karpo_kd.parquet`, `stage2_ready/v20_stage2_260k_karpo_kd.parquet`, all 55 `stage3_ready/*.parquet` (`16k–32k` longctx + curated hard waves + synthetic state-machine simulators), and `data_packs/entity_other_v1/train.jsonl`.
   - **Protected Replay (`#343`):** Shards covering tool-calling (`API-Bank`-style), high-K intent (`BANKING77`/`CLINC150`-style), `RAGTruth`/`PhishNChips` calibration, and `16K` state-machine/simulator waves are tagged `protected_replay: true` with minimum mixture floors:
     - `tool_calling`: `>= 0.04`
     - `high_k_intent`: `>= 0.05`
     - `calibration_hallucination`: `>= 0.03`
     - `state_machine_16k`: `>= 0.06`
2. **Pillar 2 — `multimodal` (`vision` + `audio` + `av` + `box`):**
   - `data_packs/omniv3_vision_wave2/` (14 shards, 30,000 real-world vision rows across 4 buckets).
   - `r3_omni_archive_20261130/mm_v2/` (`av_true_train`, `av_train_v2`, `omni_train_v2`).
   - Procedural multi-image cross-reference `box` spec (`procedural://testforge/box/multi_image_box_train_v1`).
3. **Pillar 3 — `structured_routing` (`span` + `router`):**
   - `vllm-sr/router-signal-suite` strict-CLEAR (`odc_by=False` commercial slices), `RAGTruth` MIT train, and `QuAC`/`DuoRC`/`QASPER`/`CUAD-QA` CLEAR span sources.
   - Certified adapter pointers in `certified_adapters`: `research/span_lora_v1/adapters/*.safetensors` (`span_pii`, `span_ner`, `span_evidence`, `span_hallucination`) and `research/router_lora_v2/adapters/router_lora.safetensors`.
4. **Pillar 4 — `eval_sealed` (`role: "eval_only"` — NEVER sampled in training):**
   - `eval_cal/*.parquet`, `data_packs/entity_other_v1/eval_sealed.jsonl`, `mm_v2/{av_eval_v2,av_true_eval}.parquet`, `eval_harness/multi_image_box_sealed_v1/`, `eval_harness/span_eval_sealed_v1/`, and `eval_harness/eval_firewall_v1.json` (`37,651` text hashes, `20,053` case IDs).

## 4. License-Tier Policy (`#340`) & Zero-Leakage Eval Firewall

- **`commercial_clean`:** Strictly `Apache-2.0`, `MIT`, `CC-BY-4.0`, `CC0`, `BSD`, `Public Domain`, or `synthetic-internal`.
- **`research_kd`:** `Karpo-31B-KD`, `CC-BY-NC-4.0`, `ODC-BY`, or teacher-distilled mixtures.
- **`blocked`:** `CC-BY-SA`, `GPL`/`AGPL`/`LGPL`, `CC-BY-ND`, `LMSYS`, or `gated` — never admitted.
- **Eval Firewall (`src/testforge/eval/eval_firewall.py`):** Every training shard is checked with `check_source_path_and_split` and `classify_license_tier`; `filter_shards()` excludes `role == "eval_only"` by default; multimodal prompts reject brittle literal placeholders (`` `photo` ``, `<asset_key>`, `<img_0>`).

## 5. Backbone-Agnostic Usage

```python
from testforge.data.master_pack import (
    load_master_manifest,
    filter_shards,
    adapt_row_to_canonical,
)

manifest = load_master_manifest(license_tier="commercial_clean", pillars=["text_core", "multimodal"])
for shard in manifest["shards"]:
    print(shard["id"], shard["rel_path"], shard["num_rows"])
```
