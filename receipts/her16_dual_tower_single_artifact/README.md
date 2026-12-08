# Single-Piece Dual-Tower Artifact Receipt (`herb-omni-dual`)

This receipt documents the `$0.00` live NVIDIA GB10 (`codex-banana`, `sm_121f`) pack, parity, memory, and mixed-traffic latency verification of the single-piece `herb_dual_tower` model (`herb-omni-dual`) in `deploy/herb_serve_rs`.

## 1. Unified Artifact & Provenance

Packed deterministically via `scripts/pack_herb_dual_tower.py` into `hf://buckets/ericlewis/tern-decisions-master-v20-bucket/models/herb_omni_dual_v1`:

- **Format:** `model_type: "herb_dual_tower"`, `model.safetensors` (`1,806,902,132` bytes, `1,748` tensors; `--verify` confirmed `1,806,659,676` tensor bytes) + `config.json` + UltraBERT tokenizer + `eg2_tokenizer.json` + `SHA256SUMS.txt`
- **Text Tower (`text_tower.*`):** `ericlewis/herb-150m` v1.1.4 (`6bff1d3c61164c958b8fb79771b16278b7862b41`)
  - `model.safetensors` SHA256: `13591ff9f1fe83d20800290d1f8493df8ea8144579a081a260cd06625731c272`
  - `joint_head.safetensors` SHA256: `347b7cdd9f9d061e4d7022a62531d15d6f38199ac17fe6e71f80d11c4f4748fc`
- **Multimodal Tower (`eg2_tower.*`):** `research/embeddinggemma2_omni_v2/arm_2g_modulewise` with `text_cal_keep_mm_unscaled` calibration (`receipts/her28_arm2g/arm_2g_modality_aware_cal/herb_eg2_config.modality_aware.json`)
  - Backbone SHA256: `83f99af411291f629ad44eeb0bba58a1378f76f09fbb1b3d07f2dfe24786efa2`
  - Heads SHA256: `c2c3da6704cd284b6e7857d3418f5014b2375ec80bb645bc55ffcf3e685b192e`
  - Config SHA256: `dd99d8e660de0e3055a450d538e623e877999dd4ce0034a4df2df92fada71e11`
  - EG2 Tokenizer SHA256: `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4`
  - Cross-Runtime Parity Receipt SHA256: `f63705abf110243c6341a3b8b2a82921151d54b74140f1d79bdb3174bbfb9f26`

## 2. Dual-Dtype Runtime & Bit-Exact Routing

`herb-serve` (`ModelFamily::HerbDualTower`) loads `text_tower.*` in the primary CLI `--dtype` (`bf16` with FlashAttention-2, CUDA Graph, and Prefix KV enabled) and loads `eg2_tower.*` in `HERB_DUAL_EG2_DTYPE` (defaulting to `f32`). Pure-text requests route exclusively to `text_tower`, while requests carrying `image` or `audio` media route exclusively to `eg2_tower`.

| Check | Result | Scope |
| --- | --- | --- |
| Pure-text solo max abs diff vs standalone `Herb-150M` (`bf16`) | `0.0` | `100` `fixed-1k` prompts (`1,055` questions, `46` families) |
| Pure-text mixed-batch max abs diff vs standalone `Herb-150M` (`bf16`) | `0.0` | `100` `fixed-1k` prompts concurrent with `27` `rgb_box` + `28` `pcm_decision` requests |
| Media encodes triggered on pure-text requests | `vision=0, audio=0` | `verify_real_dual_zero_encodes` + `0.0 ms` `media_enc` across `50` HTTP calls |
| Multimodal max abs diff vs standalone `EG2 arm_2g` (`f32`) | `0.0` (`rgb`, `rgb_box`, `pcm`, `rgb+pcm`) | `rwv2_chartqa_val_0315.png` + `sealed_eval_ac_00000.wav` |

## 3. Startup, Single-Process Footprint, and GB10 Latency

Measured on NVIDIA GB10 (`126,141.0 MiB` unified GPU memory) with `--device cuda --dtype bf16 --enable-cuda-graph --enable-prefix-kv` and `HERB_DUAL_EG2_DTYPE=f32`:

| Metric | Standalone `Herb-150M` | Standalone `EG2 arm_2g` | Single-Piece `herb-omni-dual` |
| --- | --- | --- | --- |
| Cold load / warmup (`ms`) | `841` / `539` | `74,787` (bucket FUSE) / `198` | `4,873` / `464` |
| CUDA VRAM delta (load / active) | — | — | `4,515.8 MiB` / `4,510.0 MiB` |
| Process `VmRSS` / `VmHWM` | `802.33` / `802.33 MiB` | `742.94` / `1,704.95 MiB` | `974.25` / `2,383.17 MiB` |
| Isolated `fixed-1k` (`100` rows) text latency | `p50=12.39 ms`, `p95=100.69 ms` | — | `p50=14.041 ms`, `p95=102.949 ms`, `p99=159.229 ms` |
| Single-question isolated pure text | — | — | `p50=5.484 ms`, `p95=5.866 ms` |
| Isolated media (`no_store=true`) | — | — | `rgb=400.433 ms`, `rgb_box=399.370 ms`, `pcm=50.314 ms`, `rgb+pcm=433.631 ms` |
| Mixed load (`100` text + `27` `rgb_box` + `28` `pcm`) | — | — | Text `p50=67.182 ms` / `p95=412.099 ms`; `rgb_box p50=539.747 ms`; `pcm p50=489.360 ms` |

## 4. Standing Caveats

- `eg2_tower` must remain in `f32` (`HERB_DUAL_EG2_DTYPE=f32`); `arm_2g_modulewise` `bf16` CUDA media parity remains unverified (see [`receipts/her16_eg2_cross_runtime_parity/README.md`](../her16_eg2_cross_runtime_parity/README.md)).
- `eg2_tower` uses the `text_cal_keep_mm_unscaled` calibration regime from `arm_2g_modality_aware_cal`.
- Although pure-text batches pre-empt queued multimodal work in `batcher.rs`, `herb-serve` executes one GPU batch at a time, so pure-text requests arriving mid-media-pass wait for the active uncached ViT/audio forward pass to complete before running on `text_tower`.
- Live cloud L4 rollout remains gated behind explicit Founder sign-off.
