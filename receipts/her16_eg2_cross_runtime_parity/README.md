# Cross-Runtime Python vs Rust EG2 Raw-Media Parity Receipt

## 1. Scope & Verdict

This receipt verifies end-to-end raw-media preprocessing and inference parity between:
- **Python runtime:** `HerbEmbeddingGemma2` + `EmbeddingGemma2Processor` (`transformers==5.24.0`, `torch==2.15.0+cu132`, `pillow==13.0.0`, `safetensors==0.8.0`, `numpy==2.5.5`, Python `3.12.3`)
- **Rust runtime:** `Eg2OmniRuntime` (`deploy/herb_serve_rs/examples/eg2_raw_media_parity.rs`, `rustc 1.100.1`, `cargo 1.100.1`, `candle-core 0.11.1`, `tokenizers 0.23.2`, `image 0.25.10`, `symphonia 0.5.5`, `rustfft 6.4.1`, `safetensors 0.8.0`)

Verified on `codex-banana` (`NVIDIA GB10` `aarch64`) against the pinned `arm_2g_modulewise` release-candidate bundle paired with `receipts/her28_arm2g/arm_2g_modality_aware_cal/herb_eg2_config.modality_aware.json` (`text_cal_keep_mm_unscaled`: text uses calibrated `cal_a`/`cal_b`, while `vision_cal_a`, `audio_cal_a`, and `omni_cal_a` stay `[0.0, 0.0, 0.0]` unscaled).

| Runtime / Precision | `rgb_only` (Decision + Box) | `pcm_only` (Decision) | `rgb_and_pcm` (Joint Omni Decision) | Overall |
| --- | --- | --- | --- | --- |
| **`f32` (`cuda`, `allow_tf32=False`)** | **`VERIFIED`** | **`VERIFIED`** | **`VERIFIED`** | **`VERIFIED`** |
| **`f32` (`cpu`, strict IEEE FP32)** | **`VERIFIED`** | **`VERIFIED`** | **`VERIFIED`** | **`VERIFIED`** |
| `bf16` (`cuda`, unscaled 7-bit mantissa) | `UNVERIFIED` | `UNVERIFIED` | `UNVERIFIED` | `UNVERIFIED` (documented below) |

## 2. Pinned Bundle, Config, & Raw Media Fixtures

Non-confirm fixtures only (`cert_suite_v2_confirm` untouched/unread):

- **Model bundle:** `hf://buckets/ericlewis/tern-decisions-master-v20-bucket/research/embeddinggemma2_omni_v2/arm_2g_modulewise` (staged at `/tmp/arm_2g_modulewise_parity` during run)
  - `herb_eg2_heads.safetensors` SHA-256: `c2c3da6704cd284b6e7857d3418f5014b2375ec80bb645bc55ffcf3e685b192e`
  - `backbone/config.json` SHA-256: `2288051dbd51154965ceb4130b3b04c9c17ea5fac6c919731c04ae0cec757e3d`
  - `backbone/model.safetensors` SHA-256: `83f99af411291f629ad44eeb0bba58a1378f76f09fbb1b3d07f2dfe24786efa2`
- **Config override (`herb_eg2_config.modality_aware.json`):**
  - Path: `receipts/her28_arm2g/arm_2g_modality_aware_cal/herb_eg2_config.modality_aware.json`
  - SHA-256: `dd99d8e660de0e3055a450d538e623e877999dd4ce0034a4df2df92fada71e11`
- **Tokenizer / Processor (`/dev/shm/eg2_eval/eg2_proc`):**
  - `tokenizer.json` SHA-256: `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4`
  - `Gemma4ImageProcessor`: `do_convert_rgb=true`, `do_resize=true`, `resample=3` (`BICUBIC`), `do_rescale=true`, `rescale_factor=1/255`, `do_normalize=false`, `patch_size=16`, `max_soft_tokens=280`, `pooling_kernel_size=3`
  - `Gemma4AudioFeatureExtractor`: `feature_size=128`, `sampling_rate=16000`, `frame_length=320`, `hop_length=160`, `fft_length=512`, `min_frequency=0.0`, `max_frequency=8000.0`, `mel_floor=0.001`, `preemphasis=0.0`, `dither=0.0`, `input_scale_factor=1.0`
- **Raw RGB image fixture:** `/dev/shm/eg2_eval/cert_suite_v2/realworld_multimodal_v2/images/rwv2_chartqa_val_0315.png`
  - `620x778` RGB PNG -> resized to `672x864` (`hp=54, wp=42, hg=18, wg=14`, `2268` valid patches, `252` soft vision tokens)
  - SHA-256: `f1b388503e84ba8eb158b38e408429d1307e14d2aaba174cf6259d5579287b7d`
- **Raw PCM audio fixture:** `/home/ericlewis/bucket/eval_harness/audio_decision_sealed_v1/wavs/sealed_eval_ac_00000.wav`
  - 16 kHz mono 16-bit PCM WAV (`16,000` samples, `t_mel=99`, `valid_frames=99`, `25` valid audio tokens)
  - SHA-256: `e3eb065adc07062ea110c766767a91a525f87ad5bc8d148b07647d4293af97c3`

## 3. Root-Cause Fixes Discovered During Parity Replay

1. **Image preprocessing divergence (`0.08627` -> `5.96e-8`, fixed in `deploy/herb_serve_rs/src/media.rs` & `src/model/eg2_vision.rs`):**
   - `preprocess_eg2_image_bytes` previously called `image::imageops::resize(..., FilterType::CatmullRom)`. Unlike `Gemma4ImageProcessor` (which routes CPU `uint8` tensors through PyTorch ATen's separable 2-pass antialiased `BICUBIC` kernel with `a=-0.5`, horizontal-pass `[0, 255]` `uint8` clamping, `Q14` `(1 << 14)` fixed-point coefficient quantization, and antialiased support scaling `filterscale = max(scale, 1.0)`), `image`'s `CatmullRom` omitted intermediate horizontal clamping and Q14 quantization, causing up to `22/255` (`0.08627`) pixel differences on high-contrast chart/text edges and `~0.005` `conf_logit` drift.
   - Extracting a unified separable row-striped `resize_rgb_pil_bicubic` helper in `src/media.rs` (sharing row stripe dispatch with `resize_rgb_pil_bilinear`) eliminated the pixel discrepancy down to `5.96e-8` (`0` integer pixel differences across all `1,741,824` channel values).
2. **CUDA `f32` `cudnn.allow_tf32` alignment (`9.64e-4` -> `3.22e-6` in `scripts/verify_eg2_cross_runtime_media_parity.py`):**
   - PyTorch defaults `torch.backends.cudnn.allow_tf32 = True` on Ampere/Blackwell CUDA `Conv2d` even when weights and inputs are `torch.float32`, causing `9.64e-4` audio logit drift in `audio_tower.subsample_conv_projection`. Setting `cudnn.allow_tf32 = False` and `cuda.matmul.allow_tf32 = False` in strict `f32` mode aligns CUDA `f32` with Candle IEEE FP32 (`3.22e-6` logit max diff).

## 4. Measured Stage A & Stage B Parity Results

### A. Canonical `f32` CUDA (`allow_tf32=False`, `receipts/her16_eg2_cross_runtime_parity/parity_report.json`)

| Mode | Stage A Image `max_abs` (`pos_ids` exact) | Stage A WAV `max_abs` / Mel `max_abs` | Prompts & Spans Exact | Choice Raw Logit `max_abs` | Choice Cal Prob `max_abs` (Pred) | Noul Raw Logit `max_abs` | Noul `p_true_cal` Diff | Box `tlbr` `max_abs` / `conf_logit` Diff / Conf Diff | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `rgb_only` | `5.960e-08` (`True`) | n/a | `True` (`320` / `306` / `278` tok) | `9.745e-06` | `1.424e-06` (`B == B`) | `3.159e-06` | `7.535e-07` | `9.537e-07` / `3.571e-05` / `7.272e-06` | **`VERIFIED`** |
| `pcm_only` | n/a | `0.0` / `4.768e-07` | `True` (`93` / `79` tok) | `3.219e-06` | `4.247e-07` (`B == B`) | `1.550e-06` | `4.742e-07` | n/a | **`VERIFIED`** |
| `rgb_and_pcm` | `5.960e-08` (`True`) | `0.0` / `4.768e-07` | `True` (`348` / `334` tok) | `3.219e-06` | `5.639e-07` (`B == B`) | `1.425e-05` | `2.553e-06` | n/a | **`VERIFIED`** |

### B. Canonical `f32` CPU (Strict IEEE FP32 Cross-Check)

| Mode | Stage A Image `max_abs` | Stage A Mel `max_abs` | Prompts Exact | Choice Raw Logit `max_abs` | Choice Cal Prob `max_abs` | Noul Raw Logit `max_abs` | Noul `p_true_cal` Diff | Box `tlbr` `max_abs` / `conf_logit` Diff | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `rgb_only` | `5.960e-08` | n/a | `True` | `1.180e-05` | `1.612e-06` | `5.856e-06` | `1.051e-06` | `9.537e-07` / `5.164e-05` | **`VERIFIED`** |
| `pcm_only` | n/a | `4.768e-07` | `True` | `6.706e-06` | `2.409e-06` | `2.623e-06` | `1.219e-06` | n/a | **`VERIFIED`** |
| `rgb_and_pcm` | `5.960e-08` | `4.768e-07` | `True` | `9.060e-06` | `1.461e-06` | `3.457e-06` | `4.806e-07` | n/a | **`VERIFIED`** |

### C. Honest `bf16` CUDA Precision Observation

| Mode | Stage A Image `max_abs` | Stage A Mel `max_abs` | Prompts Exact | Choice Raw Logit `max_abs` | Choice Cal Prob `max_abs` | Noul `p_true_cal` Diff | Box `tlbr` `max_abs` / `conf_logit` Diff | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `rgb_only` | `5.960e-08` | n/a | `True` | `3.327e-02` | `9.851e-03` | `3.212e-02` | `3.680e-02` / `4.618e-01` | `UNVERIFIED` |
| `pcm_only` | n/a | `4.768e-07` | `True` | `3.941e-02` | `7.979e-03` | `4.209e-05` | n/a | `UNVERIFIED` |
| `rgb_and_pcm` | `5.960e-08` | `4.768e-07` | `True` | `8.392e-02` | `1.531e-02` | `2.134e-02` | n/a | `UNVERIFIED` |

Note on `bf16` variance: `vision_tower` (`pre_pool` abs max `~1059.7`) and `audio_tower` (`audio_config.dtype = "float32"`, `L11` abs max `~103.5`) experience non-trivial 7-bit mantissa quantization drift even within PyTorch itself (`PyTorch bf16 CUDA` vs `PyTorch f32 CPU`: `box_tlbr` `0.7143` vs `0.6826`, `conf_logit` `1.4416` vs `0.9103`, `audio_tower L11` max `9.01`; `PyTorch bf16 CPU` vs `PyTorch f32 CPU`: `audio_tower L11` max `27.81`). Strict `f32` verification proves identical operator/preprocessing behavior across Python and Rust (`< 2.6e-6` probabilities, `< 1e-6` box `tlbr`).

## 5. Reproduction & Test Commands

```bash
# 1. Build release CUDA parity binary on aarch64 DGX Spark
RUSTFLAGS="-C target-feature=+fp16" cargo build --release --features cuda \
  --manifest-path deploy/herb_serve_rs/Cargo.toml --example eg2_raw_media_parity

# 2. Run two-stage cross-runtime parity verifier (CUDA f32)
python scripts/verify_eg2_cross_runtime_media_parity.py \
  --model-dir /tmp/arm_2g_modulewise_parity \
  --config-override receipts/her28_arm2g/arm_2g_modality_aware_cal/herb_eg2_config.modality_aware.json \
  --processor-path /dev/shm/eg2_eval/eg2_proc \
  --tokenizer-path /dev/shm/eg2_eval/eg2_proc/tokenizer.json \
  --rust-bin deploy/herb_serve_rs/target/release/examples/eg2_raw_media_parity \
  --image-path /dev/shm/eg2_eval/cert_suite_v2/realworld_multimodal_v2/images/rwv2_chartqa_val_0315.png \
  --audio-path /home/ericlewis/bucket/eval_harness/audio_decision_sealed_v1/wavs/sealed_eval_ac_00000.wav \
  --dtype f32 --device cuda \
  --artifacts-dir /tmp/eg2_parity_out/final_f32_cuda \
  --out-json receipts/her16_eg2_cross_runtime_parity/parity_report.json \
  --out-md /tmp/eg2_parity_out/final_f32_cuda/parity_report.md

# 3. Rust unit tests + Python harness unit tests
RUSTFLAGS="-C target-feature=+fp16" cargo test --manifest-path deploy/herb_serve_rs/Cargo.toml --lib
RUSTFLAGS="-C target-feature=+fp16" cargo test --manifest-path deploy/herb_serve_rs/Cargo.toml --features cuda --lib eg2_vision::tests::
pytest tests/test_eg2_cross_runtime_media_parity.py -v
```
