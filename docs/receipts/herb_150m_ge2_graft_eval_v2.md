# Single-Checkpoint Graft Eval Receipt — `herb_150m_ge2_graft_v2`

- **Timestamp:** `2026-12-06T05:23:20Z` | **Structural Pass:** `True` | **Photo Provenance:** `VERIFIED` | **Promotion Verdict:** `HOLD_DO_NOT_PROMOTE` (`promotion_eligible=False`)
- **Artifacts:** Source `e2be59e87314` (`cfg=464dadc53274`, `tok=359ef1702a8c`, `eg2_proc=2af13e9e0c2e`) -> Evaluated `993606d68ca7` (`cfg=cdbcc1e77b53`, `tok=359ef1702a8c`, `eg2_proc=2af13e9e0c2e`, `prov=verified_nonempty_asset_manifest`, `dir=/dev/shm/out_v2_calibrated_final_v2`)
- **Runtime Versions:** `pillow=13.0.0, python=3.12.16, scipy=1.18.1, soundfile=0.14.0, tokenizers=0.23.3, torch=2.14.1+cu132, transformers=5.24.1`
- **Promotion Blockers (13):** `photo_box:present_recall_iou50=0.0187<0.85`, `photo_box:absent_fp_count=1/320>0`, `photo_box:absent_fp_cp95_upper=0.0147>0.01`, `real_box_cert_v2:raw_acc50=0.6000<0.85`, `multi_image_box_cert_v2:raw_acc50=0.6900<0.95`, `multi_image_box_cert_v2:absent_fp_count=11/200>0`, `audio_decision_sealed_v1:accuracy=0.4417<0.88`, `counterfeit_or_unpinned_manifest:realworld_multimodal_v2:content_identity_sha256_mismatch`, `counterfeit_or_unpinned_manifest:realworld_multimodal_v2:media_integrity_mismatch`, `counterfeit_or_unpinned_manifest:realworld_multimodal_v2:counterfeit_on_disk_media_mismatch`, `realworld_multimodal_v2:real_acc=0.3375<0.6251`, `realworld_multimodal_v2:blank_lift_pp=-6.87<=0.0`, `realworld_multimodal_v2:swap_lift_pp=-1.87<=0.0`
- **Single Safetensors:** `1258.34 MB`, `1690` tensors (`inventory_ok=True`, `has_mm_head=True`)
- **`fixed-1k` Pure-Text Bit-Invariance (`1000` rows, `7739` Qs):** `max_raw_diff=0.0`, `max_cal_diff=0.0`, `max_prob_diff=0.0`, `cobatch_max_diff=0.0`, `top1_agree=100.00%` (`parity_pass=True`)
- **`real_box_cert_v2` (`160+320`):** Raw Acc@50 `60.00%`, PointAcc `82.50%`, mIoU `0.5231`, AUROC `0.77523` | `tau_dev_0fp` Gated Acc@50 `60.00%`, Absent FP `308/320` (`CP95 UB=97.82%`) | `tau_photo_dev_0fp` [PROVENANCE_VERIFIED] (`1.984`) PresentRecall@IoU50 `1.87%`, PresentAccept `2.50%`, Absent FP `1/320` (`CP95 UB=1.47%`)
- **`multi_image_box_cert_v2` (`200+200`):** Raw Acc@50 `69.00%`, PointAcc `76.00%`, mIoU `0.4990`, AUROC `0.60706` | `tau_dev_0fp` Gated Acc@50 `9.50%`, Absent FP `11/200` (`CP95 UB=8.94%`)
- **Combined Box (`tau_dev_0fp`):** Gated Acc@50 `31.94%`, Absent FP `319/520` (`CP95 UB=64.90%`)
- **`audio_decision_sealed_v1` (`240`):** Accuracy `44.17%`, Brier `0.58416`, Families `{'acoustic_signal': {'n': 60, 'correct': 21, 'accuracy': 0.35}, 'av_congruence': {'n': 60, 'correct': 39, 'accuracy': 0.65}, 'prosody_intent': {'n': 60, 'correct': 23, 'accuracy': 0.3833}, 'temporal_order': {'n': 60, 'correct': 23, 'accuracy': 0.3833}}`
- **`realworld_multimodal_v2` (`160` paired):** Real `33.75%` vs Blank `40.62%` (Lift `-6.87pp`, Flip `33.1%`) vs Swap `35.63%` (Lift `-1.87pp`)

## Provenance, Environment & Compute Ledger

- **Bucket Archive:** `hf://buckets/ericlewis/tern-decisions-master-v20-bucket/research/herb_150m_ge2_graft_v2/` (`ckpt/`, `calibrated_ckpt/`, `eval_receipt.json`, `eval_receipt.md`, `preflight_audit.json`, `photo_box_dev.parquet`, `train_v2.log`, `eval_v2_final.log`, `SHA256SUMS.txt`)
- **Base Code Revision:** `b363c904038e0664bbe5957f95ac449ce2454fa8`
- **Training Run (`stage1_projector` 400 steps + `stage2_modality_lora` 800 steps):**
  - Admitted training rows: `47,478` (`qwen4_35b_a3b_vqa_25k`: `24,999`, `photo_box_train`: `19,785`, `multi_image_box_synth_train`: `1,494` after `506` firewall drops, `audio_train`: `1,200`), `photo_box_dev`: `215` (`135` present, `80` absent; `0` overlap vs `photo_box_train` and `real_box_cert_v2`).
  - `mm_head` active (`34/34` trainable tensors, optimizer active, positive gradient norm across all steps), `self.head` trainable count `0`, pure-text `cal_a/cal_b` frozen, `box_donor_swap_enabled=False`.
- **Panel Digest Audit Notes:**
  - `fixed1k` (`1000/1000` rows, `7,739/7,739` Qs, `0` skipped): `0.0` raw/cal/prob/co-batch diff (`structural_checks_pass=True`, `parity_pass=True`).
  - `real_box_cert_v2`, `multi_image_box_cert_v2`, `audio_decision_sealed_v1`: `pinned_immutable_manifest_verified` (`0` media integrity errors).
  - `realworld_multimodal_v2`: `160/160` RGB pixel digests match `image_rgb_sha256`, while `144/160` PNG container files in `fast_cache/cert_suite_v2_panels_v1.tar.zst` differ in raw PNG bytes from `manifest.jsonl`'s `image_raw_sha256` (`media_integrity_errors`).
  - Model quality gates: held-out MM metrics (`real_box_cert_v2` `60.00%` raw / `1.87%` `tau_photo_dev_0fp`, `multi_image_box_cert_v2` `69.00%` raw / `11/200` FP, `audio_decision_sealed_v1` `44.17%`, `realworld_multimodal_v2` `33.75%`) remain below promotion bars -> `HOLD_DO_NOT_PROMOTE`.
- **Vast.ai Compute Reconciliation:**
  - Pre-launch credit: `$214.9803` -> Post-destroy credit: `$203.3897` (account-wide delta includes sibling concurrent runs `64342733` and `64342996`).
  - `64342886` (aborted GPU allocation failure): `$0.0000` total (`0` invoice charges).
  - `64342976` (`1x H100 SXM`, `ssh6.vast.ai:19474`, `2026-12-06T04:19:08Z` to `05:24:17Z`, destroyed): `$2.4640` total (`1.016h x $2.4000/hr = $2.439` GPU + `1.092h x $0.0083/hr = $0.009` storage + `6.160 GB x $0.003 = $0.016` download + `$0.000` upload).
