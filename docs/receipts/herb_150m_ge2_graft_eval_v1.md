# Single-Checkpoint Graft Eval Receipt — `herb_150m_ge2_graft_v2`

- **Timestamp:** `2026-12-05T13:34:29Z` | **Single Safetensors:** `1251.25 MB`, `1656` tensors (`inventory_ok=True`)
- **`fixed-1k` Pure-Text Bit-Invariance (`1000` rows, `7649` Qs):** `max_raw_diff=0.0`, `max_cal_diff=0.0`, `max_prob_diff=0.0`, `cobatch_max_diff=0.0`, `top1_agree=100.00%` (`parity_pass=True`)
- **`real_box_cert_v2` (`160+320`):** Raw Acc@50 `86.88%`, PointAcc `97.50%`, mIoU `0.7118`, AUROC `0.97595` | `tau_dev_0fp` Gated Acc@50 `83.75%`, Absent FP `26/320` (`CP95 UB=11.09%`)
- **`multi_image_box_cert_v2` (`200+200`):** Raw Acc@50 `96.00%`, PointAcc `98.00%`, mIoU `0.7653`, AUROC `0.99870` | `tau_dev_0fp` Gated Acc@50 `94.00%`, Absent FP `3/200` (`CP95 UB=3.83%`)
- **Combined Box (`tau_dev_0fp`):** Gated Acc@50 `89.44%`, Absent FP `29/520` (`CP95 UB=7.53%`)
- **`audio_decision_sealed_v1` (`240`):** Accuracy `71.25%`, Brier `0.42988`, Families `{'acoustic_signal': {'n': 60, 'correct': 42, 'accuracy': 0.7}, 'av_congruence': {'n': 60, 'correct': 25, 'accuracy': 0.4167}, 'prosody_intent': {'n': 60, 'correct': 47, 'accuracy': 0.7833}, 'temporal_order': {'n': 60, 'correct': 57, 'accuracy': 0.95}}`
- **`realworld_multimodal_v2` (`160` paired):** Real `28.12%` vs Blank `32.50%` (Lift `-4.38pp`, Flip `53.1%`) vs Swap `30.00%` (Lift `-1.88pp`)
