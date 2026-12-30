# MOBIUS-1 Flash P0–P3 Empirical Review (`Kestrel-150M`, RTX 5090)

Verified on temporary Vast `1× RTX 5090` (`69033251`, destroyed after receipt capture; only `65141478` `$0.62/hr` remains active).
Base checkpoint: `ericlewis/kestrel-150m` (`157,846,676` params, `hf://buckets/ericlewis/tern-decisions-master-v20-bucket/releases/herb_r_150m_v2`).

## Summary

| Pillar | What Was Tested | Verified Result | Receipt |
|---|---|---|---|
| **P0** Frozen-Core Isolated Extensions | `TaskLoRALinear` (rank 16 / alpha 32) + `core_fingerprint` + `O(L)` `LinearWordPointerHead` (rank 256) + hysteresis (`0.5/0.4`) on 100 real `fixed-1k` rows | `fingerprints_equal=true` (`eff906af3c09...`), **`max_core_abs_diff=0.0`**, active extension delta `0.4743`, loss `0.8042 → 0.0111`, bundle **`10.521 MB`**, pointer `0.098 ms` (`L=2048`) / `0.1247 ms` (`L=8192`) | [`p0_extensions_gpu_receipt.json`](p0_extensions_gpu_receipt.json) |
| **P1** Option-Count-Bucketed Pure-T Calib | Zero-bias calibration fitted on `public_core_val.parquet` (`--limit 10000 --bucket-choice`) + `preflight_loop_guard.py --check-calib` + full `fixed-1k` (`999` scored, `1` skipped, `6,528` fields) | `ECE-15`: `0.02910` (uncal) → `0.02834` (flat) → **`0.02787`** (bucketed); `Brier`: `0.11481` → `0.11488` → **`0.11468`**; `NLL`: `0.23022` → `0.22977` → **`0.22904`**; acc preserved (`59.66%` macro / `91.483%` micro) | [`p1_bucketed_calib_receipt.json`](p1_bucketed_calib_receipt.json), [`calib_bucketed.json`](calib_bucketed.json) |
| **P2** Shared-State Prefix-Tree Branching | `SharedStateTreeRunner` (`max_listed=0`) vs `M`-pass `QF-Dual` on `1,793`-token state | **`cross_q_leak=0.0`** (`b1_b2` and `vs_solo` exact zero); `M=8`: `1.79×` / `7.41×` tok red; `M=16`: `3.21×` / `13.61×`; `M=32`: `4.56×` / `23.38×`; `M=64`: **`5.01×`** (`152.28 ms` vs `763.05 ms`) / **`36.46×`** tok red | [`p2_shared_state_bench.json`](p2_shared_state_bench.json) |
| **P3** Iso-Parameter Mid-Backbone Loop | Two matched 600-step runs from `kestrel-150m` (`KL=0.50`, `freeze_lower=6`, `replay_kd_alpha=0.5`, `seed=2026`): Control (`24` eff layers) vs Mid-Loop (`33` eff layers, `[[6,9],[9,12],[12,15]]`, `[0.5,0.5]`, `0` new params) | See table below | [`p3_mid_loop_ablation.json`](p3_mid_loop_ablation.json) |

## P3 Iso-Parameter Mid-Backbone Loop Ablation

| Metric | Control (`24` eff layers) | Mid-Loop (`33` eff layers) | Delta |
|---|---:|---:|---:|
| Parameters | `157,846,676` | **`157,846,676`** | `0` |
| Sealed 6-Fam CF `whole_case_exact_acc` | `70.83%` | **`77.96%`** | **`+7.13 pts`** |
| Sealed 6-Fam CF `joint_decisive_flip_pair_acc` | `50.83%` | **`63.89%`** | **`+13.06 pts`** |
| Sealed 6-Fam CF `contradictions` ↓ | `141/540` (`26.11%`) | **`80/540` (`14.81%`)** | **`-43.3%`** |
| Sealed 6-Fam CF `irrelevant_mean_kl` ↓ | `0.015875` | **`0.006695`** | **`-57.8%`** |
| Sealed 6-Fam CF `irrelevant_top1_invariance` | `96.11%` | `94.72%` | `-1.39 pts` |
| `fixed-1k` `macro_case_acc` | `58.959%` | `58.959%` | `0.000` |
| `fixed-1k` `micro_field_acc` | `91.391%` | **`91.452%`** | **`+0.061 pts`** |
| `fixed-1k` `ECE-15` ↓ | `0.02740` | **`0.02165`** | **`-21.0%`** |
| `fixed-1k` `Brier` ↓ | `0.11514` | **`0.11286`** | `-0.00228` |
| `fixed-1k` `NLL` ↓ | `0.22860` | **`0.22664`** | `-0.00196` |
| Encoder CUDA-Graph `p50` / `p95` (`seq_len=512`, `bs=1`) | `4.049 / 4.053 ms` | `5.392 / 5.395 ms` | `+1.343 ms` (`1.33×`) |

## Notes

- **Bug fixed during GPU proof:** `compute_core_fingerprint` hit a PyTorch error on 0-D scalar parameters (`log_tau.view(torch.uint8)`). Fixed via `t.reshape(-1).view(torch.uint8)` in `src/testforge/modeling/kestrel_extensions.py` with a 0-D scalar regression parameter in `tests/test_kestrel_extensions.py`.
- **Binary calibration ceiling note:** `noul.T` hit the upper grid bound `2.8` in `fit_herb_v2_calib.py` across all three fits (`public_core_val.parquet` `noul` subset), indicating the grid cap can be widened in a follow-up if needed.
- **Decision Index PR status:** `apolinario/decision-index#656` was closed unmerged on `2026-12-21` alongside batch closures `#695`–`#705` (including MOBIUS-1 Flash `#703`). No duplicate PR was opened; HF Space discussion `multimodalart/jev-decision-index#132` remains open.
