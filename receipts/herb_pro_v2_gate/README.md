# Herb-Pro v2 B200 Pre-Training Gate & Quarantined Fork Receipts (`2026-12-05`)

> **Instance:** `64233670` (`1× B200`, `$9.81/hr`, `transformers==5.26.0`, BF16, destroyed `2026-12-05T12:22:02Z` -> `$0.00/hr` owned, `$8.83` spent; post-destroy Vast credit `$228.693`).
> **Canonical Serving Decision:** **`independent` (batched `1q` isolation)** is **canonical exact serving** (`0.000000` cross-question leakage, `1.3e-07` step-0 probability parity on `149/149` `k <= 26` questions). **`forward_batched_prefix_fork` (`chunk_size=64`) is quarantined as `EXPERIMENTAL / NON-EXACT ON BF16 GATED-DELTANET`** due to native BF16 `Qwen4Moe` Layer-1 chunk-vs-state drift (`0.00781` in BF16 vs `2.38e-6` in FP32).

---

## 1. Parquet-Only Preflight Audit (`preflight_audit.json`)

Executed with `--kd-parquet "/dev/shm/kd_50k/*.parquet"` (no `--data-root` mixed in):
- **`gate_pass`: `true`** (`0` failures across all 4 pinned firewall registries)
- **Inputs:** `qwen4_35b_a3b_text_10k_snap.parquet` (`bded5c44...`) + `qwen4_35b_a3b_vqa_25k.parquet` (`94e18b48...`)
- **Admitted:** **`35,717`** rows admitted (`dropped: 0` against `eval_firewall` `61,787`, `fixed1k` `25,713`, `sealed_gate` `8,337`, `cert_manifest_0` `720`).

---

## 2. Step-0 `alpha_clef = 0.0` Exact Zero-Residual Baseline Parity (`no_training_gate_b200_detailed.json`)

- **Initial PR #56 run (`no_training_gate.json`):** Caught two serializer mismatches (`format_state_text` `separators=(",", ":")` / omitting empty `{}` vs `_serialize_state_text`, plus `k > 26` multi-token `AA..FU` codes), yielding `137 / 153` matches (`exit 3`).
- **Matched Qwen4 serializer run (`no_training_gate_b200_detailed.json`, 40 `fixed-1k` rows):**
  - `n_questions_k_le_26`: **`149 / 149` exact token match** (`4` `k > 26` multi-token questions skipped cleanly)
  - `exact_top1_matches`: **`149 / 149` (`100.00%`)**
  - `max_abs_prob_diff`: **`1.3e-07`** (`mean_abs_prob_diff`: **`3e-08`**)

---

## 3. Quarantined `forward_batched_prefix_fork` vs `1q independent` (`Qwen/Qwen4-35B-A3B`, BF16)

Isolated layer probes (`use_cache=True` vs `use_cache=False`: `0.0`; `broadcast_qwen4_cache(1)` vs uncopied HF cache: `0.0`; pure HF `full_ids` vs `sp=64` split: Layer-1 `GatedDeltaNet` `0.00781` in BF16 vs `2.38e-6` in FP32) confirm BF16 prefix-cache divergence originates inside upstream BF16 `Qwen4Moe` execution:

| Condition | Active-Slot `max \|norm_logit diff\|` | Active-Slot `mean \|norm_logit diff\|` | `max \|prob diff\|` | `mean \|prob diff\|` | Paired Counterfactual Flips (`A->B`) |
| --- | ---: | ---: | ---: | ---: | --- |
| **`alpha_clef = 0.0`, no LoRA** | `3.7500` | `0.8969` | `0.0765` | `0.0108` | `100%` (`q_health: true->false`, `q_action: a->b`) |
| **`alpha_clef = 0.5` + Active LoRA (`r=8`)** | `3.8362` | `0.8992` | `0.0861` | `0.0119` | `100%` (`q_health: true->false`, `q_action: a->b`) |

Measured B200 latency (`base_2q`, unpadded `1q` vs `batched_prefix_fork`): `independent` `187.18 ms`, `batched_fork_chunk64` `177.05 ms`, `batched_fork_chunk0` `166.93 ms`.

---

## 4. Artifacts & Checksums

- [`no_training_gate.json`](no_training_gate.json) — initial PR #56 gate capture (`exit 3`, caught serializer diff)
- [`no_training_gate_b200_detailed.json`](no_training_gate_b200_detailed.json) — full question-keyed B200 gate & LoRA diagnostic receipt
- [`preflight_audit.json`](preflight_audit.json) — Parquet-only (`35,717` rows, `0` leaks) firewall preflight summary
- [`SHA256SUMS`](SHA256SUMS) — SHA-256 verification ledger
