# 06 — Calibration Thermometer, 4-Claim Releases, Shadow Mode & Company Metrics

---

## 1. Calibration Thermometer (Never a Predetermined Temperature)

`Sev` proved a narrow binary log-score mechanism where noisy objectives push fitted temperatures upward, **not** a universal rule that every deployed model needs $T > 1$. Put a **calibration thermometer** in every release process:
1. **Always fit on EMA / merged weights** (never raw weights, which mask EMA underconfidence).
2. **Fit on one population, measure transfer on another:** Fit the 6-parameter FP64 L-BFGS curve $\log T(\text{type}, K) = a_{\text{type}} + b_{\text{type}}\log(K/2)$ on a balanced multi-domain split and explicitly report out-of-population transfer NLL/Brier/debiased ECE.
3. **Never rely on plug-in binned ECE alone:** Plug-in binned ECE is discontinuous and upward-biased on finite single-seed runs (Błasiok et al. 2023; Kumar, Liang & Ma 2019). Every release scorecard reports **debiased ECE**, **bootstrap 95% confidence intervals**, and **post-temperature-scaling NLL, Brier, and RPS**.
4. **Zero-Shot Debiasing & Statistical Wrappers:**
   - **Contextual Calibration (`state=""`)**: default prior-agnostic zero-shot debiaser.
   - **Batch Calibration (`balanced_prior_only=True`)**: strictly restricted to known-balanced benchmarks/streams (harms imbalanced production queues).
   - **Learn-Then-Test (LTT):** Finite-sample Clopper-Pearson threshold guarantees (`P(Risk <= alpha) >= 1 - delta`).
   - **$O(K)$ RPS Conformal Sets:** Guaranteed contiguous ordinal intervals (e.g., `{B1, B2}`) on `score`.

### 1.1 Grounding Calibration, Hidden Abstention Trap & Zero-Error Negative Floor (`stage2_ab_results.json`)

- **Separate Geometry From Dev-Frozen Gated Operating Points:** Geometry-only `SEALED150` `Acc@50` (`84.17%` Phase 1 / `83.33%` Stage `2.0a` on EG2 Arm 2) must never be conflated with deployable detection. At uncalibrated `p=0.50` ($\text{logit}=0.0$), Arm 2's **`0/30` (`0.00%`) absent FP masked `100.0%` positive abstention (`0/120 = 0.00%` recall)** because all positive logits sat below zero ($\mu = -0.3485$); under zero-leak dev-frozen threshold `tau_dev_0fp_frozen`, Arm 2 reached **`68/120 = 56.67%` gated `Acc@50` @ `1/30 = 3.33%` absent FP** (`AUROC = 0.92639`, dev-only / no promotion vs live `herb-omni-v3` at `70.00%` @ `0.00%` FP). Contrastive mixing (Arm 3) shifted confidence logits (`+2.08` pos / `+3.12` neg) and dropped AUROC `-12.36 pp` (`0.80278`), causing `30/30` (`100.0%`) absent FP at `p=0.50`. Disjoint-dev Platt scaling reduced `SEALED150` box confidence `ECE` `11.8×` on Arm 2 (`0.46166 → 0.03901`, `Brier 0.28588 → 0.05558`).
- **Clopper–Pearson Zero-Error Negative Floor:** Even **`0/30` absent FP carries an exact 95% one-sided upper risk bound of $1 - 0.05^{1/30} = 9.50\%$**; certifying $\le 1\%$ absent FP at 95% confidence requires **$\ge 299$ independent negative cases** ($\lceil \ln(0.05)/\ln(0.99) \rceil = 299$).

---

## 2. Two Receipts, Four Separate Claims & Three Menu Denominators

Informed by the original KLM Tern baseline (`1.54` Decision Index 0.3 at `86.77%` coverage), bare-DMIS vs. reranker tradeoffs, and the first-turn specification ([SPEC.md](../docs/SPEC.md), [IMPLEMENTATION.md](../docs/IMPLEMENTATION.md)):

- **Behavior Receipt:** Family-grouped decisive pairs both-sides-correct ($\ge +5\text{ pp}$ vs. equal-budget ordinary rival, paired family-bootstrap 95% lower bound $> 0$; unsupported fails pair), irrelevant-edit stability ($\le 2\text{ pp}$ guardrail), missing-evidence routing, and candidate-omission handling.
- **Use Receipt:** Exact one-sided 95% Clopper-Pearson UCB on auto-verification error rate (**requires $\ge 149$ independent representative auto-verifications even at 0 errors to certify $<2\%$ risk** — sibling variants do not count as independent!), useful coverage vs. cost, and **three menu-coverage denominators**: (1) candidate recall on knowable cases, (2) reader accuracy conditional on candidate presence, and (3) proposed routing across ALL eligible cases (plus count unknown).
- **Event-Recomputed Release Integrity (AutoJev rule):** Recompute headline metrics directly from frozen prediction rows + separate sealed answer key, tagging `(population, split_role, denominator, producing_release, scoring_revision)` and hard-rejecting selection/development metrics mislabeled as confirmation.
- **Offline Geometric Rotation Pooling (AnyJev diagnostic):** Verified on 749 Tern Finance states (step 14,586: `39.25% / 1.9151` → arithmetic `39.92% / 1.8939` → geometric `40.32% / 1.8892`; step 21,879: `39.65% / 1.9921` → geometric `39.65% / 1.9858`). Keep as an offline `Choice`-only diagnostic; never enable running batch priors during replay.

| Claim | What It Measures | Key Artifacts |
| :--- | :--- | :--- |
| **1. Runtime Conformance** | Valid simplex probabilities, typed API contract (incl. `score` vs `choice`), compiled GPU/Mac latency, 8K–32K FP32-under-BF16 numerical parity | Conformance suite + latency percentiles |
| **2. Supported Coverage & Visibility** | Fraction of eligible requests served without error AND exact state/option token visibility (zero silent option truncation per Sev) | `VisibilityReport` summary across workflows |
| **3. Judgment Quality (by `target_semantics`)** | Accuracy, NLL, KL, Brier, RPS, debiased ECE, post-TS metrics + bootstrap 95% CIs reported **separately** for `audited_fact`, `reviewer_consensus`, `empirical_outcome`, and `teacher_estimate` | Per-semantics tables + calibration thermometer + permanent regression check |
| **4. Useful Automation** | Fraction of eligible workflow cases resolved automatically at fixed tolerated error rate + net cost per resolved case (inference + retries + escalation + review) | End-to-end `policy.py` workflow scorecard + known remaining failures |

---

## 3. Shadow Mode & Stratified Adjudication Sampling

Before promoting a candidate release, run incumbent and candidate in parallel shadow mode on eligible workflow inputs (`testforge.box.releases.ShadowModeRunner`):
- Sample **disagreements** between incumbent and candidate for adjudication.
- **Critically, ALSO sample random agreements AND confidently automated cases:** A review queue populated solely by low-confidence or escalated cases systematically misses confident errors.
- Promotion emits a versioned portable bundle (weights/ref, tokenizer, renderer, schema version, calibration thermometer, content hashes, lineage back to triggering incidents, honest known remaining failures, and a rollback target).

---

## 4. The Three Compounding Company Metrics

Judge the miniature company as a whole by three numbers:
1. **Useful Automation:** At a fixed tolerated error rate, what fraction of eligible cases does the workflow resolve, and what does each correctly resolved case cost after inference, retries, escalation, and review?
2. **Learning Efficiency:** How many reviewer hours, teacher calls, and GPU-hours did it take to produce a confirmed gain on a new source family—and did targeted case-family generation beat spending that same budget on random examples?
3. **Transfer:** When we fixed one customer-visible incident, how many independently authored workflows improved (e.g., Repair serial binding → Invoice-to-PO matching), and which old capabilities regressed?

---

## 5. Step One Milestone, Execution Gates & Host Safety Rails

- **First Gating Milestone (Step One — `evaluate_step_one_benchmark_gate`):** Before launching Turn 1+ workflow tuning, a frozen general-purpose **Tern v0** candidate (bare-DMIS `UltraBERT-150M` + `CosineSpanHead` + plain unclamped soft CE + EMA) must beat **Amber 150M (`42.75/100`)** on the complete **`140,178`-request** public **Decision Index 0.3** with the official scorer and all 5 artifact SHA-256 digests archived (historical Tern 50:50 sits at `10.73/100`, gap `-32.02`). Partial subsets and mock/smoke runs remain `status="OPEN"`.
- **Atomic CAS Release Pointers (`stage_and_promote_release` / `rollback_release`):** Releases stage digests outside the active pointer, run fixed preflight probes, verify `expected_current_release_id`, and swap `box_data/active_release.json` atomically via `os.replace()`.
- **Production Host Isolation:** Never modify active production training runs (`kfih4amf4z50hf`) without explicit human sign-off; run exploratory Gates 0–2 and Gate 4 dry-runs strictly on the study host (`68.209.74.85`) or local Mac.
- **Host Owns Gates:** Agents may summarize diagnostics and propose falsifiable hypotheses in the append-only ledger; host code exclusively computes metrics, enforces `mix_heldout` isolation, checks budgets, and evaluates multi-metric promotion bars.
- **Mandatory Human Pause Gates:** Stop and emit JSON + Markdown reports after Gate 0, Gate 1, Gate 2, Gate 3 (pre-`mix_heldout`), and Gate 4 dry-run.
- **Serving Parity Guardrail (`HERB_PREFIX_KV`, `986ce14` / `fdd54c3`):** Keep opt-in state-prefix KV caching **OFF by default** (`HERB_PREFIX_KV=false` in `deploy/herb_serve_rs/src/config.rs`) on all bidirectionally trained weights (`1/4` needle flip, `max_tv = 0.6826–0.8428`) until causal-prefix models restore exact parity.
- **Distributed Mutex Rule (`HER-30`, `scripts/ops_board.py`, `AGENTS.md`):** Never use `hf-mount` (`~/bucket/ops/`, FUSE/NFS eventual consistency and last-writer-wins semantics) as a cross-host lockfile or distributed mutex; keep transactional SQLite on hub-local `ext4` disk (`testforge-hub`) as single authoritative lease/claim writer and treat `~/bucket/ops/BOARD.md` strictly as a rendered view.
- **`HER-31` Crash-Replay & Single-Use Approval Ordering (`34625eb`, `src/testforge/linear_agent/{store,gateway}.py`):**
  - **Atomic `'interrupted'` Event Reclaim (`LinearSessionStore.try_claim_event`):** Reconciling crashed turns as `'interrupted'` without letting `try_claim_event()` atomically transition `status = 'interrupted' -> 'executing'` (`WHERE event_id = ? AND status = 'interrupted'`) inside `BEGIN IMMEDIATE` causes reconnect replays to be misclassified as `duplicate(interrupted)` and silently dropped; atomic reclaim returns `ClaimResult(True, reason="reclaimed_interrupted")`.
  - **Idempotent Crash-Replay Before Single-Use Approval (`ActionGatewayServer.execute_request`):** Checking single-use `founder_cli` approvals via `consume_approval(..., allow_consumed=False)` *before* checking `external_actions` causes crash-replay of an already-recorded `operation_id` (or `(action_type, target_hash, session_id)`) to fail `403 already consumed` instead of returning idempotent `200 {"ok": True, "deduplicated": True}`. Always check `lookup_external_action(...)` first (`status in ("started", "completed", "dry_run")`) and re-verify actor, `VALID_APPROVAL_MINT_SOURCES` (`mint_source`), expiry, `issue_id`/`action_type`/`target_scope` scope, `max_budget_usd` budget, and HMAC via `verify_consumed_replay_approval(...)` (`_validate_approval_row(..., allow_consumed=True)`), while keeping distinct-`operation_id` approval reuse fail-closed `403`.
- **Spark `aarch64` GB10 Build & Safetensors Mmap Staging (`HER-16`, `926ac38`–`0546590`):** Compiling `herb_serve_rs` (`gemm-f16` in `Cargo.lock`) on `aarch64` DGX Spark GB10 requires **`RUSTFLAGS="-C target-feature=+fp16"`**. Never memory-map multi-GB `.safetensors` checkpoints directly from `hf-mount-nfs` (`~/bucket`): random mmap page faults stall on `folio_wait_bit_common`. Always stage checkpoints onto local `/dev/shm` before running parity or serving binaries.
- **`HER-16 M5b` Mixed-Workload Burst & Why `2.39 GiB` VRAM != `3->1` Consolidation (`fc45498` — GB10 Dev-Only Preview — NOT L4 Certification):** Under `91/91` CUDA `cargo test --lib --features cuda --locked` (`88/88` CPU), strictly uncached mixed `text`/`vis_box`/`audio`/`mixed_av_r4` bursts on `codex-bunny` (`NVIDIA GB10 sm_121`, CUDA 13.0 `BF16`, no FlashAttn) hit `72/72` `200 OK` (`0` 5xx) with peak VRAM bounded at `2,162 MiB` (`c=1`), `2,290 MiB` (`c=4`), and `2,450 MiB` (`2.39 GiB` at `c=8`), plus a clean restart smoke (`SIGTERM` `0.314 s` `rc=0`, restart to `/health 200` in `6.51 s`, first multimodal `200` in `441.3 ms` — restart smoke only, distinct from live failover). Crucially, uncached `2,304`-patch ViT passes (without FlashAttn) saturate single-worker throughput at `~3.1 req/s` and degrade FIFO-shared `text wall p95` from `29.86 ms` (`c=1`, overall `814.7 ms`) to `611.6 ms` (`c=4`, queue `835.5 ms`) and `1,334.4 ms` (`c=8`, queue `1,832.2 ms`)—showing small VRAM alone is insufficient and requiring **FIFO vs. reserved-text-lane / bounded-media-admission isolation on GB10** before concluding which of FlashAttn, media caching, or `min_replica=2` are individually necessary prior to L4 production cutover.
- **`HER-16 M5c` Request Media Dedup, `no-store` LRU Guard & Pure-Text Prioritization (`1e1d285` — GB10 Dev-Only Preview, consolidation gate CLOSED — NOT L4 Certification):** Under **`95/95` CUDA tests** (`0.0` cross-binary parity diff), `RequestMediaPool` + `raw_image_asset_key`/`raw_audio_asset_key` (`deploy/herb_serve_rs/src/{api,model/media_cache}.rs`) deduplicate request-scoped media across R4 question groups and `box` questions; `request_disallows_cache` fixes a `no-store` cache leak by blocking persistent LRU `MediaCache` insertion whenever `Cache-Control: no-store` or JSON `no_store: true` is present; `DynamicBatcher::retire_media` (`batcher.rs`) routes CUDA `Arc<MediaContext>` drops safely back to `herb-batch-worker`; `Eg2OmniRuntime` adds `vision_encode_count`/`audio_encode_count` counters; and `WorkerBacklogs` separates `text_score` from `mm_score`/`media_encode` to prioritize pure-text inference with bounded anti-starvation (`MAX_MEDIA_PREEMPT_ROUNDS = 4`, `MAX_MEDIA_PREEMPT_WAIT = 600ms`). On the frozen open-arrival GB10 trace (`codex-bunny`), M5c reduces **`text wall_p50` `2,380.7 -> 124.2 ms` (`-94.8%`, `19.2×`)**, **`text wall_p95` `5,118.5 -> 424.6 ms` (`-91.7%`, `12.1×`)**, **`mixed_av_r4 wall_p95` `13,723.9 -> 7,142.2 ms` (`-48.0%`, zero AV starvation)**, **`drain_time` `15.39s -> 9.44s`**, and **peak VRAM `2.39 -> 1.96 GiB`**, with clean `SIGTERM` restart smoke (`0.264s` / `6.412s`)—remaining strictly **GB10 Dev-Only Preview, consolidation gate CLOSED** until L4 FlashAttn, `HER-28`, and HA benchmarks clear.
- **`HER-23` / `HER-28` / `HER-32` Serving Contract & Router-LoRA Retirement Gates (`6e7ff4b`, `4336a3e`, `e373102` / `90e08e2`):**
  - **R1 `noul` Key Resolution:** `render.rs` orders `noul` slots as `["true", "false"]` while Python `ordered_option_pairs` emits `["false", "true"]`; resolve `p_true` strictly by key `"true"` (`resolve_noul_p_true` in `eg2_omni.rs`), never by fixed index `probs[0]`.
  - **R6 Pre-Projection `H=512` Taps:** Tap pre-projection uniform `H=512` `language_model.layers[*]` hidden states for `HybridSetAttentionHead`, `SpatialBoxHeadV3`, and `HER-28` `SpanBilinearHead`, never post-`embedding_projection` `768`-d outputs.
  - **Router-LoRA Retirement Gate (`4336a3e`, `no-store` replay):** Live shadow replay (`n=24` `core`) proved `herb-150m` (`router` + `span` LoRA) achieves **`8.3%` wrong actions (`0` missed jailbreaks, `$1.601/1k` correct workflows)** vs. incumbent deterministic routing (`20.8%`), whereas unadapted zero-shot `herb-380m` suffers **`25.0%` false-local-resolve blocks** on `core` `grounded_synthesis`. Keep `herb-150m-rs` live until EG2 passes `HER-28` `TaskLoRA` + `SpanBilinearHead` parity (`FULL_3_TO_1_READY`).
