# 04 — Optimization, Weight Averaging & Multi-GPU Systems

---

## 1. UltraBERT & HF Optimization Presets

| Parameter | Broken Legacy Default | UltraBERT-150M / 380M Preset | ModernBERT / RoPE Encoders | Causal Decoders (Full / LoRA) |
| :--- | :--- | :--- | :--- | :--- |
| **Encoder Peak LR** | `3e-5` (uniform) | `1.0e-5 – 1.5e-5` (`5e-6` in 8K–16K tail) | `2.0e-5 – 3.0e-5` | `1.0e-5` full / `1.0e-4` LoRA |
| **LLRD** | `1.0` (none) | `0.93 – 0.95` across 24 layers; emb `0.20×` | `0.95`; emb `0.30×` | `0.95` (full FT) |
| **Head Peak LR** | `6e-4` (20×) | `1.0e-4 – 1.5e-4` (+200-step frozen warmup at `3e-4`) | `1.5e-4` | `1.0e-4` |
| **Weight Decay** | `0.02` everywhere | Enc `0.10`, Head linears `0.01`, **Scales/Norms/Biases/Gates/ScalarMix/PoolQueries `0.00`** | Enc `0.05`, Head `0.01`, Exemptions `0.00` | Enc `0.05`, Head `0.01`, Exemptions `0.00` |
| **Optimizer** | AdamW ($\epsilon=10^{-8}$) | `adamw_torch_fused`, $\beta_1=0.9, \beta_2=0.98, \epsilon=10^{-6}$ | Same | Same |
| **LR Schedule** | Linear / Cosine | **WSD**: 3% linear warmup → 77% stable → 20% `1-sqrt` cooldown | Same | Same |

### Optimizer Challengers
- **Un-fused Muon (Moonlight decoupled WD, optional Gate 2C):** Apply Newton-Schulz orthogonalization only to **un-fused** attention V/O and MLP 2D matrices (un-fusing QKV and SwiGLU prevents late-training subspace coupling, Chen et al. 2026); keep AdamW on embeddings, heads, and all 1D/0D parameters.
- **Avoid Schedule-Free AdamW:** Trails explicit WSD cooldown on downstream quality and calibration in controlled 2025–2026 studies.

---

## 2. Dual EDM2 Power-Function EMA & Post-Hoc KKT Synthesis

Fixed-decay EMA (`decay=0.999`) retains **60.6%** of the untrained random head at step 500 and **32.5%** at step 1,122, while capping the averaging horizon at 1,000 steps regardless of run length.

**EDM2 Power-Function EMA** (Karras et al., CVPR 2024):
$$\beta_\gamma(t) = \left(1 - \frac{1}{t}\right)^{\gamma + 1}, \qquad \sigma_{\text{rel}}(\gamma) = \frac{\sqrt{\gamma + 1}}{(\gamma + 2)\sqrt{\gamma + 3}}$$
- At $t = 1$, $\beta_\gamma(1) = 0.0$ → step-0 random-head bias vanishes immediately.
- **Frozen-Backbone Warmup Rule:** Pause EMA during the 200-step frozen-backbone head warmup, then call `ema.reset_from(model)` when unfreezing so $t = 1$ starts cleanly on full-backbone training.
- **Dual Shadows:** Track $\gamma_1 = 16.97$ ($\sigma_{\text{rel}} \approx 0.05$) and $\gamma_2 = 6.94$ ($\sigma_{\text{rel}} \approx 0.10$) in FP32.
- **Dtype Safety (Multi-Model Forge):** Never pass raw BF16/FP16 parameter tensors directly into `torch._foreach_lerp_` against FP32 shadows—promote per-parameter or cast source lists cleanly when `p.dtype != shadow.dtype`.
- **Overflow-Safe KKT Synthesis:** Compute Hilbert inner products $\langle w_i, w_j \rangle$ strictly in **ratio form** (`(m / t_i)**(g_i + 1)` via `math.log(m / t_i)`) so float64 never overflows at large $t$, solving the sum-to-one KKT system offline to materialize any $\sigma_{\text{rel}} \in \{0.03, 0.05, 0.075, 0.10, 0.14\}$ on $S_{\text{sentinel}}$.

---

## 3. Corrected Warmup-Stable-Merge (WSM) & 3-Point Souping

Under a WSD stable phase, merging $m$ chronological snapshots $\theta_0, \dots, \theta_{m-1}$ simulates a virtual decay schedule without extra steps (WSM, ICLR 2026).

### Bug Fix Documented: Decreasing LR Ratio Required
If $r(u)$ is the **remaining LR ratio** decreasing from $r(0) = 1$ to $r(1) = 0$ over progress $u \in [0, 1]$:
- `1-sqrt`: $r(u) = \sqrt{1 - u}$
- `cosine`: $r(u) = \frac{1}{2}(1 + \cos(\pi u))$
- `linear`: $r(u) = 1 - u$

Then the cumulative merged weight at boundary $u_j = j/m$ gives strictly positive, monotonically increasing weights toward later checkpoints without `abs()` or `reversed()` hacks:
- Assign interval weights proportional to virtual step progress simulated at decreasing LR—equivalently, with decreasing schedule $r_j = r(j / m)$ for $j = 0, \dots, m$, the exact non-negative coefficients are $c_{j-1} = \int_{(j-1)/m}^{j/m} \text{density}(u)\,du$ or discrete differences $w_j$ on the **reversed** remaining-LR curve so that $\sum_j c_j = 1$ and $c_{m-1} \ge \dots \ge c_0 > 0$.
- **Apples-to-Apples Rule:** Compare WSM(Stage 2A) vs. EDM2(Stage 2A) to pick the best **Stage 2A endpoint / Stage 2B start**, and separately compare Stage 2B 1-sqrt endpoint vs. 3-point Stage 2B soup ($\theta_{T/2}, \theta_{3T/4}, \theta_T$) vs. Stage 2B EDM2 synthesis—never confound WSM (Stage 2A data) against Stage 2B cooldown (distilled data).

---

## 4. Checkpoint Selection (`S_sentinel`)

Stop selecting on raw Original Tern 5k. Select strictly on **EMA weights** via:
$$S_{\text{sentinel}} = 0.25\,S_{\text{Stratified Tern}} + 0.35\,S_{\text{Synthetic}} + 0.40\,S_{\text{mix\_dev}}$$

---

## 5. LPT Token-Balanced DDP Packing & Kernel Realities

### Cutting the 8-Rank Straggler Bubble (~2× Speedup)
Random band distribution across 8 GPUs on heavy-tailed lengths (80–8,192 tokens) wastes **45.8%–63.0%** of GPU time waiting at all-reduce barriers (`1.84×–2.70×` max/mean step latency).
- **LPT Fix:** For every global step's $W \times G$ shuffled bands, sort descending by padded token cost and greedily assign each band to the rank with $< G$ bands and minimum cumulative load.
- Cuts idle bubble to **26.4%–27.4%** (`1.36×–1.38×` max/mean) while preserving the **mathematically identical global batch**.
- Always pair with `dataloader_num_workers=2` and `persistent_workers=True`.

### FlexAttention & `ScalarMix` Memory Realities
- **FlexAttention partial tiles:** Short options (~16 tokens on Finance 20-way) pack 7–8 options per 128×128 tile, making those tiles partial blocks. Pad sequences to multiples of 128 to avoid recompile storms, and benchmark `BLOCK_SIZE=64` vs. `128` vs. SDPA.
- **Memory-safe `LayerScalarMix`:** At 8K–32K context on 380M–7B backbones, caching all $L$ hidden states multiplies activation memory by $L$. Support `layer_stride` / strided subset selection or hook-based online accumulation.

### Frozen-Activation Reuse (`HER-30`) & Stage `2.1` Lean 3-Arm Mechanics (`900c5db`)
- **Frozen suffix activation cache (`scripts/bench_frozen_activation_reuse.py`):** Strictly for **repeated frozen-head sweeps** (not general full-backbone training), caching frozen backbone suffix layers once via `extract_suffix_layer_cache` and training/evaluating `HybridSetAttentionHead` via `forward_head_from_cached_item` across `2K–16K` achieves **`67.42×` steady-state epoch speedup** (`36.51s → 0.54s`), **`15.74×` cold 20-epoch speedup** (`730.1s → 46.4s` incl. extraction; **`10.8s`** warm cache reuse), **`break_even = 0.99` epochs**, and **`5×` lower peak VRAM** (`7,856 MB → 1,570 MB`).
- **Mixed-precision autocast parity trap (Critical):** Cached suffix tensors from BF16 backbone extraction triggered an initial **`0.028` max abs logit mismatch** when fed into an FP32 head without matching autocast context. Enclosing `forward_head_from_cached_item` inside `torch.autocast("cuda", dtype=torch.bfloat16)` restores **`0.0` forward logit, proper-scoring loss, and 1-step AdamW parameter `max_abs_diff`** (`grad_max_abs_diff = 2e-7`).
- **Stage `2.1` Lean `2A/2C/2D` Pre-Flight (`scripts/train_embeddinggemma2_omni.py`, `tests/test_herb_embeddinggemma2.py`, `29/29` PASS):** Verify bit-for-bit `ckpt_step_N` + `trainer_state.pt` optimizer/RNG resume (`2A` `stage2_1_control`), shared-trunk `apply_pcgrad_and_set_grads` conflict projection (`4/30–20/30` resolved per step on `2C` `stage2_1_pcgrad_contrastive`), and `compute_box_distill_and_margin_loss` spatial mask/box KD + asymmetric confidence margin hinge (`2D` `stage2_1_grounding_distill`) before paid cluster launch.

### Gate 3 CoT-SC Token Budget Reality Check
Before launching `M=8` CoT-SC with a 27B teacher, compute exact output tokens:
$$\text{Total Output Tokens} = N_{\text{rows}} \times M \times \bar{L}_{\text{cot}}$$
- `250k × 8 × 192 = 384M` output tokens → **7–11 hours** on 8×H100 FP8 at 10k–15k tok/s (not 1.5–2.2h!).
- Use `testforge.cli distill-budget` to size `N_rows` (typically **25k–50k** highest-epistemic-JSD rows for a 27B teacher, or use a faster sparse MoE / 4B teacher) so Stage 2B stays within budget.

---

## 6. DGX Spark (GB10) Fleet Systems & Workload Routing

Follow the installed NVIDIA skill at [dgx-spark-skills](../.agents/skills/dgx-spark-skills/SKILL.md) and fleet manifest [dgx_spark_fleet.json](../configs/dgx_spark_fleet.json) whenever targeting local DGX Spark nodes (`codex-bunny`, `codex-banana`, `codex-buttercup`, `codex-blossom`, `codex-bliss`, `codex-bolt`):

### Platform Invariants (`NVIDIA/dgx-spark-skills`)
- **Architecture & GPU:** Linux Arm64 (`aarch64`) + **NVIDIA GB10** (compute capability `12.1`, CMake `121-real`), CUDA Toolkit `>= 13.0`. Always match Arm64 wheels and NGC DGX Spark container tags (never assume `x86_64` binaries work).
- **Unified Memory Pool:** GB10 uses ~`119–123 GiB` unified system memory shared across CPU and GPU—never invent separate discrete VRAM capacities, and always check live `free -h` alongside resident inference workers before sizing batch budgets or spawning concurrent jobs.

### Workload Mapping Across the 6-Node Fleet
1. **GPU Verification & Candidate Audit (`codex-bunny` primary):** Run `pytest -v` (activating [test_torch_modules.py](../tests/test_torch_modules.py) on real GB10 CUDA) and inspect existing bare-DMIS `~/tern-runs/` checkpoints.
2. **Sharded Step One Evaluation (`140,178` Decision Index 0.3 requests):** Partition blind request shards across 4–5 idle Spark nodes (`codex-bunny`, `codex-buttercup`, `codex-banana`, plus `codex-blossom` / `codex-bliss` after disk cleanup), merge frozen `predictions.jsonl`, and evaluate centrally via `evaluate_step_one_benchmark_gate()`.
3. **Zero-API-Cost Local Teacher & SchemaLab Rollouts:** Route concurrent `RaoBlackwellMarginalizer` / Gate 3 teacher logprob calls to resident Spark 120B services (e.g., `codex-bunny` `127.0.0.1:8094` or cluster endpoints).
4. **Parallel Turn 1 Matched Arms:** Run targeted case-family training on one Spark node in parallel with equal-budget ordinary continuation (**Cheaper Rival #2**) on another idle Spark node under identical frozen seeds and configs.

### Mandatory Preflight Checklist Before Any Remote Spark Launch
Run read-only checks first (`nvidia-smi`, `free -h`, `df -h ~`, `ps -eo pid,pcpu,pmem,cmd --sort=-pmem | head -n 10`, `cat ~/spark-hold.json`):
- **Never interrupt active training:** Leave `codex-bolt` untouched while active `KLM-1.6` training is running (`96%` GPU util).
- **Disk headroom guardrail (`>= 20 GiB` free):** Do not write new checkpoints or Hugging Face caches onto critically full nodes (`codex-bliss` at `2.0G` free, `codex-blossom` at `3.9G` free) until stale artifacts are cleared.
