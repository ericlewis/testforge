# Herb-380M Architecture, Vela3-Fast Weight Surgery & Super-Teacher Spec (Track 5 `#432`)

- **Owner:** `vp-research` (AI & Science Division)
- **Date:** `2026-12-01`
- **Primary Source Audit:** [VELA3_ULTRAVBERT_AUDIT.md](VELA3_ULTRAVBERT_AUDIT.md)
- **Canonical Master Data:** [TYPED_DECISIONS_MASTER_V1.md](TYPED_DECISIONS_MASTER_V1.md) (`~/bucket/data_packs/typed_decisions_master_v1/`, `79` train shards = `7,907,850` rows, `0` eval leakage)

---

## 1. Strategic Objective

Upgrade Apache-2.0 `vllm-sr/vela3-fast` (`UltraBERT-380M`, **`50.36`** public DI 0.3) into **`Herb-380M`** (**`52–54+`** DI 0.3) with full TestForge serving & architectural advantages, then turn `Herb-380M` around as a **same-family, identical-tokenizer, 24-layer super-teacher** to drive **`Herb-150M`** from `43.03` toward **`45–47+`** DI 0.3.

| Dimension | `vllm-sr/vela3-fast` (Apache-2.0) | `Herb-380M` (Target) | Why `Herb-380M` Wins |
|---|---|---|---|
| **Backbone** | `UltraBERT-380M` (`24L, H=1024, I=3072, 8h, d=128, sw=128/global`), `vocab=49160` | Exact same `UltraBERT-380M`, **`vocab=49152`** (8 marker rows cleanly sliced) | 100% native Candle Rust `herb_serve_rs` (`ultrabert.rs` + `head.rs` already read `cfg.hidden_size`, `cfg.intermediate_size`, `cfg.vocab_size` dynamically — **ZERO Rust changes!**) |
| **Decision Head** | Single-layer `[Q]/[O]/[SEP_SCHEMA]` independent cosine+MLP (`~5.0M`), no `score` head | **`HybridSetAttentionHead`** (`LayerScalarMix` + `AttentiveSpanPool` + permutation-equivariant `SetAttentionBlock` + ordinal `score` head + `cal_a/cal_b`) | Option-to-option contrast (`SetAttentionBlock`) + multi-layer scalar mix + native ordinal `score` calibration |
| **Multi-Question Serving** | 1 full forward pass per question (`6q` = `6×` state encoding) | **Shared-State Block-Diagonal Packing** (`dense_sdpa_packed` / `varlen`) | Encodes state **ONCE** across all `Q` questions (`3–5×` lower latency on multi-question requests) |
| **Modular Adapters** | 9 adapters = **`5.1 GB`** (copies top `4–12` full layers per adapter!) | Pure flat ContextVar `TaskLoRALinear` (`r=32`, **`~24 MB`** BF16 per adapter) | **`200×` leaner per adapter** with exact **`0.00000000`** base diff when off |
| **DI 0.3 Score** | `50.36` (`K=21.2, L=53.1, R=66.9, T=73.7, A=43.1`) | **`52–54+` target** | Warm-starts from `50.36` `soup_X2` backbone + superior `HybridSetAttentionHead` + `typed_decisions_master_v1` + 2-order permutation consistency |

---

## 2. Phase 5A — Immediate Cluster E Upgrade (`vela3-fast` `50.36` -> `Herb-150M` `44–45+`)

Do NOT limit Cluster E (`Herb-150M`) to `42.9`-scoring peer teachers (`v1.1.4` / `ub_rerank_stage3b_r5`):

1. **Download Apache-2.0 `DecisionEncoder` only (`1.5 GB`):**
   ```python
   snapshot_download("vllm-sr/vela3-fast", ignore_patterns=["*_adapter.safetensors"])
   ```
2. **Fast 8-GPU Logit Scoring (`~8–10 min` on 8× RTX PRO 6000):**
   - Score high-headroom shards from `typed_decisions_master_v1`:
     - Targeted regression & headroom shards (`#419`/`#431`/`#433`): `v42_tools_retrieval_arts_60k` (`API-Bank`, `ToolRet`), `v43_real_esci_anli_hella_wino_arts_60k` (`ESCI`, `ANLI`, `HellaSwag`, `WinoGrande`), `v51_tr_o4_part{1,2}`, `v26_knowledge_arts_120k`, `v45_real_causal_halluc_math_irony_pref_60k`, and `entity_other_v1/train.jsonl` (`4,380` rows).
     - **STRICT `#227` GUARD:** NEVER distill `vela3-fast` onto `v38_pyexec_32k`, `v39_arts_math_60k`, `v41_causal_clinical_sarcasm_musr_60k`, or `invoice_matching` (keep existing verified gold / Karpo targets on those shards).
   - **Extract raw pre-softmax logits** via `DecisionEncoder._logits(H, grp)` (`tau = 0.06359`, fit `T_vela` on `v11_val`, typically `1.4–1.8`).
   - **Mandatory 2-Order Permutation Averaging (`o1` + `o2` reversed)** on `entity_other_v1` and `choice` rows (`z_avg = 0.5 * (z_o1 + z_o2_aligned)`) to eliminate Vela's RoPE last-option bias.
   - **Gold-Gated Multi-Teacher Ensemble (`vela3-fast` + `Karpo`):**
     - Both agree with gold: `0.50 * p_vela + 0.50 * p_karpo`
     - Only `vela3-fast` agrees with gold: `0.80 * p_vela + 0.20 * one_hot(gold)`
     - Only `Karpo` agrees with gold: `p_karpo`
     - `score` rows: preserve `Karpo` ordinal soft targets (since `vela3-fast` has no ordinal `score` head).
   - Keep `anchor_kl_on_all=False` (replay-only `v1.1.4` KL anchor on `stage2_ready/v20_stage2_260k` + `negation_noul_v1`) so `Demo01 >= 95%`, `H2 >= 79%`, and `Tools/Retrieval` regressions vanish -> targeting **`44–45+` Official 140k DI 0.3**.

---

## 3. Phase 5B — `Herb-380M` Exact Weight Surgery & Training Recipe (`52–54+` DI 0.3)

### 3.1 Exact Weight Surgery (`vllm-sr/vela3-fast` `model.safetensors` -> `Herb-380M`)

Every backbone key in `vllm-sr/vela3-fast/model.safetensors` (`231` tensors, `soup_X2`, `UltraBERT-380M`) maps 1:1 to `Herb-380M`'s `UltrabertModel` (`backbone.*`) with **two exact surgical steps**:

1. **Vocabulary Slice (`49160 -> 49152`):**
   - `vela3-fast` appends 8 marker IDs (`49152..49159`: `[Q], [O], [ABS], [SEP_SCHEMA], [SEG_user], [SEG_answer], [E], [SEG_context]`).
   - `Herb-380M` keeps the canonical **`vocab_size = 49152`** tokenizer (`Herb-150M` 1:1 tokenizer parity, zero control-token spoofing surface, 100% shared-state packing compatibility):
     ```python
     # Strip Vela's 8 appended marker rows cleanly
     herb_embed = vela_sd["embed_tokens.weight"][:49152, :].contiguous()  # [49152, 1024]
     ```
2. **Backbone Copy + Fresh `HybridSetAttentionHead(hidden_size=1024, width=512)`:**
   - Copy all `24` transformer layers (`layers.{0..23}.{attn_norm,self_attn.{q,k,v,o}_proj,mlp_norm,mlp.{gate,up,down}_proj}`) + final `norm.weight` (`[1024]`) directly (`strict` shape match: `H=1024, I=3072, 8h, head_dim=128, sw=[128,128,null]*8, rope_theta=[1e4,1e4,2.56e6]*8`).
   - Drop Vela's single-layer head (`w_p, w_q, w_o, cls_mlp, log_tau`).
   - Attach fresh `PortableHybridSetAttentionHead(num_layers=24, hidden_size=1024, width=512, layer_stride=4, per_type_scalar_mix=True, num_sab_layers=1, num_sab_heads=8)` (`~6.2M` params in FP32, `selected_indices=[3,7,11,15,19,23]`).
   - Verify exact Candle Rust `config.json` parity (`model_type="herb_decision"`, `hidden_size=1024`, `intermediate_size=3072`, `num_attention_heads=8`, `num_key_value_heads=8`, `vocab_size=49152`, `head_width=512`).

### 3.2 Two-Stage Training Recipe (8× RTX PRO 6000, `~35–45 min`)

Because `HybridSetAttentionHead` is freshly initialized while `backbone` starts at `50.36` DI 0.3 quality, **NEVER unfreeze the backbone at Step 0 with a random head!**

- **Stage 1 — Head Warmup (`backbone` FROZEN, `~300` steps, `B_eff=64`, `lr_head=1.5e-3`, `~3 min`):**
  - Trains ONLY `PortableHybridSetAttentionHead` (`LayerScalarMix` + `AttentiveSpanPool` + `SetAttentionBlock` + ordinal `score` head) on balanced `choice` + `noul` + `score` from `typed_decisions_master_v1`.
  - Prevents random head gradients from damaging `soup_X2`'s `50.36` backbone representations.
- **Stage 2 — Full-Model Decision Distillation + Permutation Consistency (`1,500–2,500` steps, `B_eff=64`, `lr_backbone=2e-5` w/ layerwise decay `0.95`, `lr_head=2e-4`, `~30–40 min`):**
  - **Curriculum (`typed_decisions_master_v1`):** Balanced mix of `commercial_clean` + `stage3_ready` (`Karpo-KD` + `vela3-fast` gold-gated soft targets + `entity_other_v1` + `negation_noul_v1` + `replay_longctx_48k` + `stage2_ready/v20_stage2_260k`), with zero eval leakage (`eval_firewall_v1.json`).
  - **Loss:** `0.75 * KL_dual_T(student, p_teacher) + 0.25 * CE(student, gold) + 0.25 * KL_perm(o1, o2_reversed) + ordinal_score_loss`.
  - **Souping (`soup_H380`):** Run 4 diverse arms on the 8-GPU node (2× full `research_kd + commercial_clean`, 2× `commercial_clean`-only lineage for clean commercial release; varying `lr`/`perm_weight`/`seed`), grade all 4 on `grade_v115` + Official `140,178`-row DI 0.3, and WiSE-FT / uniform soup the top checkpoints (`0` extra GPU cost)!
  - **Target Gate:** **`>= 52.0` Official DI 0.3** (beating `vela3-fast` `50.36` by **`+1.6–3.6` pts**), `Demo01 >= 95%`, `H2 >= 82%`, `v11_val >= 89%`, `ex418 <= 0.15`, `100%` Candle Rust parity (`max_abs_diff < 1e-3`).

---

## 4. Phase 5C — `Herb-380M` (`52–54+`) -> `Herb-150M` (`45–47+`) Same-Family Super-Teacher KD

Because `Herb-380M` and `Herb-150M` share the **exact same `49152` vocabulary, exact same `24` transformer depth (`L=0..23`), exact same local/global attention pattern (`sw=[128,128,null]*8`), and exact same `HybridSetAttentionHead`**, we unlock **three-level same-family distillation** (zero extra inference parameters in `Herb-150M`!):

1. **Calibrated Menu-Logit KD (`alpha_logit = 0.70`, `tau = 1.8`):**
   - Gold-gated soft targets from `Herb-380M` across all `choice`, `noul`, AND **ordinal `score`** tasks (unlocking `score` distillation that `vela3-fast` cannot provide!).
   - Run 2-order (`o1` + `o2`) averaging on `Herb-380M` teacher logits for near-zero position bias.
2. **24-Layer Hidden-State Alignment (`alpha_hid = 0.15`, training-only projector):**
   - Tap the `6` `LayerScalarMix` layers (`L3, 7, 11, 15, 19, 23`) at `[Q]` and `[O_k]` spans; align `W_proj(H_150m[l])` (`768 -> 1024`, discarded at export!) to `H_380m[l]` via cosine + smooth-L1 loss.
3. **`SetAttentionBlock` Option-Relation Alignment (`alpha_rel = 0.15`):**
   - Align the `[K × K]` pairwise option-comparison attention matrix & normalized post-SAB option similarity matrix `S_student = O_norm @ O_norm^T` directly to `S_teacher` (`Herb-380M`), transferring `380M`'s fine-grained distractor discrimination directly into `150M`!
4. **Target Gate:** **`Herb-150M v1.2` >= `45.0–47.0` Official 140k DI 0.3** at unchanged `150M` latency (`< 5ms` on L4) and zero Candle Rust changes.
