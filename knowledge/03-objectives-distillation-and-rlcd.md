# 03 — Objectives, Verified RLCD Theory, W-Clip Distillation & Bandit IPS

> Grounded directly in the verified research audit `RLCD for typed decision models.md` and local controlled experiments.

---

## 1. Verified RLCD Lineage & Attribution Hygiene

Never conflate distinct methods under the single acronym "RLCD":
- **TypeSafe (Sep 2026):** Coined RLCD as a *training target* (honest frequency-calibrated probabilities); no published reward, formula, loss, or paper. Diogo Almeida: *"the algorithm is the unimportant part; target and data are the secret."*
- **Cloudflare Clef (Oct 2026):** Only vendor naming three RLCD ingredients (adjacent-ordinal partial credit, whole-record reward, reference penalty) layered as a secondary objective on label-smoothed CE + Brier; no formulas or ablations published.
- **NandhaKishorM/laya (`3a38cbe`):** The single Gaussian-logit REINFORCE function copied by ~30 open repos: adds centred Gaussian noise ($\sigma: 0.4 \to 0.1$) to detached logits ($M=4$), scores floored log ($\ge -9.21$) + $0.75$ spherical − RPS, normalizes by pooled std, next to soft CE from step 0.
- **Unsloth (`6cc1c5f`):** Contains **no RLCD** — only soft/LS CE + optional Brier + improper Expected-L1 + optional LoRA forward KL.
- **OpenJev-RLCD / PRDO (arXiv:2609.38850 v1/v2):** Samples **reasoning rationale tokens** ahead of an option-softmax readout (NOT Gaussian-logit noise). Positive gains appear *only* where RL optimizes non-differentiable rationale traces.
- **Yang et al. (ICLR 2024, arXiv:2307.12950):** Unrelated *Reinforcement Learning from Contrastive Distillation* (acronym collision).

---

## 2. Five Exact Mathematical Facts Governing Supervised Objectives

1. **Stein's Lemma Equivalence (Why Gaussian-Logit REINFORCE Is Dominated):**
   $$\frac{1}{\sigma}\mathbb{E}\big[R(z + \sigma\varepsilon)\,\varepsilon\big] = \mathbb{E}\big[\nabla_z R(\text{softmax}(z + \sigma\varepsilon))\big]$$
   Gaussian-logit REINFORCE estimates the *exact same smoothed proper-score gradient* as direct differentiation, adding zero new signal in expectation while paying $10^3\text{–}10^4\times$ higher MSE ($\approx K\|g\|^2/(M-1)$, giving SNR $< 1$ at $K=20, M=16$), an $O(\sigma^2)$ noise-free deployment overconfidence bias, and—under Laya's pooled std—a **$1/\sigma$ step-size blowup** as $\sigma$ anneals (confirmed by GB10 probes jumping `4.5×–4.7×` from $\sigma=0.4 \to 0.1$).
2. **Inclusive-Mean Baseline Scaling & Forward Pass Cost:**
   $R_m - \bar{R} = \frac{M-1}{M}(R_m - b_m^{\text{LOO}})$ identically ($3/4$ at $M=4$; $31/32$ at $M=32$). Note also that local `PackedDecisionTrainer` runs **1 encoder forward pass** and scores 32 perturbations of the detached logits (not 32 model forward passes).
3. **Never Floor $\log p$ Inside a Supervised Proper Loss:**
   Clamping $\log p \ge \log c$ ($c = 10^{-4}$, i.e., `-9.21`) breaks strict propriety whenever true probability $q < e\cdot c \approx 2.72 \times 10^{-4}$ (e.g., at $q = 10^{-5}$, reporting $10^{-8}$ beats truth even with spherical weighting) and creates a zero-gradient dead zone. Always compute `F.log_softmax` directly without flooring.
4. **RPS vs. Improper Expected-L1:**
   Expected-L1 ($\frac{1}{K-1}\sum_{i,j} p_i |i-j| y_j$) is **improper** on soft ordinal targets ($0.140 < 0.172$ for median collapse on CEFR `[0, .1, .4, .4, .1, 0]`). **RPS** ($\frac{1}{K-1}\sum_{k=0}^{K-2}(\text{CDF}_p[k] - \text{CDF}_y[k])^2$) is **strictly proper** ($0.000 < 0.054$). Note the exact scaling: for point predictions, normalized RPS grows **linearly** with the number of ordinal thresholds crossed; what is squared is the **CDF discrepancy at each threshold**.
5. **Default Supervised Loss = Plain Unclamped Soft CE:**
   Every controlled single-pass study (SBERT2S1, Laya PR #1012, Sev, EDU-Jev, UniJev, StartLux B.4) finds Gaussian-logit RLCD tying or trailing plain CE, and on KLM-1.6 adding direct Brier *lost* `1.52 pp` (`CI -2.61 to -0.44`). Therefore TestForge defaults to **plain unclamped soft CE** (`label_smoothing=0.0`, `w_brier=0.0`, `w_rps=0.0`), treating direct differentiable RPS / spherical strictly as opt-in **multi-seed matched ablations** (3+ paired seeds against a same-length CE control).

---

## 3. Decision Theory vs. Policy-Gradient RL for Business Actions

- **When action costs $C(a, y)$ are known:** Do **NOT** use policy-gradient RL! Hard-answer or whole-record exact-match rewards collapse probabilities toward the mode (and KL anchoring yields $\pi_{\text{ref}}\exp(q/\beta)/Z$, which never recovers $q$). Instead, keep probabilities strictly calibrated via proper scoring and execute **Bayes-optimal expected-cost action selection** inside deterministic `policy.py`:
  $$a^\star(x) = \arg\min_{a} \sum_{y} p(y \mid x)\,C(a, y)$$
- **When offline RLCD *is* mathematically justified AND calibration-preserving:** Logged **partial-outcome production bandit receipts** (observing only the outcome of the taken action $a \sim \mu$, not the full label vector $y$). Under **Coupled Clipped-IPS Bandit Brier** ($\sum_k p_k^2 - 2 w r_a p_a$), **Symmetrized Clipped-IPS Bandit RPS**, and **Clipped-IPS Cutpoint RPS** ($w(\text{CDF}_p[c]-o_c)^2$), the expected objective remains strictly proper with unique minimizer $p^* = y$ (protected by $\ge 2:1$ supervised-to-bandit ratio, cached `ref_logits` Forward KL anchor, and auto-halt at `ips_clip_frac > 0.15` or Kish `ips_ess_ratio < 0.35`).

---

## 4. Multi-Teacher W-Clip Distillation (Gate 3)

- **Canonical EMNLP 2026 W-Clip:** Fires strictly on verified hard-label rows ($H(y_{\text{gold}}) \le 10^{-4}$) where teacher top-1 $k^\star \ne y$:
  $$\delta(x) = \min\!\big(\eta\, p_T(k^\star),\; m\,(p_T(k^\star) - p_T(y))\big), \quad \eta=0.50,\; m=0.70$$
  Transfers $\delta$ strictly from $k^\star \to y$, preserving non-involved dark-knowledge neighbor odds identically; never clips genuine soft targets; avoids uncalibrated DUS entropy bonuses.
- **Forward KL + Hard-CE Anchor:** $\alpha_{\text{kd}}\tau^2\text{KL}(\tilde{p}_T^{(\tau)} \| p_S^{(\tau)}) + (1 - \alpha_{\text{kd}})\mathcal{L}_{\text{CE}}(p_S, y_{\text{gold}})$ ($\alpha_{\text{kd}}=0.70, \tau \in [1.5, 2.0]$). Use mass-covering Forward KL (never Reverse KL).
- **Attribution Rule:** Always store teacher-distilled targets with `target_semantics="teacher_estimate"` and `evidence_source="teacher_sample"` so teacher agreement is never confused with human consensus or audited facts.
