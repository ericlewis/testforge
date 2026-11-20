"""Gate 3 Multi-Teacher W-Clip Distillation Scorer, Budgeter & Student Loss.

Includes:
  - Canonical EMNLP 2026 W-Clip (exact parity across NumPy & PyTorch, gated on hard targets H(y) <= 1e-4)
  - Calibrated geometric (`log_linear`) & linear multi-teacher pooling (UltraBERT-380M + 27B decoder)
  - MultiTeacherScorerClient supporting OpenAI/vLLM single-token logprobs, chunked K > 20 scoring
    (working around OpenAI's top_logprobs <= 20 limit), and M-sample CoT-SC marginalization
  - CoT-SC token & GPU-hour budget estimator preventing accidental 10-hour overshoots
  - Gate3WClipDistillLoss (Forward KL + Hard-CE anchor + exact differentiable RPS)
"""

from __future__ import annotations

import json
import math
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np

from testforge.core.types import TYPE_SCORE, apply_wclip_np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


@dataclass(frozen=True)
class CoTSCBudgetEstimate:
    n_rows: int
    rollouts_per_row: int
    avg_output_tokens: int
    aggregate_tok_per_sec: float
    total_generations: int
    total_output_tokens: int
    estimated_hours: float
    recommendation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_cot_sc_budget(
    n_rows: int,
    rollouts_per_row: int = 8,
    avg_output_tokens: int = 192,
    aggregate_tok_per_sec: float = 12_000.0,
    target_max_hours: float = 3.0,
) -> CoTSCBudgetEstimate:
    """Computes exact wall-clock hours for M-sample CoT-SC so operators size N_rows realistically."""
    total_gens = int(n_rows) * int(rollouts_per_row)
    total_toks = total_gens * int(avg_output_tokens)
    hours = float(total_toks) / max(1.0, float(aggregate_tok_per_sec)) / 3600.0
    if hours <= target_max_hours:
        rec = f"Within {target_max_hours:.1f}h target budget."
    else:
        safe_rows = int((target_max_hours * 3600.0 * aggregate_tok_per_sec) // max(1, rollouts_per_row * avg_output_tokens))
        rec = (
            f"Exceeds {target_max_hours:.1f}h target ({hours:.2f}h). "
            f"Cap CoT-SC to top ~{safe_rows:,} highest-epistemic-JSD rows or use a faster sparse MoE / 4B teacher."
        )
    return CoTSCBudgetEstimate(
        n_rows=int(n_rows),
        rollouts_per_row=int(rollouts_per_row),
        avg_output_tokens=int(avg_output_tokens),
        aggregate_tok_per_sec=float(aggregate_tok_per_sec),
        total_generations=total_gens,
        total_output_tokens=total_toks,
        estimated_hours=round(hours, 3),
        recommendation=rec,
    )


def blend_multi_teacher_probs_np(
    p_encoder: np.ndarray,            # [Q, K]
    p_decoder: np.ndarray | None,     # [Q, K]
    *,
    has_decoder_mask: np.ndarray | None = None,
    w_decoder: float = 0.55,
    blend_mode: str = "log_linear",
    opt_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Calibrated geometric (`log_linear`) or linear pooling across two distinct teacher families."""
    p_e = np.asarray(p_encoder, dtype=np.float64)
    if p_decoder is None:
        return p_e
    p_d = np.asarray(p_decoder, dtype=np.float64)
    if has_decoder_mask is None:
        has_decoder_mask = np.ones(p_e.shape[0], dtype=bool)
    else:
        has_decoder_mask = np.asarray(has_decoder_mask, dtype=bool)

    w_d = float(w_decoder)
    w_e = 1.0 - w_d
    if blend_mode == "linear":
        blended = w_e * p_e + w_d * p_d
        if opt_mask is not None:
            blended = blended * np.asarray(opt_mask, dtype=np.float64)
        blended = blended / np.maximum(blended.sum(axis=-1, keepdims=True), 1e-12)
    elif blend_mode == "log_linear":
        log_b = w_e * np.log(np.maximum(p_e, 1e-12)) + w_d * np.log(np.maximum(p_d, 1e-12))
        if opt_mask is not None:
            log_b = np.where(np.asarray(opt_mask, dtype=bool), log_b, -1e9)
        log_b = log_b - np.max(log_b, axis=-1, keepdims=True)
        exps = np.exp(log_b)
        if opt_mask is not None:
            exps = exps * np.asarray(opt_mask, dtype=np.float64)
        blended = exps / np.maximum(exps.sum(axis=-1, keepdims=True), 1e-12)
    else:
        raise ValueError(f"Unknown blend_mode: {blend_mode}")

    return np.where(has_decoder_mask[:, None], blended, p_e)


@dataclass
class AtlasTeacherConfig:
    base_url: str = "http://127.0.0.1:8000/v1"
    model_name: str = "JuneoAI/Laplace-1-Atlas"
    api_key: str = "EMPTY"
    timeout_sec: float = 60.0
    temperature_cal: float = 1.0
    max_single_pass_options: int = 20  # OpenAI/vLLM top_logprobs API ceiling


class MultiTeacherScorerClient:
    """
    vLLM / OpenAI-compatible teacher scorer with:
      - `score_option_logprobs`: exact single-token letter logprobs for K <= 20, plus automatic
        anchor-bridged chunked tournament scoring when K > 20 (avoiding top_logprobs <= 20 truncation).
      - `score_cot_self_consistency`: M-sample CoT-SC marginalization.
    """

    def __init__(self, cfg: AtlasTeacherConfig):
        self.cfg = cfg

    def _post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            url=f"{self.cfg.base_url.rstrip('/')}/{endpoint.lstrip('/')}",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.cfg.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.cfg.timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))

    @staticmethod
    def _letter_keys(k: int) -> list[str]:
        if k > 26:
            raise ValueError(f"Single-token letter keys support K <= 26, got {k}")
        return [chr(ord("A") + i) for i in range(k)]

    def _build_prompt(self, state: str, instructions: str, options: Sequence[str], cot: bool = False) -> str:
        keys = self._letter_keys(len(options))
        menu = "\n".join(f"{key}. {opt}" for key, opt in zip(keys, options))
        if cot:
            return (
                f"Context:\n{state}\n\n"
                f"Question: {instructions}\n\n"
                f"Options:\n{menu}\n\n"
                f"Reason concisely in 2-3 sentences, then finish with `FINAL: <option_key>`."
            )
        return (
            f"Context:\n{state}\n\n"
            f"Question: {instructions}\n\n"
            f"Options:\n{menu}\n\n"
            f"Respond with ONLY the single best option key ({keys[0]}..{keys[-1]})."
        )

    def _score_small_menu_logits(
        self,
        state: str,
        instructions: str,
        options: Sequence[str],
    ) -> np.ndarray:
        keys = self._letter_keys(len(options))
        prompt = self._build_prompt(state, instructions, options, cot=False)
        res = self._post(
            "chat/completions",
            {
                "model": self.cfg.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1,
                "temperature": 0.0,
                "logprobs": True,
                "top_logprobs": min(max(len(keys), 5), 20),
            },
        )
        lp_entries = res["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        token_lp: dict[str, float] = {}
        for item in lp_entries:
            tok = item["token"].strip().upper()
            if tok not in token_lp:
                token_lp[tok] = float(item["logprob"])
        floor_lp = min(token_lp.values(), default=-15.0) - 4.0
        return np.array([token_lp.get(k, floor_lp) for k in keys], dtype=np.float64)

    def score_option_logprobs(
        self,
        state: str,
        instructions: str,
        options: Sequence[str],
    ) -> np.ndarray:
        """
        Extracts calibrated probability vector over all K options.
        When K > max_single_pass_options (20), chunks options with a shared anchor option 0
        so relative log-odds calibrate cleanly across chunks without losing options beyond top-20.
        """
        K = len(options)
        cap = min(20, max(2, self.cfg.max_single_pass_options))
        if K <= cap:
            logits = self._score_small_menu_logits(state, instructions, options)
        else:
            # Anchor-bridged chunking: option 0 is included in every chunk to align log-odds offsets
            logits = np.zeros(K, dtype=np.float64)
            step = cap - 1
            for start in range(1, K, step):
                chunk_indices = [0] + list(range(start, min(K, start + step)))
                chunk_opts = [options[i] for i in chunk_indices]
                chunk_lps = self._score_small_menu_logits(state, instructions, chunk_opts)
                anchor_lp = chunk_lps[0]
                for local_i, orig_i in enumerate(chunk_indices[1:], start=1):
                    logits[orig_i] = chunk_lps[local_i] - anchor_lp

        logits = logits / max(self.cfg.temperature_cal, 1e-4)
        logits -= logits.max()
        probs = np.exp(logits)
        return (probs / probs.sum()).astype(np.float32)

    def score_cot_self_consistency(
        self,
        state: str,
        instructions: str,
        options: Sequence[str],
        n_samples: int = 8,
        temperature: float = 0.7,
        smoothing_eps: float = 1e-3,
    ) -> np.ndarray:
        keys = self._letter_keys(len(options))
        key_to_idx = {k: i for i, k in enumerate(keys)}
        prompt = self._build_prompt(state, instructions, options, cot=True)
        res = self._post(
            "chat/completions",
            {
                "model": self.cfg.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "n": n_samples,
                "max_tokens": 192,
                "temperature": temperature,
            },
        )
        counts = np.full(len(keys), smoothing_eps, dtype=np.float64)
        for ch in res["choices"]:
            txt = ch["message"]["content"]
            if "FINAL:" in txt:
                ans = txt.split("FINAL:")[-1].strip().split()[0].strip(".,:;()[]").upper()
                if ans in key_to_idx:
                    counts[key_to_idx[ans]] += 1.0
        return (counts / counts.sum()).astype(np.float32)


if _HAS_TORCH:

    def apply_wclip(
        teacher_probs: torch.Tensor,     # [Q, max_opts]
        gold_targets: torch.Tensor,      # [Q, max_opts]
        opt_mask: torch.Tensor,          # [Q, max_opts] bool
        eta: float = 0.50,
        margin_scale: float = 0.70,
        hard_entropy_tol: float = 1e-4,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """PyTorch exact EMNLP 2026 Wrong-Mass Clipping (strict parity with `apply_wclip_np`)."""
        p_t = teacher_probs.float().clone()
        y_g = gold_targets.float()
        Q = p_t.size(0)
        q_idx = torch.arange(Q, device=p_t.device)

        y_pos = torch.where(y_g > 1e-12, y_g, torch.ones_like(y_g))
        h_gold = -torch.where(y_g > 1e-12, y_g * torch.log(y_pos), torch.zeros_like(y_g)).sum(dim=-1)
        is_hard = h_gold <= hard_entropy_tol

        k_star = p_t.masked_fill(~opt_mask, -1.0).argmax(dim=-1)
        y_idx = y_g.masked_fill(~opt_mask, -1.0).argmax(dim=-1)
        teacher_wrong = is_hard & (k_star != y_idx)

        p_kstar = p_t[q_idx, k_star]
        p_y = p_t[q_idx, y_idx]
        delta = torch.minimum(eta * p_kstar, margin_scale * (p_kstar - p_y).clamp_min(0.0))
        delta = torch.where(teacher_wrong, delta, torch.zeros_like(delta))

        p_clipped = p_t.clone()
        p_clipped[q_idx, k_star] = (p_clipped[q_idx, k_star] - delta).clamp_min(0.0)
        p_clipped[q_idx, y_idx] = p_clipped[q_idx, y_idx] + delta
        p_clipped = p_clipped * opt_mask.float()
        p_clipped = p_clipped / p_clipped.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        stats = {
            "hard_row_frac": float(is_hard.float().mean().item()),
            "wclip_triggered_frac": float(teacher_wrong.float().mean().item()),
            "mean_delta_when_clipped": float(delta[teacher_wrong].mean().item()) if teacher_wrong.any() else 0.0,
        }
        return p_clipped, stats


    def blend_multi_teacher_probs(
        p_380m: torch.Tensor,
        p_atlas: torch.Tensor | None,
        has_atlas_mask: torch.Tensor | None = None,
        w_atlas: float = 0.55,
        blend_mode: str = "log_linear",
        opt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if p_atlas is None:
            return p_380m
        if has_atlas_mask is None:
            has_atlas_mask = torch.ones(p_380m.size(0), dtype=torch.bool, device=p_380m.device)
        w_a = float(w_atlas)
        w_e = 1.0 - w_a
        if blend_mode == "linear":
            blended = w_e * p_380m.float() + w_a * p_atlas.float()
            if opt_mask is not None:
                blended = blended * opt_mask.float()
                blended = blended / blended.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        elif blend_mode == "log_linear":
            log_b = w_e * torch.log(p_380m.float().clamp_min(1e-12)) + w_a * torch.log(
                p_atlas.float().clamp_min(1e-12)
            )
            if opt_mask is not None:
                log_b = log_b.masked_fill(~opt_mask, -1e9)
            blended = F.softmax(log_b, dim=-1)
        else:
            raise ValueError(f"Unknown blend_mode: {blend_mode}")
        return torch.where(has_atlas_mask.unsqueeze(-1), blended, p_380m.float())


    class Gate3WClipDistillLoss(nn.Module):
        """
        Gate 3 Stage-2B Distillation Objective in strict FP32:
            L = alpha_kd * tau^2 * ForwardKL(p_tilde_T^(tau) || p_S^(tau))
                + (1 - alpha_kd) * CE(p_S, y_gold)
                + w_rps * 1[score] * RPS(p_S, p_tilde_T)
        """

        def __init__(
            self,
            alpha_kd: float = 0.70,
            tau: float = 1.75,
            w_rps: float = 0.50,
            wclip_eta: float = 0.50,
            wclip_margin: float = 0.70,
            apply_wclip_online: bool = True,
        ):
            super().__init__()
            self.alpha_kd = float(alpha_kd)
            self.tau = float(tau)
            self.w_rps = float(w_rps)
            self.wclip_eta = float(wclip_eta)
            self.wclip_margin = float(wclip_margin)
            self.apply_wclip_online = bool(apply_wclip_online)

        def forward(
            self,
            student_logits: torch.Tensor,
            teacher_probs: torch.Tensor,
            gold_targets: torch.Tensor,
            opt_mask: torch.Tensor,
            q_types: torch.Tensor,
            q_num_opts: torch.Tensor,
            reduction: str = "sum",
        ) -> tuple[torch.Tensor, dict[str, float]]:
            z_s = student_logits.float().masked_fill(~opt_mask, -1e9)
            y_g = gold_targets.float()

            if self.apply_wclip_online:
                p_t_clean, wclip_stats = apply_wclip(
                    teacher_probs=teacher_probs,
                    gold_targets=y_g,
                    opt_mask=opt_mask,
                    eta=self.wclip_eta,
                    margin_scale=self.wclip_margin,
                )
            else:
                p_t_clean = teacher_probs.float()
                wclip_stats = {}

            log_p_t_base = torch.log(p_t_clean.clamp_min(1e-12)).masked_fill(~opt_mask, -1e9)
            log_p_t_tau = F.log_softmax(log_p_t_base / self.tau, dim=-1)
            p_t_tau = log_p_t_tau.exp() * opt_mask.float()
            log_p_s_tau = F.log_softmax(z_s / self.tau, dim=-1)

            fwd_kl = torch.where(
                opt_mask, p_t_tau * (log_p_t_tau - log_p_s_tau), torch.zeros_like(p_t_tau)
            ).sum(dim=-1)
            kd_term = (self.tau ** 2) * fwd_kl

            log_p_s = F.log_softmax(z_s, dim=-1)
            p_s = log_p_s.exp()
            ce_anchor = -torch.where(opt_mask, y_g * log_p_s, torch.zeros_like(y_g)).sum(dim=-1)

            cdf_s = p_s.cumsum(dim=-1)
            cdf_t = p_t_clean.cumsum(dim=-1)
            slot_idx = torch.arange(z_s.size(-1), device=z_s.device).unsqueeze(0)
            cut_mask = slot_idx < (q_num_opts.unsqueeze(1) - 1)
            rps = ((cdf_s - cdf_t).pow(2) * cut_mask.float()).sum(dim=-1) / (q_num_opts - 1).clamp_min(1).float()
            is_score = q_types == TYPE_SCORE

            per_q = (
                self.alpha_kd * kd_term
                + (1.0 - self.alpha_kd) * ce_anchor
                + torch.where(is_score, self.w_rps * rps, torch.zeros_like(rps))
            )
            loss = per_q.sum() if reduction == "sum" else per_q.mean()
            metrics = {
                **wclip_stats,
                "kd_fwd_kl": float(fwd_kl.detach().mean().item()),
                "ce_anchor": float(ce_anchor.detach().mean().item()),
                "rps_distill": float(rps[is_score].detach().mean().item()) if is_score.any() else 0.0,
            }
            return loss, metrics
