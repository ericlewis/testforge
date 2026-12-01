"""Muon + AdamW hybrid optimizer, WSD schedules, activation checkpointing, and FP8 stability helpers.

Designed for Division 4 from-scratch Herb Foundation pretraining (`50M / 150M / 380M / 500M`)
matching ``configs/herb_foundation_tiers.json`` and ``deploy/herb_serve_rs`` FP8 E4M3FN parity:
  - ``newton_schulz_5`` + ``MuonAdamWHybrid``: Nesterov orthogonalized updates strictly on 2D
    hidden encoder projection matrices, paired with decoupled AdamW on embeddings, norms,
    ``lm_head``, and FP32 System One heads.
  - Strict zero-WD enforcement via ``audit_zero_wd_names(param_groups) == []``.
  - WSD ``1-sqrt`` vs ``cosine`` LR scheduler wrapping ``testforge.training.losses.wsd_lr_multiplier``.
  - Per-output-channel FP8 E4M3FN quantization SNR / crest-factor diagnostics plus native
    ``torch._scaled_mm`` rowwise FP8 and FP8 STE QAT linear wrappers.
  - Non-reentrant activation checkpointing (``none`` / ``selective`` / ``full``).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from testforge.training.losses import (
    DEFAULT_ZERO_WD_PATTERNS,
    audit_zero_wd_names,
    is_zero_wd_param,
    wsd_lr_multiplier,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as _torch_checkpoint

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False

FP8_E4M3_MAX = 448.0

HERB_PRETRAIN_ZERO_WD_PATTERNS: tuple[str, ...] = DEFAULT_ZERO_WD_PATTERNS + (
    "embed_tokens",
    "word_embeddings",
    "wte",
)

QUANTIZABLE_ENCODER_SUFFIXES: tuple[str, ...] = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)

_HEAD_PREFIXES: tuple[str, ...] = (
    "head.",
    "aux_head.",
    "mlm_head.",
    "lm_head.",
    "span_head.",
    "box_head.",
    "noul_mask_readout.",
)

_EMBEDDING_TOKENS: tuple[str, ...] = (
    "embed_tokens",
    "word_embeddings",
    "wte",
    "wpe",
    "tok_embeddings",
)


@dataclass(frozen=True)
class WSDScheduleConfig:
    """Configuration for Warmup-Stable-Decay or Cosine LR schedules."""

    schedule_type: str = "wsd_1sqrt"  # "wsd_1sqrt" | "wsd_cosine" | "cosine"
    warmup_frac: float = 0.02
    stable_frac: float = 0.78
    min_lr_ratio: float = 0.05

    def multiplier(self, step: int, total_steps: int) -> float:
        """Computes the LR multiplier in [min_lr_ratio, 1.0] for `step` of `total_steps`."""
        stype = self.schedule_type.strip().lower()
        if stype == "wsd_1sqrt":
            return wsd_lr_multiplier(
                step,
                total_steps,
                warmup_frac=self.warmup_frac,
                stable_frac=self.stable_frac,
                cooldown_profile="1-sqrt",
                min_lr_ratio=self.min_lr_ratio,
            )
        if stype == "wsd_cosine":
            return wsd_lr_multiplier(
                step,
                total_steps,
                warmup_frac=self.warmup_frac,
                stable_frac=self.stable_frac,
                cooldown_profile="cosine",
                min_lr_ratio=self.min_lr_ratio,
            )
        if stype == "cosine":
            return wsd_lr_multiplier(
                step,
                total_steps,
                warmup_frac=self.warmup_frac,
                stable_frac=0.0,
                cooldown_profile="cosine",
                min_lr_ratio=self.min_lr_ratio,
            )
        raise ValueError(
            f"Unsupported schedule_type {self.schedule_type!r}; expected 'wsd_1sqrt', 'wsd_cosine', or 'cosine'."
        )


def _is_head_param(name: str) -> bool:
    low = name.lower()
    if any(low.startswith(p) or f".{p}" in low for p in _HEAD_PREFIXES):
        return True
    if low == "lm_head.weight" or low.endswith(".lm_head.weight"):
        return True
    return False


def _is_embedding_param(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in _EMBEDDING_TOKENS)


if _HAS_TORCH:

    def is_muon_matrix_param(
        name: str,
        param: torch.Tensor,
        *,
        zero_wd_patterns: Sequence[str] = HERB_PRETRAIN_ZERO_WD_PATTERNS,
    ) -> bool:
        """Returns True iff `param` is a 2D hidden encoder matrix eligible for Muon."""
        if param.ndim != 2:
            return False
        if _is_head_param(name) or _is_embedding_param(name):
            return False
        if is_zero_wd_param(name, ndim=param.ndim, patterns=zero_wd_patterns):
            return False
        return True

    def muon_rms_scale(
        rows: int,
        cols: int,
        mode: str = "match_adamw_0.2_sqrt_max",
    ) -> float:
        """Computes Muon update scaling factor for a `(rows, cols)` matrix."""
        if mode == "match_adamw_0.2_sqrt_max":
            return 0.2 * math.sqrt(max(1, rows, cols))
        if mode == "aspect_sqrt":
            return math.sqrt(max(1.0, float(rows) / float(max(1, cols))))
        if mode == "none":
            return 1.0
        raise ValueError(f"Unknown Muon rms_scale_mode {mode!r}")

    def newton_schulz_5(
        g: torch.Tensor,
        *,
        steps: int = 5,
        eps: float = 1e-7,
        ns_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """5-step quintic Newton-Schulz orthogonalization (Polar Express / Muon)."""
        if g.ndim != 2:
            raise ValueError(f"newton_schulz_5 requires a 2D tensor, got shape {tuple(g.shape)}")
        target_dtype = ns_dtype or (torch.bfloat16 if g.is_cuda else torch.float32)
        a, b, c = 3.4445, -4.7750, 2.0315
        x = g.to(dtype=target_dtype)
        transposed = x.size(0) > x.size(1)
        if transposed:
            x = x.t()
        x = x / (x.norm() + eps)
        for _ in range(int(steps)):
            gram = x @ x.t()
            poly = b * gram + c * (gram @ gram)
            x = a * x + poly @ x
        if transposed:
            x = x.t()
        return x.to(dtype=g.dtype)

    def build_herb_pretrain_param_groups(
        model: nn.Module,
        *,
        optimizer_mode: str = "muon_adamw_hybrid",
        muon_lr: float = 1.0e-3,
        adamw_lr: float = 3.0e-4,
        head_lr: float | None = None,
        muon_weight_decay: float = 0.05,
        adamw_weight_decay: float = 0.05,
        head_weight_decay: float = 0.01,
        embedding_weight_decay: float = 0.0,
        zero_wd_patterns: Sequence[str] = HERB_PRETRAIN_ZERO_WD_PATTERNS,
    ) -> list[dict[str, Any]]:
        """Builds Muon+AdamW or pure-AdamW parameter groups with strict zero-WD audit."""
        mode = optimizer_mode.strip().lower()
        if mode not in ("muon_adamw_hybrid", "adamw"):
            raise ValueError(f"Unsupported optimizer_mode {optimizer_mode!r}")
        resolved_head_lr = float(adamw_lr if head_lr is None else head_lr)

        buckets: dict[tuple[str, float, float], dict[str, Any]] = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            is_head = _is_head_param(name)
            is_emb = _is_embedding_param(name)
            no_wd = is_zero_wd_param(name, ndim=param.ndim, patterns=zero_wd_patterns)

            if mode == "muon_adamw_hybrid" and is_muon_matrix_param(
                name, param, zero_wd_patterns=zero_wd_patterns
            ):
                opt_kind = "muon"
                lr = float(muon_lr)
                wd = float(muon_weight_decay)
            elif is_head:
                opt_kind = "adamw"
                lr = resolved_head_lr
                wd = 0.0 if no_wd else float(head_weight_decay)
            elif is_emb:
                opt_kind = "adamw"
                lr = float(adamw_lr)
                wd = 0.0 if no_wd else float(embedding_weight_decay)
            else:
                opt_kind = "adamw"
                lr = float(adamw_lr)
                wd = 0.0 if no_wd else float(adamw_weight_decay)

            key = (opt_kind, round(lr, 12), round(wd, 12))
            if key not in buckets:
                buckets[key] = {
                    "params": [],
                    "param_names": [],
                    "optimizer_kind": opt_kind,
                    "lr": lr,
                    "initial_lr": lr,
                    "weight_decay": wd,
                }
            buckets[key]["params"].append(param)
            buckets[key]["param_names"].append(name)

        groups = list(buckets.values())
        violations = audit_zero_wd_names(groups, patterns=zero_wd_patterns)
        if violations:
            raise RuntimeError(f"Zero-WD audit failed for parameters: {violations}")
        return groups

    def summarize_param_groups(param_groups: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """Summarizes parameter counts and tensor counts by optimizer kind and WD status."""
        muon_params = 0
        adamw_decay_params = 0
        adamw_zero_wd_params = 0
        muon_tensors = 0
        adamw_tensors = 0
        for grp in param_groups:
            kind = str(grp.get("optimizer_kind", "adamw"))
            wd = float(grp.get("weight_decay", 0.0))
            n_el = sum(int(p.numel()) for p in grp["params"])
            n_t = len(grp["params"])
            if kind == "muon":
                muon_params += n_el
                muon_tensors += n_t
            else:
                adamw_tensors += n_t
                if wd > 0.0:
                    adamw_decay_params += n_el
                else:
                    adamw_zero_wd_params += n_el
        return {
            "muon_params": muon_params,
            "muon_tensors": muon_tensors,
            "adamw_decay_params": adamw_decay_params,
            "adamw_zero_wd_params": adamw_zero_wd_params,
            "adamw_tensors": adamw_tensors,
            "total_params": muon_params + adamw_decay_params + adamw_zero_wd_params,
        }

    class MuonAdamWHybrid(torch.optim.Optimizer):
        """Hybrid optimizer: Nesterov + Newton-Schulz Muon for 2D matrices, AdamW for all else."""

        def __init__(
            self,
            params: Iterable[dict[str, Any]],
            *,
            muon_momentum: float = 0.95,
            nesterov: bool = True,
            ns_steps: int = 5,
            rms_scale_mode: str = "match_adamw_0.2_sqrt_max",
            adamw_betas: tuple[float, float] = (0.9, 0.95),
            adamw_eps: float = 1e-8,
        ) -> None:
            defaults = {
                "lr": 3.0e-4,
                "initial_lr": 3.0e-4,
                "weight_decay": 0.0,
                "optimizer_kind": "adamw",
                "muon_momentum": float(muon_momentum),
                "nesterov": bool(nesterov),
                "ns_steps": int(ns_steps),
                "rms_scale_mode": str(rms_scale_mode),
                "betas": tuple(float(b) for b in adamw_betas),
                "eps": float(adamw_eps),
            }
            super().__init__(params, defaults)
            for grp in self.param_groups:
                grp.setdefault("initial_lr", float(grp["lr"]))

        @torch.no_grad()
        def step(self, closure: Any = None) -> Any:
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()

            for grp in self.param_groups:
                kind = str(grp.get("optimizer_kind", "adamw"))
                lr = float(grp["lr"])
                wd = float(grp.get("weight_decay", 0.0))

                if kind == "muon":
                    momentum = float(grp.get("muon_momentum", 0.95))
                    nesterov = bool(grp.get("nesterov", True))
                    ns_steps = int(grp.get("ns_steps", 5))
                    scale_mode = str(grp.get("rms_scale_mode", "match_adamw_0.2_sqrt_max"))
                    for p in grp["params"]:
                        grad = p.grad
                        if grad is None:
                            continue
                        if grad.is_sparse:
                            raise RuntimeError("MuonAdamWHybrid does not support sparse gradients.")
                        if p.ndim != 2:
                            raise RuntimeError(
                                f"Muon param group received non-2D tensor shape {tuple(p.shape)}"
                            )
                        state = self.state[p]
                        buf = state.get("momentum_buffer")
                        if buf is None:
                            buf = torch.zeros_like(p)
                            state["momentum_buffer"] = buf
                        g_typed = grad if grad.dtype == p.dtype else grad.to(dtype=p.dtype)
                        buf.mul_(momentum).add_(g_typed)
                        update = g_typed.add(buf, alpha=momentum) if nesterov else buf
                        orth = newton_schulz_5(update, steps=ns_steps)
                        scale = muon_rms_scale(p.size(0), p.size(1), mode=scale_mode)
                        if wd > 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(orth, alpha=-(lr * scale))
                else:
                    beta1, beta2 = grp.get("betas", (0.9, 0.95))
                    eps = float(grp.get("eps", 1e-8))
                    for p in grp["params"]:
                        grad = p.grad
                        if grad is None:
                            continue
                        if grad.is_sparse:
                            raise RuntimeError("MuonAdamWHybrid does not support sparse gradients.")
                        state = self.state[p]
                        if not state:
                            state["step"] = 0
                            state["exp_avg"] = torch.zeros_like(p)
                            state["exp_avg_sq"] = torch.zeros_like(p)
                        state["step"] += 1
                        step_t = state["step"]
                        exp_avg = state["exp_avg"]
                        exp_avg_sq = state["exp_avg_sq"]

                        g_f32 = grad.float() if p.dtype != torch.float32 else grad
                        if p.dtype != torch.float32:
                            ea = exp_avg.float()
                            eas = exp_avg_sq.float()
                            ea.mul_(beta1).add_(g_f32, alpha=1.0 - beta1)
                            eas.mul_(beta2).addcmul_(g_f32, g_f32, value=1.0 - beta2)
                            exp_avg.copy_(ea)
                            exp_avg_sq.copy_(eas)
                        else:
                            ea = exp_avg
                            eas = exp_avg_sq
                            ea.mul_(beta1).add_(g_f32, alpha=1.0 - beta1)
                            eas.mul_(beta2).addcmul_(g_f32, g_f32, value=1.0 - beta2)

                        bc1 = 1.0 - (beta1**step_t)
                        bc2 = 1.0 - (beta2**step_t)
                        step_size = lr / bc1
                        denom = (eas.sqrt() / math.sqrt(bc2)).add_(eps)

                        if wd > 0.0:
                            p.mul_(1.0 - lr * wd)
                        if p.dtype != torch.float32:
                            p_f32 = p.float()
                            p_f32.addcdiv_(ea, denom, value=-step_size)
                            p.copy_(p_f32)
                        else:
                            p.addcdiv_(ea, denom, value=-step_size)

            return loss

    def apply_wsd_lr_schedule(
        optimizer: torch.optim.Optimizer,
        step: int,
        total_steps: int,
        schedule_cfg: WSDScheduleConfig,
    ) -> tuple[float, float, float]:
        """Applies WSD/cosine LR multiplier to `optimizer` and returns `(mult, max_muon_lr, max_adamw_lr)`."""
        mult = schedule_cfg.multiplier(step, total_steps)
        max_muon = 0.0
        max_adamw = 0.0
        for grp in optimizer.param_groups:
            init_lr = float(grp.get("initial_lr", grp["lr"]))
            new_lr = init_lr * mult
            grp["lr"] = new_lr
            if grp.get("optimizer_kind") == "muon":
                max_muon = max(max_muon, new_lr)
            else:
                max_adamw = max(max_adamw, new_lr)
        return mult, max_muon, max_adamw

    def quantize_fp8_e4m3fn_per_channel(
        weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantizes `[out, in]` weight per-output-channel to `float8_e4m3fn` + FP32 scale."""
        if weight.ndim != 2:
            raise ValueError(f"Expected 2D weight matrix, got {tuple(weight.shape)}")
        w_f32 = weight.detach().float()
        scale = w_f32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) * (1.0 / FP8_E4M3_MAX)
        q = (w_f32 / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        dequant = q.float() * scale
        return q, scale.squeeze(-1), dequant

    @torch.no_grad()
    def measure_fp8_quant_snr(
        model: nn.Module,
        *,
        suffixes: Sequence[str] = QUANTIZABLE_ENCODER_SUFFIXES,
    ) -> dict[str, Any]:
        """Measures FP8 E4M3FN per-channel quantization SNR (dB), rel L2 error, and crest factor."""
        total_sig_sq = 0.0
        total_err_sq = 0.0
        cos_vals: list[float] = []
        crest_vals: list[float] = []
        layer_count = 0
        worst_snr_db = float("inf")

        for name, param in model.named_parameters():
            if param.ndim != 2:
                continue
            if suffixes and not any(name.endswith(sfx) for sfx in suffixes):
                continue
            w_f32 = param.detach().float()
            _, _, dq = quantize_fp8_e4m3fn_per_channel(w_f32)
            diff = w_f32 - dq
            sig_sq = float(w_f32.pow(2).sum().item())
            err_sq = float(diff.pow(2).sum().item())
            total_sig_sq += sig_sq
            total_err_sq += err_sq

            snr_db = 10.0 * math.log10(max(sig_sq, 1e-30) / max(err_sq, 1e-30))
            worst_snr_db = min(worst_snr_db, snr_db)

            rms = math.sqrt(max(sig_sq / max(1, w_f32.numel()), 1e-30))
            crest = float(w_f32.abs().max().item()) / rms
            crest_vals.append(crest)

            cos = float(F.cosine_similarity(w_f32.reshape(1, -1), dq.reshape(1, -1)).item())
            cos_vals.append(cos)
            layer_count += 1

        if layer_count == 0:
            return {
                "layers_measured": 0,
                "mean_snr_db": 0.0,
                "min_snr_db": 0.0,
                "rel_l2_error": 0.0,
                "mean_cosine": 1.0,
                "mean_crest_factor": 0.0,
                "max_crest_factor": 0.0,
            }

        agg_snr_db = 10.0 * math.log10(max(total_sig_sq, 1e-30) / max(total_err_sq, 1e-30))
        rel_l2 = math.sqrt(max(total_err_sq, 0.0) / max(total_sig_sq, 1e-30))
        return {
            "layers_measured": layer_count,
            "mean_snr_db": round(agg_snr_db, 4),
            "min_snr_db": round(worst_snr_db, 4),
            "rel_l2_error": round(rel_l2, 6),
            "mean_cosine": round(sum(cos_vals) / len(cos_vals), 7),
            "mean_crest_factor": round(sum(crest_vals) / len(crest_vals), 4),
            "max_crest_factor": round(max(crest_vals), 4),
        }

    class _FakeFP8STE(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, w: torch.Tensor) -> torch.Tensor:
            _, _, dequant = quantize_fp8_e4m3fn_per_channel(w)
            return dequant.to(dtype=w.dtype)

        @staticmethod
        def backward(ctx: Any, grad_out: torch.Tensor) -> torch.Tensor:
            return grad_out

    def _quantize_rowwise_fp8(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t_2d = t.reshape(-1, t.size(-1)).contiguous()
        scale = t_2d.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-12) * (1.0 / FP8_E4M3_MAX)
        q = (t_2d.float() / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        return q, scale

    class _RowwiseScaledMMFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x: torch.Tensor,
            w: torch.Tensor,
            bias: torch.Tensor | None,
        ) -> torch.Tensor:
            orig_shape = x.shape
            x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
            w_2d = w.contiguous()
            ctx.save_for_backward(x_2d, w_2d, bias)
            ctx.orig_shape = orig_shape

            xq, sx = _quantize_rowwise_fp8(x_2d)
            wq, sw = _quantize_rowwise_fp8(w_2d)
            out_dtype = x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
            out = torch._scaled_mm(
                xq,
                wq.t(),
                scale_a=sx,
                scale_b=sw.t(),
                out_dtype=out_dtype,
            )
            if bias is not None:
                out = out + bias.to(dtype=out_dtype)
            return out.reshape(*orig_shape[:-1], w_2d.size(0)).to(dtype=x.dtype)

        @staticmethod
        def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
            x_2d, w_2d, bias = ctx.saved_tensors
            dy_2d = grad_out.reshape(-1, w_2d.size(0)).contiguous()
            out_dtype = x_2d.dtype if x_2d.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16

            grad_x = grad_w = grad_b = None
            if ctx.needs_input_grad[0]:
                dyq, sdy = _quantize_rowwise_fp8(dy_2d)
                wtq, swt = _quantize_rowwise_fp8(w_2d.t().contiguous())
                dx = torch._scaled_mm(
                    dyq,
                    wtq.t(),
                    scale_a=sdy,
                    scale_b=swt.t(),
                    out_dtype=out_dtype,
                )
                grad_x = dx.reshape(*ctx.orig_shape).to(dtype=x_2d.dtype)
            if ctx.needs_input_grad[1]:
                dytq, sdyt = _quantize_rowwise_fp8(dy_2d.t().contiguous())
                xtq, sxt = _quantize_rowwise_fp8(x_2d.t().contiguous())
                dw = torch._scaled_mm(
                    dytq,
                    xtq.t(),
                    scale_a=sdyt,
                    scale_b=sxt.t(),
                    out_dtype=torch.float32 if w_2d.dtype == torch.float32 else out_dtype,
                )
                grad_w = dw.to(dtype=w_2d.dtype)
            if bias is not None and ctx.needs_input_grad[2]:
                grad_b = dy_2d.float().sum(dim=0).to(dtype=bias.dtype)
            return grad_x, grad_w, grad_b

    class FP8LinearWrapper(nn.Module):
        """Drop-in replacement for encoder `nn.Linear` supporting `fp8_qat` or `fp8_scaled_mm`."""

        def __init__(self, linear: nn.Linear, mode: str = "fp8_qat") -> None:
            super().__init__()
            if mode not in ("fp8_qat", "fp8_scaled_mm"):
                raise ValueError(f"Unsupported FP8 mode {mode!r}")
            self.in_features = linear.in_features
            self.out_features = linear.out_features
            self.weight = linear.weight
            self.bias = linear.bias
            self.mode = mode

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.mode == "fp8_qat":
                w_q = _FakeFP8STE.apply(self.weight)
                return F.linear(x, w_q.to(dtype=x.dtype), self.bias.to(dtype=x.dtype) if self.bias is not None else None)
            if (
                x.is_cuda
                and hasattr(torch, "_scaled_mm")
                and self.in_features % 16 == 0
                and self.out_features % 16 == 0
                and (x.numel() // max(1, x.size(-1))) % 16 == 0
            ):
                return _RowwiseScaledMMFn.apply(x, self.weight, self.bias)
            w_q = _FakeFP8STE.apply(self.weight)
            return F.linear(x, w_q.to(dtype=x.dtype), self.bias.to(dtype=x.dtype) if self.bias is not None else None)

    def swap_encoder_linears_to_fp8(
        model: nn.Module,
        *,
        mode: str = "fp8_qat",
        target_module_names: Sequence[str] = (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
    ) -> int:
        """Replaces encoder projection `nn.Linear` layers in-place with `FP8LinearWrapper`."""
        replaced = 0
        for parent_name, parent in list(model.named_modules()):
            if any(hp.rstrip(".") in parent_name for hp in _HEAD_PREFIXES):
                continue
            for child_name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear) and child_name in target_module_names:
                    setattr(parent, child_name, FP8LinearWrapper(child, mode=mode))
                    replaced += 1
        return replaced

    def apply_block_activation_checkpointing(
        blocks: nn.ModuleList,
        *,
        mode: str = "full",
    ) -> int:
        """Wraps transformer blocks with `torch.utils.checkpoint.checkpoint(use_reentrant=False)`."""
        norm_mode = mode.strip().lower()
        if norm_mode == "none":
            return 0
        if norm_mode not in ("full", "selective"):
            raise ValueError(f"Unsupported checkpoint mode {mode!r}; expected 'none', 'selective', or 'full'.")

        wrapped = 0
        for idx, block in enumerate(blocks):
            if norm_mode == "selective" and (idx % 2 == 1):
                continue
            if getattr(block, "_herb_act_ckpt_wrapped", False):
                continue
            orig_forward = block.forward

            @functools.wraps(orig_forward)
            def _ckpt_forward(*args: Any, _fn: Any = orig_forward, **kwargs: Any) -> Any:
                return _torch_checkpoint(_fn, *args, use_reentrant=False, **kwargs)

            block.forward = _ckpt_forward  # type: ignore[method-assign]
            block._herb_act_ckpt_wrapped = True  # type: ignore[attr-defined]
            wrapped += 1
        return wrapped
