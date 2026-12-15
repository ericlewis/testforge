"""Herb-R: Recurrent Candidate-Conditioned Evidence Retrieval Encoder (`<=160M`).

Builds directly on certified Question-First `HerbV2DualEncoder` (`H0`) while keeping:
  - Single UltraBERT-150M encoder pass (`vocab_size=49160` with 8 structural markers)
  - Zero generated tokens (`0`) and fixed-iteration recurrence (`T in {1, 2, 4}`) for CUDA Graphs
  - Zero-regression warm-start (`max_abs_diff < 1e-5` vs `H0` at initialization)
  - Vectorized candidate-to-evidence cross-attention with ONCE-cached `(K_ev, V_ev)`
    projections, candidate-to-candidate `SAB` comparison, SwiGLU belief updates,
    and per-step deep supervision logits `[logits_1, ..., logits_T]`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from testforge.modeling.herb_foundation import HerbFoundationConfig
from testforge.modeling.herb_v2_dual_encoder import (
    BASE_VOCAB_SIZE,
    DEFAULT_MARKER_IDS,
    FULL_VOCAB_SIZE,
    HerbV2DualEncoder,
    _default_150m_config,
    build_herb_v2_config,
)
from testforge.modeling.portable_hybrid_sab_head import RMSNormFP32
from testforge.modeling.state_cosine_residual import StateCosineResidualHead

_QTYPE_TO_ID: dict[str, int] = {"choice": 0, "noul": 1, "score": 2}


class HerbRStepBlock(nn.Module):
    """One recurrent candidate-conditioned evidence retrieval + SAB comparison block."""

    def __init__(self, d_r: int = 512, n_heads: int = 8, ffn_dim: int = 1024, *, dropout: float = 0.0) -> None:
        super().__init__()
        if d_r % n_heads != 0:
            raise ValueError(f"d_r ({d_r}) must be divisible by n_heads ({n_heads})")
        self.d_r = int(d_r)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_r // self.n_heads
        self.dropout = float(dropout)

        # Candidate -> Evidence cross-attention (K_ev, V_ev cached outside loop)
        self.norm_ev = RMSNormFP32(self.d_r)
        self.q_ev = nn.Linear(self.d_r, self.d_r, bias=False)
        self.o_ev = nn.Linear(self.d_r, self.d_r, bias=False)
        self.g_ev = nn.Parameter(torch.full((self.d_r,), 0.5, dtype=torch.float32))

        # Candidate <-> Candidate set self-attention (SAB)
        self.norm_sab = RMSNormFP32(self.d_r)
        self.qkv_sab = nn.Linear(self.d_r, 3 * self.d_r, bias=False)
        self.o_sab = nn.Linear(self.d_r, self.d_r, bias=False)
        self.g_sab = nn.Parameter(torch.full((self.d_r,), 0.5, dtype=torch.float32))

        # SwiGLU belief refinement MLP
        self.norm_ffn = RMSNormFP32(self.d_r)
        self.w1 = nn.Linear(self.d_r, int(ffn_dim), bias=False)
        self.w3 = nn.Linear(self.d_r, int(ffn_dim), bias=False)
        self.w2 = nn.Linear(int(ffn_dim), self.d_r, bias=False)
        self.g_ffn = nn.Parameter(torch.full((self.d_r,), 0.5, dtype=torch.float32))

    def forward(
        self,
        c: torch.Tensor,  # [B, K, d_r]
        k_ev: torch.Tensor,  # [B, n_heads, S, head_dim]
        v_ev: torch.Tensor,  # [B, n_heads, S, head_dim]
        ev_mask: torch.Tensor | None,  # [B, 1, 1, S] bool or None
        sab_mask: torch.Tensor | None,  # [B, 1, K, K] bool or None
    ) -> torch.Tensor:
        bsz, k_max, _ = c.shape
        drop_p = self.dropout if self.training else 0.0

        # 1. Candidate-conditioned evidence cross-attention
        q = self.q_ev(self.norm_ev(c)).view(bsz, k_max, self.n_heads, self.head_dim).transpose(1, 2)
        attn_mask_ev = None
        if ev_mask is not None:
            attn_mask_ev = ev_mask.expand(bsz, 1, k_max, k_ev.size(2))
        e = F.scaled_dot_product_attention(q, k_ev, v_ev, attn_mask=attn_mask_ev, dropout_p=drop_p, is_causal=False)
        e = self.o_ev(e.transpose(1, 2).contiguous().view(bsz, k_max, self.d_r))
        c = c + self.g_ev * e

        # 2. Candidate-to-candidate comparison (SAB)
        qkv = self.qkv_sab(self.norm_sab(c)).view(bsz, k_max, 3, self.n_heads, self.head_dim)
        qs, ks, vs = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        s = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=sab_mask, dropout_p=drop_p, is_causal=False)
        s = self.o_sab(s.transpose(1, 2).contiguous().view(bsz, k_max, self.d_r))
        c = c + self.g_sab * s

        # 3. SwiGLU belief update
        nf = self.norm_ffn(c)
        f = self.w2(F.silu(self.w1(nf)) * self.w3(nf))
        return c + self.g_ffn * f


class HerbRRecurrentHead(nn.Module):
    """Recurrent refinement module reading evidence + candidates from frozen/unfrozen UltraBERT states."""

    def __init__(
        self,
        hidden_size: int,
        *,
        d_r: int = 512,
        n_heads: int = 8,
        ffn_dim: int = 1024,
        recurrence_steps: int = 4,
        unshared_recurrence: bool = False,
        max_steps: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_r % n_heads != 0:
            raise ValueError(f"d_r ({d_r}) must be divisible by n_heads ({n_heads})")
        self.hidden_size = int(hidden_size)
        self.d_r = int(d_r)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_r // self.n_heads
        self.ffn_dim = int(ffn_dim)
        self.recurrence_steps = int(recurrence_steps)
        self.unshared_recurrence = bool(unshared_recurrence)
        self.max_steps = max(int(max_steps), self.recurrence_steps)

        # Input projections + once-per-sequence evidence KV projections
        self.norm_state = RMSNormFP32(self.hidden_size)
        self.ev_kv = nn.Linear(self.hidden_size, 2 * self.d_r, bias=False)
        self.proj_o = nn.Linear(self.hidden_size, self.d_r)
        self.proj_q = nn.Linear(self.hidden_size, self.d_r)
        self.step_emb = nn.Parameter(torch.randn(self.max_steps, self.d_r) * 0.02)

        n_blocks = self.recurrence_steps if self.unshared_recurrence else 1
        self.blocks = nn.ModuleList(
            [HerbRStepBlock(self.d_r, self.n_heads, self.ffn_dim, dropout=dropout) for _ in range(n_blocks)]
        )

        # Zero-initialized residual readout guarantees exact H0 identity at init.
        self.out_norm = RMSNormFP32(self.d_r)
        self.delta_head = nn.Linear(self.d_r, 1)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def forward_steps(
        self,
        H_ev: torch.Tensor,  # [B, L, H] FP32
        hq: torch.Tensor,  # [B, H] FP32
        ho_pad: torch.Tensor,  # [B, K_max, H] FP32
        cand_mask: torch.Tensor,  # [B, K_max] bool
        pool_bounds: Sequence[tuple[int, int]],
    ) -> list[torch.Tensor]:
        """Run `T = recurrence_steps` iterations and return per-step delta logits `[B, K_max]`."""
        bsz, k_max, _ = ho_pad.shape
        dev = H_ev.device

        if bsz == 1:
            ps0, pe0 = int(pool_bounds[0][0]), int(pool_bounds[0][1])
            if pe0 <= ps0:
                pe0 = min(H_ev.size(1), ps0 + 1)
            h_s = H_ev[:, ps0:pe0, :]
            ev_mask = None
            sab_mask = None
        else:
            s_min = max(0, min(int(pb[0]) for pb in pool_bounds))
            s_max = max(int(pb[1]) for pb in pool_bounds)
            s_max = max(s_max, s_min + 1)
            s_max = min(s_max, H_ev.size(1))
            h_s = H_ev[:, s_min:s_max, :]
            s_len = h_s.size(1)
            pos = torch.arange(s_min, s_max, device=dev, dtype=torch.long).unsqueeze(0)
            ps_t = torch.tensor([int(pb[0]) for pb in pool_bounds], device=dev, dtype=torch.long).unsqueeze(1)
            pe_t = torch.tensor(
                [max(int(pb[1]), int(pb[0]) + 1) for pb in pool_bounds],
                device=dev,
                dtype=torch.long,
            ).unsqueeze(1)
            ev_mask = ((pos >= ps_t) & (pos < pe_t)).view(bsz, 1, 1, s_len)
            if not bool(ev_mask.any(dim=-1).all()):
                # Ensure at least token 0 of the slice is unmasked to avoid NaN softmax on degenerate spans.
                ev_mask = ev_mask.clone()
                ev_mask[:, :, :, 0] = True
            sab_mask = cand_mask.view(bsz, 1, 1, k_max).expand(bsz, 1, k_max, k_max)

        # Compute evidence K, V ONCE outside recurrence loop.
        kv = self.ev_kv(self.norm_state(h_s)).view(bsz, h_s.size(1), 2, self.n_heads, self.head_dim)
        k_ev = kv[:, :, 0].permute(0, 2, 1, 3).contiguous()
        v_ev = kv[:, :, 1].permute(0, 2, 1, 3).contiguous()

        c = self.proj_o(ho_pad) + self.proj_q(hq).unsqueeze(1)
        if bsz > 1:
            c = c * cand_mask.unsqueeze(-1).to(c.dtype)

        deltas: list[torch.Tensor] = []
        for t in range(self.recurrence_steps):
            blk = self.blocks[t] if self.unshared_recurrence else self.blocks[0]
            c = blk(c + self.step_emb[t].view(1, 1, -1), k_ev, v_ev, ev_mask, sab_mask)
            if bsz > 1:
                c = c * cand_mask.unsqueeze(-1).to(c.dtype)
            d_t = self.delta_head(self.out_norm(c)).squeeze(-1)
            deltas.append(d_t)
        return deltas


class HerbRRecurrentEncoder(HerbV2DualEncoder):
    """Question-First `Herb-R` encoder preserving H0 base readout + recurrent evidence retrieval."""

    def __init__(
        self,
        cfg: HerbFoundationConfig | None = None,
        *,
        proj_dim: int = 256,
        use_scalar_mix: bool = False,
        scalar_mix_stride: int = 2,
        d_r: int = 512,
        n_heads: int = 8,
        ffn_dim: int = 1024,
        recurrence_steps: int = 4,
        unshared_recurrence: bool = False,
        head_dropout: float = 0.0,
        use_state_cosine_residual: bool = False,
        state_cosine_proj_dim: int = 128,
        marker_ids: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__(
            cfg,
            proj_dim=proj_dim,
            use_scalar_mix=use_scalar_mix,
            scalar_mix_stride=scalar_mix_stride,
            marker_ids=marker_ids,
        )
        self.d_r = int(d_r)
        self.n_heads = int(n_heads)
        self.ffn_dim = int(ffn_dim)
        self.recurrence_steps = int(recurrence_steps)
        self.unshared_recurrence = bool(unshared_recurrence)
        self.use_state_cosine_residual = bool(use_state_cosine_residual)
        self.state_cosine_proj_dim = int(state_cosine_proj_dim)

        # Zero-init scalar-mix gate keeps H_ev == last_hidden_state at initialization when mixing enabled.
        self.scalar_mix_gate: nn.Parameter | None = (
            nn.Parameter(torch.zeros(1, dtype=torch.float32)) if self.use_scalar_mix else None
        )
        self.recurrent_head = HerbRRecurrentHead(
            self.cfg.hidden_size,
            d_r=self.d_r,
            n_heads=self.n_heads,
            ffn_dim=self.ffn_dim,
            recurrence_steps=self.recurrence_steps,
            unshared_recurrence=self.unshared_recurrence,
            dropout=head_dropout,
        )
        self.state_cosine_head: StateCosineResidualHead | None = (
            StateCosineResidualHead(
                self.cfg.hidden_size,
                proj_dim=self.state_cosine_proj_dim,
                num_question_types=3,
            )
            if self.use_state_cosine_residual
            else None
        )

    def set_recurrence_steps(self, steps: int) -> None:
        """Update shared-weight recurrence iteration count without changing parameters."""
        s = int(steps)
        if s < 1 or s > self.recurrent_head.max_steps:
            raise ValueError(f"steps={s} must be in [1, {self.recurrent_head.max_steps}]")
        if self.unshared_recurrence and s > len(self.recurrent_head.blocks):
            raise ValueError(f"Cannot set steps={s} > unshared block count {len(self.recurrent_head.blocks)}")
        self.recurrence_steps = s
        self.recurrent_head.recurrence_steps = s

    def enable_state_cosine_residual(self, proj_dim: int = 128) -> None:
        """Attach a zero-init gated StateCosineResidualHead (~295k params) on the model device."""
        dev = next(self.parameters()).device
        self.state_cosine_proj_dim = int(proj_dim)
        self.use_state_cosine_residual = True
        self.state_cosine_head = StateCosineResidualHead(
            self.cfg.hidden_size,
            proj_dim=self.state_cosine_proj_dim,
            num_question_types=3,
        ).to(device=dev, dtype=torch.float32)

    def _run_encoder_pair(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(H_main, H_evidence)` in FP32, identical at init even with `use_scalar_mix=True`."""
        if not self.use_scalar_mix or self.scalar_mix is None:
            out = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,
            )
            h_main = out["last_hidden_state"].float()
            return h_main, h_main

        out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            selected_layer_indices=self.scalar_mix.selected_indices,
            output_hidden_states=False,
        )
        h_main = out["last_hidden_state"].float()
        mixed = self.scalar_mix(out["layer_taps"], None).float()
        gate = torch.tanh(self.scalar_mix_gate.float()) if self.scalar_mix_gate is not None else 1.0
        return h_main, h_main + gate * mixed

    def forward_logits_all_steps(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        q_pos: Sequence[int],
        opt_pos: Sequence[Sequence[int]],
        pool_bounds: Sequence[tuple[int, int]],
        q_types: Sequence[str | int] | None = None,
    ) -> list[list[torch.Tensor]]:
        """Compute per-step logits: returns `T` lists of length `B`, each tensor `[K_b]`."""
        H_main, H_ev = self._run_encoder_pair(input_ids=input_ids, attention_mask=attention_mask)
        dev = H_main.device
        bsz = len(opt_pos)

        flat_b = [b for b, ops in enumerate(opt_pos) for _ in ops]
        flat_p = [p for ops in opt_pos for p in ops]
        if not flat_b:
            empty = [torch.empty((0,), device=dev, dtype=torch.float32) for _ in opt_pos]
            return [empty for _ in range(self.recurrence_steps)]

        lengths = [len(ops) for ops in opt_pos]
        k_max = max(lengths)
        b_idx = torch.arange(bsz, device=dev, dtype=torch.long)
        ob = torch.tensor(flat_b, device=dev, dtype=torch.long)
        op = torch.tensor(flat_p, device=dev, dtype=torch.long)

        ps = torch.tensor([pb[0] for pb in pool_bounds], device=dev, dtype=torch.long)
        pe = torch.tensor([pb[1] for pb in pool_bounds], device=dev, dtype=torch.long)
        cs = F.pad(H_main.cumsum(dim=1), (0, 0, 1, 0))
        pooled = (cs[b_idx, pe] - cs[b_idx, ps]) / (pe - ps).clamp(min=1).unsqueeze(-1).float()

        with torch.amp.autocast("cuda", enabled=False):
            # Base H0 dual readout (FP32)
            v = F.normalize(self.w_p(self.norm(pooled.float())), dim=-1)
            q_tensor = torch.tensor(q_pos, device=dev, dtype=torch.long)
            hq_main = H_main[b_idx, q_tensor].float()
            uq = self.w_q(self.norm(hq_main))
            ho_flat = H_main[ob, op].float()
            u = F.normalize(self.w_o(self.norm(ho_flat)) + uq[ob], dim=-1)
            tau = self.log_tau.float().exp().clamp(min=1e-4)
            base_flat = (u * v[ob]).sum(dim=-1) / tau + self.cls_mlp(ho_flat).squeeze(-1)
            base_list = list(torch.split(base_flat, lengths))

            ok_idx: torch.Tensor | None = None
            if self.state_cosine_head is not None:
                h_main_dim = H_main.size(-1)
                if bsz == 1:
                    ho_main_pad = ho_flat.unsqueeze(0)
                else:
                    ho_main_pad = torch.zeros((bsz, k_max, h_main_dim), device=dev, dtype=torch.float32)
                    ok_idx = torch.tensor([i for k in lengths for i in range(k)], device=dev, dtype=torch.long)
                    ho_main_pad[ob, ok_idx] = ho_flat
                if q_types is None:
                    qt_ids = torch.zeros((bsz,), device=dev, dtype=torch.long)
                else:
                    qt_ids = torch.tensor(
                        [int(q) if isinstance(q, int) else _QTYPE_TO_ID.get(str(q).lower(), 0) for q in q_types],
                        device=dev,
                        dtype=torch.long,
                    )
                res_mat = self.state_cosine_head(
                    torch.zeros((bsz, k_max), device=dev, dtype=torch.float32),
                    hq_main,
                    ho_main_pad,
                    pooled.float(),
                    qt_ids,
                )
                base_list = [base_list[b] + res_mat[b, : lengths[b]] for b in range(bsz)]

            # Build padded candidate tensor [B, K_max, H] for vectorized recurrent evidence cross-attn + SAB
            hq_ev = H_ev[b_idx, q_tensor].float()
            ho_ev_flat = H_ev[ob, op].float()
            h_dim = H_ev.size(-1)
            if bsz == 1:
                ho_pad = ho_ev_flat.unsqueeze(0)
                cand_mask = torch.ones((1, k_max), device=dev, dtype=torch.bool)
            else:
                ho_pad = torch.zeros((bsz, k_max, h_dim), device=dev, dtype=torch.float32)
                cand_mask = torch.zeros((bsz, k_max), device=dev, dtype=torch.bool)
                if ok_idx is None:
                    ok_idx = torch.tensor([i for k in lengths for i in range(k)], device=dev, dtype=torch.long)
                ho_pad[ob, ok_idx] = ho_ev_flat
                cand_mask[ob, ok_idx] = True

            delta_steps = self.recurrent_head.forward_steps(H_ev.float(), hq_ev, ho_pad, cand_mask, pool_bounds)

        out_steps: list[list[torch.Tensor]] = []
        for d_mat in delta_steps:
            if bsz == 1:
                out_steps.append([base_list[0] + d_mat[0, : lengths[0]]])
            else:
                out_steps.append([base_list[b] + d_mat[b, : lengths[b]] for b in range(bsz)])
        return out_steps

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        q_pos: Sequence[int],
        opt_pos: Sequence[Sequence[int]],
        pool_bounds: Sequence[tuple[int, int]],
        *,
        q_types: Sequence[str | int] | None = None,
        return_all_steps: bool = False,
    ) -> list[torch.Tensor] | list[list[torch.Tensor]]:
        """Return final step logits (default) or all `T` intermediate step logits."""
        steps = self.forward_logits_all_steps(
            input_ids, attention_mask, q_pos, opt_pos, pool_bounds, q_types=q_types
        )
        return steps if return_all_steps else steps[-1]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        q_pos: Sequence[int],
        opt_pos: Sequence[Sequence[int]],
        pool_bounds: Sequence[tuple[int, int]],
        *,
        q_types: Sequence[str | int] | None = None,
        return_all_steps: bool = False,
    ) -> list[torch.Tensor] | list[list[torch.Tensor]]:
        return self.forward_logits(
            input_ids,
            attention_mask,
            q_pos,
            opt_pos,
            pool_bounds,
            q_types=q_types,
            return_all_steps=return_all_steps,
        )

    def freeze_backbone(self, freeze: bool = True) -> None:
        """Freeze or unfreeze UltraBERT encoder weights while keeping recurrent + readout heads trainable."""
        for p in self.encoder.parameters():
            p.requires_grad = not freeze

    def save_bundle(
        self,
        out_dir: str | Path,
        tokenizer_src: str | Path | None = None,
        *,
        dtype: torch.dtype = torch.float32,
        extra_meta: Mapping[str, Any] | None = None,
    ) -> Path:
        out = super().save_bundle(out_dir, tokenizer_src=tokenizer_src, dtype=dtype, extra_meta=extra_meta)
        cfg_path = out / "config.json"
        cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg_dict["herb_r_recurrent"] = {
            "format": "herb-r-recurrent/1",
            "d_r": self.d_r,
            "n_heads": self.n_heads,
            "ffn_dim": self.ffn_dim,
            "recurrence_steps": self.recurrence_steps,
            "unshared_recurrence": self.unshared_recurrence,
            "use_scalar_mix": self.use_scalar_mix,
            "scalar_mix_stride": self.scalar_mix_stride,
            "use_state_cosine_residual": self.use_state_cosine_residual,
            "state_cosine_proj_dim": self.state_cosine_proj_dim,
        }
        cfg_path.write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load_bundle(
        cls,
        bundle_dir: str | Path,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple["HerbRRecurrentEncoder", Any, dict[str, Any]]:
        from transformers import AutoTokenizer

        p = Path(str(bundle_dir))
        if not p.exists():
            from huggingface_hub import snapshot_download

            p = Path(snapshot_download(str(bundle_dir)))

        raw_cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        v2_meta = raw_cfg.get("herb_v2_dual") or {}
        hr_meta = raw_cfg.get("herb_r_recurrent") or {}
        cfg = build_herb_v2_config(raw_cfg, vocab_size=int(raw_cfg.get("vocab_size", FULL_VOCAB_SIZE)))
        model = cls(
            cfg,
            proj_dim=int(v2_meta.get("proj_dim", 256)),
            use_scalar_mix=bool(hr_meta.get("use_scalar_mix", v2_meta.get("use_scalar_mix", False))),
            scalar_mix_stride=int(hr_meta.get("scalar_mix_stride", v2_meta.get("scalar_mix_stride", 2))),
            d_r=int(hr_meta.get("d_r", 512)),
            n_heads=int(hr_meta.get("n_heads", 8)),
            ffn_dim=int(hr_meta.get("ffn_dim", 1024)),
            recurrence_steps=int(hr_meta.get("recurrence_steps", 4)),
            unshared_recurrence=bool(hr_meta.get("unshared_recurrence", False)),
            use_state_cosine_residual=bool(hr_meta.get("use_state_cosine_residual", False)),
            state_cosine_proj_dim=int(hr_meta.get("state_cosine_proj_dim", 128)),
            marker_ids=v2_meta.get("marker_ids") or DEFAULT_MARKER_IDS,
        )
        sd = load_file(str(p / "model.safetensors"))
        model.load_state_dict(sd, strict=True)
        if dtype is not None:
            model.encoder.to(dtype=dtype)
        if device is not None:
            model = model.to(device)
        model.eval()
        tok = AutoTokenizer.from_pretrained(str(p), trust_remote_code=True)
        return model, tok, raw_cfg


def load_herb_bundle_auto(
    bundle_dir: str | Path,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[HerbV2DualEncoder, Any, dict[str, Any]]:
    """Auto-load either `HerbRRecurrentEncoder` or `HerbV2DualEncoder` from `config.json`."""
    p = Path(str(bundle_dir))
    if not p.exists():
        from huggingface_hub import snapshot_download

        p = Path(snapshot_download(str(bundle_dir)))
    raw_cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
    if raw_cfg.get("herb_r_recurrent"):
        return HerbRRecurrentEncoder.load_bundle(p, device=device, dtype=dtype)
    return HerbV2DualEncoder.load_bundle(p, device=device, dtype=dtype)
