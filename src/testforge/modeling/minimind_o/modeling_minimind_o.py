"""Native MiniMind-3o Thinker backbone and multimodal projectors for TestForge."""

from __future__ import annotations

import functools
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from transformers.activations import ACT2FN
from transformers.modeling_outputs import BaseModelOutput
from transformers.modeling_utils import PreTrainedModel

from .configuration_minimind_o import MiniMindOmniConfig


class RMSNorm(nn.Module):
    """RMSNorm matching upstream MiniMind (FP32 variance reduction, cast back to input dtype)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.weight * self.norm(x.float())).type_as(x)


def precompute_freqs_cis(
    dim: int,
    end: int = 32768,
    rope_base: float = 1e6,
    rope_scaling: dict[str, Any] | None = None,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precomputes FP32 RoPE cosine/sine tables on CPU (autocast-immune) with optional YaRN scaling."""
    target_device = device
    # Compute on CPU in FP32 with autocast disabled so lazy recomputation inside BF16 autocast
    # on CUDA is bit-for-bit identical to __init__ (except when initializing under meta device).
    compute_device = target_device if (target_device is not None and target_device.type == "meta") else torch.device("cpu")
    with torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
        freqs = 1.0 / (
            rope_base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=compute_device)[: (dim // 2)] / dim)
        )
        attn_factor = 1.0
        rope_type = (
            str(rope_scaling.get("rope_type") or rope_scaling.get("type") or "").strip().lower()
            if isinstance(rope_scaling, dict)
            else ""
        )
        if isinstance(rope_scaling, dict) and rope_type != "default":
            orig_max = float(rope_scaling.get("original_max_position_embeddings", 2048))
            factor = float(rope_scaling.get("factor", 16))
            beta_fast = float(rope_scaling.get("beta_fast", 32.0))
            beta_slow = float(rope_scaling.get("beta_slow", 1.0))
            attn_factor = float(rope_scaling.get("attention_factor", 1.0))
            if end / orig_max > 1.0:
                inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))
                low = max(math.floor(inv_dim(beta_fast)), 0)
                high = min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
                ramp = torch.clamp(
                    (torch.arange(dim // 2, device=compute_device, dtype=torch.float32) - low) / max(high - low, 0.001),
                    0.0,
                    1.0,
                )
                freqs = freqs * (1.0 - ramp + ramp / factor)
        t = torch.arange(end, device=compute_device, dtype=torch.float32)
        freqs = torch.outer(t, freqs).float()
        freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
        freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    if target_device is not None and target_device != compute_device:
        freqs_cos = freqs_cos.to(device=target_device, dtype=torch.float32)
        freqs_sin = freqs_sin.to(device=target_device, dtype=torch.float32)
    return freqs_cos, freqs_sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Applies RoPE to `[B, L, H, D]` tensors with `[B, L, 1, D]` cos/sin tables."""
    q_embed = ((q * cos) + (rotate_half(q) * sin)).to(q.dtype)
    k_embed = ((k * cos) + (rotate_half(k) * sin)).to(k.dtype)
    return q_embed, k_embed


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, num_key_value_heads, n_rep, head_dim)
        .reshape(bs, slen, num_key_value_heads * n_rep, head_dim)
    )


def _prepare_sdpa_attention_mask(
    attention_mask: torch.Tensor | None,
    *,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
    is_causal_mode: bool,
) -> tuple[torch.Tensor | None, bool]:
    """
    Converts None / 2D `[B, L]` / 4D `[B, 1|H, L, L]` masks into `(attn_mask, is_causal)`
    suitable for `F.scaled_dot_product_attention`.
    """
    if attention_mask is None:
        return None, is_causal_mode
    if attention_mask.ndim == 4:
        mask_4d = attention_mask if attention_mask.dtype == torch.bool else attention_mask.to(dtype=dtype)
        return mask_4d, False
    if attention_mask.ndim == 2:
        valid = attention_mask.bool()
        if bool(valid.all().item()):
            return None, is_causal_mode
        eye = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
        valid_q = valid.unsqueeze(2)
        valid_k = valid.unsqueeze(1)
        if is_causal_mode:
            tril = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)).unsqueeze(0)
            mask_bool = (tril & valid_q & valid_k) | ((~valid_q) & eye)
        else:
            mask_bool = (valid_q & valid_k) | ((~valid_q) & eye)
        return mask_bool.unsqueeze(1), False
    raise ValueError(f"Unsupported attention_mask rank {attention_mask.ndim}; expected 2D or 4D")


class Attention(nn.Module):
    """MiniMind GQA self-attention with pre-RoPE QK-norm and unified 2D/4D SDPA masking."""

    def __init__(self, config: MiniMindOmniConfig) -> None:
        super().__init__()
        self.config = config
        self.num_key_value_heads = (
            config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        )
        self.n_local_heads = config.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = config.head_dim

        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = float(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)

        # QK-norm applied strictly BEFORE RoPE (matching upstream MiniMind)
        xq, xk = self.q_norm(xq), self.k_norm(xk)
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)

        xq = xq.transpose(1, 2)
        xk = repeat_kv(xk, self.n_rep).transpose(1, 2)
        xv = repeat_kv(xv, self.n_rep).transpose(1, 2)

        is_causal_cfg = not bool(getattr(self.config, "use_bidirectional_attention", False))
        sdpa_mask, sdpa_is_causal = _prepare_sdpa_attention_mask(
            attention_mask,
            batch_size=bsz,
            seq_len=seq_len,
            device=x.device,
            dtype=xq.dtype,
            is_causal_mode=is_causal_cfg,
        )
        dropout_p = self.dropout if self.training else 0.0
        output = F.scaled_dot_product_attention(
            xq,
            xk,
            xv,
            attn_mask=sdpa_mask,
            dropout_p=dropout_p,
            is_causal=sdpa_is_causal,
        )
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        return self.resid_dropout(self.o_proj(output))


class FeedForward(nn.Module):
    """SwiGLU MLP matching upstream MiniMind parameter names."""

    def __init__(self, config: MiniMindOmniConfig, intermediate_size: int | None = None) -> None:
        super().__init__()
        inter = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, inter, bias=False)
        self.down_proj = nn.Linear(inter, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, inter, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class MOEFeedForward(nn.Module):
    """Sparse Top-K MoE MLP matching upstream MiniMind parameter names."""

    def __init__(self, config: MiniMindOmniConfig) -> None:
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)]
        )
        self.act_fn = ACT2FN[config.hidden_act]
        self.aux_loss: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)
        scores = F.softmax(self.gate(x_flat), dim=-1)
        topk_weight, topk_idx = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False)
        if self.config.norm_topk_prob:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
        y = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask = topk_idx == i
            if mask.any():
                token_idx = mask.any(dim=-1).nonzero().flatten()
                weight = topk_weight[mask].view(-1, 1)
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
            elif self.training:
                y[0, 0] = y[0, 0] + 0.0 * sum(p.sum() for p in expert.parameters())
        if self.training and self.config.router_aux_loss_coef > 0:
            load = F.one_hot(topk_idx, self.config.num_experts).float().mean(0)
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef
        else:
            self.aux_loss = scores.new_zeros(1).squeeze()
        return y.view(batch_size, seq_len, hidden_dim)


class MiniMindBlock(nn.Module):
    """Single MiniMind transformer block."""

    def __init__(self, layer_id: int, config: MiniMindOmniConfig) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        attn_out = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings,
            attention_mask=attention_mask,
        )
        hidden_states = residual + attn_out
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states


class MiniMindOmniThinkerModel(PreTrainedModel):
    """
    Native Hugging Face `PreTrainedModel` for the `minimind-o` Thinker backbone.

    Matches upstream `jingyaogong/minimind-3o` (`MiniMindOmni.model`) parameter names
    so `from_pretrained("jingyaogong/minimind-3o")` strips `model.` and ignores
    `talker.*`, `lm_head.*`, `vision_proj.*`, `audio_proj.*` with zero missing keys.
    """

    config_class = MiniMindOmniConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_sdpa = True

    def __init__(self, config: MiniMindOmniConfig) -> None:
        super().__init__(config)
        self.config = config
        self.vocab_size = config.vocab_size
        self.num_hidden_layers = config.num_hidden_layers

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([MiniMindBlock(i, config) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        freqs_cos, freqs_sin = precompute_freqs_cis(
            dim=config.head_dim,
            end=config.max_position_embeddings,
            rope_base=config.rope_theta,
            rope_scaling=config.rope_scaling,
        )
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)
        self._rope_initialized = freqs_cos.device.type != "meta"

        self.gradient_checkpointing = False
        self._gradient_checkpointing_func: Any = None
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.embed_tokens = value

    def _init_weights(self, module: nn.Module) -> None:
        std = float(getattr(self.config, "initializer_range", 0.02))
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, RMSNorm):
            module.weight.data.fill_(1.0)

    def _ensure_rope_cache(self, *, needed_len: int, device: torch.device) -> None:
        needs_recompute = (
            not getattr(self, "_rope_initialized", False)
            or self.freqs_cos.numel() == 0
            or self.freqs_cos.size(0) < needed_len
            or self.freqs_cos.dtype != torch.float32
            or self.freqs_sin.dtype != torch.float32
            or bool((self.freqs_cos[0, 0] == 0).item())
        )
        if needs_recompute:
            freqs_cos, freqs_sin = precompute_freqs_cis(
                dim=self.config.head_dim,
                end=needed_len,
                rope_base=self.config.rope_theta,
                rope_scaling=self.config.rope_scaling,
                device=device,
            )
            self.freqs_cos = freqs_cos
            self.freqs_sin = freqs_sin
            self._rope_initialized = True
        elif self.freqs_cos.device != device:
            self.freqs_cos = self.freqs_cos.to(device)
            self.freqs_sin = self.freqs_sin.to(device)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        return_dict: bool = True,
        **kwargs: Any,
    ) -> BaseModelOutput | tuple[Any, ...]:
        del kwargs  # accept extra HF kwargs such as use_cache cleanly
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("Cannot specify both input_ids and inputs_embeds")
        if input_ids is not None:
            batch_size, seq_length = input_ids.shape
            device = input_ids.device
            hidden_states = self.dropout(self.embed_tokens(input_ids))
        elif inputs_embeds is not None:
            batch_size, seq_length = inputs_embeds.shape[:2]
            device = inputs_embeds.device
            hidden_states = self.dropout(inputs_embeds)
        else:
            raise ValueError("Either input_ids or inputs_embeds must be provided")

        if position_ids is None:
            position_ids = torch.arange(seq_length, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)
        else:
            position_ids = position_ids.to(device=device, dtype=torch.long)

        max_pos = int(position_ids.max().item()) if position_ids.numel() > 0 else 0
        needed_len = max(int(self.config.max_position_embeddings), max_pos + 1)
        self._ensure_rope_cache(needed_len=needed_len, device=device)

        cos = self.freqs_cos[position_ids].unsqueeze(2)
        sin = self.freqs_sin[position_ids].unsqueeze(2)
        position_embeddings = (cos, sin)

        # Precompute 4D mask once across layers when a 2D padded mask is supplied
        attn_mask_for_layers = attention_mask
        if attention_mask is not None and attention_mask.ndim == 2:
            is_causal_cfg = not bool(getattr(self.config, "use_bidirectional_attention", False))
            sdpa_mask, _ = _prepare_sdpa_attention_mask(
                attention_mask,
                batch_size=batch_size,
                seq_len=seq_length,
                device=device,
                dtype=hidden_states.dtype,
                is_causal_mode=is_causal_cfg,
            )
            attn_mask_for_layers = sdpa_mask

        all_hidden_states: tuple[torch.Tensor, ...] | None = (hidden_states,) if output_hidden_states else None
        for idx, layer in enumerate(self.layers):
            if self.gradient_checkpointing and self.training:
                ckpt_fn = self._gradient_checkpointing_func or functools.partial(
                    torch_checkpoint, use_reentrant=False
                )
                hidden_states = ckpt_fn(layer, hidden_states, position_embeddings, attn_mask_for_layers)
            else:
                hidden_states = layer(hidden_states, position_embeddings, attention_mask=attn_mask_for_layers)
            if output_hidden_states and idx < len(self.layers) - 1:
                assert all_hidden_states is not None
                all_hidden_states = all_hidden_states + (hidden_states,)

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            assert all_hidden_states is not None
            all_hidden_states = all_hidden_states + (hidden_states,)

        if not return_dict:
            return tuple(v for v in (hidden_states, all_hidden_states) if v is not None)
        return BaseModelOutput(last_hidden_state=hidden_states, hidden_states=all_hidden_states)


class MMVisionProjector(nn.Module):
    """Pretrained MiniMind-3o vision projector (`LayerNorm -> Linear -> GELU -> Linear`)."""

    def __init__(self, in_dim: int = 768, out_dim: int = 768) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class MMAudioProjector(nn.Module):
    """Pretrained MiniMind-3o audio projector (`LayerNorm -> Linear -> GELU -> Linear`)."""

    def __init__(self, in_dim: int = 512, out_dim: int = 768) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


def _read_projector_state_dict(model_id_or_path: str | Path) -> dict[str, torch.Tensor]:
    path = Path(str(model_id_or_path))
    wanted_prefixes = ("vision_proj.", "audio_proj.")
    out: dict[str, torch.Tensor] = {}

    if path.is_file():
        files = [path]
    elif path.is_dir():
        st_single = path / "model.safetensors"
        st_idx = path / "model.safetensors.index.json"
        bin_single = path / "pytorch_model.bin"
        bin_idx = path / "pytorch_model.bin.index.json"
        if st_single.is_file():
            files = [st_single]
        elif st_idx.is_file():
            wmap = json.loads(st_idx.read_text(encoding="utf-8")).get("weight_map", {})
            shard_names = sorted({v for k, v in wmap.items() if k.startswith(wanted_prefixes)})
            files = [path / s for s in shard_names] if shard_names else [path / s for s in sorted(set(wmap.values()))]
        elif bin_single.is_file():
            files = [bin_single]
        elif bin_idx.is_file():
            wmap = json.loads(bin_idx.read_text(encoding="utf-8")).get("weight_map", {})
            shard_names = sorted({v for k, v in wmap.items() if k.startswith(wanted_prefixes)})
            files = [path / s for s in shard_names] if shard_names else [path / s for s in sorted(set(wmap.values()))]
        else:
            raise FileNotFoundError(
                f"No model.safetensors or pytorch_model.bin found under {path}"
            )
    else:
        from huggingface_hub import hf_hub_download

        downloaded: Path | None = None
        for fname in ("model.safetensors", "pytorch_model.bin"):
            try:
                downloaded = Path(hf_hub_download(repo_id=str(model_id_or_path), filename=fname))
                break
            except Exception:
                continue
        if downloaded is None:
            raise FileNotFoundError(
                f"Could not download model.safetensors or pytorch_model.bin from {model_id_or_path!r}"
            )
        files = [downloaded]

    for fp in files:
        if fp.suffix == ".safetensors":
            from safetensors import safe_open

            with safe_open(str(fp), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k.startswith(wanted_prefixes):
                        out[k] = f.get_tensor(k)
        else:
            try:
                sd = torch.load(fp, map_location="cpu", weights_only=True)
            except Exception:
                sd = torch.load(fp, map_location="cpu", weights_only=False)
            if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
                sd = sd["state_dict"]
            for k, v in sd.items():
                if isinstance(k, str) and k.startswith(wanted_prefixes) and isinstance(v, torch.Tensor):
                    out[k] = v
    return out


def load_minimind_o_projectors(
    model_id_or_path: str | Path,
    *,
    config: MiniMindOmniConfig | None = None,
    torch_dtype: torch.dtype | None = torch.float32,
) -> tuple[MMVisionProjector, MMAudioProjector]:
    """
    Loads pretrained `MMVisionProjector` and `MMAudioProjector` from a `minimind-3o`
    checkpoint (`pytorch_model.bin` or `model.safetensors`), stripping `vision_proj.`
    and `audio_proj.` prefixes cleanly.
    """
    raw_sd = _read_projector_state_dict(model_id_or_path)
    vision_sub = {k[len("vision_proj.") :]: v for k, v in raw_sd.items() if k.startswith("vision_proj.")}
    audio_sub = {k[len("audio_proj.") :]: v for k, v in raw_sd.items() if k.startswith("audio_proj.")}

    if "mlp.0.weight" in vision_sub and "mlp.3.weight" in vision_sub:
        vis_in = int(vision_sub["mlp.0.weight"].shape[0])
        vis_out = int(vision_sub["mlp.3.weight"].shape[0])
    elif config is not None:
        vis_in = int(config.image_hidden_size)
        vis_out = int(config.hidden_size)
    else:
        vis_in, vis_out = 768, 768

    if "mlp.0.weight" in audio_sub and "mlp.3.weight" in audio_sub:
        aud_in = int(audio_sub["mlp.0.weight"].shape[0])
        aud_out = int(audio_sub["mlp.3.weight"].shape[0])
    elif config is not None:
        aud_in = int(config.audio_hidden_size)
        aud_out = int(config.hidden_size)
    else:
        aud_in, aud_out = 512, 768

    vision_proj = MMVisionProjector(in_dim=vis_in, out_dim=vis_out)
    audio_proj = MMAudioProjector(in_dim=aud_in, out_dim=aud_out)

    if not vision_sub:
        raise KeyError(f"No `vision_proj.*` keys found in {model_id_or_path!r}")
    if not audio_sub:
        raise KeyError(f"No `audio_proj.*` keys found in {model_id_or_path!r}")

    vision_proj.load_state_dict(vision_sub, strict=True)
    audio_proj.load_state_dict(audio_sub, strict=True)

    if torch_dtype is not None:
        vision_proj = vision_proj.to(dtype=torch_dtype)
        audio_proj = audio_proj.to(dtype=torch_dtype)

    return vision_proj, audio_proj


__all__ = [
    "Attention",
    "FeedForward",
    "MMAudioProjector",
    "MMVisionProjector",
    "MOEFeedForward",
    "MiniMindBlock",
    "MiniMindOmniThinkerModel",
    "RMSNorm",
    "apply_rotary_pos_emb",
    "load_minimind_o_projectors",
    "precompute_freqs_cis",
    "repeat_kv",
    "rotate_half",
]
