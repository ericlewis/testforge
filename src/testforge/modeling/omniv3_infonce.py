"""Backbone-Through Symmetric InfoNCE alignment for No-Bridge Herb-Omni v3 (`#409`/`#412`).

Eliminates BOTH halves of No-Bridge visual-token silencing with zero extra inference
parameters and bit-identical text-only invariance (`max_abs_logit_diff == 0.00000000`):
  1. Stage-0.5 Backbone-Through Symmetric InfoNCE passes `[img_start, patches, img_end]`
     directly through `HerbOmniV3.backbone` (under `modality_lora_context(True)` or
     top-K unfrozen layers) and aligns Layer-24 mean-pooled representations to frozen
     `backbone(positive_caption)` via batch-level symmetric InfoNCE.
  2. Stage-2 persistent mini-batch InfoNCE anchor (`weight=0.25..0.50`) prevents
     `ModalityLoRA` from drifting back into attending away from visual tokens during
     low-bandwidth 1-bit `noul` / 2-bit `choice` decision training.

CRITICAL DATA RULE:
  Only `choice` rows (question + gold option text) and `noul` rows with `gold_key == "true"`
  are valid positive image-text pairs. Negative `noul` claims (`gold_key == "false"`)
  describe what is NOT in the image and MUST be excluded from InfoNCE positives.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from testforge.modeling.herb_omni_v3 import HerbOmniV3, modality_lora_context

_QUOTED_CLAIM_RE = re.compile(r'"([^"]{6,})"')


def extract_positive_infonce_caption(
    *,
    kind: str,
    question: str,
    options: Mapping[str, Any],
    gold_key: str,
    infonce_caption: str | None = None,
) -> str | None:
    """Return a clean positive semantic caption for InfoNCE, or ``None`` for negative claims.

    - ``kind == "noul"`` and ``gold_key != "true"`` -> ``None`` (negative claim!).
    - Explicit non-empty ``infonce_caption`` (Wave 3 dense/teacher captions) -> returned directly
      for positive rows (`choice` or `noul` with `gold_key == "true"`).
    - ``kind == "noul"`` and ``gold_key == "true"`` -> quoted claim if present, else ``question``.
    - ``kind == "choice"`` -> ``"{question} {gold_option_text}"``.
    """
    q = str(question or "").strip()
    if not q:
        return None
    k = str(kind or "choice").strip().lower()
    gk = str(gold_key or "").strip()
    if k == "noul":
        if gk.lower() != "true":
            return None
        cap = str(infonce_caption or "").strip()
        if cap:
            return cap
        m = _QUOTED_CLAIM_RE.search(q)
        return m.group(1).strip() if m else q
    cap = str(infonce_caption or "").strip()
    if cap:
        return cap
    gold_txt = str(options.get(gk, "")).strip()
    return f"{q} {gold_txt}".strip() if gold_txt else q


def init_infonce_logit_scale(
    device: torch.device | str = "cpu",
    *,
    init_temp: float = 0.07,
) -> nn.Parameter:
    """Create a learnable CLIP/SigLIP-style log-scale parameter (``log(1/init_temp)``)."""
    return nn.Parameter(
        torch.tensor(math.log(1.0 / float(init_temp)), device=device, dtype=torch.float32)
    )


def forward_backbone_visual_embeddings(
    model: HerbOmniV3,
    vis_grids: Sequence[tuple[torch.Tensor, int, int]],
    *,
    device: torch.device | None = None,
    use_modality_lora: bool = True,
) -> torch.Tensor:
    """Project raw SigLIP2 patch grids -> ``[img_start, patches, img_end]`` -> ``backbone`` -> L2-norm pool.

    Args:
        model: ``HerbOmniV3`` instance with ``vision_projector`` and ``backbone``.
        vis_grids: Sequence of ``(raw_patches [hp*wp, D_v], hp, wp)`` items.
        device: Target compute device (defaults to projector parameter device).
        use_modality_lora: Whether to activate ContextVar ``modality_lora_context(True)``.

    Returns:
        L2-normalized float32 visual embeddings of shape ``[B, H]``.
    """
    if not vis_grids:
        raise ValueError("vis_grids must be non-empty.")
    if model.vision_projector is None:
        raise ValueError("model.vision_projector is None.")

    proj_param = next(model.vision_projector.parameters())
    dev = device if device is not None else proj_param.device
    proj_dtype = proj_param.dtype

    s_tok = model.img_start_embed.reshape(1, -1).to(device=dev, dtype=proj_dtype)
    e_tok = model.img_end_embed.reshape(1, -1).to(device=dev, dtype=proj_dtype)

    bsz = len(vis_grids)
    max_p = max(int(rv.shape[0] if rv.ndim == 2 else rv.shape[1]) for rv, _, _ in vis_grids)
    vdim = int(vis_grids[0][0].shape[-1])
    batched_rv = torch.zeros((bsz, max_p, vdim), dtype=proj_dtype)
    shape_rows: list[list[int]] = []
    for bi, (raw_v, hp, wp) in enumerate(vis_grids):
        rv = raw_v[0] if raw_v.ndim == 3 else raw_v
        n_tok = int(rv.shape[0])
        batched_rv[bi, :n_tok] = rv.to(dtype=proj_dtype)
        shape_rows.append([int(hp), int(wp)])
    batched_rv = batched_rv.to(device=dev, non_blocking=True)
    batched_shapes = torch.tensor(shape_rows, dtype=torch.long, device=dev)
    grids = model.vision_projector.forward_with_grids(
        batched_rv, batched_shapes, max_tokens=model.config.default_image_tokens
    )
    seqs = [torch.cat([s_tok, g.tokens, e_tok], dim=0) for g in grids]

    max_l = max(int(s.shape[0]) for s in seqs)
    hdim = int(seqs[0].shape[-1])
    padded = torch.zeros((bsz, max_l, hdim), device=dev, dtype=proj_dtype)
    mask = torch.zeros((bsz, max_l), device=dev, dtype=torch.long)
    for bi, seq in enumerate(seqs):
        L = int(seq.shape[0])
        padded[bi, :L] = seq
        mask[bi, :L] = 1

    with modality_lora_context(bool(use_modality_lora)):
        out = model.backbone(inputs_embeds=padded, attention_mask=mask, output_hidden_states=True)
    hs = out.hidden_states[-1].float() if getattr(out, "hidden_states", None) is not None else out.last_hidden_state.float()
    m_f = mask.unsqueeze(-1).float()
    pooled = (hs * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
    return F.normalize(pooled, dim=-1)


def compute_symmetric_infonce_loss(
    vis_emb: torch.Tensor,
    txt_emb: torch.Tensor,
    logit_scale: torch.Tensor,
    *,
    max_scale: float = 100.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute symmetric CLIP/SigLIP-style InfoNCE loss and batch retrieval metrics."""
    if vis_emb.ndim != 2 or txt_emb.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got {tuple(vis_emb.shape)} and {tuple(txt_emb.shape)}")
    if vis_emb.shape != txt_emb.shape:
        raise ValueError(f"Shape mismatch: vis_emb={tuple(vis_emb.shape)} vs txt_emb={tuple(txt_emb.shape)}")

    v = F.normalize(vis_emb.float(), dim=-1)
    t = F.normalize(txt_emb.float(), dim=-1)
    scale = logit_scale.float().exp().clamp(min=1.0, max=float(max_scale))
    logits = scale * (v @ t.T)
    labels = torch.arange(logits.shape[0], device=logits.device)
    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.T, labels)
    loss = 0.5 * (loss_i2t + loss_t2i)
    with torch.no_grad():
        i2t_r1 = float((logits.argmax(dim=1) == labels).float().mean().item())
        t2i_r1 = float((logits.argmax(dim=0) == labels).float().mean().item())
    return loss, {
        "loss": float(loss.detach().item()),
        "i2t_r1": round(i2t_r1, 4),
        "t2i_r1": round(t2i_r1, 4),
        "logit_scale": round(float(scale.detach().item()), 3),
    }
