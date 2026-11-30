"""Universal Hugging Face TypedDecisionModel wrapper.

Wraps any compatible HF AutoModel (UltraBERT, ModernBERT, DeBERTa-v3, RoBERTa, Qwen3,
Llama-3, Gemma-3, etc.) with:
  - Automatic BackboneSpec resolution from Hugging Face config
  - FP32 master weights + BF16 autocast contract (UltraBERT-JEV Sec. 5.3)
  - Prefix-Tree Shared Logical RoPE (FlexAttention w/ automatic 4D SDPA fallback)
  - Exact backbone-pass option slicing for massive menus (150-255 options)
  - Backward-compatible checkpoint saving/loading via `decision_config.json`
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Sequence

from testforge.core.types import TYPE_NOUL, DecisionConfig
from testforge.modeling.registry import BackboneSpec, inspect_hf_model_config
from testforge.modeling.sequence import (
    PackedTreeSequence,
    build_dense_tree_mask_np,
    build_prefix_tree_sequence,
    slice_option_chunks,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from testforge.modeling.heads import (
        AmberMLPHead,
        CosineSpanHead,
        HybridSetAttentionHead,
        LMHeadLogprobReadout,
        NativeJointCosineHead,
        NoulMaskVerbalizerReadout,
        UltrabertMLMPredictionHead,
        _pool_spans,
        load_pretrained_ultrabert_cls_weight,
        load_pretrained_ultrabert_mlm_weights,
    )

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False


def _has_flash_attn() -> bool:
    return bool(
        _HAS_TORCH
        and torch.cuda.is_available()
        and importlib.util.find_spec("flash_attn") is not None
    )


def _has_flex_attn() -> bool:
    if not (_HAS_TORCH and torch.cuda.is_available()):
        return False
    try:
        from transformers.utils import is_torch_flex_attn_available

        return bool(is_torch_flex_attn_available())
    except Exception:
        return False


_FLEX_DYNAMO_CONFIGURED = False


def _configure_flex_dynamo() -> None:
    """Prevent Dynamo recompile_limit fallbacks across train/eval grad_mode switches."""
    global _FLEX_DYNAMO_CONFIGURED
    if _FLEX_DYNAMO_CONFIGURED:
        return
    try:
        import torch._dynamo as _dynamo

        _dynamo.config.cache_size_limit = max(int(getattr(_dynamo.config, "cache_size_limit", 8)), 64)
        _dynamo.config.recompile_limit = max(int(getattr(_dynamo.config, "recompile_limit", 8)), 64)
    except Exception:
        pass
    _FLEX_DYNAMO_CONFIGURED = True


def _make_flex_global_mod(_v: torch.Tensor):
    def _mod(b, _h, q_idx, kv_idx):
        return (_v[b, q_idx] & _v[b, kv_idx]) | ((~_v[b, q_idx]) & (q_idx == kv_idx))

    return _mod


def _make_flex_local_mod(_v: torch.Tensor, _rad: int):
    def _mod(b, _h, q_idx, kv_idx):
        return (
            _v[b, q_idx] & _v[b, kv_idx] & ((q_idx - kv_idx).abs() <= _rad)
        ) | ((~_v[b, q_idx]) & (q_idx == kv_idx))

    return _mod


def _make_flex_logical_local_mod(_v: torch.Tensor, _pos: torch.Tensor, _rad: int):
    def _mod(b, _h, q_idx, kv_idx):
        return (
            _v[b, q_idx] & _v[b, kv_idx] & ((_pos[b, q_idx] - _pos[b, kv_idx]).abs() <= _rad)
        ) | ((~_v[b, q_idx]) & (q_idx == kv_idx))

    return _mod


if _HAS_TORCH:

    class TypedDecisionModel(nn.Module):
        """Unified typed-decision wrapper over any pretrained Hugging Face backbone."""

        def __init__(
            self,
            backbone: nn.Module,
            decision_config: DecisionConfig,
            backbone_spec: BackboneSpec | None = None,
        ):
            super().__init__()
            self.backbone = backbone
            self.decision_config = decision_config
            self.backbone_spec = backbone_spec or inspect_hf_model_config(getattr(backbone, "config", {}))
            self.gradient_checkpointing: bool = False

            hf_cfg = getattr(backbone, "config", None)
            hidden_size = int(getattr(hf_cfg, "hidden_size", 768))
            num_layers = int(getattr(hf_cfg, "num_hidden_layers", 24))

            self.aux_head: HybridSetAttentionHead | None = None
            if decision_config.aux_gold_head and decision_config.head_type != "hybrid_sab":
                raise ValueError(f"aux_gold_head is only supported with head_type='hybrid_sab', got {decision_config.head_type!r}")
            if decision_config.head_type == "hybrid_sab":
                self.head: nn.Module = HybridSetAttentionHead(
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    width=decision_config.head_width,
                    sab_heads=decision_config.sab_heads,
                    sab_ffn=decision_config.sab_ffn,
                    scalar_mix_stride=decision_config.scalar_mix_stride,
                    use_scalar_mix=decision_config.use_scalar_mix,
                    per_type_scalar_mix=decision_config.per_type_scalar_mix,
                )
                if decision_config.aux_gold_head:
                    self.aux_head = HybridSetAttentionHead(
                        hidden_size=hidden_size,
                        num_layers=num_layers,
                        width=decision_config.head_width,
                        sab_heads=decision_config.sab_heads,
                        sab_ffn=decision_config.sab_ffn,
                        scalar_mix_stride=decision_config.scalar_mix_stride,
                        use_scalar_mix=decision_config.use_scalar_mix,
                        per_type_scalar_mix=decision_config.per_type_scalar_mix,
                    )
            elif decision_config.head_type == "cosine":
                self.head = CosineSpanHead(
                    hidden_size=hidden_size,
                    width=decision_config.head_width,
                    use_input_norm=decision_config.use_input_norm,
                    use_listwise_centering=decision_config.use_listwise_centering,
                    num_layers=num_layers,
                    global_layer_indices=decision_config.scalar_mix_layer_indices,
                )
            elif decision_config.head_type == "native_cosine":
                self.head = NativeJointCosineHead(
                    hidden_size=hidden_size,
                    width=decision_config.head_width,
                )
            elif decision_config.head_type == "amber_mlp":
                self.head = AmberMLPHead(
                    hidden_size=hidden_size,
                    width=decision_config.head_width,
                )
            elif decision_config.head_type == "lm_head":
                self.head = LMHeadLogprobReadout()
            else:
                raise ValueError(f"Unknown head_type: {decision_config.head_type}")

            self.mlm_head: UltrabertMLMPredictionHead | None = None
            self.noul_mask_readout: NoulMaskVerbalizerReadout | None = None
            if decision_config.noul_mask_verbalizer:
                pred_dim = int(
                    decision_config.mlm_prediction_head_size
                    or getattr(hf_cfg, "prediction_head_size", None)
                    or hidden_size
                )
                decision_config.mlm_prediction_head_size = pred_dim
                self.mlm_head = UltrabertMLMPredictionHead(
                    hidden_size=hidden_size,
                    prediction_head_size=pred_dim,
                )
                if decision_config.mlm_uses_untied_cls:
                    self.mlm_head.uses_untied_cls = True
                self.noul_mask_readout = NoulMaskVerbalizerReadout(
                    decision_config.noul_true_token_ids,
                    decision_config.noul_false_token_ids,
                    hidden_size=hidden_size,
                )

        @staticmethod
        def _normalize_cls_source(model_id_or_path: str | Path | None) -> str | None:
            raw = str(model_id_or_path or "").strip()
            if not raw:
                return None
            p = Path(raw)
            if p.exists():
                return str(p.resolve())
            return raw

        def _requires_untied_mlm_cls(self) -> bool:
            hf_cfg = getattr(self.backbone, "config", None)
            if bool(self.decision_config.mlm_uses_untied_cls):
                return True
            if self.mlm_head is not None and bool(self.mlm_head.uses_untied_cls):
                return True
            if self.noul_mask_readout is not None and bool(self.noul_mask_readout.has_cls_weights.item()):
                return True
            if getattr(hf_cfg, "tie_word_embeddings", None) is False:
                return True
            return False

        def _restore_mlm_cls_weight(
            self,
            candidate_sources: Sequence[str | Path | None],
            *,
            device: torch.device | None = None,
        ) -> bool:
            if self.mlm_head is None:
                return False
            if self.mlm_head.cls_weight is not None:
                return True
            seen: set[str] = set()
            for cand in candidate_sources:
                raw = str(cand or "").strip()
                if not raw or raw in seen:
                    continue
                seen.add(raw)
                cls_w = load_pretrained_ultrabert_cls_weight(raw, self.mlm_head.hidden_size)
                if cls_w is not None:
                    self.mlm_head.cls_weight = cls_w
                    if device is not None:
                        self.mlm_head.cls_weight = self.mlm_head.cls_weight.to(device=device)
                    self.decision_config.mlm_cls_source = self._normalize_cls_source(raw)
                    self.decision_config.mlm_uses_untied_cls = True
                    return True
            return False

        def attach_mlm_head(
            self,
            model_id_or_path: str | Path | None = None,
            *,
            keep_full_cls_weight: bool = True,
            require_cls_weight: bool = False,
        ) -> bool:
            """
            Attaches an UltraBERT-compatible MLM prediction head and loads weights from a pretrained
            backbone or saved checkpoint. When `keep_full_cls_weight=False` (verify-readout-only mode),
            extracts the compact verbalizer rows and releases the full `[V, H]` vocabulary matrix.
            """
            hf_cfg = getattr(self.backbone, "config", None)
            hidden_size = int(getattr(hf_cfg, "hidden_size", 768))
            pred_dim = int(
                self.decision_config.mlm_prediction_head_size
                or getattr(hf_cfg, "prediction_head_size", None)
                or hidden_size
            )
            if self.mlm_head is None:
                dev = next(self.backbone.parameters()).device
                self.mlm_head = UltrabertMLMPredictionHead(
                    hidden_size=hidden_size,
                    prediction_head_size=pred_dim,
                ).to(device=dev, dtype=torch.float32)
                if self.decision_config.mlm_uses_untied_cls:
                    self.mlm_head.uses_untied_cls = True

            src = model_id_or_path if model_id_or_path is not None else self.decision_config.backbone_id
            src_path = Path(str(src)) if src is not None else None
            loaded = False
            extra_cls_sources: list[str | Path | None] = [src]

            if src_path is not None and src_path.is_dir():
                dc_file = src_path / "decision_config.json"
                if dc_file.is_file():
                    try:
                        src_dc = json.loads(dc_file.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        src_dc = {}
                    if src_dc.get("mlm_cls_source"):
                        extra_cls_sources.append(str(src_dc["mlm_cls_source"]))
                        if not self.decision_config.mlm_cls_source:
                            self.decision_config.mlm_cls_source = str(src_dc["mlm_cls_source"])
                    if src_dc.get("mlm_uses_untied_cls"):
                        self.decision_config.mlm_uses_untied_cls = True
                        self.mlm_head.uses_untied_cls = True
                noul_mlm_path = src_path / "noul_mlm_head.safetensors"
                if noul_mlm_path.is_file():
                    from safetensors.torch import load_file

                    nm_sd = load_file(str(noul_mlm_path))
                    mlm_sub = {k[len("mlm_head.") :]: v.float() for k, v in nm_sd.items() if k.startswith("mlm_head.")}
                    read_sub = {
                        k[len("noul_mask_readout.") :]: v
                        for k, v in nm_sd.items()
                        if k.startswith("noul_mask_readout.")
                    }
                    if mlm_sub:
                        self.mlm_head.load_state_dict(mlm_sub, strict=True)
                        loaded = True
                    if read_sub and self.noul_mask_readout is not None:
                        self.noul_mask_readout.load_state_dict(read_sub, strict=False)
                        if bool(self.noul_mask_readout.has_cls_weights.item()):
                            self.decision_config.mlm_uses_untied_cls = True
                            self.mlm_head.uses_untied_cls = True

            if not loaded:
                loaded = load_pretrained_ultrabert_mlm_weights(src, self.mlm_head, load_cls_weight=True)
                if loaded and self.mlm_head.cls_weight is not None:
                    self.decision_config.mlm_cls_source = self._normalize_cls_source(src)
                    self.decision_config.mlm_uses_untied_cls = True

            extra_cls_sources.extend([self.decision_config.mlm_cls_source, self.decision_config.backbone_id])
            need_cls_now = keep_full_cls_weight or (
                self.noul_mask_readout is not None and not bool(self.noul_mask_readout.has_cls_weights.item())
            )
            if need_cls_now and self.mlm_head.cls_weight is None:
                self._restore_mlm_cls_weight(extra_cls_sources, device=self.mlm_head.linear1.weight.device)

            if (
                self.noul_mask_readout is not None
                and self.mlm_head.cls_weight is not None
                and not bool(self.noul_mask_readout.has_cls_weights.item())
            ):
                self.noul_mask_readout.set_cls_weights(self.mlm_head.cls_weight)

            if not keep_full_cls_weight:
                self.mlm_head.cls_weight = None

            if require_cls_weight and self._requires_untied_mlm_cls() and self.mlm_head.cls_weight is None:
                raise RuntimeError(
                    "Auxiliary state MLM requires the untied pretrained cls.weight projection, "
                    f"which could not be restored from {extra_cls_sources!r}."
                )
            return loaded

        @classmethod
        def from_hf_pretrained(
            cls,
            model_id_or_path: str | Path,
            decision_config: DecisionConfig | None = None,
            *,
            trust_remote_code: bool = True,
            **hf_kwargs: Any,
        ) -> "TypedDecisionModel":
            from transformers import AutoConfig, AutoModel, PretrainedConfig

            path = Path(model_id_or_path)
            hf_cfg_file = path / "config.json"
            raw_model_type = ""
            if hf_cfg_file.is_file():
                try:
                    raw_model_type = str(json.loads(hf_cfg_file.read_text(encoding="utf-8")).get("model_type") or "").strip().lower()
                except json.JSONDecodeError:
                    raw_model_type = ""
            else:
                try:
                    cfg_dict, _ = PretrainedConfig.get_config_dict(
                        model_id_or_path,
                        local_files_only=bool(hf_kwargs.get("local_files_only", False)),
                    )
                    raw_model_type = str(cfg_dict.get("model_type") or "").strip().lower()
                except Exception:
                    raw_model_type = ""

            if raw_model_type == "klm" or not hf_cfg_file.is_file():
                try:
                    import testforge.modeling.klm  # noqa: F401 - register native FLA KLM AutoConfig/AutoModel
                except ImportError:
                    pass
            if raw_model_type == "minimind-o" or not hf_cfg_file.is_file():
                try:
                    import testforge.modeling.minimind_o  # noqa: F401 - register native MiniMind-3o Thinker
                except ImportError:
                    pass

            cfg_file = path / "decision_config.json"
            joint_head_path = path / "joint_head.safetensors"
            joint_cfg_path = path / "joint_head_config.json"
            if decision_config is None and cfg_file.exists():
                decision_config = DecisionConfig.from_dict(json.loads(cfg_file.read_text(encoding="utf-8")))

            cfg_trust = False if raw_model_type == "minimind-o" else trust_remote_code
            cfg_kw: dict[str, Any] = {}
            if "local_files_only" in hf_kwargs:
                cfg_kw["local_files_only"] = hf_kwargs["local_files_only"]
            hf_cfg = AutoConfig.from_pretrained(model_id_or_path, trust_remote_code=cfg_trust, **cfg_kw)
            bidir_override = hf_kwargs.pop("use_bidirectional_attention", None)
            if bidir_override is not None:
                hf_cfg.use_bidirectional_attention = bool(bidir_override)
            spec = inspect_hf_model_config(hf_cfg)
            if decision_config is None and joint_head_path.exists():
                jh_cfg = json.loads(joint_cfg_path.read_text(encoding="utf-8")) if joint_cfg_path.exists() else {}
                jh_kind = str(jh_cfg.get("kind", "cosine"))
                if jh_kind == "hybrid_sab":
                    decision_config = DecisionConfig(
                        backbone_id=str(model_id_or_path),
                        model_type=spec.model_type,
                        sequence=spec.default_sequence_mode,
                        head_type="hybrid_sab",
                        head_width=int(jh_cfg.get("width", 384)),
                        sab_heads=int(jh_cfg.get("sab_heads", 6)),
                        sab_ffn=int(jh_cfg.get("sab_ffn", 768)),
                        scalar_mix_stride=int(jh_cfg.get("scalar_mix_stride", spec.recommended_scalar_mix_stride)),
                        use_scalar_mix=bool(jh_cfg.get("use_scalar_mix", True)),
                        per_type_scalar_mix=bool(jh_cfg.get("per_type_scalar_mix", False)),
                        allow_state_to_single_q=False,
                        max_seq_len=min(4096, spec.native_max_context),
                        pad_multiple=64,
                    )
                else:
                    decision_config = DecisionConfig(
                        backbone_id=str(model_id_or_path),
                        model_type=spec.model_type,
                        sequence="tree",
                        head_type="native_cosine",
                        head_width=int(jh_cfg.get("width", 512)),
                        scalar_mix_stride=spec.recommended_scalar_mix_stride,
                        allow_state_to_single_q=False,
                        max_seq_len=min(4096, spec.native_max_context),
                        pad_multiple=64,
                    )
            elif decision_config is None:
                decision_config = DecisionConfig(
                    backbone_id=str(model_id_or_path),
                    model_type=spec.model_type,
                    sequence=spec.default_sequence_mode,
                    head_type=spec.default_head_type,
                    scalar_mix_stride=spec.recommended_scalar_mix_stride,
                    max_seq_len=min(4096, spec.native_max_context),
                )

            # Enforce FP32 master weight loading for UltraBERT and sensitive encoders
            if spec.require_fp32_master_weights:
                hf_kwargs.setdefault("torch_dtype", torch.float32)
            # Use FlashAttention-2 (or FlexAttention) for flat sequential UltraBERT when available; keep 4D SDPA for tree isolation
            if spec.model_type == "ultrabert":
                if decision_config.sequence == "shared_flat":
                    default_impl = "flex_attention" if _has_flex_attn() else "sdpa"
                elif decision_config.sequence == "sequential" and _has_flash_attn():
                    default_impl = "flash_attention_2"
                elif decision_config.sequence == "sequential" and _has_flex_attn():
                    default_impl = "flex_attention"
                else:
                    default_impl = "sdpa"
                hf_kwargs.setdefault("attn_implementation", default_impl)
            elif spec.model_type == "klm":
                # Keep native KLM FP32 master weights, FLA cache=None mode, and optional context extension
                hf_cfg.auto_map = {}
                hf_cfg.use_cache = False
                hf_cfg.max_position_embeddings = max(
                    int(getattr(hf_cfg, "max_position_embeddings", 2048)),
                    int(decision_config.max_seq_len),
                )
                hf_kwargs.setdefault(
                    "attn_implementation",
                    "flash_attention_2" if _has_flash_attn() else "sdpa",
                )
            elif spec.model_type == "minimind-o" or getattr(hf_cfg, "model_type", "") == "minimind-o":
                hf_cfg.auto_map = {}
                hf_kwargs["attn_implementation"] = "sdpa"
                hf_kwargs["torch_dtype"] = torch.float32
                trust_remote_code = False
            elif spec.model_type == "qwen3_bidirectional":
                hf_cfg.use_cache = False
                hf_kwargs.setdefault("attn_implementation", "sdpa")
            elif spec.attention_backend == "sdpa_4d":
                hf_kwargs.setdefault("attn_implementation", "sdpa")

            backbone = AutoModel.from_pretrained(
                model_id_or_path, config=hf_cfg, trust_remote_code=trust_remote_code, **hf_kwargs
            )
            model = cls(backbone=backbone, decision_config=decision_config, backbone_spec=spec)

            head_path = path / "decision_head.pt"
            if head_path.exists():
                model.head.load_state_dict(torch.load(head_path, map_location="cpu"))
            elif isinstance(model.head, (NativeJointCosineHead, HybridSetAttentionHead)) and joint_head_path.exists():
                from safetensors.torch import load_file

                jh_kind = (
                    str(json.loads(joint_cfg_path.read_text(encoding="utf-8")).get("kind", "cosine"))
                    if joint_cfg_path.exists()
                    else "cosine"
                )
                expected_kind = "cosine" if isinstance(model.head, NativeJointCosineHead) else "hybrid_sab"
                if jh_kind == expected_kind:
                    jh_sd = load_file(str(joint_head_path))
                    if isinstance(model.head, HybridSetAttentionHead) and model.head.per_type_scalar_mix:
                        if "scalar_mix.layer_logits" in jh_sd and jh_sd["scalar_mix.layer_logits"].ndim == 1:
                            jh_sd["scalar_mix.layer_logits"] = (
                                jh_sd["scalar_mix.layer_logits"].unsqueeze(0).expand(3, -1).clone()
                            )
                        if "scalar_mix.gamma" in jh_sd and jh_sd["scalar_mix.gamma"].shape == (1,):
                            jh_sd["scalar_mix.gamma"] = jh_sd["scalar_mix.gamma"].expand(3).clone()
                    model.head.load_state_dict(jh_sd, strict=True)
                    if model.aux_head is not None:
                        model.aux_head.load_state_dict({k: v.clone() for k, v in jh_sd.items()}, strict=True)

            if model.decision_config.noul_mask_verbalizer and model.mlm_head is not None and model.noul_mask_readout is not None:
                noul_mlm_path = path / "noul_mlm_head.safetensors"
                if noul_mlm_path.exists():
                    from safetensors.torch import load_file

                    nm_sd = load_file(str(noul_mlm_path))
                    mlm_sub = {k[len("mlm_head.") :]: v.float() for k, v in nm_sd.items() if k.startswith("mlm_head.")}
                    read_sub = {
                        k[len("noul_mask_readout.") :]: v
                        for k, v in nm_sd.items()
                        if k.startswith("noul_mask_readout.")
                    }
                    if mlm_sub:
                        model.mlm_head.load_state_dict(mlm_sub, strict=True)
                    if read_sub:
                        model.noul_mask_readout.load_state_dict(read_sub, strict=False)
                        if bool(model.noul_mask_readout.has_cls_weights.item()):
                            model.mlm_head.uses_untied_cls = True
                            model.decision_config.mlm_uses_untied_cls = True
                else:
                    if load_pretrained_ultrabert_mlm_weights(model_id_or_path, model.mlm_head):
                        if model.mlm_head.cls_weight is not None:
                            model.noul_mask_readout.set_cls_weights(model.mlm_head.cls_weight)
                            model.decision_config.mlm_cls_source = model._normalize_cls_source(model_id_or_path)
                            model.decision_config.mlm_uses_untied_cls = True
            return model

        def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
            """Enables or disables activation checkpointing across backbone layers during training."""
            self.gradient_checkpointing = bool(enabled)
            if getattr(getattr(self.backbone, "config", None), "model_type", "") != "ultrabert":
                if self.gradient_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
                    self.backbone.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                elif not self.gradient_checkpointing and hasattr(self.backbone, "gradient_checkpointing_disable"):
                    self.backbone.gradient_checkpointing_disable()

        def prepare_for_serving(
            self,
            *,
            quantize: str | None = "none",
            compile_layers: bool = False,
            **kwargs: Any,
        ) -> dict[str, Any]:
            """Applies serving precision / FP8 quantization and optional layer compilation."""
            from testforge.modeling.quantization import prepare_for_serving as _prepare_for_serving

            return _prepare_for_serving(
                self,
                quantize=quantize,
                compile_layers=compile_layers,
                **kwargs,
            )

        def save_pretrained(self, save_dir: str | Path) -> None:
            out = Path(save_dir)
            out.mkdir(parents=True, exist_ok=True)
            if hasattr(self.backbone, "save_pretrained"):
                if getattr(getattr(self.backbone, "config", None), "model_type", "") == "minimind-o":
                    self.backbone.config.auto_map = {}
                self.backbone.save_pretrained(out)
            torch.save(self.head.state_dict(), out / "decision_head.pt")
            if isinstance(self.head, NativeJointCosineHead):
                from safetensors.torch import save_file

                head_sd = {k: v.detach().cpu().contiguous() for k, v in self.head.state_dict().items()}
                save_file(head_sd, str(out / "joint_head.safetensors"))
                jh_cfg = {
                    "kind": "cosine",
                    "hidden_size": self.head.hidden_size,
                    "width": self.head.width,
                    "scale": round(float(self.head.logit_scale.detach().exp().item()), 6),
                }
                (out / "joint_head_config.json").write_text(json.dumps(jh_cfg, indent=2), encoding="utf-8")
            elif isinstance(self.head, HybridSetAttentionHead):
                from safetensors.torch import save_file

                head_sd = {
                    k: v.detach().cpu().to(torch.float32).contiguous()
                    for k, v in self.head.state_dict().items()
                }
                save_file(head_sd, str(out / "joint_head.safetensors"))
                jh_cfg = {
                    "kind": "hybrid_sab",
                    "hidden_size": int(self.head.hidden_size),
                    "num_layers": (
                        int(self.head.scalar_mix.num_layers)
                        if self.head.scalar_mix is not None
                        else int(getattr(getattr(self.backbone, "config", None), "num_hidden_layers", 24))
                    ),
                    "width": int(self.head.width),
                    "sab_heads": int(self.head.sab.num_heads),
                    "sab_ffn": int(self.head.sab.ffn_in.out_features),
                    "scalar_mix_stride": int(self.decision_config.scalar_mix_stride),
                    "use_scalar_mix": bool(self.head.use_scalar_mix),
                    "per_type_scalar_mix": bool(self.head.per_type_scalar_mix),
                }
                (out / "joint_head_config.json").write_text(json.dumps(jh_cfg, indent=2), encoding="utf-8")
            if (
                self.decision_config.noul_mask_verbalizer
                and self.mlm_head is not None
                and self.noul_mask_readout is not None
            ):
                from safetensors.torch import save_file

                nm_sd: dict[str, torch.Tensor] = {}
                for k, v in self.mlm_head.state_dict().items():
                    nm_sd[f"mlm_head.{k}"] = v.detach().cpu().to(torch.float32).contiguous()
                for k, v in self.noul_mask_readout.state_dict().items():
                    nm_sd[f"noul_mask_readout.{k}"] = (
                        v.detach().cpu().to(torch.float32).contiguous()
                        if v.is_floating_point()
                        else v.detach().cpu().contiguous()
                    )
                save_file(nm_sd, str(out / "noul_mlm_head.safetensors"))
            saved_cfg = self.decision_config.to_dict()
            saved_cfg["aux_gold_head"] = False
            uses_untied = bool(self._requires_untied_mlm_cls())
            self.decision_config.mlm_uses_untied_cls = uses_untied
            saved_cfg["mlm_uses_untied_cls"] = uses_untied
            saved_cfg["mlm_cls_source"] = self.decision_config.mlm_cls_source
            (out / "decision_config.json").write_text(
                json.dumps(saved_cfg, indent=2), encoding="utf-8"
            )

        def _forward_backbone_tree(
            self,
            input_ids: torch.Tensor,          # [B, L] long
            pos_ids: torch.Tensor,            # [B, L] long
            global_bool_mask: torch.Tensor | None = None,   # [B, L, L] bool
            local_bool_mask: torch.Tensor | None = None,  # [B, L, L] bool
            *,
            flat_attention_mask: torch.Tensor | None = None,  # [B, L] long/bool
            use_bf16_autocast: bool = True,
            q_types: torch.Tensor | None = None,  # [B] long when mixing per-type
            return_raw_map: bool = False,
        ) -> torch.Tensor | tuple[dict[int, torch.Tensor] | tuple[torch.Tensor, ...] | None, torch.Tensor | None]:
            """
            Runs a batch `[B, L]` through any supported HF backbone under FP32 master weights
            + optional BF16 CUDA autocast, supporting O(L) FlashAttention-2 in flat mode and
            exact Prefix-Tree global + local window masks in tree/SDPA mode. Returns FP32 `[B, L, H]`.
            """
            _, L = input_ids.shape
            device = input_ids.device
            scalar_mix = getattr(self.head, "scalar_mix", None)
            need_all_layers = scalar_mix is not None
            wanted_layers = set(scalar_mix.selected_indices) if scalar_mix is not None else set()
            autocast_enabled = use_bf16_autocast and device.type == "cuda"

            b_cfg = getattr(self.backbone, "config", None)
            is_native_ultrabert = (
                getattr(b_cfg, "model_type", "") == "ultrabert"
                and hasattr(self.backbone, "embed_tokens")
                and hasattr(self.backbone, "layers")
                and hasattr(self.backbone, "rotary_emb")
                and hasattr(self.backbone, "norm")
            )
            is_native_klm = getattr(b_cfg, "model_type", "") == "klm"
            attn_impl_name = str(getattr(b_cfg, "_attn_implementation", ""))
            use_logical_local = self.decision_config.sequence == "shared_flat"
            use_fa2_flat = (
                is_native_ultrabert
                and flat_attention_mask is not None
                and attn_impl_name == "flash_attention_2"
                and not use_logical_local
            )
            use_flex_flat = (
                is_native_ultrabert
                and flat_attention_mask is not None
                and attn_impl_name == "flex_attention"
            )
            use_generic_2d_flat = (
                (not is_native_ultrabert)
                and (not is_native_klm)
                and (global_bool_mask is None)
                and (flat_attention_mask is not None)
                and (not use_logical_local)
            )

            g_safe: torch.Tensor | None = None
            l_safe: torch.Tensor | None = None
            if not use_fa2_flat and not use_flex_flat and not is_native_klm and not use_generic_2d_flat:
                if global_bool_mask is None:
                    assert flat_attention_mask is not None, "Expected either global_bool_mask or flat_attention_mask"
                    valid = flat_attention_mask.bool()
                    global_bool_mask = valid.unsqueeze(2) & valid.unsqueeze(1)
                    if local_bool_mask is None and self.backbone_spec.local_window_radius is not None:
                        r = int(self.backbone_spec.local_window_radius)
                        if use_logical_local:
                            local_bool_mask = global_bool_mask & ((pos_ids.unsqueeze(2) - pos_ids.unsqueeze(1)).abs() <= r)
                        else:
                            idx = torch.arange(L, device=device)
                            local_bool_mask = global_bool_mask & ((idx.unsqueeze(1) - idx.unsqueeze(0)).abs() <= r).unsqueeze(0)
                # Guarantee every PAD row has at least a self-loop so SDPA softmax never sees all -inf
                eye = torch.eye(L, dtype=torch.bool, device=device).unsqueeze(0)
                g_safe = global_bool_mask | ((~global_bool_mask.any(dim=-1, keepdim=True)) & eye)
                if local_bool_mask is not None:
                    l_safe = local_bool_mask | ((~local_bool_mask.any(dim=-1, keepdim=True)) & eye)
                else:
                    l_safe = g_safe

            backbone_frozen = not any(p.requires_grad for p in self.backbone.parameters())
            bb_grad_ctx = torch.no_grad() if backbone_frozen else contextlib.nullcontext()
            raw_hidden_map: tuple[torch.Tensor, ...] | dict[int, torch.Tensor] | None = None
            raw_hidden_last: torch.Tensor | None = None

            with bb_grad_ctx:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                    if use_fa2_flat or use_flex_flat:
                        hidden_states = self.backbone.embed_tokens(input_ids)
                        is_moduledict_rope = isinstance(self.backbone.rotary_emb, nn.ModuleDict)
                        if is_moduledict_rope:
                            windows = list(getattr(b_cfg, "attention_windows", []))
                            rope_thetas = list(getattr(b_cfg, "rope_theta", []))
                            pos_embs = {}
                            for base in set(rope_thetas):
                                key = str(base).replace(".", "_")
                                if key not in self.backbone.rotary_emb:
                                    key = str(float(base)).replace(".", "_")
                                cos, sin = self.backbone.rotary_emb[key](hidden_states, pos_ids)
                                if autocast_enabled:
                                    cos = cos.to(torch.bfloat16)
                                    sin = sin.to(torch.bfloat16)
                                pos_embs[base] = (cos, sin)
                        else:
                            layer_types = list(getattr(b_cfg, "layer_types", []))
                            sliding_w = int(getattr(b_cfg, "sliding_window", 128) or 128)
                            windows = [sliding_w if lt == "sliding_attention" else None for lt in layer_types]
                            pos_embs_lt = {}
                            for lt in set(layer_types):
                                cos, sin = self.backbone.rotary_emb(hidden_states, pos_ids, lt)
                                if autocast_enabled:
                                    cos = cos.to(torch.bfloat16)
                                    sin = sin.to(torch.bfloat16)
                                pos_embs_lt[lt] = (cos, sin)

                        flex_masks: dict[int | None, Any] = {}
                        if use_flex_flat:
                            from torch.nn.attention.flex_attention import create_block_mask

                            _configure_flex_dynamo()
                            assert flat_attention_mask is not None
                            valid = flat_attention_mask.bool()
                            B = int(input_ids.shape[0])

                            for w in set(windows) | {None}:
                                if w is None:
                                    flex_masks[None] = create_block_mask(
                                        _make_flex_global_mod(valid),
                                        B=B,
                                        H=None,
                                        Q_LEN=L,
                                        KV_LEN=L,
                                        device=device,
                                    )
                                else:
                                    mask_mod_fn = (
                                        _make_flex_logical_local_mod(valid, pos_ids, int(w))
                                        if use_logical_local
                                        else _make_flex_local_mod(valid, int(w))
                                    )
                                    flex_masks[w] = create_block_mask(
                                        mask_mod_fn,
                                        B=B,
                                        H=None,
                                        Q_LEN=L,
                                        KV_LEN=L,
                                        device=device,
                                    )

                        selected_hidden: dict[int, torch.Tensor] = {}
                        n_layers = int(getattr(b_cfg, "num_hidden_layers", len(self.backbone.layers)))
                        for i, decoder_layer in enumerate(self.backbone.layers[:n_layers]):
                            win = windows[i] if i < len(windows) else None
                            layer_kwargs: dict[str, Any] = {
                                "attention_mask": flex_masks[win] if use_flex_flat else flat_attention_mask,
                                "position_ids": pos_ids,
                            }
                            if is_moduledict_rope:
                                if i < len(rope_thetas) and rope_thetas[i] in pos_embs:
                                    layer_kwargs["position_embeddings"] = pos_embs[rope_thetas[i]]
                            elif i < len(layer_types):
                                layer_kwargs["position_embeddings"] = pos_embs_lt[layer_types[i]]
                            if is_moduledict_rope and win is not None:
                                layer_kwargs["sliding_window"] = (int(win) + 1) if use_fa2_flat else win
                            if self.training and self.gradient_checkpointing and not backbone_frozen:
                                from torch.utils.checkpoint import checkpoint as _ckpt

                                hidden_states = _ckpt(
                                    lambda h, _dl=decoder_layer, _kw=layer_kwargs: _dl(h, **_kw),
                                    hidden_states,
                                    use_reentrant=False,
                                )
                            else:
                                hidden_states = decoder_layer(hidden_states, **layer_kwargs)
                            if need_all_layers and i in wanted_layers:
                                selected_hidden[i] = hidden_states

                        hidden_states = self.backbone.norm(hidden_states)
                        if need_all_layers and selected_hidden:
                            if (n_layers - 1) in wanted_layers:
                                selected_hidden[n_layers - 1] = hidden_states
                            raw_hidden_map = {
                                idx: (h.detach() if backbone_frozen else h)
                                for idx, h in selected_hidden.items()
                            }
                        else:
                            raw_hidden_last = hidden_states.detach() if backbone_frozen else hidden_states
                    elif is_native_ultrabert:
                        assert g_safe is not None and l_safe is not None
                        hidden_states = self.backbone.embed_tokens(input_ids)
                        min_val = torch.finfo(hidden_states.dtype).min
                        g_add = torch.where(g_safe, 0.0, min_val).to(hidden_states.dtype).unsqueeze(1)
                        l_add = torch.where(l_safe, 0.0, min_val).to(hidden_states.dtype).unsqueeze(1)
                        mask_by_win = {None: g_add}
                        is_moduledict_rope = isinstance(self.backbone.rotary_emb, nn.ModuleDict)
                        if is_moduledict_rope:
                            windows = list(getattr(b_cfg, "attention_windows", []))
                            rope_thetas = list(getattr(b_cfg, "rope_theta", []))
                            pos_embs = {}
                            for base in set(rope_thetas):
                                key = str(base).replace(".", "_")
                                if key not in self.backbone.rotary_emb:
                                    key = str(float(base)).replace(".", "_")
                                pos_embs[base] = self.backbone.rotary_emb[key](hidden_states, pos_ids)
                        else:
                            layer_types = list(getattr(b_cfg, "layer_types", []))
                            sliding_w = int(getattr(b_cfg, "sliding_window", 128) or 128)
                            windows = [sliding_w if lt == "sliding_attention" else None for lt in layer_types]
                            pos_embs_lt = {
                                lt: self.backbone.rotary_emb(hidden_states, pos_ids, lt)
                                for lt in set(layer_types)
                            }
                        for w in set(windows):
                            if w is not None:
                                mask_by_win[w] = l_add

                        selected_hidden = {}
                        n_layers = int(getattr(b_cfg, "num_hidden_layers", len(self.backbone.layers)))
                        for i, decoder_layer in enumerate(self.backbone.layers[:n_layers]):
                            win = windows[i] if i < len(windows) else None
                            layer_mask = mask_by_win.get(win, l_add if win is not None else g_add)
                            layer_kwargs = {
                                "attention_mask": layer_mask,
                                "position_ids": pos_ids,
                            }
                            if is_moduledict_rope:
                                if i < len(rope_thetas) and rope_thetas[i] in pos_embs:
                                    layer_kwargs["position_embeddings"] = pos_embs[rope_thetas[i]]
                            elif i < len(layer_types):
                                layer_kwargs["position_embeddings"] = pos_embs_lt[layer_types[i]]
                            if is_moduledict_rope and win is not None:
                                layer_kwargs["sliding_window"] = win
                            if self.training and self.gradient_checkpointing and not backbone_frozen:
                                from torch.utils.checkpoint import checkpoint as _ckpt

                                hidden_states = _ckpt(
                                    lambda h, _dl=decoder_layer, _kw=layer_kwargs: _dl(h, **_kw),
                                    hidden_states,
                                    use_reentrant=False,
                                )
                            else:
                                hidden_states = decoder_layer(hidden_states, **layer_kwargs)
                            if need_all_layers and i in wanted_layers:
                                selected_hidden[i] = hidden_states

                        hidden_states = self.backbone.norm(hidden_states)
                        if need_all_layers and selected_hidden:
                            if (n_layers - 1) in wanted_layers:
                                selected_hidden[n_layers - 1] = hidden_states
                            raw_hidden_map = {
                                idx: (h.detach() if backbone_frozen else h)
                                for idx, h in selected_hidden.items()
                            }
                        else:
                            raw_hidden_last = hidden_states.detach() if backbone_frozen else hidden_states
                    elif is_native_klm:
                        attn_2d = flat_attention_mask
                        if attn_2d is None:
                            pad_id = int(getattr(b_cfg, "pad_token_id", 0) or 0)
                            attn_2d = (input_ids != pad_id).long()
                        outputs = self.backbone(
                            input_ids=input_ids,
                            attention_mask=attn_2d,
                            use_cache=False,
                            output_hidden_states=False,
                            return_dict=True,
                        )
                        hs = outputs.last_hidden_state
                        raw_hidden_last = hs.detach() if backbone_frozen else hs
                    else:
                        # Generic HF AutoModel fallback
                        if use_generic_2d_flat:
                            assert flat_attention_mask is not None
                            generic_mask: torch.Tensor = flat_attention_mask.long()
                        else:
                            assert g_safe is not None
                            if attn_impl_name == "eager":
                                generic_mask = torch.where(
                                    g_safe, 0.0, torch.finfo(torch.float32).min
                                ).unsqueeze(1)
                            else:
                                generic_mask = g_safe.unsqueeze(1)
                        is_qwen3_bidir = self.backbone_spec.model_type == "qwen3_bidirectional"
                        extra_kw: dict[str, Any] = {"use_cache": False} if is_qwen3_bidir else {}
                        outputs = self.backbone(
                            input_ids=input_ids,
                            position_ids=pos_ids,
                            attention_mask=generic_mask,
                            output_hidden_states=(need_all_layers or is_qwen3_bidir),
                            return_dict=True,
                            **extra_kw,
                        )
                        if need_all_layers and outputs.hidden_states is not None:
                            raw_hidden_map = tuple(
                                h.detach() if backbone_frozen else h for h in outputs.hidden_states
                            )
                        else:
                            hs = (
                                outputs.hidden_states[-1]
                                if (is_qwen3_bidir and outputs.hidden_states is not None)
                                else outputs.last_hidden_state
                            )
                            raw_hidden_last = hs.detach() if backbone_frozen else hs

            if return_raw_map:
                return raw_hidden_map, raw_hidden_last
            # Keep head.scalar_mix outside `no_grad()` so head mix weights still train on frozen backbones!
            if raw_hidden_map is not None:
                assert scalar_mix is not None
                return scalar_mix(raw_hidden_map, q_types=q_types).float()
            assert raw_hidden_last is not None
            return raw_hidden_last.float()

        def forward(
            self,
            batch: dict[str, torch.Tensor],
            *,
            use_bf16_autocast: bool = True,
            span_pool_mode: str = "auto",
            return_mlm_loss: bool = False,
        ) -> torch.Tensor | tuple[Any, torch.Tensor]:
            """Standard nn.Module forward entry point (required for DistributedDataParallel)."""
            out = self.forward_tree_batch(
                batch,
                use_bf16_autocast=use_bf16_autocast,
                span_pool_mode=span_pool_mode,
            )
            if return_mlm_loss:
                mlm_loss = self.compute_state_mlm_loss(
                    batch["mlm_input_ids"],
                    batch["mlm_attention_mask"],
                    batch["mlm_labels"],
                    use_bf16_autocast=use_bf16_autocast,
                )
                return out, mlm_loss
            return out

        def compute_state_mlm_loss(
            self,
            mlm_input_ids: torch.Tensor,       # [B, L_s] long
            mlm_attention_mask: torch.Tensor,  # [B, L_s] long
            mlm_labels: torch.Tensor,          # [B, L_s] long (-100 = ignored)
            *,
            use_bf16_autocast: bool = True,
        ) -> torch.Tensor:
            """
            Training-only state MLM auxiliary loss using UltraBERT's pretrained
            `head.linear1/linear2` + untied `cls.weight` (or tied `embed_tokens.weight`
            strictly for tied-embedding backbones). Never silently falls back to input
            embeddings when an untied `cls.weight` projection is required but unavailable.
            """
            assert self.mlm_head is not None, "mlm_head must be attached to compute state MLM loss"
            device = mlm_input_ids.device
            if self.mlm_head.cls_weight is None and self._requires_untied_mlm_cls():
                restored = self._restore_mlm_cls_weight(
                    [self.decision_config.mlm_cls_source, self.decision_config.backbone_id],
                    device=device,
                )
                if not restored or self.mlm_head.cls_weight is None:
                    raise RuntimeError(
                        "Auxiliary state MLM requires the untied pretrained cls.weight projection, "
                        "which is omitted from saved checkpoints and could not be restored from "
                        f"mlm_cls_source={self.decision_config.mlm_cls_source!r} or "
                        f"backbone_id={self.decision_config.backbone_id!r}. "
                        "Call attach_mlm_head(<pretrained_source>) with the original pretrained "
                        "backbone before resuming auxiliary MLM training."
                    )
            seq_len = int(mlm_input_ids.size(1))
            pos_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(mlm_input_ids.size(0), -1)
            raw_map, raw_last = self._forward_backbone_tree(
                mlm_input_ids,
                pos_ids,
                flat_attention_mask=mlm_attention_mask,
                use_bf16_autocast=use_bf16_autocast,
                return_raw_map=True,
            )
            last_h = self._extract_last_hidden(raw_map, raw_last)  # [B, L_s, H]
            mask_bool = mlm_labels != -100
            if not bool(mask_bool.any().item()):
                dummy = self.mlm_head(last_h[:, :1, :].float())
                return dummy.sum() * 0.0
            masked_h = last_h[mask_bool].float()                   # [N_m, H]
            masked_y = mlm_labels[mask_bool].long()                # [N_m]
            pred_h = self.mlm_head(masked_h)                       # [N_m, H]
            proj_w = (
                self.mlm_head.cls_weight.detach().to(device=pred_h.device, dtype=torch.float32)
                if self.mlm_head.cls_weight is not None
                else self.backbone.get_input_embeddings().weight.detach().to(device=pred_h.device, dtype=torch.float32)
            )
            vocab_logits = F.linear(pred_h, proj_w)                # [N_m, V]
            return F.cross_entropy(vocab_logits, masked_y, reduction="mean")

        def _extract_last_hidden(
            self,
            raw_hidden_map: dict[int, torch.Tensor] | tuple[torch.Tensor, ...] | None,
            raw_hidden_last: torch.Tensor | None,
        ) -> torch.Tensor:
            if raw_hidden_last is not None:
                return raw_hidden_last
            assert raw_hidden_map is not None
            if isinstance(raw_hidden_map, dict):
                return raw_hidden_map[max(raw_hidden_map.keys())]
            return raw_hidden_map[-1]

        def _mix_hidden_for_head(
            self,
            head: nn.Module,
            raw_hidden_map: dict[int, torch.Tensor] | tuple[torch.Tensor, ...] | None,
            raw_hidden_last: torch.Tensor | None,
            batch: dict[str, torch.Tensor],
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            scalar_mix = getattr(head, "scalar_mix", None)
            q_seq = batch["q_seq_index"].long() if "q_seq_index" in batch else None
            if raw_hidden_map is None or scalar_mix is None:
                assert raw_hidden_last is not None
                hidden = raw_hidden_last.float()
                h_q = hidden[q_seq] if q_seq is not None else hidden
                return hidden, h_q, q_seq
            if not getattr(scalar_mix, "per_type", False):
                hidden = scalar_mix(raw_hidden_map).float()
                h_q = hidden[q_seq] if q_seq is not None else hidden
                return hidden, h_q, q_seq

            q_types = batch["q_types"].long()
            bsz = int(batch["input_ids"].size(0))
            q_total = int(q_types.size(0))
            if q_seq is None or q_total == bsz:
                if q_seq is None:
                    seq_t = q_types
                else:
                    seq_t = torch.empty(bsz, dtype=q_types.dtype, device=q_types.device)
                    seq_t[q_seq] = q_types
                hidden = scalar_mix(raw_hidden_map, q_types=seq_t).float()
                h_q = hidden[q_seq] if q_seq is not None else hidden
                return hidden, h_q, q_seq

            unique_types = [int(t) for t in torch.unique(q_types).tolist()]
            if len(unique_types) == 1:
                seq_t = torch.full((bsz,), unique_types[0], dtype=torch.long, device=q_types.device)
                hidden = scalar_mix(raw_hidden_map, q_types=seq_t).float()
                return hidden, hidden[q_seq], q_seq

            assert q_seq is not None
            first_h = scalar_mix(
                raw_hidden_map, q_types=torch.full((bsz,), unique_types[0], dtype=torch.long, device=q_types.device)
            ).float()
            _, seq_len, hidden_dim = first_h.shape
            h_q = first_h.new_empty((q_total, seq_len, hidden_dim))
            m0 = q_types == unique_types[0]
            h_q[m0] = first_h[q_seq[m0]]
            for ut in unique_types[1:]:
                h_t = scalar_mix(
                    raw_hidden_map, q_types=torch.full((bsz,), ut, dtype=torch.long, device=q_types.device)
                ).float()
                mt = q_types == ut
                h_q[mt] = h_t[q_seq[mt]]
            return h_q, h_q, None

        def _score_with_head(
            self,
            head: nn.Module,
            hidden: torch.Tensor,
            h_q: torch.Tensor,
            q_seq: torch.Tensor | None,
            batch: dict[str, torch.Tensor],
            *,
            span_pool_mode: str,
        ) -> torch.Tensor:
            q_mask = batch["q_token_mask"].bool()          # [Q_total, L]
            opt_masks = batch["opt_token_masks"].bool()    # [Q_total, K, L]
            opt_valid = batch["opt_valid"].bool()          # [Q_total, K]
            _, _, H = h_q.shape

            if isinstance(head, HybridSetAttentionHead):
                scale = 1.0 / math.sqrt(H)
                q_scores = torch.matmul(h_q, head.span_pool.q_query.float()) * scale  # [Q_total, L]
                q_has = q_mask.any(dim=-1, keepdim=True)
                q_scores = q_scores.masked_fill(~q_mask & q_has, -1e9)
                q_attn = F.softmax(q_scores, dim=-1) * q_mask.float()
                q_vecs = torch.bmm(q_attn.unsqueeze(1), h_q).squeeze(1)

                o_scores = torch.matmul(h_q, head.span_pool.o_query.float()) * scale  # [Q_total, L]
                o_scores_bk = o_scores.unsqueeze(1).expand(-1, opt_masks.size(1), -1)         # [Q_total, K, L]
                o_has = opt_masks.any(dim=-1, keepdim=True)
                o_scores_bk = o_scores_bk.masked_fill(~opt_masks & o_has, -1e9)
                o_attn = F.softmax(o_scores_bk, dim=-1) * opt_masks.float()
                o_vecs = torch.bmm(o_attn, h_q)                                               # [Q_total, K, H]
            else:
                qm = q_mask.float().unsqueeze(-1)
                if "q_spans" in batch and "opt_spans" in batch:
                    q_seq_resolved = (
                        q_seq if q_seq is not None else torch.arange(hidden.size(0), device=hidden.device)
                    )
                    all_spans = torch.cat([batch["q_spans"].unsqueeze(1), batch["opt_spans"]], dim=1)
                    pooled = _pool_spans(hidden, all_spans, mode=span_pool_mode, seq_indices=q_seq_resolved)
                    q_vecs = pooled[:, 0, :]
                    o_vecs = pooled[:, 1:, :] * opt_valid.unsqueeze(-1).float()
                else:
                    q_vecs = (h_q * qm).sum(dim=1) / qm.sum(dim=1).clamp_min(1.0)
                    om = opt_masks.float()
                    o_vecs = torch.bmm(om, h_q) / om.sum(dim=-1, keepdim=True).clamp_min(1.0)

            if isinstance(head, AmberMLPHead):
                q_seq_resolved = (
                    q_seq if q_seq is not None else torch.arange(hidden.size(0), device=hidden.device)
                )
                cls_vecs = hidden[q_seq_resolved, 0, :]
                opt_starts = batch["opt_spans"][..., 0].long().clamp(0, hidden.size(1) - 1)
                marker_vecs = (
                    hidden[q_seq_resolved.unsqueeze(-1).expand_as(opt_starts), opt_starts]
                    * opt_valid.unsqueeze(-1).float()
                )
                return head.score_pooled(
                    q_vecs,
                    o_vecs,
                    opt_valid,
                    batch["q_types"].long(),
                    batch["q_num_opts"].long(),
                    cls_vecs=cls_vecs,
                    opt_marker_vecs=marker_vecs,
                )
            return head.score_pooled(
                q_vecs,
                o_vecs,
                opt_valid,
                batch["q_types"].long(),
                batch["q_num_opts"].long(),
            )

        def forward_tree_batch(
            self,
            batch: dict[str, torch.Tensor],
            *,
            use_bf16_autocast: bool = True,
            span_pool_mode: str = "auto",
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            """
            End-to-end differentiable forward pass for a padded batch of single-question Prefix-Tree
            sequences. Pools question + option spans cleanly in FP32 and returns logits `[B, max_K]`
            (or `(logits, aux_logits)` when training with `aux_head`).
            """
            want_aux = self.training and self.aux_head is not None
            want_noul_mask = (
                self.noul_mask_readout is not None
                and self.mlm_head is not None
                and "noul_mask_pos" in batch
            )
            per_type = bool(getattr(getattr(self.head, "scalar_mix", None), "per_type", False))
            if want_aux or per_type or want_noul_mask:
                raw_hidden_map, raw_hidden_last = self._forward_backbone_tree(
                    batch["input_ids"],
                    batch["pos_ids"],
                    batch.get("global_mask"),
                    batch.get("local_mask"),
                    flat_attention_mask=batch.get("attention_mask_2d"),
                    use_bf16_autocast=use_bf16_autocast,
                    return_raw_map=True,
                )
                hidden, h_q, q_seq = self._mix_hidden_for_head(
                    self.head, raw_hidden_map, raw_hidden_last, batch
                )
                logits = self._score_with_head(
                    self.head, hidden, h_q, q_seq, batch, span_pool_mode=span_pool_mode
                )
                if want_noul_mask:
                    assert self.noul_mask_readout is not None and self.mlm_head is not None
                    last_h = self._extract_last_hidden(raw_hidden_map, raw_hidden_last)
                    q_seq_res = (
                        batch["q_seq_index"].long()
                        if "q_seq_index" in batch
                        else torch.arange(logits.size(0), device=logits.device, dtype=torch.long)
                    )
                    mask_pos = batch["noul_mask_pos"].long()
                    noul_true_idx = batch["noul_true_idx"].long()
                    h_mask = last_h[q_seq_res, mask_pos.clamp(0, last_h.size(1) - 1)]
                    active_mask = (batch["q_types"].long() == TYPE_NOUL) & (mask_pos >= 0)
                    residual = self.noul_mask_readout.compute_residual(
                        self.mlm_head,
                        self.backbone.get_input_embeddings().weight,
                        h_mask,
                        active_mask,
                        noul_true_idx,
                        logits.size(-1),
                    )
                    logits = (logits + residual).masked_fill(~batch["opt_valid"].bool(), -1e4)
                if want_aux:
                    assert self.aux_head is not None
                    aux_hidden, aux_h_q, aux_q_seq = self._mix_hidden_for_head(
                        self.aux_head, raw_hidden_map, raw_hidden_last, batch
                    )
                    aux_logits = self._score_with_head(
                        self.aux_head, aux_hidden, aux_h_q, aux_q_seq, batch, span_pool_mode=span_pool_mode
                    )
                    return logits, aux_logits
                return logits

            hidden = self._forward_backbone_tree(
                batch["input_ids"],
                batch["pos_ids"],
                batch.get("global_mask"),
                batch.get("local_mask"),
                flat_attention_mask=batch.get("attention_mask_2d"),
                use_bf16_autocast=use_bf16_autocast,
            )  # [B, L, H] float32
            assert isinstance(hidden, torch.Tensor)
            q_seq = batch["q_seq_index"].long() if "q_seq_index" in batch else None
            h_q = hidden[q_seq] if q_seq is not None else hidden
            return self._score_with_head(
                self.head, hidden, h_q, q_seq, batch, span_pool_mode=span_pool_mode
            )

        def encode_tree_sequence(
            self,
            seq: PackedTreeSequence,
            *,
            device: torch.device,
            is_causal: bool | None = None,
            local_window_radius: int | None = None,
            allow_state_to_single_q: bool | None = None,
            global_bool_mask: torch.Tensor | None = None,
            local_bool_mask: torch.Tensor | None = None,
            use_bf16_autocast: bool = True,
            q_types: torch.Tensor | Sequence[int] | None = None,
            return_raw_map: bool = False,
        ) -> torch.Tensor | tuple[dict[int, torch.Tensor] | tuple[torch.Tensor, ...] | None, torch.Tensor | None]:
            """
            Runs a single packed Prefix-Tree sequence through the HF backbone using shared
            logical `position_ids` and exact global + local 4D tree masks. Returns `[L, H]` float32
            (or `(raw_hidden_map, raw_hidden_last)` when `return_raw_map=True`).
            """
            input_ids = torch.as_tensor(seq.input_ids, dtype=torch.long, device=device).unsqueeze(0)
            pos_ids = torch.as_tensor(seq.logical_pos, dtype=torch.long, device=device).unsqueeze(0)
            causal_flag = (
                (self.decision_config.sequence == "tree_causal" or self.backbone_spec.is_causal)
                if is_causal is None
                else bool(is_causal)
            )
            allow_s2q = (
                self.decision_config.allow_state_to_single_q
                if allow_state_to_single_q is None
                else bool(allow_state_to_single_q)
            )
            loc_rad = self.backbone_spec.local_window_radius if local_window_radius is None else local_window_radius

            g_bool = (
                global_bool_mask
                if global_bool_mask is not None
                else torch.as_tensor(
                    build_dense_tree_mask_np(
                        seq,
                        is_causal=causal_flag,
                        local_window_radius=None,
                        allow_state_to_single_q=allow_s2q,
                    ),
                    dtype=torch.bool,
                    device=device,
                ).unsqueeze(0)
            )
            if local_bool_mask is not None:
                l_bool: torch.Tensor | None = local_bool_mask
            elif loc_rad is not None:
                l_bool = torch.as_tensor(
                    build_dense_tree_mask_np(
                        seq,
                        is_causal=causal_flag,
                        local_window_radius=loc_rad,
                        allow_state_to_single_q=allow_s2q,
                    ),
                    dtype=torch.bool,
                    device=device,
                ).unsqueeze(0)
            else:
                l_bool = None

            qt_tensor = (
                torch.as_tensor([int(q_types[0])], dtype=torch.long, device=device)
                if (q_types is not None and not return_raw_map)
                else None
            )
            res = self._forward_backbone_tree(
                input_ids,
                pos_ids,
                g_bool,
                l_bool,
                use_bf16_autocast=use_bf16_autocast,
                q_types=qt_tensor,
                return_raw_map=return_raw_map,
            )
            if return_raw_map:
                assert isinstance(res, tuple)
                return res
            assert isinstance(res, torch.Tensor)
            return res[0]

        def _pool_question_and_options(
            self,
            hidden: torch.Tensor,
            q_span: tuple[int, int],
            opt_spans: Sequence[tuple[int, int]],
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if isinstance(self.head, HybridSetAttentionHead):
                q_vec = self.head.span_pool.pool_spans(hidden, [q_span], role="question")[0]
                o_vecs = self.head.span_pool.pool_spans(hidden, opt_spans, role="option")
                return q_vec, o_vecs
            qs, qe = q_span
            q_vec = hidden[qs:qe].mean(dim=0)
            o_vecs = torch.stack([hidden[os_:oe_].mean(dim=0) for os_, oe_ in opt_spans], dim=0)
            return q_vec, o_vecs

        @torch.no_grad()
        def score_tree_sequence(
            self,
            seq: PackedTreeSequence,
            q_types: Sequence[int],
            *,
            device: torch.device,
            is_causal: bool | None = None,
            local_window_radius: int | None = None,
            allow_state_to_single_q: bool | None = None,
            global_bool_mask: torch.Tensor | None = None,
            local_bool_mask: torch.Tensor | None = None,
            use_bf16_autocast: bool = True,
        ) -> list[torch.Tensor]:
            """Scores all questions inside a single or multi-question `PackedTreeSequence` cleanly."""
            if len(seq.question_spans) != len(q_types):
                raise ValueError("q_types length must match seq.question_spans length")
            scalar_mix = getattr(self.head, "scalar_mix", None)
            if getattr(scalar_mix, "per_type", False) and q_types:
                raw_res = self.encode_tree_sequence(
                    seq,
                    device=device,
                    is_causal=is_causal,
                    local_window_radius=local_window_radius,
                    allow_state_to_single_q=allow_state_to_single_q,
                    global_bool_mask=global_bool_mask,
                    local_bool_mask=local_bool_mask,
                    use_bf16_autocast=use_bf16_autocast,
                    return_raw_map=True,
                )
                assert isinstance(raw_res, tuple)
                raw_map, raw_last = raw_res
                u_types = sorted({int(qt) for qt in q_types})
                if raw_map is not None:
                    assert scalar_mix is not None
                    hidden_by_type = {
                        ut: scalar_mix(
                            raw_map, q_types=torch.tensor([ut], dtype=torch.long, device=device)
                        ).float()[0]
                        for ut in u_types
                    }
                else:
                    assert raw_last is not None
                    h0 = raw_last.float()[0]
                    hidden_by_type = {ut: h0 for ut in u_types}
                single_hidden = None
            else:
                enc_hidden = self.encode_tree_sequence(
                    seq,
                    device=device,
                    is_causal=is_causal,
                    local_window_radius=local_window_radius,
                    allow_state_to_single_q=allow_state_to_single_q,
                    global_bool_mask=global_bool_mask,
                    local_bool_mask=local_bool_mask,
                    use_bf16_autocast=use_bf16_autocast,
                )
                assert isinstance(enc_hidden, torch.Tensor)
                single_hidden = enc_hidden
                hidden_by_type = {}
            out: list[torch.Tensor] = []
            for q_span, o_spans, qt in zip(seq.question_spans, seq.option_spans, q_types):
                h_q = hidden_by_type[int(qt)] if single_hidden is None else single_hidden
                q_vec, o_vecs = self._pool_question_and_options(h_q, q_span, o_spans)
                k = len(o_spans)
                opt_mask = torch.ones((1, k), dtype=torch.bool, device=device)
                qt_t = torch.tensor([int(qt)], dtype=torch.long, device=device)
                kn_t = torch.tensor([k], dtype=torch.long, device=device)
                logits = self.head.score_pooled(q_vec.unsqueeze(0), o_vecs.unsqueeze(0), opt_mask, qt_t, kn_t)
                out.append(logits[0])
            return out

        @torch.no_grad()
        def score_single_question_sliced(
            self,
            state_ids: Sequence[int],
            question_ids: Sequence[int],
            option_ids: Sequence[Sequence[int]],
            q_type_id: int,
            *,
            max_options_per_chunk: int = 32,
            device: torch.device,
            use_bf16_autocast: bool = True,
        ) -> torch.Tensor:
            """
            Exact backbone-pass option slicing for massive menus (e.g. 150-255 options):
            encodes `(State, Question)` + option chunks independently, pools all K option
            vectors, then runs ONE single head/SAB pass across all K options.
            """
            chunks = slice_option_chunks(option_ids, max_options_per_chunk=max_options_per_chunk)
            q_vec: torch.Tensor | None = None
            pooled_opts: list[torch.Tensor] = []

            for _, chunk_opts in chunks:
                seq = build_prefix_tree_sequence(
                    state_ids=state_ids,
                    question_ids_list=[question_ids],
                    option_ids_nested=[chunk_opts],
                    max_seq_len=self.decision_config.max_seq_len,
                    pad_multiple=self.decision_config.pad_multiple,
                    layout=self.decision_config.layout,
                )
                hidden = self.encode_tree_sequence(
                    seq,
                    device=device,
                    use_bf16_autocast=use_bf16_autocast,
                    q_types=[q_type_id],
                )
                assert isinstance(hidden, torch.Tensor)
                if isinstance(self.head, HybridSetAttentionHead):
                    if q_vec is None:
                        q_vec = self.head.span_pool.pool_spans(hidden, [seq.question_spans[0]], role="question")[0]
                    chunk_o = self.head.span_pool.pool_spans(hidden, seq.option_spans[0], role="option")
                else:
                    qs, qe = seq.question_spans[0]
                    if q_vec is None:
                        q_vec = hidden[qs:qe].mean(dim=0)
                    chunk_o = torch.stack([hidden[os:oe].mean(dim=0) for os, oe in seq.option_spans[0]], dim=0)
                pooled_opts.append(chunk_o)

            assert q_vec is not None
            all_o = torch.cat(pooled_opts, dim=0).unsqueeze(0)  # [1, K, H]
            K = all_o.size(1)
            opt_mask = torch.ones((1, K), dtype=torch.bool, device=device)
            q_types = torch.tensor([q_type_id], dtype=torch.long, device=device)
            q_num_opts = torch.tensor([K], dtype=torch.long, device=device)
            logits = self.head.score_pooled(q_vec.unsqueeze(0), all_o, opt_mask, q_types, q_num_opts)
            return logits[0]
