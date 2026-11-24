"""Serving-time precision, torchao FP8 quantization, and layer compilation helpers."""

from __future__ import annotations

from typing import Any

SUPPORTED_QUANTIZE_MODES: tuple[str, ...] = (
    "none",
    "fp32",
    "bf16",
    "fp8",
    "fp8_w8a8",
    "fp8_per_row",
    "fp8_w8a16",
    "fp8_weight_only",
)

_QUANTIZE_ALIASES: dict[str, str] = {
    "none": "none",
    "fp32": "none",
    "bf16": "bf16",
    "fp8": "fp8",
    "fp8_w8a8": "fp8",
    "fp8_per_row": "fp8",
    "fp8_w8a16": "fp8_w8a16",
    "fp8_weight_only": "fp8_w8a16",
}


def normalize_quantize_mode(quantize: str | None) -> str:
    """Normalizes a user quantization flag into canonical (`none`, `bf16`, `fp8`, `fp8_w8a16`)."""
    norm = (quantize or "none").strip().lower().replace("-", "_")
    if norm in ("per_tensor", "fp8_per_tensor", "fp8_w8a8_per_tensor"):
        raise ValueError(
            "Per-tensor FP8 degrades calibrated decision logits; use PerRow via quantize='fp8' instead."
        )
    if norm not in _QUANTIZE_ALIASES:
        raise ValueError(
            f"Unsupported quantize mode {quantize!r}; expected one of {SUPPORTED_QUANTIZE_MODES}"
        )
    return _QUANTIZE_ALIASES[norm]


def resolve_encoder_and_head(model: Any) -> tuple[Any, Any, Any | None]:
    """Resolves `(root_module, encoder, head)` for `TypedDecisionModel` and `UnslothDecision` wrappers."""
    root = model
    if hasattr(root, "model") and (hasattr(root.model, "encoder") or hasattr(root.model, "backbone")):
        root = root.model
    encoder = getattr(root, "backbone", None) or getattr(root, "encoder", None)
    if encoder is None:
        raise TypeError(
            f"Expected model with `.backbone` or `.encoder` (or `.model` wrapping one), got {type(model).__name__}"
        )
    head = getattr(root, "head", None)
    return root, encoder, head


def compute_weight_storage_bytes(module: Any) -> int:
    """Returns exact parameter byte storage, handling torchao `Float8Tensor` (`.qdata` + `.scale`)."""
    total = 0
    for p in module.parameters():
        if hasattr(p, "qdata"):
            qdata = p.qdata
            total += int(qdata.numel() * qdata.element_size())
            scale = getattr(p, "scale", None)
            if scale is not None:
                total += int(scale.numel() * scale.element_size())
        else:
            total += int(p.numel() * p.element_size())
    return total


def prepare_for_serving(
    model: Any,
    *,
    quantize: str | None = "none",
    compile_layers: bool = False,
    dynamic: bool = True,
    fullgraph: bool = False,
    recompile_limit: int = 64,
    freeze: bool = True,
) -> dict[str, Any]:
    """Prepares a decision model (or `UnslothDecision` engine) for FP32-head + BF16/FP8 serving."""
    import torch
    import torch.nn as nn

    mode = normalize_quantize_mode(quantize)
    root, encoder, head = resolve_encoder_and_head(model)

    if head is not None:
        head.to(dtype=torch.float32)

    if mode == "bf16":
        encoder.to(dtype=torch.bfloat16)
    elif mode in ("fp8", "fp8_w8a16"):
        try:
            import torchao.quantization as tq
        except ImportError as exc:
            raise ImportError(
                "torchao >= 0.16 is required for FP8 serving quantization (`pip install torchao`)."
            ) from exc

        cuda_devs = {p.device for p in encoder.parameters() if p.is_cuda}
        for dev in cuda_devs:
            cap = torch.cuda.get_device_capability(dev)
            if cap < (8, 9):
                raise RuntimeError(
                    f"FP8 requires Ada/Hopper/Blackwell GPU (SM >= 8.9), found SM {cap[0]}.{cap[1]} on {dev}."
                )

        # Cast encoder (including embeddings) to BF16 before linear quantization; keep head in FP32.
        encoder.to(dtype=torch.bfloat16)
        cfg = (
            tq.Float8DynamicActivationFloat8WeightConfig(granularity=tq.PerRow())
            if mode == "fp8"
            else tq.Float8WeightOnlyConfig()
        )
        tq.quantize_(encoder, cfg)

    if head is not None:
        assert all(
            p.dtype == torch.float32 for p in head.parameters() if p.is_floating_point()
        ), "Decision head must remain FP32 for calibration stability"
    emb = getattr(encoder, "embed_tokens", None)
    if mode != "none" and isinstance(emb, nn.Embedding):
        assert emb.weight.dtype == torch.bfloat16, f"Expected BF16 embeddings, got {emb.weight.dtype}"

    linear_count = sum(1 for _, m in encoder.named_modules() if isinstance(m, nn.Linear))

    if freeze:
        for p in root.parameters():
            if p.requires_grad:
                p.requires_grad_(False)
    root.eval()

    compiled_blocks = 0
    compiled_target: str | None = None
    if compile_layers:
        import torch._dynamo as dynamo

        dynamo.config.recompile_limit = max(
            int(recompile_limit), int(getattr(dynamo.config, "recompile_limit", 8))
        )
        dynamo.config.accumulated_recompile_limit = max(
            512, int(getattr(dynamo.config, "accumulated_recompile_limit", 256))
        )
        layers = getattr(encoder, "layers", None)
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            for idx, layer in enumerate(layers):
                layers[idx] = torch.compile(layer, dynamic=dynamic, fullgraph=fullgraph)
            compiled_blocks = len(layers)
            compiled_target = "encoder.layers"
        else:
            compiled = torch.compile(encoder, dynamic=dynamic, fullgraph=fullgraph)
            if hasattr(root, "backbone") and getattr(root, "backbone") is encoder:
                root.backbone = compiled
            elif hasattr(root, "encoder") and getattr(root, "encoder") is encoder:
                root.encoder = compiled
            compiled_blocks = 1
            compiled_target = "encoder"

    total_bytes = compute_weight_storage_bytes(root)
    enc_bytes = compute_weight_storage_bytes(encoder)
    head_bytes = compute_weight_storage_bytes(head) if head is not None else 0

    return {
        "quantize": mode,
        "compile_layers": bool(compile_layers),
        "compiled_blocks": compiled_blocks,
        "compiled_target": compiled_target,
        "encoder_linear_count": linear_count,
        "weight_storage_mb": round(total_bytes / (1024**2), 2),
        "encoder_weight_mb": round(enc_bytes / (1024**2), 2),
        "head_weight_mb": round(head_bytes / (1024**2), 2),
    }
