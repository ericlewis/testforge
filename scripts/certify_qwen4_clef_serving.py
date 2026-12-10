#!/usr/bin/env python3
"""Quantized + CPU-PLE (`0` lm_head VRAM) L40S/L4 Serving Certification for Herb-Qwen4 Clef.

Loads Qwen4-35B-A3B on CPU first, applies `truncate_num_layers`, physically removes
`lm_head`, keeps the frozen `20.48B` `ngram_embedding` PLE tables in CPU RAM (`0` GPU VRAM),
and quantizes BOTH `nn.Linear` trunk projections (`including _LoRALinear.base`) AND
3D `Qwen4MoeTextExperts` (`gate_up_proj`, `down_proj`) to packed `INT4` (`uint8`) or `INT8`
before moving the quantized trunk to GPU.

Measures steady/peak GPU VRAM (`<= 22.5 GiB` L4 eligibility), `1q`/`10q` `p50`/`p95` latency,
sustained `rows/s`, `$/1M` workflows, and full `fixed-1k` (`1,000` rows) + `RW-V2` (`160` images)
accuracy & calibration parity vs BF16.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_realworld_multimodal_v2 import load_realworld_v2_as_ood_items  # noqa: E402
from eval_qwen4_clef_fixed1k import (  # noqa: E402
    _load_fixed1k_rows,
    _percentile_ms,
    _run_after_fixed1k_and_rwv2,
    verify_matched_prompt_serializer_pin,
)
from testforge.modeling.herb_embeddinggemma2 import move_model_inputs  # noqa: E402
from testforge.modeling.herb_qwen4_clef import (  # noqa: E402
    DEFAULT_QWEN4_MODEL_ID,
    HerbQwen4Clef,
    HerbQwen4ClefConfig,
    QWEN4_CLEF_CONFIG_FILENAME,
    _LoRALinear,
    build_option_token_ids_tensor,
    drop_backbone_lm_head,
    load_qwen4_clef_checkpoint,
    move_qwen4_backbone_to_device,
    prepare_qwen4_decision_batch,
    prepare_qwen4_shared_prefix_row,
    truncate_qwen4_backbone_layers,
)


def _quantize_lastdim_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 quantization along last dimension."""
    w_f = w.detach().float()
    scale = (w_f.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-8)
    q = torch.round(w_f / scale).clamp(-127, 127).to(torch.int8)
    return q.contiguous(), scale.squeeze(-1).to(torch.float16).contiguous()


def _quantize_lastdim_int4_packed(w: torch.Tensor, *, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Symmetric groupwise INT4 (`[-7, 7]`, offset +8) packed 2 nibbles/uint8 along last dim."""
    orig_cols = int(w.shape[-1])
    g = max(2, int(group_size))
    if g % 2 != 0:
        g += 1
    w_f = w.detach().float()
    pad_cols = (g - (orig_cols % g)) % g
    if pad_cols:
        w_f = F.pad(w_f, (0, pad_cols), value=0.0)
    num_groups = w_f.shape[-1] // g
    w_grp = w_f.unflatten(-1, (num_groups, g))
    scale = (w_grp.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-8)
    q_grp = torch.round(w_grp / scale).clamp(-7, 7).to(torch.int16) + 8
    q = q_grp.flatten(-2)
    lo = q[..., 0::2] & 0x0F
    hi = (q[..., 1::2] & 0x0F) << 4
    packed = (lo | hi).to(torch.uint8).contiguous()
    return packed, scale.squeeze(-1).to(torch.float16).contiguous(), orig_cols


def _dequantize_lastdim_int4_packed(
    packed: torch.Tensor,
    scale: torch.Tensor,
    orig_cols: int,
    *,
    dtype: torch.dtype,
    group_size: int = 64,
) -> torch.Tensor:
    g = max(2, int(group_size))
    if g % 2 != 0:
        g += 1
    lo = (packed & 0x0F).to(torch.int16) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int16) - 8
    unpacked = torch.stack((lo, hi), dim=-1).flatten(-2)
    w_grp = unpacked.unflatten(-1, (int(scale.shape[-1]), g)).to(dtype)
    out = (w_grp * scale.to(dtype).unsqueeze(-1)).flatten(-2)
    return out[..., :orig_cols]


class QuantizedLinear(nn.Module):
    """Memory-compact symmetric INT4/INT8 `nn.Linear` replacement with on-the-fly dequant."""

    def __init__(self, linear: nn.Linear, *, quant_mode: str = "int4") -> None:
        super().__init__()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self.quant_mode = str(quant_mode)
        if self.quant_mode == "int8":
            q_w, scale = _quantize_lastdim_int8(linear.weight)
            self.register_buffer("qweight", q_w)
            self.register_buffer("scale", scale)
        elif self.quant_mode == "int4":
            packed, scale, _ = _quantize_lastdim_int4_packed(linear.weight)
            self.register_buffer("qweight", packed)
            self.register_buffer("scale", scale)
        else:
            raise ValueError(f"Unsupported quant_mode={quant_mode!r}")
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.register_buffer("bias", None)

    def _weight_as(self, dtype: torch.dtype) -> torch.Tensor:
        if self.quant_mode == "int8":
            return self.qweight.to(dtype) * self.scale.to(dtype).unsqueeze(-1)
        return _dequantize_lastdim_int4_packed(
            self.qweight, self.scale, self.in_features, dtype=dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self._weight_as(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class QuantizedQwen4MoeTextExperts(nn.Module):
    """Symmetric INT4/INT8 wrapper for stacked 3D `Qwen4MoeTextExperts` tensors."""

    def __init__(self, experts: nn.Module, *, quant_mode: str = "int4") -> None:
        super().__init__()
        self.num_experts = int(experts.num_experts)
        self.hidden_dim = int(experts.hidden_dim)
        self.intermediate_dim = int(experts.intermediate_dim)
        self.act_fn = experts.act_fn
        self.quant_mode = str(quant_mode)

        gu = experts.gate_up_proj.detach()
        dn = experts.down_proj.detach()
        if self.quant_mode == "int8":
            q_gu, s_gu = _quantize_lastdim_int8(gu)
            q_dn, s_dn = _quantize_lastdim_int8(dn)
        elif self.quant_mode == "int4":
            q_gu, s_gu, _ = _quantize_lastdim_int4_packed(gu)
            q_dn, s_dn, _ = _quantize_lastdim_int4_packed(dn)
        else:
            raise ValueError(f"Unsupported quant_mode={quant_mode!r}")
        self.register_buffer("q_gate_up_proj", q_gu)
        self.register_buffer("s_gate_up_proj", s_gu)
        self.register_buffer("q_down_proj", q_dn)
        self.register_buffer("s_down_proj", s_dn)

    def _slice_weight(
        self, q_buf: torch.Tensor, s_buf: torch.Tensor, expert_idx: Any, cols: int, dtype: torch.dtype
    ) -> torch.Tensor:
        qe = q_buf[expert_idx]
        se = s_buf[expert_idx]
        if self.quant_mode == "int8":
            return qe.to(dtype) * se.to(dtype).unsqueeze(-1)
        return _dequantize_lastdim_int4_packed(qe, se, cols, dtype=dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if int(expert_idx) == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            w_gu = self._slice_weight(
                self.q_gate_up_proj, self.s_gate_up_proj, expert_idx, self.hidden_dim, current_state.dtype
            )
            gate, up = F.linear(current_state, w_gu).chunk(2, dim=-1)
            cur_hidden = self.act_fn(gate) * up
            w_dn = self._slice_weight(
                self.q_down_proj, self.s_down_proj, expert_idx, self.intermediate_dim, cur_hidden.dtype
            )
            cur_hidden = F.linear(cur_hidden, w_dn)
            cur_hidden = cur_hidden * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, cur_hidden.to(final_hidden_states.dtype))

        return final_hidden_states


def quantize_qwen4_trunk_inplace(
    backbone: nn.Module,
    *,
    quant_mode: str = "int4",
    min_linear_dim: int = 512,
    quantize_vision: bool = False,
) -> dict[str, int]:
    """Quantize 3D MoE experts and large `nn.Linear` layers inside `backbone` on CPU before GPU upload."""
    stats = {"experts_quantized": 0, "linears_quantized": 0, "lora_bases_quantized": 0, "bytes_before": 0, "bytes_after": 0}
    mode = str(quant_mode).strip().lower()
    if mode not in ("int4", "int8"):
        return stats

    def _replace_experts_and_linears(root: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(root.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if not quantize_vision and (full_name == "model.visual" or ".visual." in full_name or full_name == "visual"):
                continue
            if "lm_head" in full_name or "ngram_embedding" in full_name:
                continue
            cls_name = type(child).__name__
            if cls_name == "Qwen4MoeTextExperts" or (hasattr(child, "gate_up_proj") and hasattr(child, "down_proj") and hasattr(child, "num_experts")):
                b_before = int(child.gate_up_proj.numel() * child.gate_up_proj.element_size() + child.down_proj.numel() * child.down_proj.element_size())
                qmod = QuantizedQwen4MoeTextExperts(child, quant_mode=mode)
                b_after = sum(int(buf.numel() * buf.element_size()) for buf in qmod.buffers() if buf is not None)
                setattr(root, child_name, qmod)
                stats["experts_quantized"] += 1
                stats["bytes_before"] += b_before
                stats["bytes_after"] += b_after
                continue
            if isinstance(child, _LoRALinear):
                base = child.base
                if isinstance(base, nn.Linear) and min(base.in_features, base.out_features) >= int(min_linear_dim):
                    b_before = int(base.weight.numel() * base.weight.element_size())
                    q_lin = QuantizedLinear(base, quant_mode=mode)
                    b_after = sum(int(buf.numel() * buf.element_size()) for buf in q_lin.buffers() if buf is not None)
                    child.base = q_lin  # type: ignore[assignment]
                    stats["lora_bases_quantized"] += 1
                    stats["bytes_before"] += b_before
                    stats["bytes_after"] += b_after
                continue
            if isinstance(child, nn.Linear) and min(child.in_features, child.out_features) >= int(min_linear_dim):
                b_before = int(child.weight.numel() * child.weight.element_size())
                q_lin = QuantizedLinear(child, quant_mode=mode)
                b_after = sum(int(buf.numel() * buf.element_size()) for buf in q_lin.buffers() if buf is not None)
                setattr(root, child_name, q_lin)
                stats["linears_quantized"] += 1
                stats["bytes_before"] += b_before
                stats["bytes_after"] += b_after
                continue
            _replace_experts_and_linears(child, full_name)

    _replace_experts_and_linears(backbone)
    gc.collect()
    return stats


def _gpu_buffer_and_param_bytes(module: nn.Module) -> dict[str, int]:
    gpu_param_b = sum(
        int(p.numel() * p.element_size())
        for p in module.parameters()
        if p.device.type == "cuda"
    )
    gpu_buf_b = sum(
        int(b.numel() * b.element_size())
        for b in module.buffers()
        if b is not None and b.device.type == "cuda"
    )
    cpu_param_b = sum(
        int(p.numel() * p.element_size())
        for p in module.parameters()
        if p.device.type == "cpu"
    )
    return {
        "gpu_param_bytes": gpu_param_b,
        "gpu_buffer_bytes": gpu_buf_b,
        "gpu_total_bytes": gpu_param_b + gpu_buf_b,
        "cpu_offloaded_bytes": cpu_param_b,
    }


def _measure_serving_latency_and_cost(
    clef_model: HerbQwen4Clef,
    processor: Any,
    *,
    device: torch.device,
    l40s_hourly_rate: float,
    l4_hourly_rate: float,
    reps: int = 10,
) -> dict[str, Any]:
    tok = getattr(processor, "tokenizer", processor)
    prompt_style = str(getattr(clef_model.config, "prompt_style", "zero_shot_shared") or "zero_shot_shared")
    use_tids = bool(clef_model.config.use_lm_head_residual and clef_model._has_active_lm_reader())
    state_ctx = " ".join(["Cluster node health metric normal latency 14ms throughput 99.1% nominal."] * 5)
    qs = [
        {"qid": f"q{i}", "kind": "choice", "question": f"Select action lane {i}", "options": {"a": "Primary", "b": "Backup", "c": "Hold", "d": "Escalate"}}
        for i in range(10)
    ]

    out: dict[str, Any] = {}
    for tag, q_slice in (("1q_independent", qs[:1]), ("10q_independent", qs)):
        row = {"state": state_ctx, "questions": q_slice}
        if len(q_slice) == 1:
            b = prepare_qwen4_decision_batch(processor, [row], prompt_style=prompt_style, max_seq_len=2048)
            di = move_model_inputs(b["model_inputs"], device)
            qt = b["q_types"].to(device)
            ot = build_option_token_ids_tensor(tok, b["opt_keys"], b["q_types"], device=device) if use_tids else None
            def _fn() -> Any:
                return clef_model(
                    model_inputs=di, question_spans=b["question_spans"], option_spans=b["option_spans"],
                    q_types=qt, row_indices=b["row_indices"], option_token_ids=ot, anchor_positions=b["anchor_positions"],
                )
        else:
            from testforge.modeling.herb_qwen4_clef import split_row_into_independent_questions
            ind_rows = split_row_into_independent_questions(row)
            bs = [prepare_qwen4_decision_batch(processor, [ir], prompt_style=prompt_style, max_seq_len=2048) for ir in ind_rows]
            ind_dev = [{**x, "model_inputs": move_model_inputs(x["model_inputs"], device)} for x in bs]
            ot = (
                build_option_token_ids_tensor(tok, [k for x in bs for k in x["opt_keys"]], torch.cat([x["q_types"] for x in bs], dim=0), device=device)
                if use_tids else None
            )
            def _fn() -> Any:
                return clef_model.forward_independent(ind_dev, option_token_ids=ot)

        for _ in range(2):
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ts: list[float] = []
        for _ in range(reps):
            t0 = time.perf_counter()
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _fn()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ts.append((time.perf_counter() - t0) * 1000.0)
        p50 = _percentile_ms(ts, 0.50)
        p95 = _percentile_ms(ts, 0.95)
        rps = 1000.0 / max(p50, 1e-3)
        rows_per_hr = rps * 3600.0
        out[tag] = {
            "n_questions": len(q_slice),
            "p50_ms": p50,
            "p95_ms": p95,
            "ms_per_q_p50": round(p50 / len(q_slice), 2),
            "sustained_rows_per_s": round(rps, 3),
            "l40s_usd_per_1m_workflows": round((l40s_hourly_rate / max(rows_per_hr, 1e-6)) * 1_000_000.0, 2),
            "l4_usd_per_1m_workflows_if_fit": round((l4_hourly_rate / max(rows_per_hr, 1e-6)) * 1_000_000.0, 2),
        }
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", type=str, default=DEFAULT_QWEN4_MODEL_ID)
    p.add_argument("--clef-ckpt", type=Path, required=True)
    p.add_argument("--quant-mode", type=str, default="int4", choices=["int4", "int8", "bf16"])
    p.add_argument("--offload-ple-to-cpu", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fixed1k", type=Path, required=True)
    p.add_argument("--rwv2-manifest", type=Path, default=None)
    p.add_argument("--max-rows", type=int, default=0)
    p.add_argument("--max-seq-len", type=int, default=32768)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--l40s-hourly-rate", type=float, default=0.79)
    p.add_argument("--l4-hourly-rate", type=float, default=0.45)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = args.clef_ckpt.expanduser()
    raw_cfg = json.loads((ckpt_dir / QWEN4_CLEF_CONFIG_FILENAME).read_text(encoding="utf-8"))
    cfg = HerbQwen4ClefConfig.from_dict(raw_cfg)

    rows = _load_fixed1k_rows(args.fixed1k.expanduser())
    if int(args.max_rows) > 0:
        rows = rows[: int(args.max_rows)]
    rwv2_items: list[Any] = []
    if args.rwv2_manifest and args.rwv2_manifest.expanduser().is_file():
        rwv2_items = load_realworld_v2_as_ood_items(args.rwv2_manifest.expanduser())

    from transformers import AutoConfig, AutoProcessor, Qwen4MoeForConditionalGeneration

    bb_cfg = AutoConfig.from_pretrained(args.model_id, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(args.model_id, trust_remote_code=True)
    backbone = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.model_id, config=bb_cfg, torch_dtype=torch.bfloat16, device_map=None
    )

    # Construct Clef wrapper on CPU first so LoRA adapters wrap linears & layers truncate cleanly
    if cfg.truncate_num_layers is not None:
        truncate_qwen4_backbone_layers(backbone, int(cfg.truncate_num_layers))
    drop_backbone_lm_head(backbone)

    model, _ = load_qwen4_clef_checkpoint(ckpt_dir, backbone=backbone, dtype=torch.bfloat16, device="cpu")
    quant_stats = quantize_qwen4_trunk_inplace(model.backbone, quant_mode=str(args.quant_mode))

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    n_ple_mods, n_ple_params = move_qwen4_backbone_to_device(
        model.backbone, device, offload_ple_to_cpu=bool(args.offload_ple_to_cpu)
    )
    model.head.to(device=device, dtype=torch.float32)
    if model.alpha_clef is not None:
        model.alpha_clef.data = model.alpha_clef.data.to(device=device, dtype=torch.float32)
    if model.tau_lm is not None:
        model.tau_lm.data = model.tau_lm.data.to(device=device, dtype=torch.float32)
    if getattr(model, "option_lm_weight", None) is not None:
        model.set_option_lm_slice(model.option_lm_token_ids, model.option_lm_weight, model.option_lm_bias)
    model.eval()

    steady_vram_gib = (
        round(float(torch.cuda.memory_allocated(device)) / (1024.0**3), 3) if device.type == "cuda" else 0.0
    )
    mem_breakdown = _gpu_buffer_and_param_bytes(model)
    latency_cost = _measure_serving_latency_and_cost(
        model,
        processor,
        device=device,
        l40s_hourly_rate=float(args.l40s_hourly_rate),
        l4_hourly_rate=float(args.l4_hourly_rate),
    )
    serving_peak_vram_gib = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024.0**3), 3) if device.type == "cuda" else 0.0
    )
    print(
        json.dumps(
            {
                "phase": "serving_telemetry_ready",
                "quant_mode": str(args.quant_mode),
                "offload_ple_to_cpu": bool(args.offload_ple_to_cpu),
                "steady_vram_gib": steady_vram_gib,
                "serving_peak_vram_gib": serving_peak_vram_gib,
                "l4_24gb_eligible_serving": bool(serving_peak_vram_gib <= 22.5),
                "quant_stats": quant_stats,
                "mem_breakdown": mem_breakdown,
                "latency_and_cost": latency_cost,
            },
            indent=2,
        ),
        flush=True,
    )

    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_pin = verify_matched_prompt_serializer_pin(
        rows,
        processor=processor,
        after_prompt_style=str(raw_cfg.get("prompt_style") or "zero_shot_shared"),
        eval_packing_mode="independent",
        max_state_chars=int(raw_cfg.get("max_state_chars") or 0),
        max_seq_len=int(args.max_seq_len),
    )
    eval_res = _run_after_fixed1k_and_rwv2(
        model,
        processor,
        rows,
        rwv2_items,
        device=device,
        max_seq_len=int(args.max_seq_len),
        batch_size=int(args.batch_size),
        out_dir=out_dir,
        suite_dir=None,
        di_src_dir=None,
        eval_packing_mode="independent",
        prompt_comparator_pin=prompt_pin,
        include_paired_control=False,
    )
    peak_vram_gib = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024.0**3), 3) if device.type == "cuda" else 0.0
    )
    report = {
        "schema_version": "qwen4_clef_serving_cert_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_name": (torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"),
        "clef_ckpt": str(ckpt_dir),
        "quant_mode": str(args.quant_mode),
        "offload_ple_to_cpu": bool(args.offload_ple_to_cpu),
        "ple_offloaded": {"modules": int(n_ple_mods), "params": int(n_ple_params)},
        "truncate_num_layers": raw_cfg.get("truncate_num_layers"),
        "lm_head_mode": raw_cfg.get("lm_head_mode"),
        "quant_stats": quant_stats,
        "memory": {
            "steady_vram_gib": steady_vram_gib,
            "serving_peak_vram_gib": serving_peak_vram_gib,
            "peak_vram_gib": peak_vram_gib,
            "l4_24gb_eligible_serving": bool(serving_peak_vram_gib <= 22.5),
            "l4_24gb_eligible": bool(peak_vram_gib <= 22.5),
            "l40s_48gb_eligible": bool(peak_vram_gib <= 45.0),
            **mem_breakdown,
        },
        "latency_and_cost": latency_cost,
        "fixed1k": eval_res["fixed1k"],
        "realworld_multimodal_v2": eval_res["realworld_multimodal_v2"],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"memory": report["memory"], "latency_and_cost": report["latency_and_cost"]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
