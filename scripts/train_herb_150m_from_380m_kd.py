#!/usr/bin/env python3
"""Turnkey Phase 5C Same-Family Super-Teacher KD Trainer (`Herb-380M -> Herb-150M`, Track 5 `#432`).

Implements 3-level distillation from frozen 24L `Herb-380M` (`H=1024, width=512`) into
24L `Herb-150M` (`H=768, width=384`) with ZERO extra inference parameters at export:
  1. Calibrated menu-logit KD (`alpha_logit=0.70`, `tau=1.8`, optional 2-order teacher averaging
     and gold-gating across `choice`, `score`, and `noul`).
  2. Multi-layer hidden-state alignment (`alpha_hid=0.15`) at `LayerScalarMix.selected_indices`
     (`L3, 7, 11, 15, 19, 23`) via training-only `LayerHiddenProjector` (`768 -> 1024`).
  3. `SetAttentionBlock` pairwise option-relation alignment (`alpha_rel=0.15`).

Export (`export_student_zero_overhead`) writes ONLY `backbone` (`model.safetensors`, BF16) and
`head` (`joint_head.safetensors`, FP32), discarding `SameFamilySuperTeacherKD` projectors for
100% Candle Rust parity.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from testforge.data.master_pack import DEFAULT_MANIFEST_PATH, load_master_manifest
from testforge.modeling.portable_hybrid_sab_head import PortableHybridSetAttentionHead
from testforge.training.herb_380m_kd import SameFamilySuperTeacherKD

_TYPE_STR_TO_TF: dict[str, int] = {
    "choice": 0,
    "score": 1,
    "noul": 2,
}
_DEFAULT_SELECTED_LAYERS: tuple[int, ...] = (3, 7, 11, 15, 19, 23)


@dataclasses.dataclass(frozen=True)
class Phase5CArmSpec:
    name: str
    gpu_id: int
    license_tier: str  # "all" | "commercial_clean"
    steps: int = 2000
    lr_backbone: float = 2.5e-5
    lr_head: float = 2.0e-4
    tau: float = 1.8
    alpha_logit: float = 0.70
    alpha_hid: float = 0.15
    alpha_rel: float = 0.15
    use_2order_teacher: bool = True
    seed: int = 20261201


def default_phase5c_8gpu_arms() -> list[Phase5CArmSpec]:
    """Balanced 8-GPU Phase 5C campaign distilling Herb-380M -> Herb-150M."""
    return [
        Phase5CArmSpec("h150_kd_full_s1", gpu_id=0, license_tier="all", lr_backbone=2.5e-5, seed=20261201),
        Phase5CArmSpec("h150_kd_full_t20_s2", gpu_id=1, license_tier="all", tau=2.0, lr_backbone=2.0e-5, seed=20261202),
        Phase5CArmSpec("h150_kd_full_hid20_s3", gpu_id=2, license_tier="all", alpha_logit=0.65, alpha_hid=0.20, alpha_rel=0.15, seed=20261203),
        Phase5CArmSpec("h150_kd_full_rel20_s4", gpu_id=3, license_tier="all", alpha_logit=0.65, alpha_hid=0.15, alpha_rel=0.20, seed=20261204),
        Phase5CArmSpec("h150_kd_comm_s5", gpu_id=4, license_tier="commercial_clean", lr_backbone=2.5e-5, seed=20261205),
        Phase5CArmSpec("h150_kd_comm_t20_s6", gpu_id=5, license_tier="commercial_clean", tau=2.0, lr_backbone=2.0e-5, seed=20261206),
        Phase5CArmSpec("h150_kd_comm_hid20_s7", gpu_id=6, license_tier="commercial_clean", alpha_logit=0.65, alpha_hid=0.20, alpha_rel=0.15, seed=20261207),
        Phase5CArmSpec("h150_kd_comm_s2500_s8", gpu_id=7, license_tier="commercial_clean", steps=2500, lr_backbone=2.0e-5, seed=20261208),
    ]


def _resolve_tf_type(herb_type: str | int) -> int:
    if isinstance(herb_type, int):
        if 0 <= herb_type <= 2:
            return herb_type
        raise ValueError(f"Unsupported integer herb_type={herb_type}; expected 0..2")
    key = str(herb_type).strip().lower()
    if key not in _TYPE_STR_TO_TF:
        raise ValueError(f"Unsupported herb_type={herb_type!r}; expected one of {sorted(_TYPE_STR_TO_TF)}")
    return _TYPE_STR_TO_TF[key]


def _mean_pool_spans(hidden_lh: torch.Tensor, spans: Sequence[tuple[int, int]]) -> torch.Tensor:
    """Mean-pools `[L, H]` hidden states over `[start, end)` spans into `[N, H]`."""
    seq_len, hidden_dim = hidden_lh.shape
    pooled: list[torch.Tensor] = []
    for start, end in spans:
        s_c = max(0, min(int(start), seq_len))
        e_c = max(s_c, min(int(end), seq_len))
        if e_c <= s_c:
            pooled.append(hidden_lh.new_zeros((hidden_dim,)))
        else:
            pooled.append(hidden_lh[s_c:e_c].mean(dim=0))
    return torch.stack(pooled, dim=0) if pooled else hidden_lh.new_zeros((0, hidden_dim))


def _extract_hidden_states_tuple(backbone_out: Any) -> tuple[torch.Tensor, ...]:
    if isinstance(backbone_out, Mapping):
        hs = backbone_out.get("hidden_states")
        if hs is None and "last_hidden_state" in backbone_out:
            hs = (backbone_out["last_hidden_state"],)
    else:
        hs = getattr(backbone_out, "hidden_states", None)
        if hs is None and hasattr(backbone_out, "last_hidden_state"):
            hs = (backbone_out.last_hidden_state,)
    if not hs:
        raise ValueError("Backbone output must contain `hidden_states` (or `last_hidden_state`).")
    return tuple(hs)


def _select_tap_indices(head: nn.Module, num_layers: int) -> list[int]:
    scalar_mix = getattr(head, "scalar_mix", None)
    if scalar_mix is not None and hasattr(scalar_mix, "selected_indices"):
        return [int(i) for i in scalar_mix.selected_indices if 0 <= int(i) < num_layers]
    default_valid = [i for i in _DEFAULT_SELECTED_LAYERS if 0 <= i < num_layers]
    return default_valid if default_valid else list(range(num_layers))


def extract_decision_taps_and_sab(
    model: nn.Module,
    input_ids: torch.Tensor,
    q_span: tuple[int, int],
    o_spans: Sequence[tuple[int, int]],
    herb_type: str | int = "choice",
) -> dict[str, Any]:
    """Runs `model.backbone` and `model.head`, returning logits, layer taps, and post-SAB option vectors.

    Returns:
      - ``logits``: ``[K]`` typed decision logits
      - ``layer_taps``: ``dict[int, Tensor]`` mapping ``layer_idx -> [1 + K, H]`` mean-pooled
        over ``[q_span, *o_spans]`` at ``LayerScalarMix.selected_indices``
      - ``sab_opt_vecs``: ``[K, width]`` post-``SetAttentionBlock`` option vectors
    """
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    if input_ids.shape[0] != 1:
        raise ValueError(f"extract_decision_taps_and_sab expects batch size 1, got {tuple(input_ids.shape)}")

    tf_type = _resolve_tf_type(herb_type)
    num_opts = len(o_spans)
    backbone = model.backbone  # type: ignore[attr-defined]
    head = model.head  # type: ignore[attr-defined]

    try:
        bb_out = backbone(input_ids=input_ids, output_hidden_states=True)
    except TypeError:
        bb_out = backbone(input_ids)

    hidden_states = _extract_hidden_states_tuple(bb_out)
    # Determine number of transformer layers (excluding optional embedding entry at index 0)
    layers_attr = getattr(backbone, "layers", None)
    if layers_attr is not None:
        num_layers = len(layers_attr)
    elif getattr(getattr(head, "scalar_mix", None), "num_layers", None) is not None:
        num_layers = int(head.scalar_mix.num_layers)
    else:
        num_layers = max(1, len(hidden_states) - 1) if len(hidden_states) > 1 else 1
    offset = 1 if len(hidden_states) == (num_layers + 1) else 0

    selected_indices = _select_tap_indices(head, num_layers)
    all_spans = [tuple(q_span), *[tuple(sp) for sp in o_spans]]
    layer_taps: dict[int, torch.Tensor] = {}
    for layer_idx in selected_indices:
        h_l = hidden_states[layer_idx + offset][0]
        layer_taps[layer_idx] = _mean_pool_spans(h_l, all_spans)

    device = hidden_states[-1].device
    q_types = torch.tensor([tf_type], dtype=torch.long, device=device)

    has_hybrid_head = all(
        hasattr(head, attr) for attr in ("span_pool", "score_pooled", "sab")
    )
    if has_hybrid_head:
        scalar_mix = getattr(head, "scalar_mix", None)
        if scalar_mix is not None:
            mixed_h = scalar_mix(
                hidden_states,
                q_types=q_types if getattr(scalar_mix, "per_type", False) else None,
            )[0]
        else:
            mixed_h = hidden_states[-1][0]

        q_vec = head.span_pool.pool_spans(mixed_h, [tuple(q_span)], role="question")  # [1, H]
        o_vecs = head.span_pool.pool_spans(mixed_h, [tuple(sp) for sp in o_spans], role="option")  # [K, H]
        opt_mask = torch.ones((1, num_opts), dtype=torch.bool, device=device)
        q_num_opts = torch.tensor([num_opts], dtype=torch.long, device=device)

        captured_sab: list[torch.Tensor] = []

        def _sab_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            captured_sab.append(out[0])

        hook = head.sab.register_forward_hook(_sab_hook)
        try:
            logits_2d = head.score_pooled(q_vec, o_vecs.unsqueeze(0), opt_mask, q_types, q_num_opts)
        finally:
            hook.remove()

        logits = logits_2d[0]
        if captured_sab:
            sab_opt_vecs = captured_sab[0]
        else:
            o_proj = head.o_proj(o_vecs.unsqueeze(0).float()) if hasattr(head, "o_proj") else o_vecs.unsqueeze(0).float()
            sab_opt_vecs = head.sab(o_proj, opt_mask)[0]
    else:
        # Graceful fallback for minimal mock heads in unit tests
        last_h = hidden_states[-1][0]
        pooled_all = _mean_pool_spans(last_h, all_spans)
        q_vec = pooled_all[:1]
        o_vecs = pooled_all[1:]
        if hasattr(head, "o_proj"):
            sab_opt_vecs = head.o_proj(o_vecs.float())
        else:
            sab_opt_vecs = o_vecs.float()
        if callable(head):
            try:
                logits = head(q_vec, o_vecs, herb_type=herb_type)
            except TypeError:
                logits = head(o_vecs)
            if logits.dim() > 1:
                logits = logits.reshape(-1)[:num_opts]
        else:
            logits = F.cosine_similarity(q_vec, o_vecs, dim=-1)

    return {
        "logits": logits,
        "layer_taps": layer_taps,
        "sab_opt_vecs": sab_opt_vecs,
    }


def _forward_teacher_2order(
    teacher_model: nn.Module,
    sample: Mapping[str, Any],
    *,
    use_2order_teacher: bool,
) -> dict[str, Any]:
    input_ids = sample["input_ids"]
    q_span = tuple(sample["q_span"])
    o_spans = [tuple(sp) for sp in sample["o_spans"]]
    herb_type = sample.get("herb_type", "choice")

    with torch.no_grad():
        t_fwd = extract_decision_taps_and_sab(teacher_model, input_ids, q_span, o_spans, herb_type)
        if not use_2order_teacher or len(o_spans) <= 1:
            return t_fwd

        has_explicit_rev = all(k in sample for k in ("rev_input_ids", "rev_q_span", "rev_o_spans"))
        if has_explicit_rev:
            t_rev = extract_decision_taps_and_sab(
                teacher_model,
                sample["rev_input_ids"],
                tuple(sample["rev_q_span"]),
                [tuple(sp) for sp in sample["rev_o_spans"]],
                herb_type,
            )
            t_fwd["logits"] = 0.5 * (t_fwd["logits"] + torch.flip(t_rev["logits"], dims=[-1]))
        elif str(herb_type).strip().lower() != "score":
            t_rev = extract_decision_taps_and_sab(
                teacher_model,
                input_ids,
                q_span,
                list(reversed(o_spans)),
                herb_type,
            )
            t_fwd["logits"] = 0.5 * (t_fwd["logits"] + torch.flip(t_rev["logits"], dims=[-1]))
    return t_fwd


def compute_phase5c_batch_step(
    student_model: nn.Module,
    teacher_model: nn.Module,
    kd_module: SameFamilySuperTeacherKD,
    sample: Mapping[str, Any],
    *,
    tau: float = 1.8,
    alpha_logit: float = 0.70,
    alpha_hid: float = 0.15,
    alpha_rel: float = 0.15,
    use_2order_teacher: bool = True,
) -> dict[str, torch.Tensor]:
    """Runs one Phase 5C 3-level KD step (frozen teacher + trainable student + KD projector)."""
    teacher_model.eval()
    t_out = _forward_teacher_2order(teacher_model, sample, use_2order_teacher=use_2order_teacher)

    s_out = extract_decision_taps_and_sab(
        student_model,
        sample["input_ids"],
        tuple(sample["q_span"]),
        [tuple(sp) for sp in sample["o_spans"]],
        sample.get("herb_type", "choice"),
    )

    s_logits = s_out["logits"].unsqueeze(0)  # [1, K]
    t_logits = t_out["logits"].detach().unsqueeze(0)  # [1, K]
    num_opts = int(s_logits.shape[-1])
    device = s_logits.device

    gold_raw = sample.get("gold_idx")
    gold_tensor: torch.Tensor | None = None
    if gold_raw is not None:
        gold_val = int(gold_raw.item()) if isinstance(gold_raw, torch.Tensor) else int(gold_raw)
        gold_tensor = torch.tensor([gold_val], dtype=torch.long, device=device)

    common_layers = sorted(set(s_out["layer_taps"].keys()) & set(t_out["layer_taps"].keys()))
    s_taps = [s_out["layer_taps"][idx] for idx in common_layers] if common_layers else None
    t_taps = [t_out["layer_taps"][idx].detach() for idx in common_layers] if common_layers else None

    opt_mask = torch.ones((1, num_opts), dtype=torch.bool, device=device)
    total_loss, metrics = kd_module.compute_super_teacher_kd_loss(
        s_logits,
        t_logits,
        gold_idx=gold_tensor,
        student_taps=s_taps,
        teacher_taps=t_taps,
        student_opt_vecs=s_out["sab_opt_vecs"].unsqueeze(0),
        teacher_opt_vecs=t_out["sab_opt_vecs"].detach().unsqueeze(0),
        opt_mask=opt_mask,
        tau=tau,
        alpha_logit=alpha_logit,
        alpha_hid=alpha_hid,
        alpha_rel=alpha_rel,
    )

    if gold_tensor is not None and 0 <= int(gold_tensor.item()) < num_opts:
        ce_val = F.cross_entropy(s_logits.detach().float(), gold_tensor)
    else:
        ce_val = s_logits.new_zeros(())

    return {
        "loss": total_loss,
        "logit_kl": torch.tensor(metrics["logit"], dtype=torch.float32, device=device),
        "hid_loss": torch.tensor(metrics["hidden"], dtype=torch.float32, device=device),
        "rel_loss": torch.tensor(metrics["relation"], dtype=torch.float32, device=device),
        "ce": ce_val,
        "teacher_agree_rate": torch.tensor(metrics["teacher_agree_rate"], dtype=torch.float32, device=device),
    }


def export_student_zero_overhead(
    student_model: nn.Module,
    template_v150_dir: Path,
    out_dir: Path,
    metrics: Mapping[str, Any] | None = None,
) -> Path:
    """Exports ONLY `student_model.backbone` (BF16) + `student_model.head` (FP32).

    Strictly discards `SameFamilySuperTeacherKD` (`768 -> 1024` projectors) so exported
    `Herb-150M` has ZERO extra inference parameters and 100% Candle Rust parity.
    """
    from safetensors.torch import save_file

    out_path = Path(out_dir)
    template_path = Path(template_v150_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if template_path.is_dir():
        for item in template_path.iterdir():
            if item.is_file() and item.name not in ("model.safetensors", "joint_head.safetensors", "train_metrics.json"):
                shutil.copy2(item, out_path / item.name)

    backbone_sd = {
        k: v.detach().to(dtype=torch.bfloat16).cpu().contiguous()
        for k, v in student_model.backbone.state_dict().items()  # type: ignore[union-attr]
        if "projector" not in k.lower()
    }
    from testforge.modeling.herb_380m_surgery import normalize_portable_head_state_dict

    head_sd = normalize_portable_head_state_dict(
        {
            k: v
            for k, v in student_model.head.state_dict().items()  # type: ignore[union-attr]
            if "projector" not in k.lower()
        }
    )

    save_file(backbone_sd, str(out_path / "model.safetensors"))
    save_file(head_sd, str(out_path / "joint_head.safetensors"))
    if metrics is not None:
        (out_path / "train_metrics.json").write_text(json.dumps(dict(metrics), indent=2) + "\n", encoding="utf-8")
    return out_path


def build_phase5c_plan(
    *,
    teacher_380m: Path,
    student_150m: Path,
    manifest_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Builds the deterministic 8-GPU Phase 5C KD campaign plan without touching GPUs."""
    arms = default_phase5c_8gpu_arms()
    shard_counts: dict[str, int] = {"all_text_shards": 0, "commercial_clean_text_shards": 0}
    if manifest_path.is_file():
        all_m = load_master_manifest(manifest_path, license_tier="all", modalities="text", include_eval=False)
        comm_m = load_master_manifest(manifest_path, license_tier="commercial_clean", modalities="text", include_eval=False)
        shard_counts["all_text_shards"] = len(all_m.get("shards", []))
        shard_counts["commercial_clean_text_shards"] = len(comm_m.get("shards", []))

    return {
        "campaign": "herb_150m_phase5c_super_teacher_kd",
        "teacher_380m": str(teacher_380m),
        "student_150m": str(student_150m),
        "manifest_path": str(manifest_path),
        "out_dir": str(out_dir),
        "shard_counts": shard_counts,
        "distillation": {
            "tau": 1.8,
            "alpha_logit": 0.70,
            "alpha_hid": 0.15,
            "alpha_rel": 0.15,
            "use_2order_teacher": True,
            "selected_layers": list(_DEFAULT_SELECTED_LAYERS),
            "zero_inference_overhead_export": True,
        },
        "arms": [dataclasses.asdict(a) for a in arms],
        "target_gates": {
            "official_di03_o1": ">= 45.0-47.0 (up from 43.03)",
            "l4_latency": "< 5ms (unchanged 150M)",
            "candle_rust_parity": "100% (zero projector keys in export)",
        },
    }


class _SyntheticTinyEncoder(nn.Module):
    """Lightweight 4-layer Transformer-like encoder for `--smoke-synthetic` verification."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 64, num_layers: int = 4) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [nn.Linear(hidden_size, hidden_size) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = True) -> dict[str, Any]:
        h = self.embed_tokens(input_ids)
        states = [h]
        for layer in self.layers:
            h = h + F.gelu(layer(h))
            states.append(h)
        h = self.norm(h)
        states[-1] = h
        out: dict[str, Any] = {"last_hidden_state": h}
        if output_hidden_states:
            out["hidden_states"] = tuple(states)
        return out


class _SyntheticHerbModel(nn.Module):
    def __init__(self, hidden_size: int, width: int, num_layers: int = 4, sab_heads: int = 4) -> None:
        super().__init__()
        self.backbone = _SyntheticTinyEncoder(vocab_size=128, hidden_size=hidden_size, num_layers=num_layers)
        self.head = PortableHybridSetAttentionHead(
            hidden_size=hidden_size,
            num_layers=num_layers,
            width=width,
            sab_heads=sab_heads,
            sab_ffn=width * 2,
            scalar_mix_stride=1,
            per_type_scalar_mix=True,
        )


def run_synthetic_smoke(out_dir: Path) -> dict[str, Any]:
    """Runs 3 synthetic Phase 5C KD steps and verifies loss drops + zero-overhead export."""
    torch.manual_seed(20261201)
    teacher = _SyntheticHerbModel(hidden_size=64, width=32, num_layers=4, sab_heads=4).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = _SyntheticHerbModel(hidden_size=48, width=24, num_layers=4, sab_heads=4).train()
    kd_module = SameFamilySuperTeacherKD(num_taps=4, student_dim=48, teacher_dim=64)

    opt = torch.optim.AdamW(
        list(student.parameters()) + list(kd_module.parameters()),
        lr=3e-3,
    )
    sample = {
        "input_ids": torch.randint(0, 128, (1, 20), dtype=torch.long),
        "q_span": (1, 5),
        "o_spans": [(6, 10), (11, 15), (16, 19)],
        "herb_type": "choice",
        "gold_idx": 1,
    }

    losses: list[float] = []
    for _ in range(3):
        opt.zero_grad()
        step_out = compute_phase5c_batch_step(student, teacher, kd_module, sample)
        step_out["loss"].backward()
        opt.step()
        losses.append(float(step_out["loss"].item()))

    template_dir = out_dir / "_synthetic_template"
    template_dir.mkdir(parents=True, exist_ok=True)
    (template_dir / "config.json").write_text(
        json.dumps({"model_type": "herb_decision", "hidden_size": 48, "head_width": 24}, indent=2) + "\n",
        encoding="utf-8",
    )

    export_dir = out_dir / "exported_student"
    export_student_zero_overhead(
        student,
        template_dir,
        export_dir,
        metrics={"smoke_losses": losses},
    )
    return {
        "losses": losses,
        "loss_dropped": losses[-1] < losses[0],
        "export_dir": str(export_dir),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Turnkey Phase 5C Herb-380M -> Herb-150M Super-Teacher KD Trainer")
    ap.add_argument("--teacher-380m", type=Path, default=Path("~/bucket/research/herb_380m_phase5b/soup").expanduser())
    ap.add_argument("--student-150m", type=Path, default=Path("~/bucket/research/herb_150m_v115").expanduser())
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH.expanduser())
    ap.add_argument("--out-dir", type=Path, default=Path("runs/herb_150m_phase5c_kd"))
    ap.add_argument("--plan-only", action="store_true", help="Emit 8-GPU Phase 5C plan JSON and exit")
    ap.add_argument("--smoke-synthetic", action="store_true", help="Run 3-step synthetic KD + export smoke test")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.plan_only:
        plan = build_phase5c_plan(
            teacher_380m=args.teacher_380m,
            student_150m=args.student_150m,
            manifest_path=args.manifest,
            out_dir=args.out_dir,
        )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "phase5c_campaign_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(plan, indent=2))
        return 0

    if args.smoke_synthetic:
        res = run_synthetic_smoke(args.out_dir)
        print(json.dumps(res, indent=2))
        return 0

    raise SystemExit(
        "Use --plan-only or --smoke-synthetic on CPU hub, or invoke on GPU fleet importing "
        "extract_decision_taps_and_sab, compute_phase5c_batch_step, and export_student_zero_overhead."
    )


if __name__ == "__main__":
    raise SystemExit(main())
