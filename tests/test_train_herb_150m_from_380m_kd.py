"""Unit tests for Phase 5C Herb-380M -> Herb-150M Super-Teacher KD trainer & zero-overhead export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from testforge.training.herb_380m_kd import SameFamilySuperTeacherKD
from train_herb_150m_from_380m_kd import (
    _SyntheticHerbModel,
    compute_phase5c_batch_step,
    export_student_zero_overhead,
    extract_decision_taps_and_sab,
    main,
)


@pytest.mark.parametrize("herb_type", ["choice", "score", "noul"])
def test_extract_decision_taps_and_sab_shapes_teacher_and_student(herb_type: str) -> None:
    torch.manual_seed(7)
    teacher = _SyntheticHerbModel(hidden_size=64, width=32, num_layers=4, sab_heads=4)
    student = _SyntheticHerbModel(hidden_size=48, width=24, num_layers=4, sab_heads=4)

    input_ids = torch.randint(0, 128, (1, 18), dtype=torch.long)
    q_span = (1, 4)
    o_spans = [(5, 8), (9, 12), (13, 17)]
    k_opts = len(o_spans)

    t_out = extract_decision_taps_and_sab(teacher, input_ids, q_span, o_spans, herb_type)
    s_out = extract_decision_taps_and_sab(student, input_ids, q_span, o_spans, herb_type)

    assert t_out["logits"].shape == (k_opts,)
    assert s_out["logits"].shape == (k_opts,)
    assert t_out["sab_opt_vecs"].shape == (k_opts, 32)
    assert s_out["sab_opt_vecs"].shape == (k_opts, 24)
    assert set(t_out["layer_taps"].keys()) == {0, 1, 2, 3}
    assert set(s_out["layer_taps"].keys()) == {0, 1, 2, 3}
    for idx in (0, 1, 2, 3):
        assert t_out["layer_taps"][idx].shape == (1 + k_opts, 64)
        assert s_out["layer_taps"][idx].shape == (1 + k_opts, 48)


def test_extract_decision_taps_and_sab_tiny_mock_head_fallback() -> None:
    class _MockBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 16)
            self.layers = nn.ModuleList([nn.Linear(16, 16) for _ in range(4)])

        def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = True):
            h = self.emb(input_ids)
            hs = [h]
            for layer in self.layers:
                h = layer(h)
                hs.append(h)
            return {"hidden_states": tuple(hs), "last_hidden_state": h}

    class _MockHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.o_proj = nn.Linear(16, 8, bias=False)

        def forward(self, q_vec: torch.Tensor, o_vecs: torch.Tensor, herb_type: str = "choice") -> torch.Tensor:
            del herb_type
            return (q_vec * o_vecs).sum(dim=-1)

    model = nn.Module()
    model.backbone = _MockBackbone()
    model.head = _MockHead()

    out = extract_decision_taps_and_sab(
        model,
        torch.randint(0, 32, (1, 10)),
        (1, 3),
        [(4, 6), (7, 9)],
        "choice",
    )
    assert out["logits"].shape == (2,)
    assert out["sab_opt_vecs"].shape == (2, 8)
    assert out["layer_taps"][3].shape == (3, 16)


def test_compute_phase5c_batch_step_gradients_and_losses() -> None:
    torch.manual_seed(11)
    teacher = _SyntheticHerbModel(hidden_size=64, width=32, num_layers=4, sab_heads=4).eval()
    student = _SyntheticHerbModel(hidden_size=48, width=24, num_layers=4, sab_heads=4).train()
    kd_module = SameFamilySuperTeacherKD(num_taps=4, student_dim=48, teacher_dim=64)

    sample = {
        "input_ids": torch.randint(0, 128, (1, 20), dtype=torch.long),
        "q_span": (1, 5),
        "o_spans": [(6, 10), (11, 15), (16, 19)],
        "herb_type": "choice",
        "gold_idx": 1,
    }

    out = compute_phase5c_batch_step(
        student,
        teacher,
        kd_module,
        sample,
        tau=1.8,
        alpha_logit=0.70,
        alpha_hid=0.15,
        alpha_rel=0.15,
        use_2order_teacher=True,
    )

    for key in ("loss", "logit_kl", "hid_loss", "rel_loss", "ce"):
        assert key in out
        assert torch.isfinite(out[key])
    assert out["logit_kl"].item() > 0.0
    assert out["hid_loss"].item() > 0.0
    assert out["rel_loss"].item() > 0.0

    out["loss"].backward()

    student_grads = [p.grad.abs().sum().item() for p in student.parameters() if p.grad is not None]
    proj_grads = [p.grad.abs().sum().item() for p in kd_module.hidden_projector.parameters() if p.grad is not None]
    teacher_grads = [p.grad for p in teacher.parameters() if p.grad is not None]

    assert len(student_grads) > 0 and sum(student_grads) > 0.0
    assert len(proj_grads) > 0 and sum(proj_grads) > 0.0
    assert len(teacher_grads) == 0


def test_export_student_zero_overhead_drops_projectors(tmp_path: Path) -> None:
    from safetensors.torch import load_file

    student = _SyntheticHerbModel(hidden_size=48, width=24, num_layers=4, sab_heads=4)
    template_dir = tmp_path / "template_v150"
    template_dir.mkdir()
    (template_dir / "config.json").write_text('{"model_type": "herb_decision", "hidden_size": 48}\n', encoding="utf-8")
    (template_dir / "tokenizer.json").write_text("{}\n", encoding="utf-8")

    out_dir = tmp_path / "exported_v150"
    export_student_zero_overhead(
        student,
        template_dir,
        out_dir,
        metrics={"di03": 46.2},
    )

    assert (out_dir / "model.safetensors").is_file()
    assert (out_dir / "joint_head.safetensors").is_file()
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "tokenizer.json").is_file()
    assert json.loads((out_dir / "train_metrics.json").read_text(encoding="utf-8"))["di03"] == 46.2

    bb_sd = load_file(str(out_dir / "model.safetensors"))
    hd_sd = load_file(str(out_dir / "joint_head.safetensors"))
    assert all("projector" not in k.lower() for k in bb_sd)
    assert all("projector" not in k.lower() for k in hd_sd)
    assert all(v.dtype == torch.bfloat16 for v in bb_sd.values())
    assert all(v.dtype == torch.float32 for v in hd_sd.values())


def test_cli_plan_only_and_smoke_synthetic(tmp_path: Path) -> None:
    plan_out = tmp_path / "plan_out"
    rc_plan = main(["--out-dir", str(plan_out), "--plan-only"])
    assert rc_plan == 0
    plan_json = plan_out / "phase5c_campaign_plan.json"
    assert plan_json.is_file()
    plan = json.loads(plan_json.read_text(encoding="utf-8"))
    assert len(plan["arms"]) == 8
    assert plan["distillation"]["zero_inference_overhead_export"] is True

    smoke_out = tmp_path / "smoke_out"
    rc_smoke = main(["--out-dir", str(smoke_out), "--smoke-synthetic"])
    assert rc_smoke == 0
    assert (smoke_out / "exported_student" / "model.safetensors").is_file()
    assert (smoke_out / "exported_student" / "joint_head.safetensors").is_file()
