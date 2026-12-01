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


def test_build_phase5c_param_groups_zero_wd_and_llrd() -> None:
    from testforge.modeling.herb_foundation import HerbFoundationConfig, HerbFoundationForDecisions
    from testforge.training.herb_optim import HERB_PRETRAIN_ZERO_WD_PATTERNS
    from testforge.training.losses import audit_zero_wd_names
    from train_herb_150m_from_380m_kd import build_phase5c_param_groups

    cfg = HerbFoundationConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        head_width=16,
        sab_heads=2,
        sab_ffn=32,
        scalar_mix_stride=2,
    )
    student = HerbFoundationForDecisions(cfg)
    kd = SameFamilySuperTeacherKD(num_taps=3, student_dim=32, teacher_dim=48)

    groups_s1 = build_phase5c_param_groups(student, kd, lr_head=1e-3, backbone_trainable=False)
    assert audit_zero_wd_names(groups_s1, patterns=HERB_PRETRAIN_ZERO_WD_PATTERNS) == []
    assert all(not p.requires_grad for p in student.backbone.parameters())

    groups_s2 = build_phase5c_param_groups(student, kd, lr_backbone=2e-5, lr_head=2e-4, backbone_trainable=True)
    assert audit_zero_wd_names(groups_s2, patterns=HERB_PRETRAIN_ZERO_WD_PATTERNS) == []
    assert all(p.requires_grad for p in student.backbone.parameters())
    lrs = sorted({g["lr"] for g in groups_s2})
    assert len(lrs) >= 4  # LLRD across layers + embed + head


def test_load_phase5c_training_rows_manifest_and_blocklist(tmp_path: Path) -> None:
    from train_herb_150m_from_380m_kd import load_phase5c_training_rows

    pack = tmp_path / "cluster_h_clean_slate_v1.jsonl"
    rows = [
        {
            "id": "r1",
            "state": {"x": 1},
            "questions": [{"id": "q0", "type": "choice", "prompt": "Pick one", "options": ["a", "b"]}],
            "gold": "a",
            "license_tier": "commercial_clean",
            "source_path": "stage3_ready/good.parquet",
        },
        {
            "id": "r_tainted",
            "state": {"x": 2},
            "questions": [{"id": "q0", "type": "choice", "prompt": "Leak", "options": ["a", "b"]}],
            "gold": "b",
            "license_tier": "research_kd",
            "source_path": "data_packs/vela3_gold_gated_32k_cluster_e.parquet",
        },
        {
            "id": "r_kd",
            "state": {"x": 3},
            "questions": [{"id": "q0", "type": "noul", "prompt": "True?"}],
            "gold": True,
            "license_tier": "research_kd",
            "source_path": "stage1/karpo.parquet",
        },
    ]
    pack.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": "1.0",
                "shards": [
                    {
                        "id": "clean_h",
                        "rel_path": "cluster_h_clean_slate_v1.parquet",  # non-existent to test missing skip below
                    },
                    {
                        "id": "clean_jsonl",
                        "rel_path": "cluster_h_clean_slate_v1.jsonl",
                        "role": "train",
                        "modality": "text",
                        "license": "apache-2.0",
                        "license_tier": "commercial_clean",
                        "firewall_status": "train_cleared",
                        "schema_adapter": "stage_decision_v1",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    loaded_comm = load_phase5c_training_rows(
        unified_pack=pack,
        manifest_path=manifest_path,
        license_tier="commercial_clean",
        max_examples=10,
    )
    assert len(loaded_comm) == 1
    assert loaded_comm[0]["gold"] == "a"

    loaded_all = load_phase5c_training_rows(
        unified_pack=pack,
        manifest_path=manifest_path,
        license_tier="all",
        max_examples=10,
    )
    assert len(loaded_all) == 2  # tainted vela3 row strictly dropped

    loaded_manifest = load_phase5c_training_rows(
        unified_pack=None,
        manifest_path=manifest_path,
        license_tier="commercial_clean",
        max_examples=10,
        bucket_root=tmp_path,
    )
    assert len(loaded_manifest) == 1

    tainted_path = tmp_path / "vela3_gold_gated_32k_cluster_e.jsonl"
    tainted_path.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Blocked source path"):
        load_phase5c_training_rows(
            unified_pack=tainted_path,
            manifest_path=manifest_path,
            license_tier="all",
            max_examples=5,
        )


def test_run_arm_phase5c_kd_real_foundation_models_and_soup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types
    import transformers
    from safetensors.torch import load_file
    from testforge.modeling.herb_foundation import HerbFoundationConfig, HerbFoundationForDecisions, export_herb_bundle
    from train_herb_150m_from_380m_kd import Phase5CArmSpec, run_arm_phase5c_kd, soup_phase5c_checkpoints

    class _DummyTok:
        bos_token_id = 0
        sep_token_id = 15

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [20 + (ord(c) % 80) for c in text[:24]] or [21]

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", staticmethod(lambda *a, **kw: _DummyTok()))

    t_cfg = HerbFoundationConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        head_width=32,
        sab_heads=4,
        sab_ffn=64,
        scalar_mix_stride=2,
    )
    s_cfg = HerbFoundationConfig(
        vocab_size=128,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=6,
        num_attention_heads=3,
        num_key_value_heads=3,
        head_dim=16,
        head_width=24,
        sab_heads=4,
        sab_ffn=48,
        scalar_mix_stride=2,
    )
    t_dir = tmp_path / "teacher_380m"
    s_dir = tmp_path / "student_150m"
    export_herb_bundle(HerbFoundationForDecisions(t_cfg), t_dir)
    export_herb_bundle(HerbFoundationForDecisions(s_cfg), s_dir)
    (t_dir / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    (s_dir / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    (t_dir / "modeling_herb.py").write_text("# dummy wrapper\n", encoding="utf-8")

    pack = tmp_path / "unified_pack.jsonl"
    samples = [
        {
            "id": f"ex_{i}",
            "state": {"status": "ok", "idx": i},
            "questions": [{"id": "q0", "type": "choice", "prompt": "Select best", "options": ["alpha", "beta", "gamma"]}],
            "gold": "alpha" if i % 2 == 0 else "beta",
            "license_tier": "commercial_clean",
        }
        for i in range(6)
    ]
    pack.write_text("\n".join(json.dumps(r) for r in samples) + "\n", encoding="utf-8")

    out_dir = tmp_path / "phase5c_run"
    arm0 = Phase5CArmSpec("arm_test_0", gpu_id=0, license_tier="commercial_clean", steps=2, head_warmup_steps=1)
    arm1 = Phase5CArmSpec("arm_test_1", gpu_id=0, license_tier="commercial_clean", steps=2, head_warmup_steps=1, seed=99)

    m0 = run_arm_phase5c_kd(
        arm0,
        teacher_ref=t_dir,
        student_ref=s_dir,
        unified_pack=pack,
        manifest_path=tmp_path / "unused_manifest.json",
        out_dir=out_dir,
        grad_accum=2,
        max_seq_len=128,
    )
    m1 = run_arm_phase5c_kd(
        arm1,
        teacher_ref=t_dir,
        student_ref=s_dir,
        unified_pack=pack,
        manifest_path=tmp_path / "unused_manifest.json",
        out_dir=out_dir,
        grad_accum=2,
        max_seq_len=128,
    )
    assert m0["zero_wd_violations"] == 0
    assert m0["common_taps"] == [1, 3, 5]
    assert m0["fp8_post_quant_snr"]["mean_snr_db"] > 20.0
    assert (out_dir / "arm_test_0" / "modeling_herb.py").is_file()
    assert (out_dir / "arm_test_0" / "decision_config.json").is_file()
    assert (out_dir / "arm_test_0" / "joint_head_config.json").is_file()

    jh_sd = load_file(str(out_dir / "arm_test_0" / "joint_head.safetensors"))
    assert jh_sd["rank_gate"].shape == ()
    assert jh_sd["rank_gate"].dtype == torch.float32
    assert all("projector" not in k.lower() for k in jh_sd)

    soup_dir = soup_phase5c_checkpoints([out_dir / "arm_test_0", out_dir / "arm_test_1"], out_dir / "soup_test")
    soup_jh = load_file(str(soup_dir / "joint_head.safetensors"))
    assert soup_jh["rank_gate"].shape == ()
    assert soup_jh["rank_gate"].dtype == torch.float32

    # Verify launcher-compatible CLI flags (--arm, --teacher-dir, --student-dir, --bucket-root, --out-dir)
    from train_herb_150m_from_380m_kd import main

    cli_manifest = tmp_path / "cli_manifest.json"
    cli_manifest.write_text(
        json.dumps(
            {
                "version": "1.0",
                "shards": [
                    {
                        "id": "cli_pack",
                        "rel_path": "unified_pack.jsonl",
                        "role": "train",
                        "modality": "text",
                        "license": "apache-2.0",
                        "license_tier": "commercial_clean",
                        "firewall_status": "train_cleared",
                        "schema_adapter": "stage_decision_v1",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    cli_arm_dir = out_dir / "h150_kd_comm_s5"
    rc_cli = main(
        [
            "--arm",
            "h150_kd_comm_s5",
            "--teacher-dir",
            str(t_dir),
            "--student-dir",
            str(s_dir),
            "--manifest",
            str(cli_manifest),
            "--bucket-root",
            str(tmp_path),
            "--out-dir",
            str(cli_arm_dir),
            "--steps",
            "1",
            "--head-warmup-steps",
            "1",
            "--grad-accum",
            "2",
            "--max-seq-len",
            "128",
        ]
    )
    assert rc_cli == 0
    assert (cli_arm_dir / "model.safetensors").is_file()
    assert not (cli_arm_dir / "h150_kd_comm_s5").exists()  # no double-nesting when out_dir ends with arm name


def test_cluster_h_phase_b_arms_and_ultrabert_null_config_loading(tmp_path: Path) -> None:
    from safetensors.torch import save_file
    from testforge.modeling.herb_foundation import HerbFoundationConfig, HerbFoundationModel
    from train_herb_150m_from_380m_kd import (
        _load_foundation_config_and_state,
        _resolve_arm_spec,
        cluster_h_phase_b_arms,
    )

    arms = cluster_h_phase_b_arms()
    assert len(arms) == 8
    assert [a.gpu_id for a in arms] == list(range(8))
    assert all(a.license_tier == "all" for a in arms)
    assert {"wsd_1sqrt", "cosine"} <= {a.schedule for a in arms}
    assert len({a.lr_backbone for a in arms}) >= 3
    assert len({a.tau for a in arms}) >= 3
    assert len({(a.alpha_logit, a.alpha_hid, a.alpha_rel) for a in arms}) >= 4
    assert len({a.steps for a in arms}) >= 3

    # Default --arm resolution must find Cluster H arm names without --campaign flag
    for arm in arms:
        assert _resolve_arm_spec(arm.name, None) == arm

    # Plan-only with --campaign cluster_h emits all 8 Cluster H arms
    plan_dir = tmp_path / "cluster_h_plan"
    assert main(["--plan-only", "--campaign", "cluster_h", "--manifest", str(tmp_path / "missing.json"), "--out-dir", str(plan_dir)]) == 0
    plan = json.loads((plan_dir / "phase5c_campaign_plan.json").read_text(encoding="utf-8"))
    assert [a["name"] for a in plan["arms"]] == [a.name for a in arms]

    # Simulate dmis-lab/UltraBERT-150M config.json (max_position_embeddings: null) + ultrabert.* keys + MLM head
    ub_dir = tmp_path / "ultrabert_clean_base"
    ub_dir.mkdir(parents=True)
    cfg = HerbFoundationConfig(
        vocab_size=256,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        attention_windows=[128, None],
        rope_theta=[10000.0, 2560000.0],
    )
    raw_cfg = cfg.to_dict()
    raw_cfg["max_position_embeddings"] = None
    (ub_dir / "config.json").write_text(json.dumps(raw_cfg, indent=2) + "\n", encoding="utf-8")

    bb = HerbFoundationModel(cfg)
    raw_sd = {f"ultrabert.{k}": v for k, v in bb.state_dict().items()}
    raw_sd["cls.weight"] = torch.zeros(256, 48)
    raw_sd["head.linear1.weight"] = torch.zeros(48, 48)
    raw_sd["head.linear2.weight"] = torch.zeros(48, 48)
    save_file(raw_sd, str(ub_dir / "model.safetensors"))

    loaded_cfg, loaded_bb_sd, loaded_head_sd, _ = _load_foundation_config_and_state(
        ub_dir, default_tier="herb_150m"
    )
    assert loaded_cfg.max_position_embeddings == 32768
    assert loaded_head_sd is None
    assert "cls.weight" not in loaded_bb_sd
    assert "head.linear1.weight" not in loaded_bb_sd
    assert set(loaded_bb_sd.keys()) == set(bb.state_dict().keys())



