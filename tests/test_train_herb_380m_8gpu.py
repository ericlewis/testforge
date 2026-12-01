"""Unit tests for Phase 5B Herb-380M 8-GPU campaign planner, layerwise LR, KD loss, and souping."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from train_herb_380m_8gpu import (
    build_campaign_plan,
    build_layerwise_param_groups,
    compute_decision_kd_step_loss,
    default_8gpu_campaign_arms,
    soup_herb_380m_checkpoints,
)


class _Tiny380M(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.embed_tokens = nn.Embedding(32, 16)
        self.backbone.layers = nn.ModuleList([nn.Linear(16, 16) for _ in range(6)])
        self.backbone.norm = nn.LayerNorm(16)
        self.head = nn.Linear(16, 4)


def test_default_8gpu_campaign_arms_balanced() -> None:
    arms = default_8gpu_campaign_arms()
    assert len(arms) == 8
    assert [a.gpu_id for a in arms] == list(range(8))
    assert sum(1 for a in arms if a.license_tier == "all") == 4
    assert sum(1 for a in arms if a.license_tier == "commercial_clean") == 4


def test_build_layerwise_param_groups_decay_and_freeze() -> None:
    m = _Tiny380M()
    groups = build_layerwise_param_groups(
        m,
        lr_backbone=2.0e-5,
        lr_head=2.0e-4,
        layer_decay=0.90,
        num_layers=6,
        freeze_below_layer=2,
    )
    assert not m.backbone.embed_tokens.weight.requires_grad
    assert not m.backbone.layers[0].weight.requires_grad
    assert not m.backbone.layers[1].weight.requires_grad
    assert m.backbone.layers[2].weight.requires_grad
    assert m.head.weight.requires_grad

    lrs = {g["lr"] for g in groups}
    assert round(2.0e-4, 10) in lrs
    assert round(2.0e-5, 10) in lrs
    assert any(lr < 2.0e-5 for lr in lrs)


def test_compute_decision_kd_step_loss_gold_gating_and_perm() -> None:
    s = torch.tensor([0.2, 1.5, -0.3, 0.0], requires_grad=True)
    # Matching teacher agrees with gold=1 -> KD active
    out_match = compute_decision_kd_step_loss(
        s,
        gold_idx=1,
        teacher_probs=[0.05, 0.80, 0.10, 0.05],
        rev_logits=torch.flip(s, dims=[-1]) + torch.tensor([0.2, -0.1, 0.05, -0.15]),
        alpha_kd=0.75,
        kd_tau=1.8,
        perm_weight=0.25,
    )
    assert out_match["kd"].item() > 0.0
    assert out_match["perm"].item() > 0.0
    out_match["loss"].backward()
    assert s.grad is not None and s.grad.abs().sum().item() > 0.0

    # Disagreeing teacher (argmax=0 != gold=1) -> gold-gated OFF, kd == 0
    s2 = torch.tensor([0.2, 1.5, -0.3, 0.0], requires_grad=True)
    out_disagree = compute_decision_kd_step_loss(
        s2,
        gold_idx=1,
        teacher_probs=[0.85, 0.05, 0.05, 0.05],
        alpha_kd=0.75,
    )
    assert out_disagree["kd"].item() == 0.0
    assert torch.allclose(out_disagree["loss"], out_disagree["ce"])


def test_soup_herb_380m_checkpoints(tmp_path: Path) -> None:
    from safetensors.torch import load_file, save_file

    c1 = tmp_path / "ckpt1"
    c2 = tmp_path / "ckpt2"
    out = tmp_path / "soup"
    for d, val in ((c1, 1.0), (c2, 3.0)):
        d.mkdir()
        (d / "config.json").write_text('{"hidden_size": 1024}\n', encoding="utf-8")
        save_file({"w": torch.full((4, 4), val, dtype=torch.bfloat16)}, str(d / "model.safetensors"))
        save_file({"h": torch.full((4,), val, dtype=torch.float32)}, str(d / "joint_head.safetensors"))

    soup_herb_380m_checkpoints([c1, c2], out)
    sd_b = load_file(str(out / "model.safetensors"))
    sd_h = load_file(str(out / "joint_head.safetensors"))
    assert torch.allclose(sd_b["w"].float(), torch.full((4, 4), 2.0), atol=1e-2)
    assert torch.allclose(sd_h["h"], torch.full((4,), 2.0), atol=1e-5)
    assert (out / "config.json").is_file()


def test_build_campaign_plan_reads_real_master_manifest_when_present(tmp_path: Path) -> None:
    manifest = Path("~/bucket/data_packs/typed_decisions_master_v1/manifest.json").expanduser()
    plan = build_campaign_plan(
        init_dir=tmp_path / "init",
        manifest_path=manifest,
        out_root=tmp_path / "out",
    )
    assert len(plan["arms"]) == 8
    if manifest.is_file():
        assert plan["shard_counts"]["all_text_shards"] > 0
        assert plan["shard_counts"]["commercial_clean_text_shards"] > 0


def test_launch_herb_380m_8gpu_sh_safety_rails() -> None:
    import os
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    launcher = repo_root / "scripts" / "launch_herb_380m_8gpu.sh"
    assert launcher.is_file()
    assert os.access(launcher, os.X_OK), "launch_herb_380m_8gpu.sh must be executable"
    subprocess.run(["bash", "-n", str(launcher)], check=True)

    text = launcher.read_text(encoding="utf-8")
    assert "/dev/shm/herb_380m_8gpu" in text
    assert 'trap \'echo FAIL > "$WORK_ROOT/campaign.done"\' ERR' in text
    assert "buckets sync" in text
    assert "native_di03_8gpu.py" in text
    assert "soup_H380_full" in text
    assert "soup_H380_comm" in text
    for arm in default_8gpu_campaign_arms():
        assert arm.name in text


def test_resolve_gold_index_and_extract_teacher_probs() -> None:
    from train_herb_380m_8gpu import _extract_teacher_probs, _resolve_gold_index

    perm_keys = ["__no_tool__", "calculate_rental_income"]
    gold_dict = {
        "probabilities": {"calculate_rental_income": 1.0, "__no_tool__": 0.0},
        "type": "choice",
        "label": "calculate_rental_income",
    }
    assert _resolve_gold_index("choice", gold_dict, perm_keys, None) == 1
    assert _resolve_gold_index("noul", {"label": "true"}, ["false", "true"], None) == 1
    assert _resolve_gold_index("noul", False, ["false", "true"], None) == 0

    nested_tp = {"tool_choice": {"calculate_rental_income": 0.9, "__no_tool__": 0.1}}
    assert _extract_teacher_probs({"teacher_probs": nested_tp}, perm_keys) == [0.1, 0.9]


def test_iter_training_examples_stratified_across_multiple_shards(tmp_path: Path) -> None:
    import json
    from train_herb_380m_8gpu import iter_training_examples

    shards = []
    for i in range(4):
        p = tmp_path / f"shard_{i}.jsonl"
        rows = [
            json.dumps({
                "id": f"s{i}_{j}",
                "pillar": "text_core",
                "modality": "text",
                "task_type": "choice",
                "state": {"shard": i, "idx": j},
                "question": f"Pick shard {i}?",
                "options": {"a": "alpha", "b": "beta"},
                "gold": "a",
                "media_refs": {},
                "license": "apache-2.0",
                "license_tier": "commercial_clean",
                "source": f"shard_{i}",
                "split": "train",
            })
            for j in range(50)
        ]
        p.write_text("\n".join(rows) + "\n", encoding="utf-8")
        shards.append({"path": str(p), "rel_path": f"shard_{i}.jsonl", "num_rows": 50, "schema_adapter": "canonical_v1"})

    exs = iter_training_examples(shards, max_examples=40, seed=42)
    assert len(exs) == 40
    seen_shards = {ex["raw"]["state"]["shard"] for ex in exs}
    assert seen_shards == {0, 1, 2, 3}, f"Expected all 4 shards represented, got {seen_shards}"


def test_build_cosine_lr_lambda_warmup_and_decay() -> None:
    from train_herb_380m_8gpu import build_cosine_lr_lambda

    fn = build_cosine_lr_lambda(100, warmup_frac=0.10, min_lr_ratio=0.10)
    assert fn(0) == 0.1  # linear warmup step 1/10
    assert fn(9) == 1.0  # end of warmup
    assert 0.50 < fn(55) < 0.60  # mid cosine decay
    assert abs(fn(100) - 0.10) < 1e-6  # floor min_lr_ratio




