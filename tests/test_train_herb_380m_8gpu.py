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


def test_build_lr_lambda_wsd_1sqrt_and_cluster_h_arms() -> None:
    from train_herb_380m_8gpu import build_lr_lambda, cluster_h_phase_a_arms

    fn = build_lr_lambda(100, schedule_type="wsd_1sqrt", warmup_frac=0.05, stable_frac=0.75, min_lr_ratio=0.05)
    assert 0.15 < fn(0) < 0.25  # step 1/5 warmup
    assert abs(fn(10) - 1.0) < 1e-6  # stable plateau
    assert abs(fn(70) - 1.0) < 1e-6  # still in stable plateau
    assert 0.05 <= fn(99) < 0.25  # cooled down

    arms = cluster_h_phase_a_arms()
    assert len(arms) == 8
    assert [a.gpu_id for a in arms] == list(range(8))
    assert all(1.5e-5 <= a.lr_backbone_s2 <= 2.5e-5 for a in arms)
    assert all(a.perm_weight >= 0.30 for a in arms)
    assert all(a.stage2_steps >= 8000 for a in arms)


def test_zero_wd_audit_stage1_and_stage2() -> None:
    from testforge.training.losses import audit_zero_wd_names
    from train_herb_380m_8gpu import build_head_param_groups, build_layerwise_param_groups

    class _TinyHerbWithScalars(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.Module()
            self.backbone.embed_tokens = nn.Embedding(32, 16)
            self.backbone.layers = nn.ModuleList([nn.Linear(16, 16) for _ in range(4)])
            self.backbone.norm = nn.LayerNorm(16)
            self.head = nn.Module()
            self.head.proj = nn.Linear(16, 16)
            self.head.rank_gate = nn.Parameter(torch.tensor(0.25))
            self.head.log_scale = nn.Parameter(torch.zeros(3))
            self.head.card_slope = nn.Parameter(torch.zeros(3))
            self.head.lin_gate = nn.Parameter(torch.zeros(3))
            self.head.q_query = nn.Parameter(torch.zeros(16))
            self.head.o_query = nn.Parameter(torch.zeros(16))

    m = _TinyHerbWithScalars()
    g1 = build_head_param_groups(m, lr_head=1.5e-3, weight_decay=0.01)
    assert audit_zero_wd_names(g1) == []
    zero_names_1 = {n for g in g1 if g["weight_decay"] == 0.0 for n in g["param_names"]}
    for must_zero in ("head.rank_gate", "head.log_scale", "head.card_slope", "head.lin_gate", "head.q_query", "head.o_query"):
        assert must_zero in zero_names_1

    g2 = build_layerwise_param_groups(m, lr_backbone=2.0e-5, lr_head=2.0e-4, num_layers=4)
    assert audit_zero_wd_names(g2) == []
    zero_names_2 = {n for g in g2 if g["weight_decay"] == 0.0 for n in g["param_names"]}
    assert "head.rank_gate" in zero_names_2


def test_iter_training_examples_two_tier_broad_core_dominance(tmp_path: Path) -> None:
    import json
    from train_herb_380m_8gpu import iter_training_examples

    def _mk_shard(fname: str, tag: str, n: int) -> dict:
        p = tmp_path / fname
        rows = [
            json.dumps({
                "id": f"{tag}_{j}",
                "pillar": "text_core",
                "modality": "text",
                "task_type": "choice",
                "state": {"tag": tag, "idx": j},
                "question": "Pick option?",
                "options": {"a": "alpha", "b": "beta"},
                "gold": "a",
                "media_refs": {},
                "license": "apache-2.0",
                "license_tier": "commercial_clean",
                "source": tag,
                "split": "train",
            })
            for j in range(n)
        ]
        p.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return {"path": str(p), "rel_path": fname, "num_rows": n, "schema_adapter": "canonical_v1"}

    shards = [_mk_shard("v19_stage1_broad.jsonl", "broad", 200)] + [
        _mk_shard(f"micro_spec_{i}.jsonl", f"spec_{i}", 100) for i in range(6)
    ]
    exs = iter_training_examples(shards, max_examples=150, seed=7, broad_tier_frac=0.72)
    broad_cnt = sum(1 for ex in exs if ex["raw"]["state"]["tag"] == "broad")
    assert broad_cnt >= 95, f"Expected >= 63% broad tier examples despite 6 micro-shards, got {broad_cnt}/{len(exs)}"


def test_launch_cluster_h_8gpu_sh_safety_rails() -> None:
    import os
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    launcher = repo_root / "scripts" / "launch_cluster_h_8gpu.sh"
    assert launcher.is_file()
    assert os.access(launcher, os.X_OK), "launch_cluster_h_8gpu.sh must be executable"
    subprocess.run(["bash", "-n", str(launcher)], check=True)

    text = launcher.read_text(encoding="utf-8")
    assert "OMP_NUM_THREADS=4" in text
    assert "eval_firewall_receipt.json" in text
    assert "firewall_text_hash_count" in text
    assert 'trap \'echo FAIL > "$WORK_ROOT/campaign.done"\' ERR' in text
    assert "cluster_h_clean_slate_campaign/phase_a_380m" in text
    assert "cluster_h_clean_slate_campaign/phase_b_150m" in text
    assert "dmis-lab/UltraBERT-150M" in text
    assert "cluster_h_phase_b_arms" in text
    assert "soup_ch_150m_top3" in text
    assert "di_fixed1k" in text and "48.0" in text
    from train_herb_380m_8gpu import cluster_h_phase_a_arms
    for arm in cluster_h_phase_a_arms():
        assert arm.name in text


def test_herb_380m_v2_arms_and_cli_overrides(tmp_path: Path) -> None:
    from train_herb_380m_8gpu import (
        apply_arm_overrides,
        build_campaign_plan,
        herb_380m_v2_arms,
        parse_args,
    )

    arms = herb_380m_v2_arms()
    assert len(arms) == 8
    assert [a.gpu_id for a in arms] == list(range(8))
    assert len({a.name for a in arms}) == 8
    assert all(a.schedule_type == "wsd_1sqrt" for a in arms)
    assert all(abs(a.stable_frac - 0.65) < 1e-9 for a in arms)
    assert all(0.88 <= a.layer_decay <= 0.92 for a in arms)
    assert all(a.freeze_below_layer == 0 for a in arms)
    assert {a.layer_decay for a in arms} >= {0.88, 0.90, 0.92}
    assert {a.l2sp_lambda for a in arms} >= {0.0, 1.0e-4, 3.0e-4}
    assert any(a.license_tier == "commercial_clean" for a in arms)

    args = parse_args(
        [
            "--campaign",
            "herb_380m_v2",
            "--arm",
            arms[0].name,
            "--llrd",
            "0.89",
            "--l2sp-lambda",
            "2e-4",
            "--stable-frac",
            "0.60",
        ]
    )
    assert args.campaign == "herb_380m_v2"
    overridden = apply_arm_overrides(
        arms[0],
        llrd=args.llrd,
        l2sp_lambda=args.l2sp_lambda,
        stable_frac=args.stable_frac,
    )
    assert abs(overridden.layer_decay - 0.89) < 1e-12
    assert abs(overridden.l2sp_lambda - 2.0e-4) < 1e-12
    assert abs(overridden.stable_frac - 0.60) < 1e-12

    plan = build_campaign_plan(
        init_dir=tmp_path / "init",
        manifest_path=tmp_path / "missing_manifest.json",
        out_root=tmp_path / "out",
        campaign="herb_380m_v2",
    )
    assert plan["campaign"] == "herb_380m_v2_8gpu"
    assert len(plan["arms"]) == 8
    assert len(plan["post_train_soup"]["full_soup_arms"]) == 7
    assert len(plan["post_train_soup"]["commercial_soup_arms"]) == 1


def test_llrd_monotonic_decay_across_layers() -> None:
    from testforge.training.losses import audit_zero_wd_names

    m = _Tiny380M()
    lr_backbone = 2.0e-5
    lr_head = 2.0e-4
    decay = 0.90
    groups = build_layerwise_param_groups(
        m,
        lr_backbone=lr_backbone,
        lr_head=lr_head,
        layer_decay=decay,
        num_layers=6,
        freeze_below_layer=0,
    )
    assert audit_zero_wd_names(groups) == []
    lr_by_name = {n: g["lr"] for g in groups for n in g["param_names"]}

    layer_lrs = [lr_by_name[f"backbone.layers.{i}.weight"] for i in range(6)]
    embed_lr = lr_by_name["backbone.embed_tokens.weight"]
    head_lr = lr_by_name["head.weight"]
    assert embed_lr < layer_lrs[0] < layer_lrs[1] < layer_lrs[2] < layer_lrs[3] < layer_lrs[4] < layer_lrs[5] < head_lr
    assert abs(layer_lrs[5] - lr_backbone) < 1e-10
    assert abs((layer_lrs[4] / layer_lrs[5]) - decay) < 1e-5
    assert abs((embed_lr / layer_lrs[0]) - decay) < 1e-5


def test_l2sp_anchor_and_penalty_gradients() -> None:
    from train_herb_380m_8gpu import compute_l2sp_loss, snapshot_backbone_l2sp_anchor

    m = _Tiny380M()
    anchor = snapshot_backbone_l2sp_anchor(m)
    # Must include backbone matrix weights and exclude head.* and zero-WD norms/biases
    assert "backbone.layers.0.weight" in anchor
    assert "backbone.embed_tokens.weight" in anchor
    assert "head.weight" not in anchor
    assert "backbone.norm.weight" not in anchor
    assert "backbone.layers.0.bias" not in anchor

    # Exact zero at initialization weights
    loss_init = compute_l2sp_loss(m, anchor, l2sp_lambda=1.0e-4)
    assert loss_init.item() == 0.0

    # Perturb backbone.layers.0.weight by +0.5 and verify exact quadratic penalty & gradient direction
    delta = 0.5
    with torch.no_grad():
        m.backbone.layers[0].weight.add_(delta)

    # Disabled when l2sp_lambda == 0.0
    loss_off = compute_l2sp_loss(m, anchor, l2sp_lambda=0.0)
    assert loss_off.item() == 0.0

    lam = 2.0e-4
    loss_on = compute_l2sp_loss(m, anchor, l2sp_lambda=lam)
    expected = 0.5 * lam * (delta ** 2) * m.backbone.layers[0].weight.numel()
    assert abs(loss_on.item() - expected) < 1e-7
    loss_on.backward()
    grad = m.backbone.layers[0].weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert torch.allclose(grad, torch.full_like(grad, lam * delta), atol=1e-7)
    # Head receives zero L2-SP gradient
    assert m.head.weight.grad is None


def test_herb_380m_v2_mixture_config_invariants() -> None:
    import json

    repo_root = Path(__file__).resolve().parent.parent
    cfg_path = repo_root / "configs" / "herb_380m_v2_mixture_v1.json"
    assert cfg_path.is_file()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    assert cfg["schema_version"] == "herb_380m_v2_mixture_v1"
    total_rows = int(cfg["target_total_rows"])
    assert total_rows == 450000

    buckets = cfg["buckets"]
    t1_w = sum(float(b["weight"]) for b in buckets if b["tier"] == "tier1_broad_core")
    t2_w = sum(float(b["weight"]) for b in buckets if b["tier"] == "tier2_specialist_replay")
    assert abs(t1_w - 0.72) < 1e-9
    assert abs(t2_w - 0.28) < 1e-9
    assert sum(int(b["target_rows"]) for b in buckets) == total_rows

    # Each bucket's shard target_rows + procedural_negation_rows equals bucket target_rows
    for b in buckets:
        shard_sum = sum(int(s["target_rows"]) for s in b["shards"]) + int(b.get("procedural_negation_rows", 0))
        assert shard_sum == int(b["target_rows"]), f"Bucket {b['name']} row sum mismatch: {shard_sum} != {b['target_rows']}"

    # Verify #343 protected replay floors
    pr = cfg["protected_replay_summary"]
    assert pr["all_floors_met"] is True
    for k, floor in (("state_machine_16k", 0.06), ("high_k_intent", 0.05), ("tool_calling", 0.04), ("calibration_hallucination", 0.03)):
        assert float(pr["fractions"][k]) >= floor
    assert float(pr["fractions"]["calibration_hallucination"]) >= 0.06

    # Verify noul uplift >= 20% and canonical polarity true=0, false=1
    tt = cfg["task_type_targets"]
    assert float(tt["noul_min_frac"]) >= 0.20
    assert tt["noul_canonical_index"] == {"true": 0, "false": 1}

    # Verify commercial_clean_broad_qa_v1 included in Tier 1 & vela3 blocked
    all_rel_paths = [s["rel_path"] for b in buckets for s in b["shards"]]
    assert "data_packs/commercial_clean_broad_qa_v1/commercial_clean_broad_qa_v1.parquet" in all_rel_paths
    blocked = cfg["eval_firewall_policy"]["blocked_shards"]
    assert "data_packs/vela3_gold_gated_32k_cluster_e.parquet" in blocked
    assert cfg["eval_firewall_policy"]["max_violations"] == 0
    assert cfg["eval_firewall_policy"]["max_six_gram_collisions"] == 0






