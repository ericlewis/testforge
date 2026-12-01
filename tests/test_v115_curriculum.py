"""Unit tests for Herb-150M v1.1.5 headroom-weighted curriculum & 8-GPU campaign spec."""

from __future__ import annotations

from testforge.training.v115_curriculum import (
    V115_HEADROOM_TABLE,
    ZERO_COT_WALL_CIDS,
    build_v115_8gpu_campaign_arms,
    export_headroom_summary,
    sample_headroom_weighted_rows,
)


def test_headroom_table_weights_and_no_zero_cot_walls() -> None:
    total_w = sum(s.recommended_weight for s in V115_HEADROOM_TABLE)
    assert abs(total_w - 1.0) < 1e-6
    cids = {s.catalog_id for s in V115_HEADROOM_TABLE}
    for wall in ZERO_COT_WALL_CIDS:
        assert wall not in cids
    for s in V115_HEADROOM_TABLE:
        assert s.proven_ceiling_pct > s.v114_skill_pct
        assert len(s.source_families) >= 1


def test_sample_headroom_weighted_rows_respects_exclusions_and_determinism() -> None:
    rows_by_fam = {}
    for s in V115_HEADROOM_TABLE:
        fam = s.source_families[0]
        rows_by_fam[fam] = [{"id": f"{fam}_{i}", "source_family": fam} for i in range(50)]

    excluded = {"v38_pyexec_0", "v38_pyexec_1", "v41_causal_cladder_2"}
    s1, c1 = sample_headroom_weighted_rows(rows_by_fam, total_target_rows=100, exclude_ids=excluded, seed=7)
    s2, c2 = sample_headroom_weighted_rows(rows_by_fam, total_target_rows=100, exclude_ids=excluded, seed=7)

    assert s1 == s2
    assert c1 == c2
    sampled_ids = {r["id"] for r in s1}
    assert sampled_ids.isdisjoint(excluded)
    assert c1["43"] > c1["59"]  # higher weight slice gets larger quota


def test_v115_8gpu_campaign_arms_enforce_replay_only_lwf() -> None:
    arms = build_v115_8gpu_campaign_arms(seed=1150)
    assert len(arms) == 4
    for arm in arms:
        cfg = arm["cfg"]
        # Critical v1.1.5 scientific invariant: never pull target slices back to v1.1.4 anchor logits
        assert cfg["anchor_kl_on_all"] is False
        assert cfg["beta_lwf"] > 0.0
        assert cfg["perm_consistency_weight"] > 0.0
        assert cfg["freeze_below_layer"] <= 8


def test_export_headroom_summary_sorted_desc() -> None:
    summary = export_headroom_summary()
    headrooms = [row["headroom_pp"] for row in summary]
    assert headrooms == sorted(headrooms, reverse=True)
    assert summary[0]["catalog_id"] == "29"  # HellaSwag +26.32pp
