"""Tests for Cluster H Clean-Slate Two-Tier Unified Pack Builder & Manifest (`#718`)."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build_cluster_h_clean_slate_pack as chp  # noqa: E402
from testforge.data.from_scratch_mix import (  # noqa: E402
    is_path_explicitly_blocked,
    load_from_scratch_mixture_config,
)
from testforge.data.master_pack import (  # noqa: E402
    CANONICAL_FIELDS,
    PROTECTED_REPLAY_FLOORS,
    adapt_row_to_canonical,
    load_master_manifest,
    validate_master_manifest,
)
from testforge.eval.eval_firewall import EvalFirewallIndex, audit_training_rows  # noqa: E402


def _load_h380_helpers():
    """Import train_herb_380m_8gpu helpers (or AST-load pure-Python `_extract_teacher_probs` if torch absent)."""
    try:
        import train_herb_380m_8gpu as h380  # type: ignore

        return h380._extract_teacher_probs, h380.resolve_training_shards
    except ModuleNotFoundError:
        src = (_REPO_ROOT / "scripts" / "train_herb_380m_8gpu.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        ns: dict[str, Any] = {"json": json, "Any": Any, "Mapping": Mapping, "Sequence": Sequence}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "_extract_teacher_probs":
                seg = ast.get_source_segment(src, node)
                assert seg is not None
                exec(compile(seg, "train_herb_380m_8gpu.py", "exec"), ns)
                break
        assert "_extract_teacher_probs" in ns
        return ns["_extract_teacher_probs"], None


def test_cluster_h_manifest_v1_two_tier_floors_and_no_blocked_shards() -> None:
    manifest_path = _REPO_ROOT / "configs" / "cluster_h_clean_slate_manifest_v1.json"
    assert manifest_path.is_file(), f"Missing {manifest_path}"

    plan = json.loads(manifest_path.read_text(encoding="utf-8"))
    cfg = load_from_scratch_mixture_config(_REPO_ROOT / "configs" / "from_scratch_mixture_v1.json")

    assert plan["schema_version"] == "cluster_h_clean_slate_manifest_v1"
    assert chp.MIN_TOTAL_ROWS <= int(plan["total_rows"]) <= chp.MAX_TOTAL_ROWS
    assert int(plan["total_rows"]) == 400_000
    assert int(plan["seed"]) == 20261201

    two_tier = plan["two_tier_summary"]
    assert two_tier["tier1_broad_core_rows"] == 288_000
    assert two_tier["tier2_specialist_replay_rows"] == 112_000
    assert abs(float(two_tier["tier_fractions"]["tier1_broad_core"]) - 0.72) < 1e-6
    assert abs(float(two_tier["tier_fractions"]["tier2_specialist_replay"]) - 0.28) < 1e-6

    pr = plan["protected_replay_summary"]
    assert pr["all_floors_met"] is True
    for bucket_name, floor_val in PROTECTED_REPLAY_FLOORS.items():
        assert float(pr["fractions"][bucket_name]) >= float(floor_val), (
            f"Protected replay {bucket_name} below floor: {pr['fractions'][bucket_name]} < {floor_val}"
        )

    staging_shards = plan["staging_shards"]
    assert len(staging_shards) == 26
    assert [s["rel_path"] for s in plan["selected_shards"]] == staging_shards
    assert sum(int(s["target_rows"]) for s in plan["selected_shards"]) > 380_000
    for rel in staging_shards:
        blocked, reason = is_path_explicitly_blocked(rel, cfg, split="train")
        assert not blocked, f"Blocked shard leaked into staging_shards: {rel} ({reason})"
        assert "vela3_gold_gated" not in rel.lower()
        assert not rel.startswith(("stage2/", "stage3_pending/", "stage3_unscored/", "eval_cal/", "eval_harness/"))

    # Verify excluded blocked/eval_only shards were explicitly recorded
    excluded_rels = {e["rel_path"] for e in plan["blocked_shards_excluded"]}
    assert "eval_cal/v11_val_balanced.parquet" in excluded_rels
    assert "data_packs/entity_other_v1/eval_sealed.jsonl" in excluded_rels
    assert len(plan["blocked_shards_excluded"]) >= 12


def _make_stage_decision_row(
    row_id: str,
    state_text: str,
    *,
    kind: str = "choice",
    source_family: str = "synthetic_test",
    with_teacher: bool = True,
    zero_mass: bool = False,
    score_complete: bool = True,
    criteria_override: dict[str, str] | None = None,
) -> dict[str, object]:
    if kind == "noul":
        criteria = criteria_override if criteria_override is not None else {"false": "No", "true": "Yes"}
        probs = {"false": 0.0, "true": 0.0} if zero_mass else {"false": 0.15, "true": 0.85}
        gold_obj: dict[str, object] = {"type": "noul", "choice": "true", "probabilities": probs}
    elif kind == "score":
        criteria = criteria_override if criteria_override is not None else {"low": "Low", "mid": "Mid", "high": "High"}
        probs = {"low": 0.0, "mid": 0.0, "high": 0.0} if zero_mass else {"low": 0.1, "mid": 0.3, "high": 0.6}
        gold_obj = {"type": "score", "choice": "high", "probabilities": probs, "score": 0.8}
    else:
        criteria = criteria_override if criteria_override is not None else {"opt_a": "Alpha choice", "opt_b": "Beta choice"}
        probs = {"opt_a": 0.0, "opt_b": 0.0} if zero_mass else {"opt_a": 0.88, "opt_b": 0.12}
        gold_obj = {"type": "choice", "choice": "opt_a", "probabilities": probs}

    if not score_complete:
        gold_obj["score_complete"] = False

    questions = {"q": {"type": kind, "instructions": f"Decide {kind} for {row_id}.", "criteria": criteria}}
    gold = {"q": gold_obj}
    tp = {"q": probs} if with_teacher else None
    tl = {"q": {k: float(v) * 2.0 for k, v in probs.items()}} if with_teacher else None
    return {
        "id": row_id,
        "source_family": source_family,
        "source": source_family,
        "workflow": source_family,
        "state": json.dumps({"context": state_text}),
        "questions": json.dumps(questions),
        "gold": json.dumps(gold),
        "teacher_probs": json.dumps(tp) if tp is not None else None,
        "teacher_logits": json.dumps(tl) if tl is not None else None,
    }


def _write_parquet_rows(path: Path, rows: list[dict[str, object]]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    data = {c: [r.get(c) for r in rows] for c in cols}
    pq.write_table(pa.Table.from_pydict(data), str(path))


def test_end_to_end_synthetic_build_blocks_vela3_collisions_and_zero_mass(tmp_path: Path) -> None:
    bucket_root = tmp_path / "bucket"
    bucket_root.mkdir()

    # Sealed eval text + case ID injected into firewall index
    sealed_text = "Confidential sealed evaluation document alpha beta gamma delta 9991."
    from testforge.eval.eval_firewall import text_fingerprint

    fw_idx = EvalFirewallIndex(
        text_hashes={text_fingerprint(json.dumps({"context": sealed_text}))},
        case_ids={"sealed_eval_case_leak_001"},
    )

    # Create representative cleared shards across Tier 1 & Tier 2
    shard_specs = [
        ("p1_stage1_v19_820k", "stage1/v19_stage1_820k_karpo_kd.parquet", "research_kd", "Karpo-31B-KD", False, None),
        ("p1_stage2_v20_260k", "stage2_ready/v20_stage2_260k_karpo_kd.parquet", "research_kd", "Karpo-31B-KD", False, None),
        ("p1_stage3_v11_1_stage1_kd", "stage3_ready/v11_1_stage1_kd.parquet", "research_kd", "Karpo-31B-KD", False, None),
        ("p1_stage3_v55_gen4_v47_alltypes_allow380_500k", "stage3_ready/v55_gen4_v47_alltypes_allow380_500k.parquet", "research_kd", "Karpo-31B-KD", True, "high_k_intent"),
        ("p1_stage3_v34_statemachine_policy_48k", "stage3_ready/v34_statemachine_policy_48k.parquet", "commercial_clean", "synthetic-internal", True, "state_machine_16k"),
        ("p1_stage3_v21_tsj_clean_204_karpo_kd", "stage3_ready/v21_tsj_clean_204_karpo_kd.parquet", "research_kd", "Karpo-31B-KD", True, "tool_calling"),
        ("p1_stage3_v45_real_causal_halluc_math_irony_pref_60k_karpo_kd", "stage3_ready/v45_real_causal_halluc_math_irony_pref_60k_karpo_kd.parquet", "research_kd", "Karpo-31B-KD", True, "calibration_hallucination"),
    ]

    manifest_shards: list[dict[str, object]] = []
    kinds = ("choice", "noul", "score")
    for s_idx, (sid, rel, ltier, lic, is_pr, pr_bucket) in enumerate(shard_specs):
        rows = [
            _make_stage_decision_row(
                f"{sid}_{i}",
                f"Unique training document {sid} example {i} with distinct context payload.",
                kind=kinds[i % 3],
                source_family=sid,
            )
            for i in range(60)
        ]
        # Inject tainted/invalid rows into the first broad shard to verify row-level quarantine & firewall
        if s_idx == 0:
            rows.append(_make_stage_decision_row("fw_text_leak", sealed_text, source_family=sid))
            rows.append(_make_stage_decision_row("sealed_eval_case_leak_001", "Innocent text with leaked id", source_family=sid))
            rows.append(_make_stage_decision_row("zero_mass_row", "Zero mass target state 1", zero_mass=True, source_family=sid))
            rows.append(_make_stage_decision_row("incomplete_row", "Incomplete score state 2", score_complete=False, source_family=sid))
            rows.append(_make_stage_decision_row(f"{sid}_0_dup", f"Unique training document {sid} example 0 with distinct context payload.", kind="choice", source_family=sid))
            # Duplicate exact payload (same state+questions)
            dup_row = dict(rows[0])
            rows.append(dup_row)
            rows.append(_make_stage_decision_row("lt2_opts", "Only one option here", criteria_override={"only_one": "1"}, source_family=sid))

        _write_parquet_rows(bucket_root / rel, rows)
        entry: dict[str, object] = {
            "id": sid,
            "rel_path": rel,
            "role": "train",
            "split": "train",
            "pillar": "text_core",
            "modality": "text",
            "modalities": ["text"],
            "task_types": ["choice", "noul", "score"],
            "schema_adapter": "stage_decision_v1",
            "license": lic,
            "license_tier": ltier,
            "num_rows": len(rows),
            "size_bytes": (bucket_root / rel).stat().st_size,
            "sha256": "a" * 64,
            "firewall_status": "train_cleared",
            "protected_replay": is_pr,
        }
        if pr_bucket:
            entry["protected_replay_bucket"] = pr_bucket
            entry["min_mixture_weight"] = PROTECTED_REPLAY_FLOORS[pr_bucket]
        manifest_shards.append(entry)

    # Cleared entity_other_v1 train.jsonl
    ent_rel = "data_packs/entity_other_v1/train.jsonl"
    ent_path = bucket_root / ent_rel
    ent_path.parent.mkdir(parents=True, exist_ok=True)
    ent_rows = [
        _make_stage_decision_row(f"ent_{i}", f"Entity binding warehouse state {i}", kind="choice", source_family="entity_binding_v1", with_teacher=False)
        for i in range(25)
    ]
    ent_path.write_text("\n".join(json.dumps(r) for r in ent_rows) + "\n", encoding="utf-8")
    manifest_shards.append(
        {
            "id": "p1_entity_other_v1_train",
            "rel_path": ent_rel,
            "role": "train",
            "split": "train",
            "pillar": "text_core",
            "modality": "text",
            "modalities": ["text"],
            "task_types": ["choice", "noul"],
            "schema_adapter": "entity_other_v1",
            "license": "synthetic-internal",
            "license_tier": "commercial_clean",
            "num_rows": len(ent_rows),
            "size_bytes": ent_path.stat().st_size,
            "sha256": "b" * 64,
            "firewall_status": "train_cleared",
            "protected_replay": False,
        }
    )

    # Inject blocked shards (vela3_gold_gated_32k_cluster_e + stage2/ + stage3_pending/ + eval_cal/)
    vela_rel = "data_packs/vela3_gold_gated_32k_cluster_e.parquet"
    _write_parquet_rows(
        bucket_root / vela_rel,
        [_make_stage_decision_row(f"vela_{i}", f"SENTINEL_VELA3_NEVER_ADMIT_{i}", source_family="vela3_contractnli") for i in range(10)],
    )
    for bad_id, bad_rel, bad_role, bad_split in (
        ("bad_vela3", vela_rel, "train", "train"),
        ("bad_stage2", "stage2/v16_stage2_karpo_kd.parquet", "train", "train"),
        ("bad_pending", "stage3_pending/v21_longctx_16k_32k_unscored.parquet", "train", "train"),
        ("bad_eval", "eval_cal/v11_val_balanced.parquet", "eval_only", "eval"),
    ):
        manifest_shards.append(
            {
                "id": bad_id,
                "rel_path": bad_rel,
                "role": bad_role,
                "split": bad_split,
                "pillar": "text_core" if bad_role == "train" else "eval_sealed",
                "modality": "text",
                "modalities": ["text"],
                "task_types": ["choice"],
                "schema_adapter": "stage_decision_v1",
                "license": "Karpo-31B-KD",
                "license_tier": "research_kd",
                "num_rows": 10,
                "size_bytes": 100,
                "sha256": "c" * 64,
                "firewall_status": "blocked",
                "protected_replay": False,
            }
        )

    manifest = {"schema_version": "typed_decisions_master_v1", "shards": manifest_shards}
    cfg = load_from_scratch_mixture_config(_REPO_ROOT / "configs" / "from_scratch_mixture_v1.json")
    out_dir = tmp_path / "cluster_h_out"

    receipt = chp.build_cluster_h_clean_slate_pack(
        cfg=cfg,
        manifest=manifest,
        out_dir=out_dir,
        total_rows=200,
        seed=20261201,
        bucket_root=bucket_root,
        firewall_index=fw_idx,
    )

    assert receipt["verdict"] == "GO"
    assert receipt["total_violations"] == 0
    assert receipt["firewall_text_hash_count"] == 1
    assert receipt["firewall_case_id_count"] == 1
    assert receipt["post_audit"]["total_violations"] == 0
    assert receipt["rows_emitted"] > 0
    assert receipt["teacher_probs_rows"] > 0
    assert receipt["dropped_counts"]["eval_firewall_collision"] >= 2
    assert receipt["dropped_counts"]["zero_mass_or_incomplete"] >= 2
    assert receipt["dropped_counts"]["exact_duplicate"] >= 1
    assert receipt["dropped_counts"]["lt_2_options"] >= 1

    # Verify parquet contents, zero vela3 leakage, and trainer/loader compatibility
    import pyarrow.parquet as pq

    emitted_rows = pq.read_table(receipt["parquet_path"]).to_pylist()
    assert len(emitted_rows) == receipt["rows_emitted"]
    for row in emitted_rows:
        assert "SENTINEL_VELA3_NEVER_ADMIT" not in str(row.get("state", ""))
        assert row.get("id") != "sealed_eval_case_leak_001"
        canon = adapt_row_to_canonical(row, schema_adapter="stage_decision_v1")
        assert tuple(canon.keys()) == CANONICAL_FIELDS
        assert canon["task_type"] in ("choice", "noul", "score")

    # Independent firewall re-audit
    re_audit = audit_training_rows(emitted_rows, fw_idx, required_license_tier="research_kd")
    assert re_audit["verdict"] == "GO"
    assert re_audit["total_violations"] == 0

    # Verify teacher_probs preserved and readable by train_herb_380m_8gpu._extract_teacher_probs
    extract_tp_fn, resolve_shards_fn = _load_h380_helpers()
    tp_checked = 0
    for row in emitted_rows:
        if row.get("teacher_probs"):
            q_obj = json.loads(str(row["questions"]))
            first_q = next(iter(q_obj.values()))
            perm_keys = list(first_q["criteria"].keys())
            tp_vec = extract_tp_fn(row, perm_keys)
            assert tp_vec is not None and len(tp_vec) == len(perm_keys)
            assert sum(tp_vec) > 0.0
            tp_checked += 1
    assert tp_checked > 0

    # Verify load_master_manifest + validate_master_manifest + resolve_training_shards compatibility
    out_manifest_path = Path(receipt["manifest_path"])
    val_report = validate_master_manifest(
        load_master_manifest(out_manifest_path),
        bucket_root=out_dir,
        check_files_exist=True,
    )
    assert val_report["valid"], f"Manifest validation failed: {val_report['errors']}"
    filtered = load_master_manifest(out_manifest_path, license_tier="all", modalities="text", include_eval=False)
    assert len(filtered["shards"]) == 1
    assert filtered["shards"][0]["firewall_status"] in ("train_cleared", "PASS")
    if resolve_shards_fn is not None:
        resolved = resolve_shards_fn(out_manifest_path, license_tier="all", bucket_root=out_dir)
        assert len(resolved) == 1
        assert Path(resolved[0]["path"]).is_file()


def test_live_bucket_plan_only_cli_matches_committed_manifest(tmp_path: Path) -> None:
    manifest_path = Path("~/bucket/data_packs/typed_decisions_master_v1/manifest.json").expanduser()
    if not manifest_path.is_file():
        pytest.skip(f"Bucket manifest not present at {manifest_path}")

    plan_out = tmp_path / "cluster_h_plan_live.json"
    rc = chp.main(
        [
            "--plan-only",
            "--total-rows",
            "400000",
            "--seed",
            "20261201",
            "--plan-out",
            str(plan_out),
        ]
    )
    assert rc == 0
    live_plan = json.loads(plan_out.read_text(encoding="utf-8"))
    committed_plan = json.loads((_REPO_ROOT / "configs" / "cluster_h_clean_slate_manifest_v1.json").read_text(encoding="utf-8"))

    assert live_plan["total_rows"] == committed_plan["total_rows"] == 400_000
    assert live_plan["two_tier_summary"] == committed_plan["two_tier_summary"]
    assert live_plan["protected_replay_summary"] == committed_plan["protected_replay_summary"]
    assert live_plan["staging_shards"] == committed_plan["staging_shards"]
    assert live_plan["selected_shards"] == committed_plan["selected_shards"]
    assert live_plan["staging_shard_target_rows"] == committed_plan["staging_shard_target_rows"]
    assert len(live_plan["blocked_shards_excluded"]) == len(committed_plan["blocked_shards_excluded"])

    # Verify launch_cluster_h_8gpu.sh `--firewall` CLI alias parses cleanly
    parsed = chp.parse_args(["--bucket-root", str(tmp_path), "--firewall", str(tmp_path / "fw.json"), "--out-dir", str(tmp_path / "out")])
    assert parsed.firewall_path == tmp_path / "fw.json"


def test_fail_closed_when_firewall_missing_or_empty(tmp_path: Path) -> None:
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps({"schema_version": "typed_decisions_master_v1", "shards": []}), encoding="utf-8")

    # 1. Missing --firewall path fails closed with SystemExit
    with pytest.raises(SystemExit):
        chp.main(
            [
                "--bucket-root",
                str(tmp_path),
                "--manifest",
                str(manifest_file),
                "--firewall",
                str(tmp_path / "missing_eval_firewall.json"),
                "--out-dir",
                str(tmp_path / "out"),
                "--total-rows",
                "100",
                "--allow-small-total",
            ]
        )

    # 2. Empty text_hashes firewall index fails closed with SystemExit
    empty_fw = tmp_path / "empty_fw.json"
    EvalFirewallIndex().save(empty_fw)
    with pytest.raises(SystemExit):
        chp.main(
            [
                "--bucket-root",
                str(tmp_path),
                "--manifest",
                str(manifest_file),
                "--firewall",
                str(empty_fw),
                "--out-dir",
                str(tmp_path / "out"),
                "--total-rows",
                "100",
                "--allow-small-total",
            ]
        )

    # 3. Direct function call without non-empty firewall fails closed
    cfg = load_from_scratch_mixture_config(_REPO_ROOT / "configs" / "from_scratch_mixture_v1.json")
    with pytest.raises(RuntimeError, match="Fail-closed firewall guard"):
        chp.build_cluster_h_clean_slate_pack(
            cfg=cfg,
            manifest={"shards": []},
            out_dir=tmp_path / "out",
            total_rows=100,
            bucket_root=tmp_path,
            firewall_index=EvalFirewallIndex(),
        )
