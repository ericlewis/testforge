"""Regression tests for `noul` polarity and `teacher_probs` key alignment in `train_herb_380m_8gpu.py`."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
for _p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from train_herb_380m_8gpu import _extract_teacher_probs, _resolve_gold_index  # noqa: E402


def test_noul_true_is_index_0_matching_modeling_herb_and_render_rs() -> None:
    """modeling_herb._prepare_question_spec(kind='noul') & render.rs use ['true', 'false']."""
    perm_keys = ["true", "false"]
    assert _resolve_gold_index("noul", True, perm_keys, None) == 0
    assert _resolve_gold_index("noul", False, perm_keys, None) == 1
    assert _resolve_gold_index("noul", {"label": "true"}, perm_keys, None) == 0
    assert _resolve_gold_index("noul", {"label": "false"}, perm_keys, None) == 1
    assert _resolve_gold_index("noul", 1, perm_keys, None) == 0
    assert _resolve_gold_index("noul", 0, perm_keys, None) == 1
    assert _resolve_gold_index("noul", {"noul": 1.0}, perm_keys, None) == 0
    assert _resolve_gold_index("noul", {"noul": 0.0}, perm_keys, None) == 1
    assert _resolve_gold_index("noul", {"noul": 0.85}, perm_keys, None) == 0
    assert _resolve_gold_index("noul", {"noul": 0.15}, perm_keys, None) == 1
    assert _resolve_gold_index("noul", {"choice": "false"}, perm_keys, None) == 1
    assert _resolve_gold_index("noul", 0.8, perm_keys, None) == 0
    assert _resolve_gold_index("noul", 0.2, perm_keys, None) == 1
    assert _resolve_gold_index("noul", "yes", [], None) == 0
    assert _resolve_gold_index("noul", "no", [], None) == 1


def test_teacher_probs_extraction_for_choice_noul_and_score() -> None:
    noul_tp = {"q": {"true": 0.92, "false": 0.08}}
    assert _extract_teacher_probs({"teacher_probs": noul_tp}, ["true", "false"]) == [0.92, 0.08]

    score_keys = ["low", "medium", "high"]
    score_tp = {"q": {"low": 0.1, "medium": 0.3, "high": 0.6}}
    assert _extract_teacher_probs({"teacher_probs": score_tp}, score_keys) == [0.1, 0.3, 0.6]

    choice_keys = ["b", "a"]
    choice_tp = {"q": {"a": 0.25, "b": 0.75}}
    assert _extract_teacher_probs({"teacher_probs": choice_tp}, choice_keys) == [0.75, 0.25]


def test_teacher_probs_option_key_collision_multi_question_and_scalar_noul() -> None:
    # Single-key nested dict where outer question key collides with perm_keys (#889/#991)
    assert _extract_teacher_probs({"teacher_probs": {"a": {"a": 0.7, "b": 0.3}}}, ["a", "b"]) == [0.7, 0.3]
    assert _extract_teacher_probs({"teacher_probs": {"true": {"true": 0.9, "false": 0.1}}}, ["true", "false"]) == [0.9, 0.1]

    # Multi-question nested dict fallback
    multi_tp = {"q1": {"true": 0.8, "false": 0.2}, "q2": {"true": 0.4, "false": 0.6}}
    assert _extract_teacher_probs({"teacher_probs": multi_tp}, ["true", "false"]) == [0.8, 0.2]

    # Scalar noul teacher_probs (float, {q: float}, {noul: float})
    assert _extract_teacher_probs({"teacher_probs": 0.85}, ["true", "false"]) == [0.85, 0.15000000000000002]
    assert _extract_teacher_probs({"teacher_probs": {"q": 0.8}}, ["true", "false"]) == [0.8, 0.19999999999999996]
    assert _extract_teacher_probs({"teacher_probs": {"noul": 0.25}}, ["true", "false"]) == [0.25, 0.75]


def test_herb_380m_v3_arms_and_launcher_parity() -> None:
    import ast
    import re
    import subprocess
    from train_herb_380m_8gpu import herb_380m_v3_arms

    arms = herb_380m_v3_arms()
    assert len(arms) == 8
    assert all(a.layer_decay in (0.98, 1.00) for a in arms)
    assert all(a.freeze_below_layer == 0 for a in arms)
    assert all(a.l2sp_lambda in (0.0, 5e-5, 1e-4) for a in arms)
    assert all(a.schedule_type == "wsd_1sqrt" for a in arms)
    assert any(a.license_tier == "commercial_clean" for a in arms)

    launcher = _REPO / "scripts" / "launch_herb_380m_v3_8gpu.sh"
    res = subprocess.run(["bash", "-n", str(launcher)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr

    text = launcher.read_text(encoding="utf-8")
    arms_block = re.search(r"ARMS=\((.*?)\)", text, re.S)
    assert arms_block is not None
    assert re.findall(r'"([^"]+)"', arms_block.group(1)) == [a.name for a in arms]

    tree = ast.parse((_REPO / "scripts" / "train_herb_380m_8gpu.py").read_text(encoding="utf-8"))
    flags = {
        arg.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"
        for arg in node.args
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--")
    }
    invoc = re.search(r'"\$TRAINER"\s+(.*?)\s+>\s+"\$OUT_DIR/', text, re.S)
    assert invoc is not None
    used_flags = set(re.findall(r"(--[a-z0-9-]+)", invoc.group(1)))
    assert used_flags.issubset(flags)


def test_iter_training_examples_linear_quota_for_prebalanced_v2_v3_packs(tmp_path: Path) -> None:
    """Pre-balanced 2-shard v2/v3 packs must use linear proportional quotas, not sqrt (#998)."""
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from train_herb_380m_8gpu import iter_training_examples

    def _write_shard(path: Path, n: int, prefix: str) -> None:
        rows = [
            {
                "id": f"{prefix}_{i}",
                "state": f"ctx {prefix} {i}",
                "questions": json.dumps({"q": {"type": "choice", "options": ["a", "b"], "instructions": "Pick"}}),
                "gold": json.dumps({"q": "a"}),
            }
            for i in range(n)
        ]
        pq.write_table(pa.Table.from_pylist(rows), path)

    comm_p = tmp_path / "herb_380m_v3_commercial_clean.parquet"
    kd_p = tmp_path / "herb_380m_v3_research_kd.parquet"
    _write_shard(comm_p, 22, "comm")
    _write_shard(kd_p, 78, "kd")

    shards = [
        {"path": str(comm_p), "rel_path": comm_p.name, "num_rows": 22},
        {"path": str(kd_p), "rel_path": kd_p.name, "num_rows": 78},
    ]
    out = iter_training_examples(shards, max_examples=50, seed=42)
    n_comm = sum(1 for ex in out if str(ex["raw"]["id"]).startswith("comm_"))
    n_kd = sum(1 for ex in out if str(ex["raw"]["id"]).startswith("kd_"))
    assert n_comm == 11
    assert n_kd == 39
