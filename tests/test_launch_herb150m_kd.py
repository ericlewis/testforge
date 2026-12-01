"""Tests for `scripts/launch_herb150m_from_380m_v2_kd_8gpu.sh` CLI parity and safety gates."""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = REPO_ROOT / "scripts" / "launch_herb150m_from_380m_v2_kd_8gpu.sh"
TRAINER = REPO_ROOT / "scripts" / "train_herb_150m_from_380m_kd.py"


def _extract_trainer_flags(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    flags: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                    flags.add(arg.value)
    return flags


def _extract_cluster_h_arm_names(py_path: Path) -> list[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "cluster_h_phase_b_arms":
            names: list[str] = []
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "Phase5CArmSpec":
                    if sub.args and isinstance(sub.args[0], ast.Constant) and isinstance(sub.args[0].value, str):
                        names.append(sub.args[0].value)
            return names
    raise AssertionError("cluster_h_phase_b_arms not found")


def test_launcher_bash_syntax_and_required_guards():
    res = subprocess.run(["bash", "-n", str(LAUNCHER)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"bash -n failed: {res.stderr}"

    text = LAUNCHER.read_text(encoding="utf-8")
    assert "eval_firewall_receipt.json" in text
    assert "firewall_text_hash_count" in text
    assert 'verdict != "GO"' in text
    assert "rank_gate" in text
    assert "grade_v115_candidate.py" in text
    assert "native_di03_8gpu.py" in text
    assert "soup_h380_v2_top3" in text
    assert "soup_h150_v2_kd_top3" in text
    assert "campaign.done" in text


def test_launcher_arms_and_cli_flags_match_trainer():
    text = LAUNCHER.read_text(encoding="utf-8")

    # Verify all 8 ARMS in launcher match cluster_h_phase_b_arms() exactly.
    arms_block = re.search(r"ARMS=\((.*?)\)", text, re.S)
    assert arms_block is not None
    launcher_arms = re.findall(r'"([^"]+)"', arms_block.group(1))
    trainer_arms = _extract_cluster_h_arm_names(TRAINER)
    assert launcher_arms == trainer_arms
    assert len(launcher_arms) == 8

    # Verify every --flag passed to $TRAINER exists in train_herb_150m_from_380m_kd.py parse_args().
    trainer_flags = _extract_trainer_flags(TRAINER)
    invoc = re.search(r'"\$TRAINER"\s+(.*?)\s+>\s+"\$OUT_DIR/', text, re.S)
    assert invoc is not None
    used_flags = set(re.findall(r"(--[a-z0-9-]+)", invoc.group(1)))
    assert used_flags.issubset(trainer_flags), f"Unknown flags: {used_flags - trainer_flags}"
    assert {"--campaign", "--arm", "--teacher-dir", "--student-dir", "--manifest", "--bucket-root", "--out-dir"}.issubset(
        used_flags
    )
