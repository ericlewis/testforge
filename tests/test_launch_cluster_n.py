"""AST CLI flag parity and safety checks for `scripts/launch_cluster_n_omni_wave4_8gpu.sh`."""

from __future__ import annotations

import ast
import re
import shlex
import subprocess
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
_SCRIPT = _REPO / "scripts" / "launch_cluster_n_omni_wave4_8gpu.sh"


def _extract_argparse_flags(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    flags: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            is_bool_opt = False
            for kw in node.keywords:
                if kw.arg == "action" and isinstance(kw.value, ast.Attribute) and kw.value.attr == "BooleanOptionalAction":
                    is_bool_opt = True
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                    flags.add(arg.value)
                    if is_bool_opt:
                        flags.add("--no-" + arg.value[2:])
    return flags


def _extract_invoked_flags(sh_text: str, target_var_or_name: str) -> set[str]:
    # Collapse line continuations so each command sits on one logical line.
    joined = re.sub(r"\\\n\s*", " ", sh_text)
    used: set[str] = set()
    for line in joined.splitlines():
        if target_var_or_name not in line:
            continue
        cmd_part = line.split("|", 1)[0]
        for tok in shlex.split(cmd_part, comments=True):
            if tok.startswith("--"):
                used.add(tok.split("=", 1)[0])
    return used


def test_cluster_n_launcher_bash_syntax() -> None:
    res = subprocess.run(["bash", "-n", str(_SCRIPT)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"bash -n failed: {res.stderr}"


def test_cluster_n_launcher_ast_cli_flag_parity() -> None:
    sh_text = _SCRIPT.read_text(encoding="utf-8")

    targets = {
        "STAGE3_BOX": _REPO / "scripts" / "train_omni_v3_stage3_box.py",
        "TRAINER_W4": _REPO / "scripts" / "train_omni_v3_wave25_infonce.py",
        "vision_ood_gate.py": _REPO / "src" / "testforge" / "eval" / "vision_ood_gate.py",
        "eval_omni_realworld_demo.py": _REPO / "scripts" / "eval_omni_realworld_demo.py",
    }
    for marker, py_path in targets.items():
        valid_flags = _extract_argparse_flags(py_path)
        invoked_flags = _extract_invoked_flags(sh_text, marker)
        # Skip the dynamic `--help | grep -q -- "--real-box-dir" / "--box-pack-dir"` probe lines
        if marker == "STAGE3_BOX":
            invoked_flags.discard("--help")
            invoked_flags.discard("--real-box-dir")
            invoked_flags.discard("--box-pack-dir")
            invoked_flags.discard("-q")
        assert invoked_flags, f"No flags extracted for {marker}"
        unknown = sorted(invoked_flags - valid_flags)
        assert not unknown, f"Unknown CLI flags for {py_path.name}: {unknown}"


def test_cluster_n_launcher_env_firewall_and_arm_contract() -> None:
    sh_text = _SCRIPT.read_text(encoding="utf-8")

    # Preserve HF_TOKEN before setting HF_HOME=/tmp/hf_cache
    tok_pos = sh_text.index("HF_TOKEN=")
    hf_home_pos = sh_text.index('export HF_HOME="/tmp/hf_cache"')
    assert tok_pos < hf_home_pos

    assert "export OMP_NUM_THREADS=4" in sh_text
    assert 'ln -sfn "$DATA_DIR" /root/bucket' in sh_text
    assert 'real_box_grounding_v1/eval_firewall_receipt.json' in sh_text
    assert 'real_vision_vqa_ocr_v1/eval_firewall_receipt.json' in sh_text

    # GPUs 0-3 Warm-Start Stage-3 box_lora contract
    assert "--no-reinit-box-head" in sh_text
    assert "--init-box-head" in sh_text
    assert "--absent-conf-weight 3.2" in sh_text
    for lr in ("--lr-box-lora 3e-5", "--lr-box-lora 5e-5", "--lr-box-lora 8e-5"):
        assert lr in sh_text

    # GPUs 4-7 Wave 4 Vision InfoNCE contract
    for nce in ("--infonce-stage2-weight 0.35", "--infonce-stage2-weight 0.40"):
        assert nce in sh_text
    for tok in ("--default-image-tokens 64", "--default-image-tokens 80"):
        assert tok in sh_text
    assert "--vision-proj-max-scale 0.085" in sh_text
    assert "--stage2-steps 1400" in sh_text
    # Ensure #995 eval CLI fixes are used (never --trainable-ckpt)
    assert "--trainable-ckpt" not in sh_text
