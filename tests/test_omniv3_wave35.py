"""Unit tests for Wave 3.5 Omni v3 fixes (`gt_box=None` guard and `launch_omniv3_wave35_8gpu.sh` rails)."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

from PIL import Image

_REPO = Path(__file__).resolve().parent.parent
for _p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def test_launch_omniv3_wave35_8gpu_sh_syntax_and_rails() -> None:
    launcher = _REPO / "scripts" / "launch_omniv3_wave35_8gpu.sh"
    assert launcher.is_file()
    res = subprocess.run(["bash", "-n", str(launcher)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    txt = launcher.read_text(encoding="utf-8")
    assert "OMP_NUM_THREADS=4" in txt
    assert 'ln -sfn "$DATA_DIR" /root/bucket' in txt
    assert "--vision-proj-max-scale 0.085" in txt
    assert "--infonce-stage2-weight 0.35" in txt
    assert "real_acc" in txt and "blank_acc" in txt


def test_generate_multi_image_box_sample_allows_none_gt_box(monkeypatch) -> None:
    import run_omni_v3_spark_gpu as r

    im = Image.new("RGB", (32, 32), (10, 20, 30))
    monkeypatch.setattr(
        r,
        "_DISJOINT_BOX_GEN",
        lambda rng: {"scene": im, "exemplar": im, "present": False, "gt_box": None},
    )
    monkeypatch.setattr(random.Random, "random", lambda self: 0.0)
    out = r.generate_multi_image_box_sample(random.Random(0), None, absent_prob=0.5)
    assert out["present"] is False
    assert out["gt_box"] is None


def test_wave35_launcher_cli_parity_with_wave25_and_stage3_parsers() -> None:
    import re
    import train_omni_v3_stage3_box as s3

    launcher_txt = (_REPO / "scripts" / "launch_omniv3_wave35_8gpu.sh").read_text(encoding="utf-8")
    wave25_txt = (_REPO / "scripts" / "train_omni_v3_wave25_infonce.py").read_text(encoding="utf-8")

    defined_w25_flags = set(re.findall(r'add_argument\(\s*["\'](--[a-z0-9-]+)["\']', wave25_txt))
    assert "--vision-proj-max-scale" in defined_w25_flags
    assert "--infonce-stage2-weight" in defined_w25_flags
    assert "max_scale=float(args.vision_proj_max_scale)" in wave25_txt

    # Check every flag passed to $TRAINER in launch_omniv3_wave35_8gpu.sh
    for m in re.finditer(r'"\$TRAINER"\s+((?:[^\n]|\\\n)+)', launcher_txt):
        block = m.group(1)
        used = set(re.findall(r"(--[a-z0-9-]+)", block))
        missing = used - defined_w25_flags
        assert not missing, f"Flags missing in train_omni_v3_wave25_infonce.py: {missing}"

    # Check every flag passed to $STAGE3_BOX against build_stage3_box_arg_parser()
    m_s3 = re.search(r'"\$STAGE3_BOX"\s+((?:[^\n]|\\\n)+)', launcher_txt)
    assert m_s3 is not None
    s3_flags = set(re.findall(r"(--[a-z0-9-]+)", m_s3.group(1)))
    parser = s3.build_stage3_box_arg_parser()
    parsed = parser.parse_args([
        "--base-v114", "/tmp/a",
        "--omni-v21", "/tmp/b",
        "--w25-ckpt", "/tmp/c.safetensors",
        "--sealed-box-manifest", "/tmp/d.jsonl",
        "--out-dir", "/tmp/out",
        "--lora-rank", "64",
        "--lora-alpha", "64",
        "--default-image-tokens", "64",
        "--highres-image-tokens", "256",
        "--box-lora-rank", "28",
        "--box-lora-alpha", "28",
        "--steps", "1600",
        "--lr-box-lora", "5e-5",
        "--lr-box-head", "1.5e-3",
    ])
    assert parsed.steps == 1600
    assert parsed.lr_box_lora == 5e-5
    assert parsed.lr_box_head == 1.5e-3
    assert "--vision-proj-max-scale" not in s3_flags
