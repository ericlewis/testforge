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
