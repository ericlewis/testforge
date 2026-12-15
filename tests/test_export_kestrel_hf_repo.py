"""Unit tests for standalone `export_kestrel_hf_repo.py`."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.export_kestrel_hf_repo import render_kestrel_engine, render_modeling_kestrel


def test_rendered_standalone_kestrel_files_compile_and_include_state_cosine(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    modeling_src = render_modeling_kestrel(repo_root, model_repo="ericlewis/kestrel-150m")
    assert "testforge." not in modeling_src
    assert "class StateCosineResidualHead" in modeling_src
    assert "_QTYPE_TO_ID" in modeling_src
    assert "class HerbRRecurrentEncoder" in modeling_src
    assert "def apply_calibration" in modeling_src
    assert modeling_src.index("class StateCosineResidualHead") < modeling_src.index("class HerbRRecurrentEncoder")

    engine_src = render_kestrel_engine("ericlewis/kestrel-150m", "kestrel-150m", "a" * 40)
    assert "testforge." not in engine_src
    assert "class KestrelEngine" in engine_src
    assert "modeling_kestrel.py" in engine_src

    m_path = tmp_path / "modeling_kestrel.py"
    e_path = tmp_path / "kestrel_engine.py"
    m_path.write_text(modeling_src, encoding="utf-8")
    e_path.write_text(engine_src, encoding="utf-8")
    subprocess.run([sys.executable, "-m", "py_compile", str(m_path), str(e_path)], check=True)
