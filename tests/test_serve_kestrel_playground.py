"""Unit tests for standalone Kestrel-150M playground server & UI."""

from __future__ import annotations

import py_compile
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import serve_kestrel_playground as skp


def test_playground_compiles_and_has_valid_presets_and_html() -> None:
    py_compile.compile(str(SCRIPTS_DIR / "serve_kestrel_playground.py"), doraise=True)
    assert skp.HTML_PATH.is_file()
    html = skp.HTML_PATH.read_text(encoding="utf-8")
    assert "Kestrel-150M" in html
    assert "/api/compare" in html and "/api/score" in html

    assert len(skp.PRESETS) == 6
    for preset in skp.PRESETS:
        assert preset["id"] and preset["state_a"] and preset["state_b"]
        qs = [skp.QuestionIn(**q) for q in preset["questions"]]
        di_q, meta = skp._normalize_questions(qs)
        assert len(di_q) == len(qs)
        assert len(meta) == len(qs)
