"""Tests for scripts/verify_docs_drift.py (Zero-Drift Docs Guard)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import verify_docs_drift as vdd  # noqa: E402


def _create_minimal_valid_repo(root: Path) -> None:
    """Create a minimal synthetic repo that passes all verify_docs_drift checks."""
    api_dir = root / "deploy" / "herb_serve_rs" / "src"
    api_dir.mkdir(parents=True, exist_ok=True)
    (api_dir / "api.rs").write_text(
        '\n'.join(
            [
                'const PRIMS: [&str; 5] = ["noul", "choice", "score", "box", "span"];',
                'const ROUTES: [&str; 3] = ["/v1/systemone", "/v1/models", "/health"];',
                'const TIMING: &str = "server-timing";',
                'const USAGE: &str = "input_tokens";',
            ]
        ),
        encoding="utf-8",
    )
    (api_dir / "render.rs").write_text(
        'const USAGE_FIELD: &str = "input_tokens";\n',
        encoding="utf-8",
    )

    papers_dir = root / "papers"
    papers_dir.mkdir(parents=True, exist_ok=True)
    (papers_dir / "INDEX.md").write_text(
        "\n".join(
            [
                "# Papers",
                "- papers/herb_omni_v3/",
                "- papers/typed_decision_adapters/",
                "- papers/herb_serve_rs/",
                "- papers/cross_basin_born_again_kd/",
            ]
        ),
        encoding="utf-8",
    )

    docs_dir = root / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "GUIDE.md").write_text(
        "# Guide\n\nValid guide.\n",
        encoding="utf-8",
    )
    (docs_dir / "herb-tokens.css").write_text(
        ":root { --herb-ink: #1F2D27; }\n",
        encoding="utf-8",
    )
    (docs_dir / "INDEX.md").write_text(
        "\n".join(
            [
                "# Docs Index",
                "- [INDEX.md](INDEX.md)",
                "- [GUIDE.md](GUIDE.md)",
                "- [herb-tokens.css](herb-tokens.css)",
                "- papers/herb_omni_v3/",
                "- papers/typed_decision_adapters/",
                "- papers/herb_serve_rs/",
                "- papers/cross_basin_born_again_kd/",
            ]
        ),
        encoding="utf-8",
    )


class TestVerifyDocsDrift(unittest.TestCase):
    """Test suite for Zero-Drift Docs Guard."""

    def test_real_repo_passes_cleanly(self) -> None:
        report = vdd.verify_docs_drift(REPO_ROOT)
        self.assertEqual(
            report.errors,
            [],
            f"Expected 0 errors on real repo, got: {report.errors}",
        )
        self.assertTrue(report.ok)
        self.assertGreaterEqual(report.files_checked, 20)

    def test_api_rs_contract_extraction_matches_all_five_primitives(self) -> None:
        api_rs = REPO_ROOT / "deploy" / "herb_serve_rs" / "src" / "api.rs"
        render_rs = REPO_ROOT / "deploy" / "herb_serve_rs" / "src" / "render.rs"
        contract, findings = vdd.extract_api_contract(api_rs, render_rs)
        self.assertEqual(findings, [])
        self.assertEqual(
            contract["primitives"],
            ["noul", "choice", "score", "box", "span"],
        )
        self.assertEqual(
            contract["routes"],
            ["/v1/systemone", "/v1/models", "/health"],
        )
        self.assertTrue(contract["input_tokens"])
        self.assertTrue(contract["omits_output_tokens"])
        self.assertTrue(contract["server_timing"])

    def test_catches_stale_output_tokens_in_json_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_minimal_valid_repo(root)
            (root / "docs" / "GUIDE.md").write_text(
                '# Guide\n\n```json\n{\n  "usage": { "input_tokens": 42, "output_tokens": 0 }\n}\n```\n',
                encoding="utf-8",
            )
            report = vdd.verify_docs_drift(root)
            rules = [e.rule for e in report.errors]
            self.assertIn("stale_output_tokens", rules)

    def test_allows_prose_mention_of_output_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_minimal_valid_repo(root)
            (root / "docs" / "GUIDE.md").write_text(
                '# Guide\n\nThe `/v1/systemone` response emits zero `output_tokens` and omits `"output_tokens"`.\n',
                encoding="utf-8",
            )
            report = vdd.verify_docs_drift(root)
            self.assertEqual(report.errors, [])

    def test_catches_list_style_assets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_minimal_valid_repo(root)
            (root / "docs" / "GUIDE.md").write_text(
                '# Guide\n\n```json\n{\n  "assets": ["https://example.com/a.png"]\n}\n```\n',
                encoding="utf-8",
            )
            report = vdd.verify_docs_drift(root)
            rules = [e.rule for e in report.errors]
            self.assertIn("assets_list_syntax", rules)

    def test_catches_legacy_criteria_true_in_json_example(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_minimal_valid_repo(root)
            (root / "docs" / "GUIDE.md").write_text(
                '# Guide\n\n```json\n{\n  "type": "noul",\n  "criteria_true": "yes"\n}\n```\n',
                encoding="utf-8",
            )
            report = vdd.verify_docs_drift(root)
            rules = [e.rule for e in report.errors]
            self.assertIn("legacy_criteria_keys", rules)

    def test_catches_broken_relative_markdown_link_and_skips_paper_singular(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_minimal_valid_repo(root)
            (root / "docs" / "GUIDE.md").write_text(
                "\n".join(
                    [
                        "# Guide",
                        "Valid: [index](INDEX.md)",
                        "Skipped singular paper: [draft](../paper/main.tex)",
                        "Broken: [missing](DOES_NOT_EXIST.md)",
                    ]
                ),
                encoding="utf-8",
            )
            report = vdd.verify_docs_drift(root)
            broken = [e for e in report.errors if e.rule == "broken_relative_link"]
            self.assertEqual(len(broken), 1)
            self.assertIn("DOES_NOT_EXIST.md", broken[0].message)

    def test_catches_unindexed_doc_missing_from_docs_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_minimal_valid_repo(root)
            (root / "docs" / "ORPHAN.md").write_text("# Orphan\n", encoding="utf-8")
            report = vdd.verify_docs_drift(root)
            unindexed = [e for e in report.errors if e.rule == "unindexed_doc"]
            self.assertEqual(len(unindexed), 1)
            self.assertIn("ORPHAN.md", unindexed[0].message)

    def test_catches_legacy_pink_outside_design_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_minimal_valid_repo(root)
            (root / "docs" / "HERB_DESIGN_SYSTEM.md").write_text(
                "# Design\nNever use legacy pink (`#ad267e` / `#e74cbc`).\n",
                encoding="utf-8",
            )
            (root / "docs" / "GUIDE.md").write_text(
                "# Guide\nBad accent color: #ad267e\n",
                encoding="utf-8",
            )
            idx = root / "docs" / "INDEX.md"
            idx.write_text(
                idx.read_text(encoding="utf-8") + "\n- [HERB_DESIGN_SYSTEM.md](HERB_DESIGN_SYSTEM.md)\n",
                encoding="utf-8",
            )
            report = vdd.verify_docs_drift(root)
            pink_errors = [e for e in report.errors if e.rule == "legacy_pink_hex"]
            self.assertEqual(len(pink_errors), 1)
            self.assertEqual(pink_errors[0].file, "docs/GUIDE.md")

    def test_playground_dir_and_cli_json_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_minimal_valid_repo(root)
            pg = root / "playground"
            (pg / "lib").mkdir(parents=True, exist_ok=True)
            (pg / "public").mkdir(parents=True, exist_ok=True)
            (pg / "lib" / "docs-data.ts").write_text(
                'export const bad = { "assets": ["img0"] };\n',
                encoding="utf-8",
            )
            (pg / "public" / "openapi.json").write_text(
                json.dumps({"usage": {"input_tokens": 10}}),
                encoding="utf-8",
            )
            exit_code = vdd.main(
                ["--repo-root", str(root), "--playground-dir", str(pg), "--json"]
            )
            self.assertEqual(exit_code, 1)


if __name__ == "__main__":
    unittest.main()
