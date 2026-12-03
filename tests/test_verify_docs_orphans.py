from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import verify_docs_orphans as audit  # noqa: E402


def _write_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _build_clean_fixture(root: Path) -> None:
    _write_file(
        root / "docs" / "INDEX.md",
        "\n".join(
            [
                "# Docs Index",
                "",
                "- [Guide](GUIDE.md)",
                "- [Research Memo](research/MEMO.md)",
                "- [Model Card](model_cards/herb/README.md)",
            ]
        )
        + "\n",
    )
    _write_file(
        root / "docs" / "GUIDE.md",
        "\n".join(
            [
                "# Guide",
                "",
                "See [Research Memo](research/MEMO.md) and [Knowledge 01](../knowledge/01-basics.md).",
                "External [Link](https://example.com) and anchor [Top](#guide).",
                "Ephemeral [Run](../runs/test_run/report.md) and local [Old](file:///tmp/old.md).",
                "Inline code `[not_a_link](missing_inline.md)` should be skipped.",
                "",
                "```markdown",
                "[fenced_link](missing_fenced.md)",
                "```",
            ]
        )
        + "\n",
    )
    _write_file(
        root / "docs" / "research" / "MEMO.md",
        "# Research Memo\n\nBack to [Guide](../GUIDE.md).\n",
    )
    _write_file(
        root / "docs" / "model_cards" / "herb" / "README.md",
        "# Model Card\n\nSee [Guide](../../GUIDE.md#guide).\n",
    )
    _write_file(
        root / "knowledge" / "README.md",
        "\n".join(
            [
                "# Knowledge",
                "",
                "- [Basics](01-basics.md)",
                "- [Ops Note](ops/02-runbook.md)",
            ]
        )
        + "\n",
    )
    _write_file(
        root / "knowledge" / "01-basics.md",
        "# Basics\n\nSee [Guide](../docs/GUIDE.md) and [Ops](ops/02-runbook.md).\n",
    )
    _write_file(
        root / "knowledge" / "ops" / "02-runbook.md",
        "# Runbook\n\nBack to [Basics](../01-basics.md).\n",
    )


class VerifyDocsOrphansTests(unittest.TestCase):
    def test_clean_tree_passes_strict(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _build_clean_fixture(root)

            report = audit.verify_docs_orphans(root)
            self.assertTrue(report.passed(strict=True))
            self.assertEqual(report.docs_checked, 4)
            self.assertEqual(report.knowledge_checked, 3)
            self.assertGreaterEqual(report.links_checked, 7)
            self.assertEqual(report.unindexed_docs, [])
            self.assertEqual(report.broken_links, [])

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exit_code = audit.main(["--repo-root", str(root), "--strict"])
            self.assertEqual(exit_code, 0)
            self.assertIn("PASS", stdout.getvalue())

    def test_detects_unindexed_docs_top_level_and_nested(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _build_clean_fixture(root)

            # 1) Top-level docs orphan.
            _write_file(root / "docs" / "ORPHAN.md", "# Orphan\n")
            # 2) Nested template must NOT match sibling README.md in INDEX.md.
            _write_file(
                root / "docs" / "model_cards" / "herb" / "README.template.md",
                "# Template\n",
            )
            # 3) Top-level GUIDE sibling name clash under subdir must NOT mask unindexed file.
            _write_file(root / "docs" / "research" / "GUIDE.md", "# Nested Guide\n")
            # 4) Knowledge orphan.
            _write_file(root / "knowledge" / "07-orphan.md", "# Forgotten Note\n")

            report = audit.verify_docs_orphans(root)
            self.assertFalse(report.passed(strict=True))
            self.assertEqual(
                sorted(report.unindexed_docs),
                [
                    "docs/ORPHAN.md",
                    "docs/model_cards/herb/README.template.md",
                    "docs/research/GUIDE.md",
                    "knowledge/07-orphan.md",
                ],
            )

            with contextlib.redirect_stdout(io.StringIO()):
                exit_code = audit.main(["--repo-root", str(root), "--json"])
            self.assertEqual(exit_code, 1)

    def test_detects_broken_relative_links_in_docs_and_knowledge(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _build_clean_fixture(root)

            _write_file(
                root / "docs" / "GUIDE.md",
                "\n".join(
                    [
                        "# Guide",
                        "",
                        "Broken local [Missing](MISSING_DOC.md).",
                        "Outside repo [Escape](../../../etc/passwd).",
                        "Valid [Memo](research/MEMO.md).",
                    ]
                )
                + "\n",
            )
            _write_file(
                root / "knowledge" / "01-basics.md",
                "# Basics\n\nBroken cross link [Bad](../docs/NO_SUCH_DOC.md).\n",
            )

            report = audit.verify_docs_orphans(root)
            self.assertFalse(report.passed(strict=False))
            self.assertEqual(len(report.broken_links), 3)
            broken_targets = {(item["file"], item["target"]) for item in report.broken_links}
            self.assertEqual(
                broken_targets,
                {
                    ("docs/GUIDE.md", "MISSING_DOC.md"),
                    ("docs/GUIDE.md", "../../../etc/passwd"),
                    ("knowledge/01-basics.md", "../docs/NO_SUCH_DOC.md"),
                },
            )

    def test_strictly_ignores_paper_singular_tree_and_links(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _build_clean_fixture(root)

            # Singular `paper/` dir with broken links must never be touched or reported.
            _write_file(root / "paper" / "draft.md", "# Draft\n\n[Dead](dead.md)\n")
            _write_file(root / "papers" / "herb_v1" / "main.tex", "% valid plural papers dir\n")
            _write_file(
                root / "docs" / "GUIDE.md",
                "\n".join(
                    [
                        "# Guide",
                        "",
                        "Ignore singular [Paper](../paper/nonexistent.md).",
                        "Ignore rooted singular [PaperRoot](/paper/draft.md).",
                        "Check plural [ValidPaper](../papers/herb_v1/main.tex).",
                    ]
                )
                + "\n",
            )

            report = audit.verify_docs_orphans(root)
            self.assertTrue(report.passed(strict=True))
            self.assertEqual(report.errors, [])

            # Broken link to `papers/` plural MUST still be flagged.
            _write_file(
                root / "docs" / "GUIDE.md",
                "# Guide\n\n[BrokenPlural](../papers/herb_v1/missing.tex)\n",
            )
            broken_report = audit.verify_docs_orphans(root)
            self.assertFalse(broken_report.passed(strict=True))
            self.assertEqual(len(broken_report.broken_links), 1)
            self.assertEqual(
                broken_report.broken_links[0]["target"],
                "../papers/herb_v1/missing.tex",
            )

    def test_cli_json_and_both_formats(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _build_clean_fixture(root)
            _write_file(root / "docs" / "STRAY.md", "# Stray\n")

            json_out = io.StringIO()
            with contextlib.redirect_stdout(json_out):
                code_json = audit.main(
                    ["--repo-root", str(root), "--format", "json", "--strict"]
                )
            self.assertEqual(code_json, 1)
            payload = json.loads(json_out.getvalue())
            self.assertFalse(payload["ok"])
            self.assertTrue(payload["strict"])
            self.assertEqual(payload["summary"]["unindexed_count"], 1)
            self.assertEqual(payload["unindexed_docs"], ["docs/STRAY.md"])

            both_out = io.StringIO()
            with contextlib.redirect_stdout(both_out):
                code_both = audit.main(["--repo-root", str(root), "--format", "both"])
            self.assertEqual(code_both, 1)
            text = both_out.getvalue()
            self.assertIn("# Docs & Knowledge Orphan Audit (FAIL)", text)
            self.assertIn('"unindexed_docs"', text)

    def test_missing_index_files_reported_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _write_file(root / "docs" / "ONLY.md", "# Only\n")
            _write_file(root / "knowledge" / "NOTE.md", "# Note\n")

            report = audit.verify_docs_orphans(root)
            self.assertFalse(report.passed(strict=True))
            codes = [item.code for item in report.errors]
            self.assertEqual(codes.count("missing_index"), 2)

    def test_live_repo_root_excludes_paper_and_checks_knowledge(self) -> None:
        report = audit.verify_docs_orphans(REPO_ROOT)
        self.assertGreater(report.docs_checked, 0)
        self.assertGreater(report.knowledge_checked, 0)
        self.assertGreater(report.links_checked, 0)

        for item in report.findings:
            self.assertFalse(item.file.startswith("paper/"))
            if item.target is not None:
                self.assertNotIn("paper/", item.target)

        knowledge_findings = [item for item in report.findings if item.section == "knowledge"]
        self.assertEqual(knowledge_findings, [])


if __name__ == "__main__":
    unittest.main()
