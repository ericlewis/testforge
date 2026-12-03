"""Tests for scripts/verify_papers_lint.py (LaTeX & papers/INDEX.md linter)."""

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

import verify_papers_lint as vpl  # noqa: E402


def _create_clean_papers_repo(root: Path, include_singular_paper: bool = True) -> None:
    """Create a synthetic repo with clean multi-file and single-file papers/."""
    papers_dir = root / "papers"
    alpha_dir = papers_dir / "alpha_paper"
    (alpha_dir / "sections").mkdir(parents=True, exist_ok=True)
    beta_dir = papers_dir / "beta_paper"
    beta_dir.mkdir(parents=True, exist_ok=True)

    (papers_dir / "INDEX.md").write_text(
        "\n".join(
            [
                "# Living Papers Index",
                "",
                "| # | Directory | Title |",
                "| :-: | :--- | :--- |",
                "| 1 | `papers/alpha_paper/` | Alpha |",
                "| 2 | `papers/beta_paper/` | Beta |",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (alpha_dir / "refs.bib").write_text(
        "\n".join(
            [
                "@inproceedings{vaswani2017attention,",
                "  title={Attention Is All You Need},",
                "  year={2017}",
                "}",
                "@article{herb2026omni,",
                "  title={Herb Omni},",
                "  year={2026}",
                "}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (alpha_dir / "main.tex").write_text(
        "\n".join(
            [
                r"\documentclass[10pt]{article}",
                r"\usepackage[numbers,sort&compress]{natbib}",
                r"\usepackage{amsmath,booktabs,hyperref}",
                r"\begin{document}",
                r"\section{Overview \& Setup}",
                r"\label{sec:overview}",
                r"See Section~\ref{sec:results}, Eq.~\eqref{eq:piecewise}, and Table~\ref{tab:scores}.",
                r"Prior work~\citep[see][p.~2]{vaswani2017attention,herb2026omni} holds 100\%.% fake & \cite{missing}",
                r"Docs: \url{https://herb.ericlewis.ai/v1?a=1&b=2} and \href{https://example.org?x=1&y=2}{Portal \& Docs}.",
                r"Inline literal: \verb|raw & 100% \ref{nope} \cite{nope}| works cleanly.",
                r"\input{sections/01_results}",
                r"\bibliographystyle{plainnat}",
                r"\bibliography{refs}",
                r"\end{document}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (alpha_dir / "sections" / "01_results.tex").write_text(
        "\n".join(
            [
                r"\section{Empirical Results}",
                r"\label{sec:results}",
                r"\begin{equation}",
                r"\label{eq:piecewise}",
                r"f(x) = \begin{cases}",
                r"x, & x \ge 0 \\",
                r"0, & \text{otherwise}.",
                r"\end{cases}",
                r"\end{equation}",
                r"\begin{table}[t]",
                r"\centering",
                r"\begin{tabular}{lc}",
                r"\toprule",
                r"Arm & Score \\",
                r"\midrule",
                r"Baseline & 0.85 \\",
                r"Herb & 0.94 \\",
                r"\bottomrule",
                r"\end{tabular}",
                r"\caption{Main \& Ablation Scores \cite{herb2026omni}.}",
                r"\label{tab:scores}",
                r"\end{table}",
                r"\begin{verbatim}",
                r"unescaped & inside verbatim, \cite{ghost}, \ref{broken}, \begin{open}",
                r"\end{verbatim}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Single-file paper with no refs.bib and no citations (like cross_basin_born_again_kd).
    (beta_dir / "main.tex").write_text(
        "\n".join(
            [
                r"\documentclass[10pt]{article}",
                r"\begin{document}",
                r"\section{Single File}",
                r"\label{sec:single}",
                r"Self-reference to Section~\ref{sec:single}.",
                r"Inline table: \begin{tabular}{ll} K & V \\ \end{tabular}",
                r"\end{document}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    if include_singular_paper:
        # Must NEVER be scanned or required in papers/INDEX.md.
        singular_dir = root / "paper"
        singular_dir.mkdir(parents=True, exist_ok=True)
        (singular_dir / "main.tex").write_text(
            "\n".join(
                [
                    r"\begin{document}",
                    r"\section{Unrelated Singular Paper & Draft}",
                    r"\cite{not_in_bib} \ref{not_defined}",
                    r"% intentionally unclosed document!",
                ]
            )
            + "\n",
            encoding="utf-8",
        )


class TestVerifyPapersLint(unittest.TestCase):
    """Test suite for scripts/verify_papers_lint.py."""

    def test_clean_papers_pass_and_ignore_singular_paper_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_clean_papers_repo(root, include_singular_paper=True)

            discovered_names = [d.name for d in vpl.discover_paper_dirs(root)]
            self.assertEqual(discovered_names, ["alpha_paper", "beta_paper"])
            self.assertNotIn("paper", discovered_names)

            report = vpl.verify_papers_lint(root)
            self.assertEqual(report.errors, [], f"Unexpected errors: {report.errors}")
            self.assertEqual(
                report.warnings, [], f"Unexpected warnings: {report.warnings}"
            )
            self.assertTrue(report.ok)
            self.assertEqual(report.papers_checked, 2)
            self.assertEqual(vpl.main(["--repo-root", str(root), "--strict"]), 0)

    def test_catches_unescaped_ampersand_outside_tables_and_math(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_clean_papers_repo(root)
            sec = root / "papers" / "alpha_paper" / "sections" / "01_results.tex"
            sec.write_text(
                sec.read_text(encoding="utf-8")
                + "\n"
                + r"\subsection{Sealed Benchmark & SpatialBoxHead Pilot}"
                + "\n"
                + r"\href{https://example.org?q=1&p=2}{Bad Display & Text}"
                + "\n",
                encoding="utf-8",
            )

            report = vpl.verify_papers_lint(root)
            amp_errors = [e for e in report.errors if e.rule == "unescaped_ampersand"]
            self.assertEqual(len(amp_errors), 2)
            self.assertEqual(
                amp_errors[0].file, "papers/alpha_paper/sections/01_results.tex"
            )
            self.assertEqual(vpl.main(["--repo-root", str(root)]), 1)

    def test_catches_unbalanced_begin_end_environments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_clean_papers_repo(root)
            beta_tex = root / "papers" / "beta_paper" / "main.tex"
            beta_tex.write_text(
                "\n".join(
                    [
                        r"\begin{document}",
                        r"\begin{itemize}",
                        r"\item Mismatched closer",
                        r"\end{enumerate}",
                        r"\begin{table}",
                        r"\end{document}",
                        r"\end{abstract}",
                        r"\begin{center}",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            report = vpl.verify_papers_lint(root)
            env_errors = [
                e for e in report.errors if e.rule == "unbalanced_environment"
            ]
            self.assertGreaterEqual(len(env_errors), 4)
            self.assertTrue(
                any("Mismatched \\end{enumerate}" in e.message for e in env_errors)
            )
            self.assertTrue(
                any("Unclosed \\begin{itemize}" in e.message for e in env_errors)
            )
            self.assertTrue(
                any("Unclosed \\begin{table}" in e.message for e in env_errors)
            )
            self.assertTrue(
                any("Unexpected \\end{abstract}" in e.message for e in env_errors)
            )
            self.assertTrue(
                any("Unclosed \\begin{center}" in e.message for e in env_errors)
            )

    def test_catches_missing_cite_in_refs_bib(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_clean_papers_repo(root)
            sec = root / "papers" / "alpha_paper" / "sections" / "01_results.tex"
            sec.write_text(
                sec.read_text(encoding="utf-8")
                + "\n"
                + r"See prior multimodal bridge work~\citep{vaswani2017attention,liu2023llava}."
                + "\n",
                encoding="utf-8",
            )

            report = vpl.verify_papers_lint(root)
            cite_errors = [e for e in report.errors if e.rule == "missing_citation"]
            self.assertEqual(len(cite_errors), 1)
            self.assertIn("liu2023llava", cite_errors[0].message)
            self.assertEqual(
                cite_errors[0].file, "papers/alpha_paper/sections/01_results.tex"
            )

    def test_catches_missing_cite_when_paper_lacks_bib_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_clean_papers_repo(root)
            beta_tex = root / "papers" / "beta_paper" / "main.tex"
            beta_tex.write_text(
                beta_tex.read_text(encoding="utf-8").replace(
                    r"\end{document}",
                    r"Needs bib~\cite{missing2026}." + "\n" + r"\end{document}",
                ),
                encoding="utf-8",
            )

            report = vpl.verify_papers_lint(root)
            cite_errors = [e for e in report.errors if e.rule == "missing_citation"]
            self.assertEqual(len(cite_errors), 1)
            self.assertIn("missing2026", cite_errors[0].message)
            self.assertIn("no refs.bib", cite_errors[0].message)

    def test_catches_broken_ref_missing_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_clean_papers_repo(root)
            sec = root / "papers" / "alpha_paper" / "sections" / "01_results.tex"
            sec.write_text(
                sec.read_text(encoding="utf-8")
                + "\n"
                + r"Broken reference Table~\ref{tab:does_not_exist} and Eq.~\eqref{eq:missing}."
                + "\n",
                encoding="utf-8",
            )

            report = vpl.verify_papers_lint(root)
            ref_errors = [e for e in report.errors if e.rule == "broken_ref"]
            self.assertEqual(len(ref_errors), 2)
            messages = " | ".join(e.message for e in ref_errors)
            self.assertIn("tab:does_not_exist", messages)
            self.assertIn("eq:missing", messages)

    def test_catches_unindexed_paper_in_papers_index_and_boundary_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_clean_papers_repo(root)

            # Create an unindexed paper plus a prefix-collision test (alpha vs alpha_paper).
            orphan = root / "papers" / "alpha"
            orphan.mkdir(parents=True, exist_ok=True)
            (orphan / "main.tex").write_text(
                r"\begin{document}" + "\nHello.\n" + r"\end{document}" + "\n",
                encoding="utf-8",
            )

            report = vpl.verify_papers_lint(root)
            unindexed = [e for e in report.errors if e.rule == "unindexed_paper"]
            self.assertEqual(len(unindexed), 1)
            self.assertIn("papers/alpha/", unindexed[0].message)
            self.assertEqual(unindexed[0].file, "papers/INDEX.md")

    def test_cli_json_output_and_real_repo_discovery(self) -> None:
        # Discover real papers/ under repo root (must strictly exclude paper/ singular).
        discovered = [d.name for d in vpl.discover_paper_dirs(REPO_ROOT)]
        self.assertGreaterEqual(len(discovered), 4)
        self.assertNotIn("paper", discovered)

        # Clean baseline papers already clean on origin/main must pass strictly.
        clean_subset = vpl.verify_papers_lint(
            REPO_ROOT,
            paper_names=[
                "cross_basin_born_again_kd",
                "herb_serve_rs",
                "typed_decision_adapters",
            ],
        )
        self.assertEqual(
            clean_subset.errors,
            [],
            f"Expected clean baseline papers to pass, got: {clean_subset.errors}",
        )
        self.assertEqual(clean_subset.warnings, [])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _create_clean_papers_repo(root)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exit_code = vpl.main(["--repo-root", str(root), "--json"])
            self.assertEqual(exit_code, 0)
            decoded = json.loads(buf.getvalue())
            self.assertTrue(decoded["ok"])
            self.assertEqual(decoded["papers_checked"], 2)
            self.assertEqual(decoded["error_count"], 0)
            self.assertEqual(len(decoded["papers"]), 2)


if __name__ == "__main__":
    unittest.main()
