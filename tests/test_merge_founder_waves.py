#!/usr/bin/env python3
"""Offline unit & CLI tests for scripts/merge_founder_waves.py."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import merge_founder_waves as mfw  # noqa: E402


def _git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"git {' '.join(args)} failed ({proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    return proc


def _short_sha(cwd: Path, ref: str) -> str:
    return _git(cwd, "rev-parse", "--short=7", f"{ref}^{{commit}}").stdout.strip()


def _create_temp_git_fixture(tmp_dir: Path, *, with_conflict: bool = False) -> tuple[Path, dict[str, str]]:
    """Create an isolated bare remote + local clone with main and wave branches."""
    bare = tmp_dir / "remote.git"
    work = tmp_dir / "work"
    _git(tmp_dir, "init", "--bare", "--initial-branch=main", str(bare))
    _git(tmp_dir, "clone", str(bare), str(work))
    _git(work, "config", "user.name", "TestForge CI")
    _git(work, "config", "user.email", "ci@testforge.local")

    # Initial main commit.
    (work / "README.md").write_text("# Base\n", encoding="utf-8")
    (work / "shared.txt").write_text("line1=base\n", encoding="utf-8")
    _git(work, "add", "README.md", "shared.txt")
    _git(work, "commit", "-m", "chore: initial main")
    _git(work, "push", "-u", "origin", "main")

    shas: dict[str, str] = {"main": _short_sha(work, "main")}

    # Wave A branch (stacked base).
    _git(work, "checkout", "-b", "ops/wave-a-base", "main")
    (work / "wave_a.txt").write_text("wave a\n", encoding="utf-8")
    _git(work, "add", "wave_a.txt")
    _git(work, "commit", "-m", "feat: wave a")
    _git(work, "push", "-u", "origin", "ops/wave-a-base")
    shas["ops/wave-a-base"] = _short_sha(work, "ops/wave-a-base")

    # Wave A child stacked directly on ops/wave-a-base (tests fast-forward/ancestor handling).
    _git(work, "checkout", "-b", "ops/wave-a-child", "ops/wave-a-base")
    (work / "wave_a_child.txt").write_text("wave a child\n", encoding="utf-8")
    _git(work, "add", "wave_a_child.txt")
    _git(work, "commit", "-m", "feat: wave a child")
    _git(work, "push", "-u", "origin", "ops/wave-a-child")
    shas["ops/wave-a-child"] = _short_sha(work, "ops/wave-a-child")

    # Wave B branch off main.
    _git(work, "checkout", "-b", "gtm/wave-b-kit", "main")
    if with_conflict:
        (work / "shared.txt").write_text("line1=from-wave-b\n", encoding="utf-8")
        _git(work, "add", "shared.txt")
    else:
        (work / "wave_b.txt").write_text("wave b\n", encoding="utf-8")
        _git(work, "add", "wave_b.txt")
    _git(work, "commit", "-m", "feat: wave b")
    _git(work, "push", "-u", "origin", "gtm/wave-b-kit")
    shas["gtm/wave-b-kit"] = _short_sha(work, "gtm/wave-b-kit")

    # Wave C branch off main (conflicts with wave-b when with_conflict=True).
    _git(work, "checkout", "-b", "gtm/wave-c-doc", "main")
    if with_conflict:
        (work / "shared.txt").write_text("line1=from-wave-c\n", encoding="utf-8")
        _git(work, "add", "shared.txt")
    else:
        (work / "wave_c.txt").write_text("wave c\n", encoding="utf-8")
        _git(work, "add", "wave_c.txt")
    _git(work, "commit", "-m", "feat: wave c")
    _git(work, "push", "-u", "origin", "gtm/wave-c-doc")
    shas["gtm/wave-c-doc"] = _short_sha(work, "gtm/wave-c-doc")

    # Return worktree to main and clean up local feature branch refs so origin/* is authoritative.
    _git(work, "checkout", "main")
    for br in ("ops/wave-a-base", "ops/wave-a-child", "gtm/wave-b-kit", "gtm/wave-c-doc"):
        _git(work, "branch", "-D", br)
    _git(work, "fetch", "origin", "--prune")
    return work, shas


def _write_digest(
    digest_path: Path,
    rows: list[tuple[int, str, str, str]],
) -> Path:
    lines = [
        "# Test Founder Merge Digest",
        "",
        "| Order | Wave | Branch | Verified Tip SHA | Linear | Scope |",
        "| :---: | :---: | :--- | :--- | :--- | :--- |",
    ]
    for order, wave, branch, sha in rows:
        lines.append(f"| {order} | {wave} | [`{branch}`](docs/INDEX.md) | `{sha}` | HER-1 | Scope {order} |")
    lines.append("")
    digest_path.write_text("\n".join(lines), encoding="utf-8")
    return digest_path


class TestMergeFounderWaves(unittest.TestCase):
    def test_parse_live_digest_table_and_wave_filtering(self) -> None:
        digest = REPO_ROOT / "docs/FOUNDER_MERGE_DIGEST_20261203.md"
        all_entries = mfw.parse_digest_table(digest, wave_filter="all")
        self.assertEqual(len(all_entries), 37)
        self.assertEqual(len({e.branch for e in all_entries}), 37)
        self.assertEqual([e.order for e in all_entries], list(range(1, 38)))

        by_wave = {w: mfw.parse_digest_table(digest, wave_filter=w) for w in ("A", "B", "C", "D")}
        self.assertEqual(sum(len(v) for v in by_wave.values()), 37)
        for wave_key, entries in by_wave.items():
            self.assertGreater(len(entries), 0)
            self.assertTrue(all(e.wave == wave_key for e in entries))

        with self.assertRaises(ValueError):
            mfw.parse_digest_table(digest, wave_filter="Z")
        with self.assertRaises(FileNotFoundError):
            mfw.parse_digest_table(REPO_ROOT / "docs/DOES_NOT_EXIST.md")

    def test_default_dry_run_checks_shas_and_leaves_main_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work, shas = _create_temp_git_fixture(Path(td), with_conflict=False)
            digest = _write_digest(
                Path(td) / "digest.md",
                [
                    (1, "A", "ops/wave-a-child", shas["ops/wave-a-child"]),
                    (2, "B", "gtm/wave-b-kit", shas["gtm/wave-b-kit"]),
                    (3, "C", "gtm/wave-c-doc", shas["gtm/wave-c-doc"]),
                ],
            )
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = mfw.main(["--repo-root", str(work), "--digest", str(digest), "--format", "json"])
            self.assertEqual(rc, 0)
            report = json.loads(stdout.getvalue())
            self.assertEqual(report["mode"], "dry-run")
            self.assertTrue(report["ok"])
            self.assertFalse(report["mutated_main"])
            self.assertEqual(report["sha_exact_matches"], 3)
            self.assertEqual(report["sha_mismatches"], 0)
            self.assertEqual(_short_sha(work, "main"), shas["main"])

            # Stale SHA fails dry-run without mutating main.
            stale_digest = _write_digest(
                Path(td) / "digest_stale.md",
                [(1, "B", "gtm/wave-b-kit", "0000000")],
            )
            stdout_stale = io.StringIO()
            with contextlib.redirect_stdout(stdout_stale):
                rc_stale = mfw.main(
                    ["--repo-root", str(work), "--digest", str(stale_digest), "--format", "json"]
                )
            self.assertEqual(rc_stale, 1)
            stale_report = json.loads(stdout_stale.getvalue())
            self.assertFalse(stale_report["ok"])
            self.assertEqual(stale_report["sha_mismatches"], 1)
            self.assertEqual(stale_report["branches"][0]["status"], "sha_mismatch")
            self.assertEqual(_short_sha(work, "main"), shas["main"])

    def test_verify_worktree_clean_merge_and_temp_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work, shas = _create_temp_git_fixture(Path(td), with_conflict=False)
            # Notice wave-a-child (order 1) already contains wave-a-base (order 2) -> exercises ancestor handling.
            digest = _write_digest(
                Path(td) / "digest.md",
                [
                    (1, "A", "ops/wave-a-child", shas["ops/wave-a-child"]),
                    (2, "A", "ops/wave-a-base", shas["ops/wave-a-base"]),
                    (3, "B", "gtm/wave-b-kit", shas["gtm/wave-b-kit"]),
                    (4, "C", "gtm/wave-c-doc", shas["gtm/wave-c-doc"]),
                ],
            )
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = mfw.main(
                    [
                        "--repo-root",
                        str(work),
                        "--digest",
                        str(digest),
                        "--verify-worktree",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc, 0)
            report = json.loads(stdout.getvalue())
            self.assertEqual(report["mode"], "verify-worktree")
            self.assertTrue(report["ok"])
            self.assertFalse(report["mutated_main"])
            self.assertEqual(report["merged_cleanly"], 4)
            self.assertEqual(report["conflicts"], [])
            self.assertEqual(report["branches"][1]["status"], "already_merged")
            self.assertEqual(_short_sha(work, "main"), shas["main"])

            # Verify ephemeral temp worktree was deleted.
            wt_list = _git(work, "worktree", "list", "--porcelain").stdout
            self.assertEqual(wt_list.count("worktree "), 1)

    def test_verify_worktree_detects_conflicts_without_polluting_repo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work, shas = _create_temp_git_fixture(Path(td), with_conflict=True)
            digest = _write_digest(
                Path(td) / "digest_conflict.md",
                [
                    (1, "B", "gtm/wave-b-kit", shas["gtm/wave-b-kit"]),
                    (2, "C", "gtm/wave-c-doc", shas["gtm/wave-c-doc"]),
                ],
            )
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = mfw.main(
                    [
                        "--repo-root",
                        str(work),
                        "--digest",
                        str(digest),
                        "--verify-worktree",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc, 1)
            report = json.loads(stdout.getvalue())
            self.assertFalse(report["ok"])
            self.assertFalse(report["mutated_main"])
            self.assertEqual(len(report["conflicts"]), 1)
            self.assertEqual(report["conflicts"][0]["branch"], "gtm/wave-c-doc")
            self.assertEqual(report["conflicts"][0]["files"], ["shared.txt"])
            self.assertEqual(_short_sha(work, "main"), shas["main"])
            self.assertEqual(_git(work, "status", "--porcelain").stdout.strip(), "")
            self.assertEqual(_git(work, "worktree", "list", "--porcelain").stdout.count("worktree "), 1)

    def test_execute_fails_closed_without_confirm_and_merges_with_confirm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work, shas = _create_temp_git_fixture(Path(td), with_conflict=False)
            digest = _write_digest(
                Path(td) / "digest.md",
                [
                    (1, "A", "ops/wave-a-child", shas["ops/wave-a-child"]),
                    (2, "B", "gtm/wave-b-kit", shas["gtm/wave-b-kit"]),
                ],
            )
            entries = mfw.parse_digest_table(digest)
            with self.assertRaises(PermissionError):
                mfw.run_execute(work, entries, confirm_main_merge=False)

            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                rc_denied = mfw.main(
                    ["--repo-root", str(work), "--digest", str(digest), "--execute"]
                )
            self.assertEqual(rc_denied, 2)
            self.assertIn("--confirm-main-merge", stderr.getvalue())
            self.assertEqual(_short_sha(work, "main"), shas["main"])

            # Confirmed local execution merges onto main.
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc_ok = mfw.main(
                    [
                        "--repo-root",
                        str(work),
                        "--digest",
                        str(digest),
                        "--execute",
                        "--confirm-main-merge",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc_ok, 0)
            report = json.loads(stdout.getvalue())
            self.assertTrue(report["ok"])
            self.assertTrue(report["mutated_main"])
            self.assertEqual(report["merged_cleanly"], 2)
            self.assertNotEqual(_short_sha(work, "main"), shas["main"])
            self.assertTrue((work / "wave_a_child.txt").is_file())
            self.assertTrue((work / "wave_b.txt").is_file())

    def test_cli_markdown_output_formatting(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work, shas = _create_temp_git_fixture(Path(td), with_conflict=False)
            digest = _write_digest(
                Path(td) / "digest.md",
                [(1, "B", "gtm/wave-b-kit", shas["gtm/wave-b-kit"])],
            )
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                rc = mfw.main(
                    ["--repo-root", str(work), "--digest", str(digest), "--format", "markdown"]
                )
            self.assertEqual(rc, 0)
            md = stdout.getvalue()
            self.assertIn("# Founder Wave Merge Report — `dry-run` (PASS)", md)
            self.assertIn("**Mutated `main`:** `False`", md)
            self.assertIn("**SHA Matches:** `1/1`", md)
            self.assertIn("| 1 | B | `gtm/wave-b-kit` |", md)


if __name__ == "__main__":
    unittest.main()
