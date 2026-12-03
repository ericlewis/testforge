"""Offline unit & real-git fixture tests for `scripts/verify_branch_hygiene.py`."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import scripts.verify_branch_hygiene as vbh


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        text=True,
        capture_output=True,
        check=True,
    )
    return proc.stdout.strip()


class BranchHygieneClassifierTests(unittest.TestCase):
    def test_secret_and_paper_classifiers(self) -> None:
        self.assertEqual(vbh.match_secret_path(".env"), "secret_dotenv")
        self.assertEqual(vbh.match_secret_path("sub/.env.local"), "secret_dotenv")
        self.assertEqual(vbh.match_secret_path("config/secrets.env"), "secret_env_file")
        self.assertEqual(vbh.match_secret_path("tls/server.pem"), "secret_pem")
        self.assertEqual(vbh.match_secret_path("ssh/id_ed25519"), "secret_ssh_key")

        # Safe templates and public keys must not false-positive.
        self.assertIsNone(vbh.match_secret_path("deploy/enterprise_kit/.env.example"))
        self.assertIsNone(vbh.match_secret_path(".env.template"))
        self.assertIsNone(vbh.match_secret_path(".env.sample"))
        self.assertIsNone(vbh.match_secret_path("ssh/id_ed25519.pub"))

        # Singular paper/ is protected; plural papers/ is separate.
        self.assertTrue(vbh.touches_frozen_paper("paper/main.tex"))
        self.assertTrue(vbh.touches_frozen_paper("./paper/README.md"))
        self.assertFalse(vbh.touches_frozen_paper("papers/herb_omni_v3/main.tex"))

    def test_parse_worktree_porcelain_and_status(self) -> None:
        porcelain = "\n".join(
            [
                "worktree /tmp/repo",
                "HEAD 1111111222222233333334444444555555566666",
                "branch refs/heads/main",
                "",
                "worktree /tmp/wt-detached",
                "HEAD aaaaaaabbbbbbbcccccccdddddddeeeeeeefffff",
                "detached",
                "locked maintenance",
                "",
                "worktree /tmp/wt-gone",
                "HEAD 9999999888888877777776666666555555544444",
                "branch refs/heads/ops/stale",
                "prunable gitdir file points to non-existent location",
                "",
            ]
        )
        parsed = vbh.parse_worktree_porcelain(porcelain)
        self.assertEqual(len(parsed), 3)
        self.assertEqual(parsed[0]["branch"], "main")
        self.assertFalse(parsed[0]["detached"])
        self.assertTrue(parsed[1]["detached"])
        self.assertTrue(parsed[1]["locked"])
        self.assertEqual(parsed[1]["locked_reason"], "maintenance")
        self.assertTrue(parsed[2]["prunable"])

        status = vbh.parse_porcelain_status(
            "M  scripts/a.py\n M docs/b.md\nR  old.py -> new.py\n?? scratch.txt\n"
        )
        self.assertTrue(status["is_dirty"])
        self.assertEqual(status["dirty_count"], 4)
        self.assertEqual(status["staged_count"], 2)
        self.assertEqual(status["unstaged_count"], 1)
        self.assertEqual(status["untracked_count"], 1)
        self.assertIn("new.py", status["dirty_files"])
        self.assertIn("scratch.txt", status["dirty_files"])


class BranchHygieneEndToEndGitTests(unittest.TestCase):
    def _init_fixture_repo(self, root: Path) -> tuple[Path, Path, Path]:
        bare = root / "origin.git"
        work = root / "repo"
        wt_dirty = root / "wt-dirty"
        bare.mkdir()
        _git(bare, "init", "--bare", "--initial-branch=main")

        _git(root, "clone", str(bare), str(work))
        _git(work, "config", "user.name", "Test User")
        _git(work, "config", "user.email", "test@example.com")

        # Initial main commits (including safe .env.example and pre-existing paper/)
        (work / "deploy" / "enterprise_kit").mkdir(parents=True)
        (work / "deploy" / "enterprise_kit" / ".env.example").write_text("API_KEY=\n", encoding="utf-8")
        (work / "paper").mkdir()
        (work / "paper" / "main.tex").write_text("frozen paper snapshot\n", encoding="utf-8")
        (work / "README.md").write_text("hello\n", encoding="utf-8")
        _git(work, "add", ".")
        _git(work, "commit", "-m", "initial")

        # Stale already-merged branch forked before second main commit
        _git(work, "branch", "gtm/merged-old")
        _git(work, "push", "origin", "gtm/merged-old")

        # Advance main
        (work / "README.md").write_text("hello v2\n", encoding="utf-8")
        _git(work, "add", "README.md")
        _git(work, "commit", "-m", "advance main")
        _git(work, "push", "-u", "origin", "main")

        # Active branch forked from first commit (ahead 2, behind 1)
        _git(work, "checkout", "-b", "ops/active-feature", "origin/gtm/merged-old")
        (work / "scripts").mkdir()
        (work / "scripts" / "tool.py").write_text("print('ok')\n", encoding="utf-8")
        _git(work, "add", "scripts/tool.py")
        _git(work, "commit", "-m", "add tool")
        (work / "scripts" / "tool2.py").write_text("print('ok2')\n", encoding="utf-8")
        _git(work, "add", "scripts/tool2.py")
        _git(work, "commit", "-m", "add tool2")
        _git(work, "push", "origin", "ops/active-feature")

        # Return to main & create a dirty detached worktree (zero violations)
        _git(work, "checkout", "main")
        _git(work, "worktree", "add", "--detach", str(wt_dirty), "origin/main")
        (wt_dirty / "README.md").write_text("dirty edit\n", encoding="utf-8")
        (wt_dirty / "untracked.txt").write_text("temp\n", encoding="utf-8")

        return bare, work, wt_dirty

    def test_clean_policy_with_stale_branch_and_dirty_worktree(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, work, wt_dirty = self._init_fixture_repo(Path(td))
            _git(work, "fetch", "origin", "--prune")

            report = vbh.collect_branch_hygiene(work)
            self.assertTrue(report["ok"])
            self.assertFalse(report["hygiene_clean"])
            self.assertEqual(report["summary"]["branch_count"], 2)
            self.assertEqual(report["summary"]["stale_merged_count"], 1)
            self.assertEqual(report["summary"]["dirty_worktree_count"], 1)
            self.assertEqual(report["summary"]["secret_violation_count"], 0)
            self.assertEqual(report["summary"]["paper_violation_count"], 0)

            by_ref = {b["ref"]: b for b in report["branches"]}
            merged = by_ref["origin/gtm/merged-old"]
            self.assertTrue(merged["already_merged"])
            self.assertTrue(merged["stale_merged"])
            self.assertEqual(merged["ahead"], 0)
            self.assertEqual(merged["behind"], 1)

            active = by_ref["origin/ops/active-feature"]
            self.assertFalse(active["already_merged"])
            self.assertEqual(active["ahead"], 2)
            self.assertEqual(active["behind"], 1)
            self.assertEqual(active["changed_files_count"], 2)

            # Audit must remain strictly read-only on dirty worktree and branches.
            self.assertTrue((wt_dirty / "untracked.txt").is_file())
            self.assertEqual((wt_dirty / "README.md").read_text(encoding="utf-8"), "dirty edit\n")

            # Strict hygiene exits 1 when dirty/stale exist; default exits 0.
            md_path = Path(td) / "hygiene.md"
            json_path = Path(td) / "hygiene.json"
            rc_default = vbh.main(
                [
                    "--repo-root",
                    str(work),
                    "--format",
                    "markdown",
                    "--markdown-out",
                    str(md_path),
                    "--json-out",
                    str(json_path),
                ]
            )
            self.assertEqual(rc_default, 0)
            rc_strict = vbh.main(["--repo-root", str(work), "--strict-hygiene", "--json"])
            self.assertEqual(rc_strict, 1)

            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("| Branch | Prefix | Ahead | Behind |", md_text)
            self.assertIn("`origin/gtm/merged-old`", md_text)
            self.assertIn("STALE_MERGED", md_text)
            parsed_json = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed_json["schema_version"], "branch_hygiene_audit_v1")

    def test_detects_secret_patterns_and_paper_touches(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, work, wt_dirty = self._init_fixture_repo(Path(td))

            _git(work, "checkout", "-b", "model-science/policy-violation", "origin/main")
            (work / "paper" / "main.tex").write_text("tampered paper\n", encoding="utf-8")
            (work / ".env").write_text("SECRET=1\n", encoding="utf-8")
            (work / "secrets.env").write_text("TOKEN=2\n", encoding="utf-8")
            (work / "cert.pem").write_text("PEM\n", encoding="utf-8")
            (work / "id_ed25519").write_text("KEY\n", encoding="utf-8")
            _git(work, "add", ".")
            _git(work, "commit", "-m", "bad secrets and paper edit")
            _git(work, "push", "origin", "model-science/policy-violation")
            _git(work, "checkout", "main")
            _git(work, "fetch", "origin", "--prune")

            # Also dirty-touch paper/ in wt_dirty
            (wt_dirty / "paper" / "main.tex").write_text("dirty paper\n", encoding="utf-8")

            report = vbh.collect_branch_hygiene(work)
            self.assertFalse(report["ok"])
            self.assertGreaterEqual(report["summary"]["secret_violation_count"], 4)
            self.assertEqual(report["summary"]["paper_violation_count"], 2)

            rules = {item["rule"] for item in report["violations"]["secrets"]}
            self.assertEqual(rules, {"secret_dotenv", "secret_env_file", "secret_pem", "secret_ssh_key"})
            targets = {item["target"] for item in report["violations"]["paper_touches"]}
            self.assertIn("origin/model-science/policy-violation", targets)
            self.assertIn(str(wt_dirty.resolve()), targets)

            rc = vbh.main(["--repo-root", str(work), "--json"])
            self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
