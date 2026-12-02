"""Offline unit tests for scripts/ops_dashboard_ctl.sh and systemd user unit template."""

from __future__ import annotations

import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CTL_SCRIPT = REPO_ROOT / "scripts" / "ops_dashboard_ctl.sh"
UNIT_TEMPLATE = REPO_ROOT / "deploy" / "systemd" / "testforge-ops-dashboard.service"


class TestOpsDashboardCtl(unittest.TestCase):
    def test_bash_syntax_and_executable_bit(self) -> None:
        res = subprocess.run(["bash", "-n", str(CTL_SCRIPT)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertTrue(os.access(CTL_SCRIPT, os.X_OK), "ops_dashboard_ctl.sh must be executable")

    def test_render_unit_loopback_and_hardening(self) -> None:
        res = subprocess.run(
            [str(CTL_SCRIPT), "--secrets-env", "/tmp/fake-secrets.env", "render-unit"],
            capture_output=True,
            text=True,
            check=True,
        )
        unit = res.stdout
        self.assertIn("EnvironmentFile=/tmp/fake-secrets.env", unit)
        self.assertIn("--host 127.0.0.1 --port 8787", unit)
        self.assertIn("NoNewPrivileges=true", unit)
        self.assertIn("PrivateTmp=true", unit)
        self.assertIn("UMask=0077", unit)
        non_comments = "\n".join(ln for ln in unit.splitlines() if not ln.lstrip().startswith("#"))
        self.assertNotIn("--token", non_comments)
        self.assertNotIn("__REPO_DIR__", unit)

    def test_render_unit_tailscale_bind(self) -> None:
        res = subprocess.run(
            [str(CTL_SCRIPT), "--tailscale-bind", "--port", "9001", "render-unit"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--host 100.70.127.107 --port 9001", res.stdout)

    def test_ensure_token_creates_600_secret_and_never_prints_value(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sec = Path(td) / "testforge" / "secrets.env"
            r1 = subprocess.run(
                [str(CTL_SCRIPT), "--secrets-env", str(sec), "ensure-token"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(sec.is_file())
            mode = stat.S_IMODE(sec.stat().st_mode)
            self.assertEqual(mode, 0o600)
            lines = [ln.strip() for ln in sec.read_text(encoding="utf-8").splitlines() if ln.strip()]
            tok_lines = [ln for ln in lines if ln.startswith("HIVE_STATUS_TOKEN=")]
            self.assertEqual(len(tok_lines), 1)
            tok_val = tok_lines[0].split("=", 1)[1]
            self.assertGreaterEqual(len(tok_val), 32)
            # Strict secrets hygiene: token value must NEVER appear in stdout or stderr.
            self.assertNotIn(tok_val, r1.stdout)
            self.assertNotIn(tok_val, r1.stderr)

            # Second invocation must be idempotent and preserve the exact same token.
            r2 = subprocess.run(
                [str(CTL_SCRIPT), "--secrets-env", str(sec), "ensure-token"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("already configured", r2.stdout)
            self.assertNotIn(tok_val, r2.stdout)
            self.assertNotIn(tok_val, r2.stderr)
            self.assertEqual(sec.read_text(encoding="utf-8").count("HIVE_STATUS_TOKEN="), 1)

    def test_tailscale_serve_dry_run_and_cf_access_plan(self) -> None:
        ts = subprocess.run(
            [str(CTL_SCRIPT), "--dry-run", "tailscale-serve"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("tailscale serve --bg --https=8787 http://127.0.0.1:8787", ts.stdout)

        cf = subprocess.run(
            [str(CTL_SCRIPT), "cf-access-plan"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("ops.typesafe.ai", cf.stdout)
        self.assertIn("127.0.0.1:8787", cf.stdout)
        self.assertIn("HIVE_STATUS_TOKEN", cf.stdout)
        self.assertTrue(UNIT_TEMPLATE.is_file())


if __name__ == "__main__":
    unittest.main()
