"""Static checks on the single-page workbench UI.

Record text (incident notes, workflow titles, release fields, telemetry strings) is untrusted:
it must never reach an HTML sink unescaped, and HTTP failures must never be shown as success.
"""

from __future__ import annotations

import re
import unittest

from testforge.box.ui_template import WORKBENCH_HTML as _WORKBENCH_HTML


class TestWorkbenchPage(unittest.TestCase):
    """Static checks on the single-page UI: stored record text must never reach innerHTML unescaped."""

    SAFE_PREFIXES = ("esc(", "renderProbBlock(", "pill(", "pct(")

    def test_every_template_interpolation_is_escaped(self) -> None:
        script = _WORKBENCH_HTML.split("<script>", 1)[1].split("</script>", 1)[0]
        unescaped = [
            expr for expr in re.findall(r"\$\{([^}]*)\}", script) if not expr.strip().startswith(self.SAFE_PREFIXES)
        ]
        self.assertEqual(unescaped, [])

    def test_no_inline_handlers_built_from_record_fields(self) -> None:
        script = _WORKBENCH_HTML.split("<script>", 1)[1].split("</script>", 1)[0]
        self.assertNotRegex(script, r"onclick=\"[^\"]*\$\{")

    def test_api_helper_surfaces_http_errors(self) -> None:
        script = _WORKBENCH_HTML.split("<script>", 1)[1].split("</script>", 1)[0]
        self.assertIn("res.ok", script)

    def test_five_views_and_dynamic_telemetry_parity(self) -> None:
        for view_id in ("view-fleet", "view-swarm", "view-hq", "view-lab", "view-cases", "view-releases"):
            self.assertIn(f'id="{view_id}"', _WORKBENCH_HTML)
        for endpoint in (
            "/api/state",
            "/api/company",
            "/api/leaderboard",
            "/api/live",
            "/api/swarm/state",
            "/api/swarm/inbox",
            "/api/swarm/inbox/ack",
            "/api/swarm/test-alert",
            "/api/herb/models",
            "/api/herb/live",
            "/api/lineage/",
            "/api/auto-workflow",
            "/api/compare",
            "/api/auto-diagnose",
            "/api/intervene",
            "/api/flag",
            "/api/triage",
            "/api/revoke",
            "/api/shadow",
            "/api/install",
            "/api/rollback",
            "/api/worker/sync",
        ):
            self.assertIn(endpoint, _WORKBENCH_HTML)
        self.assertIn("https://herb.ericlewis.ai/", _WORKBENCH_HTML)
        self.assertIn("https://herb.ericlewis.ai/language/omni-studio", _WORKBENCH_HTML)
        self.assertIn("https://drive.ericlewis.ai/", _WORKBENCH_HTML)
        self.assertNotIn("Herb-150M v1.1.1", _WORKBENCH_HTML)
        self.assertNotIn("4× RTX PRO 6000", _WORKBENCH_HTML)


if __name__ == "__main__":
    unittest.main()
