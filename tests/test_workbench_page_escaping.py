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


if __name__ == "__main__":
    unittest.main()
