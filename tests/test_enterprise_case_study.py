"""Stealth-hygiene and quantitative consistency tests for CASE_STUDY_FRONTIER_ROUTING.md."""

from __future__ import annotations

import math
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CASE_STUDY_PATH = REPO_ROOT / "deploy" / "enterprise_kit" / "CASE_STUDY_FRONTIER_ROUTING.md"
RELIABILITY_REPORT_PATH = REPO_ROOT / "docs" / "VERIFIED_DECISION_RELIABILITY_REPORT.md"
COGS_DOC_PATH = REPO_ROOT / "docs" / "HERB_T4_VS_L4_COGS_ANALYSIS.md"

STEALTH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("embeddinggemma", re.compile(r"embedding[-_]?gemma", re.IGNORECASE)),
    ("eg2", re.compile(r"(?<![a-z0-9_])eg[-_]?2(?![a-z0-9_])", re.IGNORECASE)),
    ("744m", re.compile(r"\b744\s*m\b", re.IGNORECASE)),
    ("hermes", re.compile(r"(?<![a-z0-9_])hermes(?![a-z0-9_])", re.IGNORECASE)),
    ("internal_her_ticket", re.compile(r"\bHER-\d+\b", re.IGNORECASE)),
    (
        "internal_cluster_node",
        re.compile(r"\b(?:testforge-hub|codex-bolt|bolt-1|banana|bliss|blossom|bubbles|breeze|bunny|buttercup)\b", re.IGNORECASE),
    ),
)
MD_LINK_RE = re.compile(r"(?<!\!)\[[^\]]*\]\(([^)]+)\)")


class EnterpriseCaseStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = CASE_STUDY_PATH.read_text(encoding="utf-8")
        cls.reliability_doc = RELIABILITY_REPORT_PATH.read_text(encoding="utf-8")
        cls.cogs_doc = COGS_DOC_PATH.read_text(encoding="utf-8")

    def test_exists_links_resolve_and_zero_stealth_or_output_tokens(self) -> None:
        self.assertTrue(CASE_STUDY_PATH.is_file())
        self.assertNotIn("output_tokens", self.text)

        for rule_name, pat in STEALTH_PATTERNS:
            self.assertIsNone(
                pat.search(self.text),
                f"Forbidden stealth/internal reference ({rule_name}) in {CASE_STUDY_PATH.name}",
            )

        for target in MD_LINK_RE.findall(self.text):
            if target.startswith(("http://", "https://", "#")):
                continue
            resolved = (CASE_STUDY_PATH.parent / target.split("#", 1)[0]).resolve()
            self.assertTrue(resolved.exists(), f"Broken relative link in case study: {target!r} -> {resolved}")

    def test_cited_slos_security_and_routing_metrics_match_canonical_receipts(self) -> None:
        for expected in (
            "3.75 ms",
            "5.54 ms",
            "4.30 ms",
            "deterministic_router",
            "70.8%",
            "72.7%",
            "87.5%",
            "75.0%",
            "25.0%",
            "79.2%",
            "95.8%",
            "92.5 ms",
            "$0.00062",
            "$0.624/1k",
            "$0.00114",
            "$0.00373",
            "0 / 1,500",
            "Cache-Control: no-store",
            "no_store=True",
            "HF_HUB_OFFLINE=1",
            "X-Herb-Truncated",
            "149+",
        ):
            self.assertIn(expected, self.text)

        # Cross-verify shared production receipts against canonical docs in repo.
        self.assertIn("0 / 1,500", self.reliability_doc)
        self.assertIn("81.25%", self.reliability_doc)
        self.assertIn("95.83%", self.reliability_doc)
        self.assertIn("1.09%", self.reliability_doc)
        self.assertIn("81.25%", self.text)
        self.assertIn("95.83%", self.text)
        self.assertIn("1.09%", self.text)

        self.assertIn("$576 / mo", self.cogs_doc)
        self.assertIn("$0.80/hr", self.cogs_doc)
        self.assertIn("$576/mo", self.text)
        self.assertIn("$1,728/mo", self.text)

    def test_tco_and_breakeven_table_math_exact(self) -> None:
        req_per_day = 1_000_000
        monthly_reqs = req_per_day * 30
        in_tok, out_tok = 512, 150
        avoidance = 0.708
        l4_1ep_mo = 0.80 * 720  # $576.00
        l4_3ep_mo = 3 * l4_1ep_mo  # $1,728.00

        rows = [
            ("claude-sonnet-4", 3.00, 15.00),
            ("gpt-4o", 2.50, 10.00),
            ("gpt-5", 1.25, 10.00),
            ("gpt-4o-mini", 0.15, 0.60),
        ]
        for model, p_in, p_out in rows:
            cost_per_req = (in_tok / 1e6) * p_in + (out_tok / 1e6) * p_out
            frontier_mo = monthly_reqs * cost_per_req
            hybrid_3ep_mo = l4_3ep_mo + (1.0 - avoidance) * frontier_mo
            net_mo = frontier_mo - hybrid_3ep_mo
            net_yr = net_mo * 12
            pct = (net_mo / frontier_mo) * 100.0
            be_1ep = math.ceil(l4_1ep_mo / (30 * avoidance * cost_per_req))
            be_3ep = math.ceil(l4_3ep_mo / (30 * avoidance * cost_per_req))

            with self.subTest(model=model):
                self.assertIn(model, self.text)
                self.assertIn(f"${frontier_mo:,.2f}", self.text)
                self.assertIn(f"${hybrid_3ep_mo:,.2f}", self.text)
                self.assertIn(f"${net_mo:,.2f}", self.text)
                self.assertIn(f"(`{pct:.1f}%`)", self.text)
                self.assertIn(f"${net_yr:,.2f}", self.text)
                self.assertIn(f"{be_1ep:,}", self.text)
                self.assertIn(f"{be_3ep:,}", self.text)

        # Sensitivity band on claude-sonnet-4: 60% and 73% avoidance
        sonnet_cost_req = (512 / 1e6) * 3.0 + (150 / 1e6) * 15.0
        sonnet_frontier = monthly_reqs * sonnet_cost_req
        net_60 = 0.60 * sonnet_frontier - l4_3ep_mo
        net_73 = 0.73 * sonnet_frontier - l4_3ep_mo
        self.assertIn(f"${net_60:,.2f}/mo", self.text)
        self.assertIn(f"${net_73:,.2f}/mo", self.text)

    def test_illustrative_scenario_caveats_and_zero_savings_downside(self) -> None:
        lower = self.text.lower()
        for expected in (
            "illustrative scenario (not measured savings)",
            "1m req/day",
            "gpu compute only",
            "wrong-action cost",
            "non-gpu ops overhead",
            "zero-savings / negative-savings case",
            "-$576/mo",
            "-$1,728/mo",
            "only once wrong actions and cost per correctly completed workflow are measured at comparable error/coverage",
        ):
            self.assertIn(expected, lower)


if __name__ == "__main__":
    unittest.main()
