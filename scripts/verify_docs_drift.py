#!/usr/bin/env python3
"""Zero-Drift Docs Guard CLI for TestForge & Herb.

Parses canonical wire-contract invariants from ``deploy/herb_serve_rs/src/api.rs``
(and ``render.rs``) and verifies ``docs/``, ``README.md``, ``examples/``, and
optional playground docs against them.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

EXPECTED_PRIMITIVES = ("noul", "choice", "score", "box", "span")
EXPECTED_ROUTES = ("/v1/systemone", "/v1/models", "/health")
CANONICAL_PAPERS = (
    "papers/herb_omni_v3/",
    "papers/typed_decision_adapters/",
    "papers/herb_serve_rs/",
    "papers/cross_basin_born_again_kd/",
)

LEGACY_PINK_RE = re.compile(r"#(?:ad267e|e74cbc)\b", re.IGNORECASE)
ASSETS_LIST_RE = re.compile(r'"assets"\s*:\s*\[')
CRITERIA_LEGACY_RE = re.compile(r'"criteria_(?:true|false)"\s*:')
OUTPUT_TOKENS_KV_RE = re.compile(r'"output_tokens"\s*:')
MD_LINK_RE = re.compile(r"(?<!\!)\[([^\]]*)\]\(([^)]+)\)")
PAPER_DIR_RE = re.compile(r"\b(papers/[a-zA-Z0-9_.-]+/)")
NEGATIVE_DESIGN_WARN_RE = re.compile(
    r"\b(?:never|do\s+not\s+use|don't\s+use|forbidden|avoid|deprecated|ban(?:ned)?)\b",
    re.IGNORECASE,
)


@dataclass
class DriftFinding:
    """Single drift error or warning."""

    rule: str
    severity: str  # "error" | "warning"
    file: str
    line: int
    message: str


@dataclass
class DriftReport:
    """Aggregated result of a docs drift verification run."""

    repo_root: str
    files_checked: int
    contract: dict
    errors: list[DriftFinding] = field(default_factory=list)
    warnings: list[DriftFinding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "repo_root": self.repo_root,
            "files_checked": self.files_checked,
            "contract": self.contract,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "errors": [asdict(e) for e in self.errors],
            "warnings": [asdict(w) for w in self.warnings],
        }


def _strip_rust_tests(source: str) -> str:
    """Return the production slice of a Rust source file before #[cfg(test)]."""
    marker = re.search(r"^\s*#\[cfg\(test\)\]", source, re.MULTILINE)
    return source[: marker.start()] if marker else source


def extract_api_contract(
    api_rs_path: Path, render_rs_path: Path | None = None
) -> tuple[dict, list[DriftFinding]]:
    """Extract and validate canonical wire-contract invariants from api.rs / render.rs."""
    findings: list[DriftFinding] = []
    if not api_rs_path.is_file():
        findings.append(
            DriftFinding(
                rule="api_contract_missing",
                severity="error",
                file=str(api_rs_path),
                line=1,
                message=f"Canonical Rust API file not found: {api_rs_path}",
            )
        )
        return {}, findings

    api_raw = api_rs_path.read_text(encoding="utf-8")
    api_prod = _strip_rust_tests(api_raw)
    render_prod = ""
    if render_rs_path is not None and render_rs_path.is_file():
        render_prod = _strip_rust_tests(render_rs_path.read_text(encoding="utf-8"))
    combined_prod = api_prod + "\n" + render_prod

    primitives_found = [
        p for p in EXPECTED_PRIMITIVES if re.search(rf'"{re.escape(p)}"', api_prod)
    ]
    missing_primitives = [p for p in EXPECTED_PRIMITIVES if p not in primitives_found]
    for p in missing_primitives:
        findings.append(
            DriftFinding(
                rule="api_contract_primitive",
                severity="error",
                file=str(api_rs_path),
                line=1,
                message=f"Primitive '{p}' missing from production api.rs",
            )
        )

    routes_found = [
        r for r in EXPECTED_ROUTES if re.search(rf'"{re.escape(r)}"', api_prod)
    ]
    missing_routes = [r for r in EXPECTED_ROUTES if r not in routes_found]
    for r in missing_routes:
        findings.append(
            DriftFinding(
                rule="api_contract_route",
                severity="error",
                file=str(api_rs_path),
                line=1,
                message=f"Route '{r}' missing from production api.rs",
            )
        )

    has_input_tokens = '"input_tokens"' in combined_prod
    if not has_input_tokens:
        findings.append(
            DriftFinding(
                rule="api_contract_usage",
                severity="error",
                file=str(api_rs_path),
                line=1,
                message="Expected 'input_tokens' in production api.rs/render.rs",
            )
        )

    emits_output_tokens = bool(OUTPUT_TOKENS_KV_RE.search(combined_prod))
    if emits_output_tokens:
        findings.append(
            DriftFinding(
                rule="api_contract_usage",
                severity="error",
                file=str(api_rs_path),
                line=1,
                message="Unexpected 'output_tokens' field emitted in production api.rs/render.rs",
            )
        )

    has_server_timing = "server-timing" in api_prod.lower()
    if not has_server_timing:
        findings.append(
            DriftFinding(
                rule="api_contract_header",
                severity="error",
                file=str(api_rs_path),
                line=1,
                message="Expected 'server-timing' header in production api.rs",
            )
        )

    contract = {
        "primitives": primitives_found,
        "routes": routes_found,
        "input_tokens": has_input_tokens,
        "omits_output_tokens": not emits_output_tokens,
        "server_timing": has_server_timing,
    }
    return contract, findings


def _iter_lines_with_fence_state(text: str) -> Iterable[tuple[int, str, bool]]:
    """Yield (1-based line_no, line_text, in_fenced_code_block)."""
    in_fence = False
    fence_char = ""
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            ch = stripped[:3]
            if not in_fence:
                in_fence = True
                fence_char = ch
            elif ch == fence_char:
                in_fence = False
                fence_char = ""
            yield lineno, line, True
            continue
        yield lineno, line, in_fence


def _rel_display(path: Path, repo_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        return str(path)


def _check_wire_and_brand_lines(
    path: Path,
    repo_root: Path,
    is_markdown: bool,
) -> list[DriftFinding]:
    """Scan a single doc/example/playground file for wire-contract and brand drift."""
    findings: list[DriftFinding] = []
    rel = _rel_display(path, repo_root)
    text = path.read_text(encoding="utf-8", errors="replace")
    is_design_system = path.name == "HERB_DESIGN_SYSTEM.md"

    for lineno, line, in_fence in _iter_lines_with_fence_state(text):
        check_json_patterns = in_fence or not is_markdown

        if check_json_patterns and OUTPUT_TOKENS_KV_RE.search(line):
            findings.append(
                DriftFinding(
                    rule="stale_output_tokens",
                    severity="error",
                    file=rel,
                    line=lineno,
                    message=(
                        'Stale "output_tokens" key in /v1/systemone JSON block '
                        '(wire contract emits only "input_tokens").'
                    ),
                )
            )

        if check_json_patterns and ASSETS_LIST_RE.search(line):
            findings.append(
                DriftFinding(
                    rule="assets_list_syntax",
                    severity="error",
                    file=rel,
                    line=lineno,
                    message=(
                        'List-style "assets": [...] found; wire contract requires '
                        'object-map "assets": {...}.'
                    ),
                )
            )

        if check_json_patterns and CRITERIA_LEGACY_RE.search(line):
            findings.append(
                DriftFinding(
                    rule="legacy_criteria_keys",
                    severity="error",
                    file=rel,
                    line=lineno,
                    message=(
                        'Stale "criteria_true"/"criteria_false" key in JSON example; '
                        'use "criteria": {"true": ..., "false": ...}.'
                    ),
                )
            )

        if LEGACY_PINK_RE.search(line):
            if is_design_system and NEGATIVE_DESIGN_WARN_RE.search(line):
                continue
            findings.append(
                DriftFinding(
                    rule="legacy_pink_hex",
                    severity="error",
                    file=rel,
                    line=lineno,
                    message=(
                        "Legacy TypeSafe pink hex (#ad267e / #e74cbc) found outside "
                        "explicit 'never use' warning in HERB_DESIGN_SYSTEM.md."
                    ),
                )
            )

    return findings


def _should_skip_relative_link(target: str) -> bool:
    """Return True if a markdown link target is external, anchor-only, paper/, or runs/."""
    if not target or target.startswith(("http://", "https://", "mailto:", "#", "file://")):
        return True
    path_part = target.split("#", 1)[0].split("?", 1)[0].strip()
    if not path_part:
        return True
    # Strictly skip paper/ (singular) — owned by a parallel thread.
    if (
        path_part == "paper"
        or path_part.startswith(("paper/", "../paper/", "./paper/"))
        or "/paper/" in path_part
    ):
        return True
    # Skip ephemeral gitignored runs/ artifacts.
    if (
        path_part == "runs"
        or path_part.startswith(("runs/", "../runs/", "./runs/"))
        or "/runs/" in path_part
    ):
        return True
    return False


def _strip_inline_code(line: str) -> str:
    return re.sub(r"`[^`]*`", "", line)


def _check_markdown_links(md_path: Path, repo_root: Path) -> list[DriftFinding]:
    """Check relative markdown links inside a markdown file."""
    findings: list[DriftFinding] = []
    rel = _rel_display(md_path, repo_root)
    text = md_path.read_text(encoding="utf-8", errors="replace")

    for lineno, line, in_fence in _iter_lines_with_fence_state(text):
        if in_fence:
            continue
        cleaned = _strip_inline_code(line)
        for m in MD_LINK_RE.finditer(cleaned):
            raw_target = m.group(2).strip()
            # Handle optional title in [text](path "title")
            target = raw_target.split()[0].strip("<>")
            if _should_skip_relative_link(target):
                continue
            path_part = target.split("#", 1)[0].split("?", 1)[0].strip()
            if not path_part:
                continue
            resolved = (md_path.parent / path_part).resolve()
            if not resolved.exists():
                findings.append(
                    DriftFinding(
                        rule="broken_relative_link",
                        severity="error",
                        file=rel,
                        line=lineno,
                        message=f"Broken relative markdown link: '{target}'",
                    )
                )
    return findings


def _check_index_coverage(repo_root: Path) -> list[DriftFinding]:
    """Verify every doc in docs/ and every paper in papers/INDEX.md is in docs/INDEX.md."""
    findings: list[DriftFinding] = []
    docs_dir = repo_root / "docs"
    index_path = docs_dir / "INDEX.md"
    if not index_path.is_file():
        findings.append(
            DriftFinding(
                rule="missing_docs_index",
                severity="error",
                file="docs/INDEX.md",
                line=1,
                message="docs/INDEX.md does not exist.",
            )
        )
        return findings

    index_text = index_path.read_text(encoding="utf-8", errors="replace")

    # Check all docs/*.md and docs/herb-tokens.css
    doc_candidates = sorted(docs_dir.glob("*.md"))
    tokens_css = docs_dir / "herb-tokens.css"
    if tokens_css.is_file():
        doc_candidates.append(tokens_css)

    for doc_file in doc_candidates:
        if doc_file.name not in index_text:
            findings.append(
                DriftFinding(
                    rule="unindexed_doc",
                    severity="error",
                    file="docs/INDEX.md",
                    line=1,
                    message=f"Document '{doc_file.name}' is not indexed in docs/INDEX.md.",
                )
            )

    # Check all living papers from papers/INDEX.md (or canonical 4 fallback)
    papers_index = repo_root / "papers" / "INDEX.md"
    expected_papers: list[str]
    if papers_index.is_file():
        papers_text = papers_index.read_text(encoding="utf-8", errors="replace")
        found = list(dict.fromkeys(PAPER_DIR_RE.findall(papers_text)))
        expected_papers = found if found else list(CANONICAL_PAPERS)
    else:
        expected_papers = list(CANONICAL_PAPERS)

    for paper_dir in expected_papers:
        if paper_dir not in index_text:
            findings.append(
                DriftFinding(
                    rule="unindexed_paper",
                    severity="error",
                    file="docs/INDEX.md",
                    line=1,
                    message=f"Living research paper '{paper_dir}' is not indexed in docs/INDEX.md.",
                )
            )

    return findings


def verify_docs_drift(
    repo_root: Path,
    playground_dir: Path | None = None,
) -> DriftReport:
    """Run all Zero-Drift Docs Guard checks and return a DriftReport."""
    repo_root = repo_root.resolve()
    api_rs = repo_root / "deploy" / "herb_serve_rs" / "src" / "api.rs"
    render_rs = repo_root / "deploy" / "herb_serve_rs" / "src" / "render.rs"

    contract, contract_findings = extract_api_contract(api_rs, render_rs)
    all_findings: list[DriftFinding] = list(contract_findings)

    # Gather target files
    target_files: list[tuple[Path, bool]] = []  # (path, is_markdown)
    docs_dir = repo_root / "docs"
    if docs_dir.is_dir():
        for md in sorted(docs_dir.glob("*.md")):
            target_files.append((md, True))
        tokens_css = docs_dir / "herb-tokens.css"
        if tokens_css.is_file():
            target_files.append((tokens_css, False))
        for openapi_name in ("openapi_systemone.yaml", "openapi_systemone.json"):
            openapi_file = docs_dir / openapi_name
            if openapi_file.is_file():
                target_files.append((openapi_file, False))
        model_cards_dir = docs_dir / "model_cards"
        if model_cards_dir.is_dir():
            for card_md in sorted(model_cards_dir.rglob("*.md")):
                target_files.append((card_md, True))

    readme = repo_root / "README.md"
    if readme.is_file():
        target_files.append((readme, True))

    examples_dir = repo_root / "examples"
    if examples_dir.is_dir():
        for ex in sorted(examples_dir.rglob("*")):
            if ex.is_file() and ex.suffix.lower() in {
                ".md",
                ".json",
                ".yaml",
                ".yml",
                ".py",
                ".ts",
                ".js",
                ".sh",
            }:
                target_files.append((ex, ex.suffix.lower() == ".md"))

    if playground_dir is not None:
        pg = playground_dir.resolve()
        for rel_pg in ("lib/docs-data.ts", "public/openapi.json"):
            pg_file = pg / rel_pg
            if pg_file.is_file():
                target_files.append((pg_file, False))
        for pg_sub in ("app/docs", "components/docs"):
            sub_dir = pg / pg_sub
            if sub_dir.is_dir():
                for pg_file in sorted(sub_dir.rglob("*")):
                    if pg_file.is_file() and pg_file.suffix.lower() in {
                        ".ts",
                        ".tsx",
                        ".css",
                        ".json",
                    }:
                        target_files.append((pg_file, False))

    for path, is_md in target_files:
        all_findings.extend(_check_wire_and_brand_lines(path, repo_root, is_md))
        if is_md and path.parent == docs_dir:
            all_findings.extend(_check_markdown_links(path, repo_root))

    all_findings.extend(_check_index_coverage(repo_root))

    errors = [f for f in all_findings if f.severity == "error"]
    warnings = [f for f in all_findings if f.severity == "warning"]

    return DriftReport(
        repo_root=str(repo_root),
        files_checked=len(target_files),
        contract=contract,
        errors=errors,
        warnings=warnings,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero-Drift Docs Guard: verify docs against deploy/herb_serve_rs/src/api.rs."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory (default: auto-detected).",
    )
    parser.add_argument(
        "--playground-dir",
        type=Path,
        default=None,
        help="Optional Herb playground directory (checks lib/docs-data.ts & public/openapi.json).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit machine-readable JSON report.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings as failures (non-zero exit code).",
    )
    args = parser.parse_args(argv)

    report = verify_docs_drift(args.repo_root, playground_dir=args.playground_dir)

    if args.json_output:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        status = "PASS" if report.ok else "FAIL"
        print(
            f"[verify_docs_drift] {status}: "
            f"{report.files_checked} files checked, "
            f"{len(report.errors)} errors, {len(report.warnings)} warnings"
        )
        if report.contract:
            print(
                f"  contract: primitives={report.contract.get('primitives')} "
                f"routes={report.contract.get('routes')} "
                f"server_timing={report.contract.get('server_timing')}"
            )
        for finding in report.errors + report.warnings:
            print(
                f"  [{finding.severity.upper()}] {finding.file}:{finding.line} "
                f"({finding.rule}): {finding.message}"
            )

    if report.errors:
        return 1
    if args.strict and report.warnings:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
