#!/usr/bin/env python3
"""Audit docs/ and knowledge/ for unindexed orphan docs and broken relative links.

Strictly ignores the singular `paper/` directory and links targeting `paper/`.
Also ignores ephemeral `runs/` links, URI schemes (`http://`, `https://`,
`mailto:`, `file://`, etc.), anchor-only fragments (`#...`), fenced code blocks,
and inline code spans.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parent.parent

MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
INLINE_CODE_RE = re.compile(r"`[^`]*`")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")

SKIP_PREFIXES = ("http://", "https://", "mailto:", "tel:", "data:", "javascript:", "file://", "#")


@dataclass(frozen=True)
class AuditFinding:
    """Single orphan-index or broken-link diagnostic."""

    severity: str  # "error" | "warning"
    code: str
    section: str  # "docs" | "knowledge"
    file: str
    message: str
    line: int | None = None
    target: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "severity": self.severity,
            "code": self.code,
            "section": self.section,
            "file": self.file,
            "message": self.message,
        }
        if self.line is not None:
            payload["line"] = self.line
        if self.target is not None:
            payload["target"] = self.target
        return payload


@dataclass
class AuditReport:
    """Aggregated audit report across docs/ and knowledge/."""

    repo_root: str
    docs_checked: int
    knowledge_checked: int
    links_checked: int
    unindexed_docs: list[str] = field(default_factory=list)
    broken_links: list[dict[str, Any]] = field(default_factory=list)
    findings: list[AuditFinding] = field(default_factory=list)

    @property
    def errors(self) -> list[AuditFinding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[AuditFinding]:
        return [f for f in self.findings if f.severity == "warning"]

    def passed(self, strict: bool = False) -> bool:
        if self.errors:
            return False
        if strict and self.warnings:
            return False
        return True

    def to_dict(self, strict: bool = False) -> dict[str, Any]:
        return {
            "ok": self.passed(strict=strict),
            "strict": strict,
            "repo_root": self.repo_root,
            "summary": {
                "docs_checked": self.docs_checked,
                "knowledge_checked": self.knowledge_checked,
                "links_checked": self.links_checked,
                "error_count": len(self.errors),
                "warning_count": len(self.warnings),
                "unindexed_count": len(self.unindexed_docs),
                "broken_link_count": len(self.broken_links),
            },
            "unindexed_docs": list(self.unindexed_docs),
            "broken_links": list(self.broken_links),
            "findings": [f.to_dict() for f in self.findings],
        }

    def render_markdown(self, strict: bool = False) -> str:
        status = "PASS" if self.passed(strict=strict) else "FAIL"
        lines = [
            f"# Docs & Knowledge Orphan Audit ({status})",
            "",
            "| Metric | Count |",
            "| --- | ---: |",
            f"| `docs/**/*.md` scanned | {self.docs_checked} |",
            f"| `knowledge/**/*.md` scanned | {self.knowledge_checked} |",
            f"| Relative links verified | {self.links_checked} |",
            f"| Unindexed docs | {len(self.unindexed_docs)} |",
            f"| Broken relative links | {len(self.broken_links)} |",
            f"| Errors | {len(self.errors)} |",
            f"| Warnings | {len(self.warnings)} |",
        ]
        if self.findings:
            lines.extend(["", "## Findings", ""])
            for item in self.findings:
                loc = f"{item.file}:{item.line}" if item.line is not None else item.file
                target_note = f" (`{item.target}`)" if item.target else ""
                lines.append(
                    f"- **[{item.severity.upper()}] `{item.code}`** `{loc}`{target_note}: {item.message}"
                )
        else:
            lines.extend(["", "Zero orphan docs and zero broken relative links detected."])
        lines.append("")
        return "\n".join(lines)


def _strip_markdown_target(raw_target: str) -> str:
    """Extract clean path portion from a raw markdown link destination."""
    target = raw_target.strip()
    if target.startswith("<") and ">" in target:
        target = target[1 : target.index(">")].strip()
    elif " " in target:
        target = target.split(None, 1)[0].strip()
    target = target.split("#", 1)[0].split("?", 1)[0].strip()
    return unquote(target)


def _is_excluded_special_tree(clean_target: str, source_file: Path, repo_root: Path) -> bool:
    """Return True if target points to ignored trees (`paper/` singular or `runs/`)."""
    normalized = clean_target.replace("\\", "/")
    stripped = normalized.lstrip("/")
    while stripped.startswith("./") or stripped.startswith("../"):
        if stripped.startswith("./"):
            stripped = stripped[2:]
        else:
            stripped = stripped[3:]
    for excluded in ("paper", "runs"):
        if stripped == excluded or stripped.startswith(f"{excluded}/"):
            return True
    resolved_root = repo_root.resolve()
    base = resolved_root if normalized.startswith("/") else source_file.parent.resolve()
    rel = normalized.lstrip("/") if normalized.startswith("/") else normalized
    try:
        resolved = (base / rel).resolve()
    except OSError:
        return False
    for excluded in ("paper", "runs"):
        excluded_dir = (resolved_root / excluded).resolve()
        if resolved == excluded_dir or excluded_dir in resolved.parents:
            return True
    return False


def _should_skip_target(clean_target: str, source_file: Path, repo_root: Path) -> bool:
    """Return True if a link target is external, anchor-only, placeholder, or excluded."""
    if not clean_target:
        return True
    lower = clean_target.lower()
    if lower.startswith(SKIP_PREFIXES):
        return True
    if SCHEME_RE.match(clean_target):
        return True
    if "{" in clean_target or "<" in clean_target or "$" in clean_target:
        return True
    return _is_excluded_special_tree(clean_target, source_file, repo_root)


def _iter_markdown_links(text: str) -> list[tuple[int, str]]:
    """Yield (1-based line_number, raw_target) outside fenced code blocks and inline code."""
    results: list[tuple[int, str]] = []
    in_fence = False
    fence_char = ""
    for line_no, line in enumerate(text.splitlines(), start=1):
        fence_match = FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)[0]
            if not in_fence:
                in_fence = True
                fence_char = marker
            elif marker == fence_char:
                in_fence = False
                fence_char = ""
            continue
        if in_fence:
            continue
        scrubbed = INLINE_CODE_RE.sub("", line)
        for match in MD_LINK_RE.finditer(scrubbed):
            results.append((line_no, match.group(1)))
    return results


def _collect_section_docs(section_dir: Path, repo_root: Path) -> list[Path]:
    """Collect sorted `*.md` files under section_dir, skipping dot-dirs and `paper/`."""
    if not section_dir.is_dir():
        return []
    paper_dir = (repo_root / "paper").resolve()
    collected: list[Path] = []
    for md_path in sorted(section_dir.rglob("*.md")):
        if not md_path.is_file():
            continue
        rel_parts = md_path.relative_to(section_dir).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        resolved = md_path.resolve()
        if resolved == paper_dir or paper_dir in resolved.parents:
            continue
        collected.append(md_path)
    return collected


def _collect_index_targets(index_path: Path, repo_root: Path) -> set[Path]:
    """Resolve all non-skipped markdown link destinations inside an index file."""
    text = HTML_COMMENT_RE.sub("", index_path.read_text(encoding="utf-8"))
    resolved_targets: set[Path] = set()
    resolved_root = repo_root.resolve()
    for _, raw in _iter_markdown_links(text):
        clean = _strip_markdown_target(raw)
        if _should_skip_target(clean, index_path, repo_root):
            continue
        if clean.startswith("/"):
            candidate = (resolved_root / clean.lstrip("/")).resolve()
        else:
            candidate = (index_path.parent / clean).resolve()
        resolved_targets.add(candidate)
    return resolved_targets


def _is_doc_indexed(
    doc_path: Path,
    section_name: str,
    section_dir: Path,
    index_text_clean: str,
    index_link_targets: set[Path],
) -> bool:
    """Check whether doc_path is referenced by link target or exact path in index."""
    if doc_path.resolve() in index_link_targets:
        return True
    rel_posix = doc_path.relative_to(section_dir).as_posix()
    pattern = re.compile(
        rf"(?<![A-Za-z0-9_./-])(?:{re.escape(section_name)}/)?{re.escape(rel_posix)}"
        r"(?:#[A-Za-z0-9_./-]*)?(?![A-Za-z0-9_.-])"
    )
    return bool(pattern.search(index_text_clean))


def _audit_section(
    section_name: str,
    index_filename: str,
    repo_root: Path,
) -> tuple[list[Path], list[str], list[AuditFinding]]:
    """Verify index coverage for a single section (`docs` or `knowledge`)."""
    section_dir = repo_root / section_name
    index_path = section_dir / index_filename
    docs = _collect_section_docs(section_dir, repo_root)
    unindexed: list[str] = []
    findings: list[AuditFinding] = []

    if not section_dir.is_dir():
        findings.append(
            AuditFinding(
                severity="error",
                code="missing_section_dir",
                section=section_name,
                file=section_name,
                message=f"Required directory `{section_name}/` does not exist.",
            )
        )
        return docs, unindexed, findings

    if not index_path.is_file():
        findings.append(
            AuditFinding(
                severity="error",
                code="missing_index",
                section=section_name,
                file=f"{section_name}/{index_filename}",
                message=f"Index file `{section_name}/{index_filename}` is missing.",
            )
        )
        return docs, unindexed, findings

    index_text_clean = HTML_COMMENT_RE.sub("", index_path.read_text(encoding="utf-8"))
    index_link_targets = _collect_index_targets(index_path, repo_root)

    for doc_path in docs:
        if doc_path.resolve() == index_path.resolve():
            continue
        if not _is_doc_indexed(
            doc_path=doc_path,
            section_name=section_name,
            section_dir=section_dir,
            index_text_clean=index_text_clean,
            index_link_targets=index_link_targets,
        ):
            rel_repo = doc_path.relative_to(repo_root).as_posix()
            unindexed.append(rel_repo)
            findings.append(
                AuditFinding(
                    severity="error",
                    code="unindexed_doc",
                    section=section_name,
                    file=rel_repo,
                    message=f"Document `{rel_repo}` is not indexed in `{section_name}/{index_filename}`.",
                )
            )
    return docs, unindexed, findings


def _check_relative_links(
    section_name: str,
    docs: list[Path],
    repo_root: Path,
) -> tuple[int, list[dict[str, Any]], list[AuditFinding]]:
    """Verify every non-skipped relative link in `docs` resolves inside `repo_root`."""
    resolved_root = repo_root.resolve()
    links_checked = 0
    broken_records: list[dict[str, Any]] = []
    findings: list[AuditFinding] = []

    for doc_path in docs:
        rel_repo = doc_path.relative_to(repo_root).as_posix()
        text = doc_path.read_text(encoding="utf-8")
        for line_no, raw_target in _iter_markdown_links(text):
            clean = _strip_markdown_target(raw_target)
            if _should_skip_target(clean, doc_path, repo_root):
                continue
            links_checked += 1
            if clean.startswith("/"):
                resolved_target = (resolved_root / clean.lstrip("/")).resolve()
            else:
                resolved_target = (doc_path.parent / clean).resolve()

            inside_repo = (
                resolved_target == resolved_root or resolved_root in resolved_target.parents
            )
            if not inside_repo or not resolved_target.exists():
                reason = (
                    "Target resolves outside repository root"
                    if not inside_repo
                    else "Target file does not exist"
                )
                broken_records.append(
                    {
                        "section": section_name,
                        "file": rel_repo,
                        "line": line_no,
                        "target": clean,
                        "reason": reason,
                    }
                )
                findings.append(
                    AuditFinding(
                        severity="error",
                        code="broken_relative_link",
                        section=section_name,
                        file=rel_repo,
                        line=line_no,
                        target=clean,
                        message=f"{reason}: `{clean}`",
                    )
                )
    return links_checked, broken_records, findings


def verify_docs_orphans(repo_root: Path = REPO_ROOT) -> AuditReport:
    """Run orphan index checks and relative-link checks across `docs/` and `knowledge/`."""
    resolved_root = repo_root.resolve()
    docs_files, docs_unindexed, docs_findings = _audit_section("docs", "INDEX.md", resolved_root)
    know_files, know_unindexed, know_findings = _audit_section(
        "knowledge", "README.md", resolved_root
    )

    docs_links, docs_broken, docs_link_findings = _check_relative_links(
        "docs", docs_files, resolved_root
    )
    know_links, know_broken, know_link_findings = _check_relative_links(
        "knowledge", know_files, resolved_root
    )

    return AuditReport(
        repo_root=str(resolved_root),
        docs_checked=len(docs_files),
        knowledge_checked=len(know_files),
        links_checked=docs_links + know_links,
        unindexed_docs=docs_unindexed + know_unindexed,
        broken_links=docs_broken + know_broken,
        findings=docs_findings + know_findings + docs_link_findings + know_link_findings,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify docs/ and knowledge/ index coverage and internal relative links."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root containing docs/ and knowledge/ (default: auto-detected).",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json", "both"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Shortcut for --format json.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat warnings as failures in addition to errors.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_format = "json" if args.json else args.format
    report = verify_docs_orphans(args.repo_root)

    if output_format == "json":
        print(json.dumps(report.to_dict(strict=args.strict), indent=2))
    elif output_format == "both":
        print(report.render_markdown(strict=args.strict))
        print(json.dumps(report.to_dict(strict=args.strict), indent=2))
    else:
        print(report.render_markdown(strict=args.strict), end="")

    return 0 if report.passed(strict=args.strict) else 1


if __name__ == "__main__":
    sys.exit(main())
