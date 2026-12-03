#!/usr/bin/env python3
"""LaTeX & Index Integrity Linter for ``papers/`` (plural only).

Scans every directory under ``papers/`` (strictly ignoring ``paper/`` singular)
and enforces:
1. Balanced ``\\begin{env}`` / ``\\end{env}`` environments per ``.tex`` file.
2. No unescaped ``&`` outside table/math-alignment environments, package
   options (e.g. ``natbib`` ``sort&compress``), URLs, or verbatim blocks.
3. Every ``\\cite{...}`` (and natbib/biblatex cite variants) resolves to a
   defined BibTeX entry in ``refs.bib`` / ``*.bib`` within that paper.
4. No duplicate or empty ``\\label{...}`` definitions, and every ``\\ref`` /
   ``\\eqref`` / ``\\autoref`` / ``\\cref`` / ``\\crefrange`` variant resolves to
   a defined ``\\label{...}`` within that paper.
5. Every ``papers/<dir>/`` directory is indexed in ``papers/INDEX.md``.
6. External-paper stealth hygiene: external papers (outside
   ``INTERNAL_ONLY_PAPERS``) contain zero stealth ``eg2`` / ``embeddinggemma`` /
   ``gemma4`` / ``744M`` / ``hermes`` leaks, while internal-only Paper #5
   (``herb_embeddinggemma2_omni``) remains explicitly marked ``Dev-Only`` /
   ``internal-only``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

SKIP_DIR_NAMES = frozenset({"__pycache__", ".git", ".pytest_cache"})

# Table and math-alignment environments where unescaped '&' is a valid column/tab separator.
ALIGNMENT_MATH_ENVS = frozenset(
    {
        "tabular",
        "tabular*",
        "tabularx",
        "tabulary",
        "longtable",
        "supertabular",
        "array",
        "align",
        "align*",
        "aligned",
        "alignedat",
        "alignat",
        "alignat*",
        "flalign",
        "flalign*",
        "gather",
        "gather*",
        "gathered",
        "split",
        "eqnarray",
        "eqnarray*",
        "cases",
        "dcases",
        "rcases",
        "matrix",
        "pmatrix",
        "bmatrix",
        "Bmatrix",
        "vmatrix",
        "Vmatrix",
        "smallmatrix",
        "tikzcd",
    }
)

VERBATIM_ENVS = frozenset(
    {"verbatim", "verbatim*", "Verbatim", "lstlisting", "minted", "comment"}
)

ENV_TAG_RE = re.compile(r"\\(begin|end)\{([^}]+)\}")
LABEL_RE = re.compile(r"\\label\s*\{([^}]*)\}")
REF_RE = re.compile(
    r"\\(?:eq|page|auto|name|labelc|cpage|Cpage|v|V|c|C|f|F|sub)?ref\*?\s*\{([^}]*)\}"
)
REFRANGE_RE = re.compile(
    r"\\(?:[cC](?:page)?|[vV](?:page)?)?refrange\*?\s*\{([^}]*)\}\s*\{([^}]*)\}"
)
CITE_RE = re.compile(
    r"\\(?:no|auto|paren|text|foot|full)?[cC]ite"
    r"(?:p|t|alp|alt|author|authorfull|year|yearpar|num|s|S)?\*?"
    r"(?:\s*\[[^\]]*\]){0,2}\s*\{([^}]*)\}"
)
BIB_ENTRY_RE = re.compile(
    r"^\s*@\s*([a-zA-Z]+)\s*[({]\s*([^,\s)}]+)\s*,",
    re.MULTILINE,
)
OPTION_CMD_RE = re.compile(
    r"\\(?:usepackage|PassOptionsToPackage|documentclass)\s*\["
)
URL_CMD_RE = re.compile(r"\\(url|href)\s*\{")
PAPER_INDEX_REF_RE = re.compile(r"\b(papers/[a-zA-Z0-9_.-]+/)")

# Internal-only research papers exempt from external stealth redaction, which must
# instead carry explicit Dev-Only / internal-only frontmatter & index markings.
INTERNAL_ONLY_PAPERS = frozenset({"herb_embeddinggemma2_omni"})

EXTERNAL_STEALTH_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "stealth_embeddinggemma",
        "EmbeddingGemma identifier",
        re.compile(r"embedding[-_]?gemma", re.IGNORECASE),
    ),
    (
        "stealth_gemma4",
        "Gemma-4 tower identifier",
        re.compile(r"(?<![a-zA-Z0-9])gemma[-_]?4(?![a-zA-Z0-9])", re.IGNORECASE),
    ),
    (
        "stealth_eg2",
        "EG2 stealth codename",
        re.compile(r"(?<![a-zA-Z0-9])eg[-_]?2(?![a-zA-Z0-9])", re.IGNORECASE),
    ),
    (
        "stealth_744m_backbone",
        "744M/748M internal parameter count",
        re.compile(
            r"(?<![0-9.])(?:744|748(?:\.58)?)(?:\$)?\s*(?:\\,|~|\\text\{)?[Mm](?![a-zA-Z0-9])"
        ),
    ),
    (
        "stealth_hermes",
        "Hermes codename",
        re.compile(r"(?<![a-zA-Z0-9])hermes(?![a-zA-Z0-9])", re.IGNORECASE),
    ),
)

DEV_ONLY_MARKER_RE = re.compile(
    r"\b(?:dev[- ]?only|internal[- ]only)\b",
    re.IGNORECASE,
)


@dataclass
class LintFinding:
    """Single LaTeX or index lint finding."""

    rule: str
    severity: str  # "error" | "warning"
    file: str
    line: int
    message: str


@dataclass
class PaperLintSummary:
    """Per-paper structural verification summary."""

    name: str
    tex_files: int
    bib_files: int
    labels: int
    refs: int
    cites: int
    bib_keys: int
    indexed: bool
    ok: bool


@dataclass
class PapersLintReport:
    """Aggregated verification report across papers/."""

    repo_root: str
    papers_checked: int
    files_checked: int
    papers: list[PaperLintSummary] = field(default_factory=list)
    errors: list[LintFinding] = field(default_factory=list)
    warnings: list[LintFinding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "repo_root": self.repo_root,
            "papers_checked": self.papers_checked,
            "files_checked": self.files_checked,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "papers": [asdict(p) for p in self.papers],
            "errors": [asdict(e) for e in self.errors],
            "warnings": [asdict(w) for w in self.warnings],
        }


def _is_escaped(text: str, index: int) -> bool:
    """Return True if text[index] is preceded by an odd number of backslashes."""
    backslashes = 0
    pos = index - 1
    while pos >= 0 and text[pos] == "\\":
        backslashes += 1
        pos -= 1
    return (backslashes % 2) == 1


def _strip_comments_and_inline_verb(line: str) -> str:
    """Strip TeX % comments and mask inline \\verb<d>...<d> in a single left-to-right pass."""
    out: list[str] = []
    idx = 0
    n = len(line)
    while idx < n:
        ch = line[idx]
        if ch == "%" and not _is_escaped(line, idx):
            break
        if line.startswith(r"\verb", idx) and not _is_escaped(line, idx):
            after = idx + 5
            if after < n and line[after] == "*":
                after += 1
            if after == n or not line[after].isalpha():
                if after < n:
                    delim = line[after]
                    close_idx = line.find(delim, after + 1)
                    span_end = close_idx + 1 if close_idx != -1 else n
                    out.append(" " * (span_end - idx))
                    idx = span_end
                    continue
        out.append(ch)
        idx += 1
    return "".join(out)


def _preprocess_tex(source: str) -> str:
    """Strip comments, inline \\verb, and verbatim bodies while preserving line numbers."""
    processed_lines: list[str] = []
    active_verbatim: str | None = None

    for raw_line in source.splitlines():
        if active_verbatim is not None:
            end_pat = re.compile(rf"\\end\{{{re.escape(active_verbatim)}\}}")
            end_match = end_pat.search(raw_line)
            if end_match is None or _is_escaped(raw_line, end_match.start()):
                processed_lines.append("")
                continue
            # Keep \end{verbatim} and sanitize trailing content on the same line.
            prefix = " " * end_match.start() + end_match.group(0)
            tail = _strip_comments_and_inline_verb(raw_line[end_match.end() :])
            active_verbatim = None
            raw_clean = prefix + tail
        else:
            raw_clean = _strip_comments_and_inline_verb(raw_line)

        # Mask any verbatim block(s) started on this line while preserving \begin/\end tags.
        out_parts: list[str] = []
        cursor = 0
        while cursor < len(raw_clean):
            begin_match = ENV_TAG_RE.search(raw_clean, cursor)
            if begin_match is None:
                out_parts.append(raw_clean[cursor:])
                break
            kind, env_raw = begin_match.groups()
            env_name = env_raw.strip()
            if _is_escaped(raw_clean, begin_match.start()):
                out_parts.append(raw_clean[cursor : begin_match.start() + 1])
                cursor = begin_match.start() + 1
                continue
            if kind == "begin" and env_name in VERBATIM_ENVS:
                out_parts.append(raw_clean[cursor : begin_match.end()])
                end_pat = re.compile(rf"\\end\{{{re.escape(env_name)}\}}")
                end_match = end_pat.search(raw_clean, begin_match.end())
                if end_match is None:
                    active_verbatim = env_name
                    cursor = len(raw_clean)
                    break
                out_parts.append(" " * (end_match.start() - begin_match.end()))
                out_parts.append(end_match.group(0))
                cursor = end_match.end()
            else:
                out_parts.append(raw_clean[cursor : begin_match.end()])
                cursor = begin_match.end()

        processed_lines.append("".join(out_parts))

    return "\n".join(processed_lines)


def _find_matching_delimiter(
    text: str, open_idx: int, open_ch: str, close_ch: str
) -> int:
    """Return index of matching close_ch for open_ch at open_idx, or -1."""
    depth = 0
    idx = open_idx
    n = len(text)
    while idx < n:
        ch = text[idx]
        if ch == open_ch and not _is_escaped(text, idx):
            depth += 1
        elif ch == close_ch and not _is_escaped(text, idx):
            depth -= 1
            if depth == 0:
                return idx
        idx += 1
    return -1


def _mask_allowed_ampersand_spans(text: str) -> str:
    """Mask package option brackets and URL brace groups while keeping newlines."""
    chars = list(text)

    def _blank_range(start: int, end: int) -> None:
        for pos in range(start, end + 1):
            if chars[pos] != "\n":
                chars[pos] = " "

    for match in OPTION_CMD_RE.finditer(text):
        if _is_escaped(text, match.start()):
            continue
        open_idx = match.end() - 1
        close_idx = _find_matching_delimiter(text, open_idx, "[", "]")
        if close_idx != -1:
            _blank_range(open_idx, close_idx)

    for match in URL_CMD_RE.finditer(text):
        if _is_escaped(text, match.start()):
            continue
        open_idx = match.end() - 1
        close_idx = _find_matching_delimiter(text, open_idx, "{", "}")
        if close_idx != -1:
            # For both \url{url} and \href{url}{display}, only the first {...} is a URL;
            # display text in the second argument of \href still requires \&.
            _blank_range(open_idx, close_idx)

    return "".join(chars)


def _line_number_at(text: str, offset: int) -> int:
    """Return 1-based line number for character offset within text."""
    return 1 + text[:offset].count("\n")


def _extract_bib_keys(bib_files: Iterable[Path]) -> set[str]:
    """Parse all BibTeX entry keys from *.bib files."""
    keys: set[str] = set()
    for bib_path in bib_files:
        raw = bib_path.read_text(encoding="utf-8", errors="replace")
        for entry_type, key in BIB_ENTRY_RE.findall(raw):
            if entry_type.lower() in {"comment", "preamble", "string"}:
                continue
            keys.add(key.strip())
    return keys


def discover_paper_dirs(repo_root: Path) -> list[Path]:
    """Return sorted paper directories directly under papers/ (ignoring paper/ singular)."""
    papers_dir = repo_root / "papers"
    if not papers_dir.is_dir():
        return []
    return sorted(
        entry
        for entry in papers_dir.iterdir()
        if entry.is_dir()
        and not entry.name.startswith(".")
        and entry.name not in SKIP_DIR_NAMES
    )


def _matching_index_lines(index_text: str, paper_name: str) -> list[str]:
    """Return papers/INDEX.md lines referencing papers/<paper_name>/."""
    pattern = re.compile(
        rf"(?<![a-zA-Z0-9_.-])papers/{re.escape(paper_name)}/?(?![a-zA-Z0-9_.-])"
    )
    return [line for line in index_text.splitlines() if pattern.search(line)]


def _is_paper_indexed(index_text: str, paper_name: str) -> bool:
    """Return True if papers/<paper_name>/ is explicitly referenced in papers/INDEX.md."""
    return bool(_matching_index_lines(index_text, paper_name))


def _scan_external_stealth_leaks(
    rel_path: str,
    raw_text: str,
    findings: list[LintFinding],
) -> None:
    """Flag stealth EG2 / embeddinggemma / gemma4 / 744M / hermes terms in raw paper source."""
    for line_no, line in enumerate(raw_text.splitlines(), start=1):
        for rule_id, label, pattern in EXTERNAL_STEALTH_RULES:
            match = pattern.search(line)
            if match is not None:
                findings.append(
                    LintFinding(
                        rule="external_paper_stealth_leak",
                        severity="error",
                        file=rel_path,
                        line=line_no,
                        message=(
                            f"External paper contains disallowed {label} "
                            f"'{match.group(0)}' ({rule_id})."
                        ),
                    )
                )


def _lint_single_paper(
    paper_dir: Path,
    repo_root: Path,
    indexed: bool,
    index_lines: Iterable[str] = (),
) -> tuple[PaperLintSummary, list[LintFinding], int]:
    """Run LaTeX structural, cite, and ref/label checks across one paper directory."""
    findings: list[LintFinding] = []
    tex_files = sorted(paper_dir.rglob("*.tex"))
    bib_files = sorted(paper_dir.rglob("*.bib"))
    bib_keys = _extract_bib_keys(bib_files)

    if not indexed:
        findings.append(
            LintFinding(
                rule="unindexed_paper",
                severity="error",
                file="papers/INDEX.md",
                line=1,
                message=(
                    f"Paper directory 'papers/{paper_dir.name}/' is not indexed in "
                    "papers/INDEX.md."
                ),
            )
        )

    if not tex_files:
        findings.append(
            LintFinding(
                rule="missing_tex_files",
                severity="error",
                file=paper_dir.relative_to(repo_root).as_posix(),
                line=1,
                message=f"No .tex files found inside papers/{paper_dir.name}/.",
            )
        )
        summary = PaperLintSummary(
            name=paper_dir.name,
            tex_files=0,
            bib_files=len(bib_files),
            labels=0,
            refs=0,
            cites=0,
            bib_keys=len(bib_keys),
            indexed=indexed,
            ok=False,
        )
        return summary, findings, len(bib_files)

    label_locations: dict[str, tuple[str, int]] = {}
    ref_uses: list[tuple[str, int, str]] = []
    cite_uses: list[tuple[str, int, str]] = []
    is_internal = paper_dir.name in INTERNAL_ONLY_PAPERS
    main_clean_text: str | None = None
    all_clean_tex: list[str] = []

    if not is_internal:
        for bib_path in bib_files:
            rel_bib = bib_path.relative_to(repo_root).as_posix()
            raw_bib = bib_path.read_text(encoding="utf-8", errors="replace")
            _scan_external_stealth_leaks(rel_bib, raw_bib, findings)

    for tex_path in tex_files:
        rel_path = tex_path.relative_to(repo_root).as_posix()
        raw = tex_path.read_text(encoding="utf-8", errors="replace")
        if not is_internal:
            _scan_external_stealth_leaks(rel_path, raw, findings)
        clean = _preprocess_tex(raw)
        all_clean_tex.append(clean)
        if tex_path.name == "main.tex" and tex_path.parent == paper_dir:
            main_clean_text = clean

        # 1. Collect labels, refs, and cites across the cleaned file.
        for match in LABEL_RE.finditer(clean):
            if _is_escaped(clean, match.start()):
                continue
            label_name = match.group(1).strip()
            line_no = _line_number_at(clean, match.start())
            if not label_name:
                findings.append(
                    LintFinding(
                        rule="empty_label",
                        severity="error",
                        file=rel_path,
                        line=line_no,
                        message="Empty \\label{} definition.",
                    )
                )
            elif label_name in label_locations:
                first_file, first_line = label_locations[label_name]
                findings.append(
                    LintFinding(
                        rule="duplicate_label",
                        severity="error",
                        file=rel_path,
                        line=line_no,
                        message=(
                            f"Duplicate \\label{{{label_name}}} "
                            f"(first defined at {first_file}:{first_line})."
                        ),
                    )
                )
            else:
                label_locations[label_name] = (rel_path, line_no)

        for match in REF_RE.finditer(clean):
            if _is_escaped(clean, match.start()):
                continue
            line_no = _line_number_at(clean, match.start())
            keys = [k.strip() for k in match.group(1).split(",")]
            if not any(keys):
                findings.append(
                    LintFinding(
                        rule="broken_ref",
                        severity="error",
                        file=rel_path,
                        line=line_no,
                        message="Empty reference target in \\ref{}.",
                    )
                )
                continue
            for key in keys:
                if key:
                    ref_uses.append((rel_path, line_no, key))

        for match in REFRANGE_RE.finditer(clean):
            if _is_escaped(clean, match.start()):
                continue
            line_no = _line_number_at(clean, match.start())
            for group_idx in (1, 2):
                key = match.group(group_idx).strip()
                if not key:
                    findings.append(
                        LintFinding(
                            rule="broken_ref",
                            severity="error",
                            file=rel_path,
                            line=line_no,
                            message="Empty reference target in \\refrange{}{}.",
                        )
                    )
                else:
                    ref_uses.append((rel_path, line_no, key))

        for match in CITE_RE.finditer(clean):
            if _is_escaped(clean, match.start()):
                continue
            line_no = _line_number_at(clean, match.start())
            keys = [k.strip() for k in match.group(1).split(",")]
            if not any(keys):
                findings.append(
                    LintFinding(
                        rule="empty_citation",
                        severity="error",
                        file=rel_path,
                        line=line_no,
                        message="Empty citation target in \\cite{}.",
                    )
                )
                continue
            for key in keys:
                if key:
                    cite_uses.append((rel_path, line_no, key))

        # 2. Check balanced \begin/\end environments and unescaped & outside tables/math.
        masked_for_amp = _mask_allowed_ampersand_spans(clean)
        env_stack: list[tuple[str, int]] = []
        cursor = 0

        def _scan_ampersands(span_start: int, span_end: int) -> None:
            if any(env in ALIGNMENT_MATH_ENVS for env, _ in env_stack):
                return
            segment = masked_for_amp[span_start:span_end]
            for pos, ch in enumerate(segment):
                if ch == "&":
                    abs_pos = span_start + pos
                    if not _is_escaped(masked_for_amp, abs_pos):
                        amp_line = _line_number_at(masked_for_amp, abs_pos)
                        findings.append(
                            LintFinding(
                                rule="unescaped_ampersand",
                                severity="error",
                                file=rel_path,
                                line=amp_line,
                                message=(
                                    "Unescaped '&' outside table/math alignment environment; "
                                    "use '\\&'."
                                ),
                            )
                        )

        for tag_match in ENV_TAG_RE.finditer(clean):
            if _is_escaped(clean, tag_match.start()):
                continue
            _scan_ampersands(cursor, tag_match.start())
            kind, env_raw = tag_match.groups()
            env_name = env_raw.strip()
            tag_line = _line_number_at(clean, tag_match.start())
            if kind == "begin":
                env_stack.append((env_name, tag_line))
            else:
                if not env_stack:
                    findings.append(
                        LintFinding(
                            rule="unbalanced_environment",
                            severity="error",
                            file=rel_path,
                            line=tag_line,
                            message=f"Unexpected \\end{{{env_name}}} with no matching \\begin.",
                        )
                    )
                elif env_stack[-1][0] != env_name:
                    match_idx = next(
                        (
                            idx
                            for idx in range(len(env_stack) - 2, -1, -1)
                            if env_stack[idx][0] == env_name
                        ),
                        None,
                    )
                    if match_idx is not None:
                        for unclosed_env, unclosed_line in env_stack[match_idx + 1 :]:
                            findings.append(
                                LintFinding(
                                    rule="unbalanced_environment",
                                    severity="error",
                                    file=rel_path,
                                    line=unclosed_line,
                                    message=(
                                        f"Unclosed \\begin{{{unclosed_env}}} before "
                                        f"\\end{{{env_name}}} at line {tag_line}."
                                    ),
                                )
                            )
                        del env_stack[match_idx:]
                    else:
                        open_env, open_line = env_stack[-1]
                        findings.append(
                            LintFinding(
                                rule="unbalanced_environment",
                                severity="error",
                                file=rel_path,
                                line=tag_line,
                                message=(
                                    f"Mismatched \\end{{{env_name}}}; expected "
                                    f"\\end{{{open_env}}} (opened at line {open_line})."
                                ),
                            )
                        )
                else:
                    env_stack.pop()
            cursor = tag_match.end()

        _scan_ampersands(cursor, len(clean))

        for open_env, open_line in env_stack:
            findings.append(
                LintFinding(
                    rule="unbalanced_environment",
                    severity="error",
                    file=rel_path,
                    line=open_line,
                    message=f"Unclosed \\begin{{{open_env}}} (missing \\end{{{open_env}}}).",
                )
            )

    # 3. Verify all \ref{...} targets resolve to a \label{...} in this paper.
    for rel_path, line_no, target in ref_uses:
        if target not in label_locations:
            findings.append(
                LintFinding(
                    rule="broken_ref",
                    severity="error",
                    file=rel_path,
                    line=line_no,
                    message=(
                        f"Reference '{target}' does not resolve to any \\label{{...}} "
                        f"in papers/{paper_dir.name}/."
                    ),
                )
            )

    # 4. Verify all \cite{...} keys resolve in *.bib within this paper.
    missing_bib_hint = (
        " (no refs.bib/*.bib file found)" if not bib_files else ""
    )
    for rel_path, line_no, cite_key in cite_uses:
        if cite_key not in bib_keys:
            findings.append(
                LintFinding(
                    rule="missing_citation",
                    severity="error",
                    file=rel_path,
                    line=line_no,
                    message=(
                        f"Citation key '{cite_key}' not found in "
                        f"papers/{paper_dir.name}/ .bib files{missing_bib_hint}."
                    ),
                )
            )

    # 5. Internal-only papers (e.g. Paper #5) must retain explicit Dev-Only / internal markings.
    if is_internal:
        frontmatter_text = (
            main_clean_text if main_clean_text is not None else "\n".join(all_clean_tex)
        )
        frontmatter_file = (
            f"papers/{paper_dir.name}/main.tex"
            if main_clean_text is not None
            else tex_files[0].relative_to(repo_root).as_posix()
        )
        if not DEV_ONLY_MARKER_RE.search(frontmatter_text):
            findings.append(
                LintFinding(
                    rule="missing_internal_dev_only_marker",
                    severity="error",
                    file=frontmatter_file,
                    line=1,
                    message=(
                        f"Internal paper 'papers/{paper_dir.name}/' must carry an explicit "
                        "'Dev-Only' or 'internal-only' marker in its visible frontmatter."
                    ),
                )
            )
        idx_line_list = list(index_lines)
        if indexed and not any(DEV_ONLY_MARKER_RE.search(ln) for ln in idx_line_list):
            findings.append(
                LintFinding(
                    rule="missing_internal_dev_only_marker",
                    severity="error",
                    file="papers/INDEX.md",
                    line=1,
                    message=(
                        f"papers/INDEX.md row for internal 'papers/{paper_dir.name}/' must "
                        "retain an explicit 'Dev-Only' or 'internal-only' status marking."
                    ),
                )
            )

    paper_errors = [f for f in findings if f.severity == "error"]
    summary = PaperLintSummary(
        name=paper_dir.name,
        tex_files=len(tex_files),
        bib_files=len(bib_files),
        labels=len(label_locations),
        refs=len(ref_uses),
        cites=len(cite_uses),
        bib_keys=len(bib_keys),
        indexed=indexed,
        ok=len(paper_errors) == 0,
    )
    return summary, findings, len(tex_files) + len(bib_files)


def verify_papers_lint(
    repo_root: Path,
    paper_names: Iterable[str] | None = None,
) -> PapersLintReport:
    """Verify LaTeX integrity and INDEX.md coverage across papers/ (ignoring paper/)."""
    repo_root = repo_root.resolve()
    papers_dir = repo_root / "papers"
    all_findings: list[LintFinding] = []
    summaries: list[PaperLintSummary] = []

    if not papers_dir.is_dir():
        all_findings.append(
            LintFinding(
                rule="missing_papers_dir",
                severity="error",
                file="papers",
                line=1,
                message=f"Required papers/ directory not found at {papers_dir}.",
            )
        )
        return PapersLintReport(
            repo_root=str(repo_root),
            papers_checked=0,
            files_checked=0,
            papers=[],
            errors=all_findings,
            warnings=[],
        )

    index_path = papers_dir / "INDEX.md"
    index_text = ""
    index_exists = index_path.is_file()
    files_checked = 1 if index_exists else 0
    if not index_exists:
        all_findings.append(
            LintFinding(
                rule="missing_papers_index",
                severity="error",
                file="papers/INDEX.md",
                line=1,
                message=f"Missing portfolio index file at {index_path}.",
            )
        )
    else:
        index_text = index_path.read_text(encoding="utf-8", errors="replace")

    discovered = discover_paper_dirs(repo_root)
    discovered_names = {d.name for d in discovered}

    selected_filter = list(paper_names) if paper_names is not None else None
    if selected_filter is not None:
        target_dirs = [papers_dir / name for name in selected_filter]
        for target in target_dirs:
            if not target.is_dir():
                all_findings.append(
                    LintFinding(
                        rule="unknown_paper_dir",
                        severity="error",
                        file=f"papers/{target.name}",
                        line=1,
                        message=f"Requested paper directory 'papers/{target.name}' does not exist.",
                    )
                )
        target_dirs = [d for d in target_dirs if d.is_dir()]
    else:
        target_dirs = discovered

    # Flag stale INDEX.md links pointing to non-existent papers/<dir>/ paths when scanning all.
    if index_exists and selected_filter is None:
        for ref in dict.fromkeys(PAPER_INDEX_REF_RE.findall(index_text)):
            dir_name = ref.split("/")[1]
            if dir_name not in discovered_names:
                all_findings.append(
                    LintFinding(
                        rule="stale_index_entry",
                        severity="warning",
                        file="papers/INDEX.md",
                        line=1,
                        message=(
                            f"papers/INDEX.md references '{ref}' which does not exist "
                            "on disk."
                        ),
                    )
                )

    for paper_dir in target_dirs:
        index_lines = (
            _matching_index_lines(index_text, paper_dir.name) if index_exists else []
        )
        summary, paper_findings, n_files = _lint_single_paper(
            paper_dir,
            repo_root,
            indexed=bool(index_lines),
            index_lines=index_lines,
        )
        summaries.append(summary)
        all_findings.extend(paper_findings)
        files_checked += n_files

    errors = [f for f in all_findings if f.severity == "error"]
    warnings = [f for f in all_findings if f.severity == "warning"]

    return PapersLintReport(
        repo_root=str(repo_root),
        papers_checked=len(summaries),
        files_checked=files_checked,
        papers=summaries,
        errors=errors,
        warnings=warnings,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "LaTeX & index integrity linter for papers/ (plural only; ignores paper/)."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory (default: auto-detected).",
    )
    parser.add_argument(
        "--papers",
        nargs="*",
        default=None,
        help="Optional subset of directory names under papers/ to check.",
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

    report = verify_papers_lint(args.repo_root, paper_names=args.papers)

    if args.json_output:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        status = "PASS" if report.ok else "FAIL"
        print(
            f"[verify_papers_lint] {status}: "
            f"{report.papers_checked} papers, {report.files_checked} files checked, "
            f"{len(report.errors)} errors, {len(report.warnings)} warnings"
        )
        for paper in report.papers:
            p_status = "OK" if paper.ok else "FAIL"
            print(
                f"  - {paper.name} [{p_status}]: "
                f"tex={paper.tex_files} bib={paper.bib_files} "
                f"labels={paper.labels} refs={paper.refs} cites={paper.cites} "
                f"indexed={paper.indexed}"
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
