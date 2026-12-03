#!/usr/bin/env python3
"""Read-only Git Branch & Worktree Hygiene Auditor for TestForge.

Strictly read-only (never modifies, prunes, resets, checks out, or deletes any
worktree or branch, and sets ``GIT_OPTIONAL_LOCKS=0`` on git subprocesses).

Inspects:
- ``git worktree list --porcelain`` (dirty state, ahead/behind, secret/paper hits)
- Remote ``<remote>/{ops,gtm,model-science}/*`` branches vs ``<base_ref>``
  (ahead/behind counts, already-merged stale status, ``paper/`` touches, and
  tracked secret file patterns ``.env``, ``secrets.env``, ``*.pem``,
  ``id_ed25519``).

Emits clean JSON and/or Markdown tables.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

DEFAULT_BASE_REF = "origin/main"
DEFAULT_REMOTE = "origin"
DEFAULT_BRANCH_PREFIXES = ("ops", "gtm", "model-science")
SAFE_ENV_BASENAMES = frozenset({".env.example", ".env.template", ".env.sample"})


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601 with trailing Z."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_rel_path(rel_path: str) -> str:
    norm = rel_path.strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.lstrip("/")


def match_secret_path(rel_path: str) -> str | None:
    """Return rule name if ``rel_path`` matches a forbidden secret file pattern."""
    norm = _normalize_rel_path(rel_path)
    if not norm:
        return None
    name = norm.rsplit("/", 1)[-1]
    if name == ".env" or (name.startswith(".env.") and name not in SAFE_ENV_BASENAMES):
        return "secret_dotenv"
    if name == "secrets.env" or name.startswith("secrets.env."):
        return "secret_env_file"
    if name.endswith(".pem"):
        return "secret_pem"
    if name == "id_ed25519" or (name.startswith("id_ed25519") and not name.endswith(".pub")):
        return "secret_ssh_key"
    return None


def touches_frozen_paper(rel_path: str) -> bool:
    """Return True when ``rel_path`` lies under ``paper/`` (singular)."""
    norm = _normalize_rel_path(rel_path)
    return norm == "paper" or norm.startswith("paper/")


def find_path_violations(paths: Iterable[str]) -> tuple[list[dict[str, str]], list[str]]:
    """Classify secret-pattern hits and ``paper/`` touches across ``paths``."""
    secret_hits: list[dict[str, str]] = []
    paper_touches: list[str] = []
    seen_secrets: set[tuple[str, str]] = set()
    seen_paper: set[str] = set()

    for raw in paths:
        norm = _normalize_rel_path(raw)
        if not norm:
            continue
        rule = match_secret_path(norm)
        if rule and (norm, rule) not in seen_secrets:
            seen_secrets.add((norm, rule))
            secret_hits.append({"path": norm, "rule": rule})
        if touches_frozen_paper(norm) and norm not in seen_paper:
            seen_paper.add(norm)
            paper_touches.append(norm)

    return secret_hits, paper_touches


def _run_git(
    repo_root: Path,
    args: Sequence[str],
    *,
    cwd: Path | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Execute a strictly read-only git invocation without touching index locks."""
    env = os.environ.copy()
    env["GIT_OPTIONAL_LOCKS"] = "0"
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd or repo_root),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )
    return proc


def _ahead_behind(repo_root: Path, base_ref: str, target_ref: str) -> tuple[int | None, int | None]:
    """Return ``(ahead, behind)`` of ``target_ref`` relative to ``base_ref``."""
    proc = _run_git(
        repo_root,
        ["rev-list", "--left-right", "--count", f"{base_ref}...{target_ref}"],
        check=False,
    )
    if proc.returncode != 0:
        return None, None
    parts = proc.stdout.strip().split()
    if len(parts) != 2:
        return None, None
    try:
        behind = int(parts[0])
        ahead = int(parts[1])
        return ahead, behind
    except ValueError:
        return None, None


def _is_ancestor(repo_root: Path, ancestor_ref: str, descendant_ref: str) -> bool:
    """Return True if ``ancestor_ref`` is already merged into ``descendant_ref``."""
    proc = _run_git(
        repo_root,
        ["merge-base", "--is-ancestor", ancestor_ref, descendant_ref],
        check=False,
    )
    return proc.returncode == 0


def parse_worktree_porcelain(output: str) -> list[dict[str, Any]]:
    """Parse ``git worktree list --porcelain`` output into structured entries."""
    entries: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    def _flush() -> None:
        nonlocal current
        if current is not None:
            entries.append(current)
            current = None

    for raw_line in output.splitlines():
        line = raw_line.rstrip("\r")
        if not line:
            _flush()
            continue
        key, _, value = line.partition(" ")
        if key == "worktree":
            _flush()
            current = {
                "path": value,
                "head": None,
                "short_head": None,
                "branch": None,
                "branch_ref": None,
                "detached": False,
                "bare": False,
                "locked": False,
                "locked_reason": None,
                "prunable": False,
                "prunable_reason": None,
            }
            continue
        if current is None:
            continue
        if key == "HEAD":
            current["head"] = value or None
            current["short_head"] = value[:7] if value else None
        elif key == "branch":
            current["branch_ref"] = value or None
            prefix = "refs/heads/"
            current["branch"] = value[len(prefix) :] if value.startswith(prefix) else value
        elif key == "detached":
            current["detached"] = True
        elif key == "bare":
            current["bare"] = True
        elif key == "locked":
            current["locked"] = True
            current["locked_reason"] = value or None
        elif key == "prunable":
            current["prunable"] = True
            current["prunable_reason"] = value or None

    _flush()
    return entries


def parse_porcelain_status(status_output: str) -> dict[str, Any]:
    """Parse ``git status --porcelain=v1`` lines into dirty counts and file list."""
    staged = 0
    unstaged = 0
    untracked = 0
    dirty_files: list[str] = []

    for line in status_output.splitlines():
        if len(line) < 4:
            continue
        x = line[0]
        y = line[1]
        raw_path = line[3:]
        if " -> " in raw_path:
            raw_path = raw_path.split(" -> ", 1)[1]
        if raw_path.startswith('"') and raw_path.endswith('"') and len(raw_path) >= 2:
            raw_path = raw_path[1:-1]

        if x == "?" and y == "?":
            untracked += 1
        else:
            if x not in (" ", "?"):
                staged += 1
            if y not in (" ", "?"):
                unstaged += 1
        dirty_files.append(_normalize_rel_path(raw_path))

    return {
        "is_dirty": bool(dirty_files),
        "dirty_count": len(dirty_files),
        "staged_count": staged,
        "unstaged_count": unstaged,
        "untracked_count": untracked,
        "dirty_files": dirty_files,
    }


def _audit_worktree(repo_root: Path, base_ref: str, entry: dict[str, Any]) -> dict[str, Any]:
    wt_path = Path(entry["path"])
    exists = wt_path.is_dir() and not entry.get("bare", False)
    status_info: dict[str, Any] = {
        "is_dirty": False,
        "dirty_count": 0,
        "staged_count": 0,
        "unstaged_count": 0,
        "untracked_count": 0,
        "dirty_files": [],
    }
    status_error: str | None = None

    if exists and not entry.get("prunable", False):
        proc = _run_git(
            repo_root,
            ["status", "--porcelain=v1", "--untracked-files=normal"],
            cwd=wt_path,
            check=False,
        )
        if proc.returncode == 0:
            status_info = parse_porcelain_status(proc.stdout)
        else:
            status_error = proc.stderr.strip() or f"status exit {proc.returncode}"

    ahead, behind = (None, None)
    if entry.get("head"):
        ahead, behind = _ahead_behind(repo_root, base_ref, str(entry["head"]))

    secret_hits, paper_hits = find_path_violations(status_info["dirty_files"])
    return {
        **entry,
        "missing": not wt_path.exists(),
        "ahead": ahead,
        "behind": behind,
        **status_info,
        "secret_hits": secret_hits,
        "paper_hits": paper_hits,
        "status_error": status_error,
    }


def _list_remote_branches(
    repo_root: Path,
    *,
    remote: str,
    prefixes: Sequence[str],
) -> list[dict[str, Any]]:
    patterns = [f"refs/remotes/{remote}/{p.strip('/')}" for p in prefixes if p.strip("/")]
    if not patterns:
        return []
    proc = _run_git(
        repo_root,
        [
            "for-each-ref",
            "--sort=refname",
            "--format=%(refname:short)\t%(objectname)\t%(objectname:short)\t%(committerdate:iso-strict)",
            *patterns,
        ],
    )
    rows: list[dict[str, Any]] = []
    remote_prefix = f"{remote}/"
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        ref_short, head_sha, short_head, commit_date = parts[:4]
        if ref_short.endswith("/HEAD"):
            continue
        branch_name = ref_short[len(remote_prefix) :] if ref_short.startswith(remote_prefix) else ref_short
        prefix = branch_name.split("/", 1)[0] if "/" in branch_name else ""
        rows.append(
            {
                "ref": ref_short,
                "branch": branch_name,
                "prefix": prefix,
                "head": head_sha,
                "short_head": short_head,
                "committer_date": commit_date,
            }
        )
    return rows


def _audit_branch(repo_root: Path, base_ref: str, info: dict[str, Any]) -> dict[str, Any]:
    ref = str(info["ref"])
    ahead, behind = _ahead_behind(repo_root, base_ref, ref)
    already_merged = _is_ancestor(repo_root, ref, base_ref)

    diff_proc = _run_git(repo_root, ["diff", "--name-only", f"{base_ref}...{ref}"], check=False)
    changed_files = [
        _normalize_rel_path(line)
        for line in diff_proc.stdout.splitlines()
        if diff_proc.returncode == 0 and line.strip()
    ]
    diff_secrets, paper_touches = find_path_violations(changed_files)

    tree_proc = _run_git(repo_root, ["ls-tree", "-r", "--name-only", ref], check=False)
    tree_files = (
        tree_proc.stdout.splitlines() if tree_proc.returncode == 0 else []
    )
    tree_secrets, _ = find_path_violations(tree_files)

    merged_secrets: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for hit in tree_secrets + diff_secrets:
        key = (hit["path"], hit["rule"])
        if key not in seen:
            seen.add(key)
            merged_secrets.append(hit)

    return {
        **info,
        "ahead": ahead,
        "behind": behind,
        "already_merged": already_merged,
        "stale_merged": already_merged,
        "changed_files_count": len(changed_files),
        "paper_touches": paper_touches,
        "secret_hits": merged_secrets,
    }


def collect_branch_hygiene(
    repo_root: Path,
    *,
    base_ref: str = DEFAULT_BASE_REF,
    remote: str = DEFAULT_REMOTE,
    prefixes: Sequence[str] = DEFAULT_BRANCH_PREFIXES,
) -> dict[str, Any]:
    """Run a complete read-only hygiene audit of worktrees and prefixed remote branches."""
    repo_root = Path(repo_root).resolve()

    base_proc = _run_git(repo_root, ["rev-parse", base_ref], check=False)
    if base_proc.returncode != 0:
        raise RuntimeError(
            f"Base ref '{base_ref}' could not be resolved in {repo_root}: {base_proc.stderr.strip()}"
        )
    base_sha = base_proc.stdout.strip()
    base_short_sha = base_sha[:7]

    base_tree_proc = _run_git(repo_root, ["ls-tree", "-r", "--name-only", base_ref], check=False)
    base_tree_files = base_tree_proc.stdout.splitlines() if base_tree_proc.returncode == 0 else []
    base_secret_hits, _ = find_path_violations(base_tree_files)

    wt_proc = _run_git(repo_root, ["worktree", "list", "--porcelain"])
    raw_worktrees = parse_worktree_porcelain(wt_proc.stdout)
    worktrees = [_audit_worktree(repo_root, base_ref, wt) for wt in raw_worktrees]

    raw_branches = _list_remote_branches(repo_root, remote=remote, prefixes=prefixes)
    branches = [_audit_branch(repo_root, base_ref, br) for br in raw_branches]

    dirty_worktrees = [wt["path"] for wt in worktrees if wt["is_dirty"]]
    stale_merged_branches = [br["ref"] for br in branches if br["stale_merged"]]
    paper_violations: list[dict[str, Any]] = []
    secret_violations: list[dict[str, Any]] = []

    for hit in base_secret_hits:
        secret_violations.append({"scope": "base_ref", "target": base_ref, **hit})
    for br in branches:
        for hit in br["secret_hits"]:
            secret_violations.append({"scope": "branch", "target": br["ref"], **hit})
        if br["paper_touches"]:
            paper_violations.append(
                {"scope": "branch", "target": br["ref"], "paths": br["paper_touches"]}
            )
    for wt in worktrees:
        for hit in wt["secret_hits"]:
            secret_violations.append({"scope": "worktree", "target": wt["path"], **hit})
        if wt["paper_hits"]:
            paper_violations.append(
                {"scope": "worktree", "target": wt["path"], "paths": wt["paper_hits"]}
            )

    policy_ok = len(secret_violations) == 0 and len(paper_violations) == 0
    hygiene_clean = policy_ok and len(dirty_worktrees) == 0 and len(stale_merged_branches) == 0

    return {
        "schema_version": "branch_hygiene_audit_v1",
        "generated_at_utc": utc_now_iso(),
        "read_only": True,
        "repo_root": str(repo_root),
        "base_ref": base_ref,
        "base_sha": base_sha,
        "base_short_sha": base_short_sha,
        "remote": remote,
        "prefixes": list(prefixes),
        "ok": policy_ok,
        "hygiene_clean": hygiene_clean,
        "summary": {
            "branch_count": len(branches),
            "stale_merged_count": len(stale_merged_branches),
            "worktree_count": len(worktrees),
            "dirty_worktree_count": len(dirty_worktrees),
            "secret_violation_count": len(secret_violations),
            "paper_violation_count": len(paper_violations),
            "stale_merged_branches": stale_merged_branches,
            "dirty_worktrees": dirty_worktrees,
        },
        "base_secret_hits": base_secret_hits,
        "violations": {
            "secrets": secret_violations,
            "paper_touches": paper_violations,
        },
        "branches": branches,
        "worktrees": worktrees,
    }


def _fmt_int(val: int | None) -> str:
    return "—" if val is None else str(val)


def render_markdown(report: dict[str, Any]) -> str:
    """Render a branch hygiene report dict into clean Markdown tables."""
    s = report["summary"]
    lines: list[str] = [
        "# TestForge Branch & Worktree Hygiene Audit",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Base Ref:** `{report['base_ref']}` (`{report['base_short_sha']}`)",
        f"- **Prefixes Audited:** `{', '.join(report['prefixes'])}` (`{s['branch_count']}` branches)",
        f"- **Worktrees Audited:** `{s['worktree_count']}` (`{s['dirty_worktree_count']}` dirty)",
        f"- **Policy Gate (`secrets == 0` & `paper/ touches == 0`):** `{'PASS' if report['ok'] else 'FAIL'}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Audited remote branches | {s['branch_count']} |",
        f"| Already-merged stale branches | {s['stale_merged_count']} |",
        f"| Active git worktrees | {s['worktree_count']} |",
        f"| Dirty worktrees | {s['dirty_worktree_count']} |",
        f"| Secret-pattern hits (`.env`, `secrets.env`, `*.pem`, `id_ed25519`) | {s['secret_violation_count']} |",
        f"| Frozen `paper/` (singular) touches | {s['paper_violation_count']} |",
        "",
        f"## Remote Branches vs `{report['base_ref']}`",
        "",
        "| Branch | Prefix | Ahead | Behind | Merged / Stale | Changed Files | `paper/` Touches | Secret Hits | Head |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |",
    ]

    branches = report.get("branches") or []
    if branches:
        for br in branches:
            stale_label = "STALE_MERGED" if br["stale_merged"] else "active"
            lines.append(
                "| `{ref}` | `{prefix}` | {ahead} | {behind} | {stale} | {chg} | {paper} | {sec} | `{head}` |".format(
                    ref=br["ref"],
                    prefix=br["prefix"] or "—",
                    ahead=_fmt_int(br["ahead"]),
                    behind=_fmt_int(br["behind"]),
                    stale=stale_label,
                    chg=br["changed_files_count"],
                    paper=len(br["paper_touches"]),
                    sec=len(br["secret_hits"]),
                    head=br["short_head"],
                )
            )
    else:
        lines.append("| _(none matched)_ | — | — | — | — | — | — | — | — |")

    lines.extend(
        [
            "",
            "## Local Git Worktrees",
            "",
            "| Worktree | Branch | State | Dirty Files | Ahead | Behind | `paper/` | Secrets |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    worktrees = report.get("worktrees") or []
    if worktrees:
        for wt in worktrees:
            branch_label = "(detached)" if wt.get("detached") else (wt.get("branch") or "—")
            if wt.get("missing"):
                state = "missing"
            elif wt.get("prunable"):
                state = "prunable"
            elif wt.get("is_dirty"):
                state = f"dirty (+{wt['staged_count']}/~{wt['unstaged_count']}/?{wt['untracked_count']})"
            else:
                state = "clean"
            lines.append(
                "| `{path}` | `{branch}` | {state} | {dirty} | {ahead} | {behind} | {paper} | {sec} |".format(
                    path=wt["path"],
                    branch=branch_label,
                    state=state,
                    dirty=wt["dirty_count"],
                    ahead=_fmt_int(wt["ahead"]),
                    behind=_fmt_int(wt["behind"]),
                    paper=len(wt["paper_hits"]),
                    sec=len(wt["secret_hits"]),
                )
            )
    else:
        lines.append("| _(none)_ | — | — | — | — | — | — | — |")

    lines.extend(["", "## Policy Violations & Hygiene Notes", ""])
    sec_viols = report["violations"]["secrets"]
    paper_viols = report["violations"]["paper_touches"]
    if not sec_viols and not paper_viols:
        lines.append("- **Secret & `paper/` Policy Check:** `0` violations across audited base, branches, and worktrees.")
    else:
        for v in sec_viols:
            lines.append(
                f"- **SECRET VIOLATION** (`{v['scope']}` `{v['target']}`): `{v['path']}` (`{v['rule']}`)"
            )
        for v in paper_viols:
            lines.append(
                f"- **PAPER TOUCH VIOLATION** (`{v['scope']}` `{v['target']}`): {', '.join(f'`{p}`' for p in v['paths'])}"
            )

    if s["stale_merged_branches"]:
        lines.append(
            "- **Already-Merged Stale Branches:** "
            + ", ".join(f"`{b}`" for b in s["stale_merged_branches"])
        )
    if s["dirty_worktrees"]:
        lines.append(
            "- **Dirty Worktrees:** " + ", ".join(f"`{w}`" for w in s["dirty_worktrees"])
        )

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only auditor for TestForge worktrees and origin/{ops,gtm,model-science}/* branches."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Git repository root to inspect (default: auto-detected).",
    )
    parser.add_argument(
        "--base-ref",
        default=DEFAULT_BASE_REF,
        help=f"Base ref for ahead/behind and diff checks (default: {DEFAULT_BASE_REF}).",
    )
    parser.add_argument(
        "--remote",
        default=DEFAULT_REMOTE,
        help=f"Remote name to inspect (default: {DEFAULT_REMOTE}).",
    )
    parser.add_argument(
        "--prefixes",
        default=",".join(DEFAULT_BRANCH_PREFIXES),
        help="Comma-separated branch prefixes under <remote>/ to audit.",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json", "both"),
        default="markdown",
        help="Output format for stdout (default: markdown).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Shortcut for --format json.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to also write JSON report.",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional path to also write Markdown report.",
    )
    parser.add_argument(
        "--strict-hygiene",
        action="store_true",
        help="Also exit non-zero if dirty worktrees or already-merged stale branches exist.",
    )
    args = parser.parse_args(argv)

    prefixes = tuple(p.strip() for p in args.prefixes.split(",") if p.strip())
    report = collect_branch_hygiene(
        args.repo_root,
        base_ref=args.base_ref,
        remote=args.remote,
        prefixes=prefixes,
    )
    md_text = render_markdown(report)
    json_text = json.dumps(report, indent=2)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json_text + "\n", encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md_text + "\n", encoding="utf-8")

    fmt = "json" if args.json else args.format
    if fmt == "json":
        print(json_text)
    elif fmt == "both":
        print(md_text)
        print("\n--- JSON ---\n")
        print(json_text)
    else:
        print(md_text)

    if not report["ok"]:
        return 1
    if args.strict_hygiene and not report["hygiene_clean"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
