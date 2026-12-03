#!/usr/bin/env python3
"""Dry-run-first Founder Wave Merge Helper for TestForge (`Waves A -> B -> C -> D`).

Parses the canonical merge sequence table from ``docs/FOUNDER_MERGE_DIGEST_20261203.md``
and defaults strictly to read-only ``--dry-run`` mode: verifying tip SHAs against
``origin/*`` and checking merge readiness without ever mutating ``main``.

Modes:
  * ``--dry-run`` (default): read-only SHA & ancestry audit against ``origin/*``.
  * ``--verify-worktree``: creates an ephemeral detached ``/tmp`` worktree at
    ``origin/main``, runs ``git merge --no-ff`` across the selected wave(s),
    reports clean vs conflicted files, and deletes the temporary worktree.
  * ``--execute --confirm-main-merge``: merges selected waves locally into the
    target base branch (fails closed unless ``--confirm-main-merge`` is set).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIGEST_REL = "docs/FOUNDER_MERGE_DIGEST_20261203.md"
VALID_WAVES = ("A", "B", "C", "D")

TABLE_ROW_RE = re.compile(
    r"^\|\s*(?P<order>\d+)\s*\|\s*(?P<wave>[A-D])\s*\|\s*"
    r"\[`(?P<branch>[^`]+)`\][^\|]*\|\s*`(?P<sha>[0-9a-f]{7,40})`\s*\|"
    r"(?P<rest>.*)$"
)


@dataclass(frozen=True)
class WaveBranchEntry:
    """Single row parsed from the Founder Merge Digest sequence table."""

    order: int
    wave: str
    branch: str
    documented_sha: str
    linear_cell: str = ""
    scope_cell: str = ""


@dataclass
class BranchCheckResult:
    """Verification or merge status for a single wave branch."""

    order: int
    wave: str
    branch: str
    documented_sha: str
    resolved_sha: str | None
    sha_matches: bool
    already_merged: bool
    status: str  # "ready" | "already_merged" | "sha_mismatch" | "missing_ref" | "merged" | "conflict" | "aborted"
    conflict_files: list[str] = field(default_factory=list)
    note: str = ""


def parse_digest_table(digest_path: str | Path, *, wave_filter: str = "all") -> list[WaveBranchEntry]:
    """Parse Wave A/B/C/D entries from a Founder Merge Digest Markdown file."""
    path = Path(digest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Digest file not found: {path}")

    wanted = set(VALID_WAVES) if wave_filter.lower() == "all" else {wave_filter.upper()}
    if not wanted <= set(VALID_WAVES):
        raise ValueError(f"Invalid wave filter {wave_filter!r}; expected A, B, C, D, or all.")

    entries: list[WaveBranchEntry] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = TABLE_ROW_RE.match(line.strip())
        if not m:
            continue
        wave = m.group("wave")
        if wave not in wanted:
            continue
        cells = [c.strip() for c in m.group("rest").strip("|").split("|")]
        linear_cell = cells[0] if len(cells) > 0 else ""
        scope_cell = cells[1] if len(cells) > 1 else ""
        entries.append(
            WaveBranchEntry(
                order=int(m.group("order")),
                wave=wave,
                branch=m.group("branch").strip(),
                documented_sha=m.group("sha").strip(),
                linear_cell=linear_cell,
                scope_cell=scope_cell,
            )
        )

    if not entries:
        raise ValueError(f"No Wave entries matched filter {wave_filter!r} in {path}")
    return entries


def _git(repo_dir: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        check=False,
        capture_output=True,
        text=True,
    )


def _resolve_ref_sha(repo_dir: Path, ref_name: str) -> str | None:
    proc = _git(repo_dir, "rev-parse", "--short=7", f"{ref_name}^{{commit}}")
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def _is_ancestor(repo_dir: Path, ancestor_ref: str, descendant_ref: str) -> bool:
    return _git(repo_dir, "merge-base", "--is-ancestor", ancestor_ref, descendant_ref).returncode == 0


def run_dry_run(
    repo_root: Path,
    entries: Sequence[WaveBranchEntry],
    *,
    remote: str = "origin",
    base_branch: str = "main",
) -> dict[str, Any]:
    """Read-only SHA & ancestry check against `<remote>/<branch>` and `<remote>/<base_branch>`."""
    base_ref = f"{remote}/{base_branch}"
    base_sha = _resolve_ref_sha(repo_root, base_ref)
    if base_sha is None:
        base_ref = base_branch
        base_sha = _resolve_ref_sha(repo_root, base_ref)
    if base_sha is None:
        raise RuntimeError(f"Cannot resolve base branch {remote}/{base_branch} or {base_branch} in {repo_root}")

    results: list[BranchCheckResult] = []
    sha_mismatches = 0
    missing_refs = 0

    for entry in entries:
        target_ref = f"{remote}/{entry.branch}"
        resolved_sha = _resolve_ref_sha(repo_root, target_ref)
        if resolved_sha is None:
            missing_refs += 1
            results.append(
                BranchCheckResult(
                    order=entry.order,
                    wave=entry.wave,
                    branch=entry.branch,
                    documented_sha=entry.documented_sha,
                    resolved_sha=None,
                    sha_matches=False,
                    already_merged=False,
                    status="missing_ref",
                    note=f"Ref {target_ref} not found",
                )
            )
            continue

        sha_ok = resolved_sha == entry.documented_sha
        if not sha_ok:
            sha_mismatches += 1
        already = _is_ancestor(repo_root, target_ref, base_ref)
        results.append(
            BranchCheckResult(
                order=entry.order,
                wave=entry.wave,
                branch=entry.branch,
                documented_sha=entry.documented_sha,
                resolved_sha=resolved_sha,
                sha_matches=sha_ok,
                already_merged=already,
                status="already_merged" if already else ("ready" if sha_ok else "sha_mismatch"),
                note="" if sha_ok else f"Digest {entry.documented_sha} != {target_ref} {resolved_sha}",
            )
        )

    ok = sha_mismatches == 0 and missing_refs == 0
    return {
        "mode": "dry-run",
        "ok": ok,
        "mutated_main": False,
        "repo_root": str(repo_root),
        "base_ref": base_ref,
        "base_sha": base_sha,
        "total_branches": len(results),
        "sha_exact_matches": sum(1 for r in results if r.sha_matches),
        "sha_mismatches": sha_mismatches,
        "missing_refs": missing_refs,
        "already_merged": sum(1 for r in results if r.already_merged),
        "conflicts": [],
        "branches": [asdict(r) for r in results],
    }


def _merge_sequence_in_dir(
    work_dir: Path,
    entries: Sequence[WaveBranchEntry],
    *,
    remote: str,
) -> tuple[list[BranchCheckResult], list[dict[str, Any]]]:
    """Run sequential `--no-ff --no-edit` merges inside `work_dir`, aborting conflicts cleanly."""
    results: list[BranchCheckResult] = []
    conflicts: list[dict[str, Any]] = []

    for entry in entries:
        target_ref = f"{remote}/{entry.branch}"
        resolved_sha = _resolve_ref_sha(work_dir, target_ref)
        if resolved_sha is None:
            results.append(
                BranchCheckResult(
                    order=entry.order,
                    wave=entry.wave,
                    branch=entry.branch,
                    documented_sha=entry.documented_sha,
                    resolved_sha=None,
                    sha_matches=False,
                    already_merged=False,
                    status="missing_ref",
                    note=f"Ref {target_ref} not found",
                )
            )
            conflicts.append({"order": entry.order, "wave": entry.wave, "branch": entry.branch, "files": [], "reason": "missing_ref"})
            continue

        sha_ok = resolved_sha == entry.documented_sha
        already = _is_ancestor(work_dir, target_ref, "HEAD")
        if already:
            results.append(
                BranchCheckResult(
                    order=entry.order,
                    wave=entry.wave,
                    branch=entry.branch,
                    documented_sha=entry.documented_sha,
                    resolved_sha=resolved_sha,
                    sha_matches=sha_ok,
                    already_merged=True,
                    status="already_merged",
                    note="Ancestor of current HEAD (fast-forward/stack covered)",
                )
            )
            continue

        merge_proc = _git(work_dir, "merge", "--no-ff", "--no-edit", target_ref)
        if merge_proc.returncode == 0:
            results.append(
                BranchCheckResult(
                    order=entry.order,
                    wave=entry.wave,
                    branch=entry.branch,
                    documented_sha=entry.documented_sha,
                    resolved_sha=resolved_sha,
                    sha_matches=sha_ok,
                    already_merged=False,
                    status="merged",
                )
            )
            continue

        # Capture unmerged conflict paths and abort so repo/worktree stays uncorrupted.
        unmerged = _git(work_dir, "diff", "--name-only", "--diff-filter=U")
        conflict_files = sorted(line.strip() for line in unmerged.stdout.splitlines() if line.strip())
        _git(work_dir, "merge", "--abort")
        results.append(
            BranchCheckResult(
                order=entry.order,
                wave=entry.wave,
                branch=entry.branch,
                documented_sha=entry.documented_sha,
                resolved_sha=resolved_sha,
                sha_matches=sha_ok,
                already_merged=False,
                status="conflict",
                conflict_files=conflict_files,
                note=merge_proc.stderr.strip() or merge_proc.stdout.strip(),
            )
        )
        conflicts.append(
            {
                "order": entry.order,
                "wave": entry.wave,
                "branch": entry.branch,
                "files": conflict_files,
                "reason": "merge_conflict",
            }
        )

    return results, conflicts


def run_verify_worktree(
    repo_root: Path,
    entries: Sequence[WaveBranchEntry],
    *,
    remote: str = "origin",
    base_branch: str = "main",
) -> dict[str, Any]:
    """Merge sequentially in an ephemeral detached `/tmp` worktree and clean up afterward."""
    base_ref = f"{remote}/{base_branch}"
    base_sha = _resolve_ref_sha(repo_root, base_ref)
    if base_sha is None:
        base_ref = base_branch
        base_sha = _resolve_ref_sha(repo_root, base_ref)
    if base_sha is None:
        raise RuntimeError(f"Cannot resolve base branch {remote}/{base_branch} or {base_branch} in {repo_root}")

    tmp_parent = Path(tempfile.mkdtemp(prefix="founder_wave_verify_"))
    wt_dir = tmp_parent / "wt"
    try:
        add_proc = _git(repo_root, "worktree", "add", "--detach", str(wt_dir), base_ref)
        if add_proc.returncode != 0:
            raise RuntimeError(f"Failed creating temp worktree at {base_ref}: {add_proc.stderr.strip()}")
        results, conflicts = _merge_sequence_in_dir(wt_dir, entries, remote=remote)
    finally:
        _git(repo_root, "worktree", "remove", "--force", str(wt_dir))
        _git(repo_root, "worktree", "prune")
        shutil.rmtree(tmp_parent, ignore_errors=True)

    sha_mismatches = sum(1 for r in results if r.resolved_sha is not None and not r.sha_matches)
    ok = len(conflicts) == 0 and sha_mismatches == 0
    return {
        "mode": "verify-worktree",
        "ok": ok,
        "mutated_main": False,
        "repo_root": str(repo_root),
        "base_ref": base_ref,
        "base_sha": base_sha,
        "total_branches": len(results),
        "sha_exact_matches": sum(1 for r in results if r.sha_matches),
        "sha_mismatches": sha_mismatches,
        "merged_cleanly": sum(1 for r in results if r.status in ("merged", "already_merged")),
        "conflicts": conflicts,
        "branches": [asdict(r) for r in results],
    }


def run_execute(
    repo_root: Path,
    entries: Sequence[WaveBranchEntry],
    *,
    remote: str = "origin",
    base_branch: str = "main",
    confirm_main_merge: bool = False,
) -> dict[str, Any]:
    """Execute `--no-ff` merges onto `base_branch` ONLY when `--confirm-main-merge` is set."""
    if not confirm_main_merge:
        raise PermissionError(
            "Refusing --execute: --confirm-main-merge is required to mutate the base branch."
        )

    status_proc = _git(repo_root, "status", "--porcelain")
    if status_proc.returncode != 0 or status_proc.stdout.strip():
        raise RuntimeError(f"Working tree in {repo_root} is dirty; aborting --execute.")

    co_proc = _git(repo_root, "checkout", base_branch)
    if co_proc.returncode != 0:
        raise RuntimeError(f"Failed checking out {base_branch}: {co_proc.stderr.strip()}")

    results, conflicts = _merge_sequence_in_dir(repo_root, entries, remote=remote)
    ok = len(conflicts) == 0
    return {
        "mode": "execute",
        "ok": ok,
        "mutated_main": True,
        "repo_root": str(repo_root),
        "base_ref": base_branch,
        "base_sha": _resolve_ref_sha(repo_root, base_branch),
        "total_branches": len(results),
        "sha_exact_matches": sum(1 for r in results if r.sha_matches),
        "sha_mismatches": sum(1 for r in results if r.resolved_sha is not None and not r.sha_matches),
        "merged_cleanly": sum(1 for r in results if r.status in ("merged", "already_merged")),
        "conflicts": conflicts,
        "branches": [asdict(r) for r in results],
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render dry-run / verify-worktree / execute result in crisp Markdown."""
    verdict = "PASS" if report["ok"] else "FAIL"
    lines = [
        f"# Founder Wave Merge Report — `{report['mode']}` ({verdict})",
        "",
        (
            f"- **Base:** `{report['base_ref']}` (`{report['base_sha']}`) · "
            f"**Mutated `main`:** `{report['mutated_main']}` · "
            f"**Branches:** `{report['total_branches']}` · "
            f"**SHA Matches:** `{report['sha_exact_matches']}/{report['total_branches']}` · "
            f"**Conflicts:** `{len(report['conflicts'])}`"
        ),
        "",
        "| Order | Wave | Branch | Digest SHA | Remote SHA | Status | Notes |",
        "| :---: | :---: | :--- | :--- | :--- | :--- | :--- |",
    ]
    for b in report["branches"]:
        note = b["note"] or (", ".join(b["conflict_files"]) if b["conflict_files"] else "—")
        lines.append(
            f"| {b['order']} | {b['wave']} | `{b['branch']}` | `{b['documented_sha']}` | "
            f"`{b['resolved_sha'] or 'missing'}` | `{b['status']}` | {note} |"
        )
    if report["conflicts"]:
        lines.extend(["", "## Conflicts Detected", ""])
        for c in report["conflicts"]:
            files = ", ".join(f"`{f}`" for f in c["files"]) if c["files"] else c["reason"]
            lines.append(f"- **#{c['order']} (Wave {c['wave']}) `{c['branch']}`:** {files}")
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Dry-run-first Founder Wave A->D merge planner & worktree verifier",
    )
    parser.add_argument("--repo-root", default=str(REPO_ROOT), help="Git repository root")
    parser.add_argument("--digest", default=DEFAULT_DIGEST_REL, help="Path to Founder Merge Digest Markdown")
    parser.add_argument("--remote", default="origin", help="Git remote name (default: origin)")
    parser.add_argument("--base-branch", default="main", help="Base branch name (default: main)")
    parser.add_argument("--wave", default="all", help="Wave to check: A, B, C, D, or all (default: all)")
    parser.add_argument("--format", dest="output_format", choices=["markdown", "json"], default="markdown")

    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--dry-run", action="store_true", help="Read-only SHA & ancestry verification (default)")
    mode_group.add_argument(
        "--verify-worktree",
        action="store_true",
        help="Run ephemeral /tmp detached worktree merges without mutating repo",
    )
    mode_group.add_argument(
        "--execute",
        action="store_true",
        help="Perform local --no-ff merges onto base-branch (requires --confirm-main-merge)",
    )
    parser.add_argument(
        "--confirm-main-merge",
        action="store_true",
        help="Explicit safety confirmation required alongside --execute",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    repo_root = Path(args.repo_root).resolve()
    digest_path = Path(args.digest)
    if not digest_path.is_absolute():
        digest_path = repo_root / digest_path

    try:
        entries = parse_digest_table(digest_path, wave_filter=args.wave)
        if args.execute:
            report = run_execute(
                repo_root,
                entries,
                remote=args.remote,
                base_branch=args.base_branch,
                confirm_main_merge=args.confirm_main_merge,
            )
        elif args.verify_worktree:
            report = run_verify_worktree(
                repo_root,
                entries,
                remote=args.remote,
                base_branch=args.base_branch,
            )
        else:
            report = run_dry_run(
                repo_root,
                entries,
                remote=args.remote,
                base_branch=args.base_branch,
            )
    except PermissionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.output_format == "json":
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
    else:
        sys.stdout.write(render_markdown(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
