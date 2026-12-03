"""Kernel-enforced child process sandbox (`unshare` user/mount/PID namespaces + Linux Landlock + prctl)."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

# Linux x86_64/aarch64 PRCTL constants
_PR_SET_DUMPABLE = 4
_PR_SET_NO_NEW_PRIVS = 38

# Linux mount flags
_MS_BIND = 4096
_MS_REC = 16384

# Linux Landlock syscalls (x86_64 and aarch64 both use 444/445/446)
_SYS_LANDLOCK_CREATE_RULESET = 444
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446
_LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
_LANDLOCK_RULE_PATH_BENEATH = 1

# Landlock ABI v1 access rights
_FS_EXECUTE = 1 << 0
_FS_WRITE_FILE = 1 << 1
_FS_READ_FILE = 1 << 2
_FS_READ_DIR = 1 << 3
_FS_REMOVE_DIR = 1 << 4
_FS_REMOVE_FILE = 1 << 5
_FS_MAKE_CHAR = 1 << 6
_FS_MAKE_DIR = 1 << 7
_FS_MAKE_REG = 1 << 8
_FS_MAKE_SOCK = 1 << 9
_FS_MAKE_FIFO = 1 << 10
_FS_MAKE_BLOCK = 1 << 11
_FS_MAKE_SYM = 1 << 12
_HANDLED_FS_V1 = (1 << 13) - 1

_FILE_ONLY_MASK = _FS_EXECUTE | _FS_WRITE_FILE | _FS_READ_FILE
_DIR_READ_EXEC = _FS_EXECUTE | _FS_READ_FILE | _FS_READ_DIR
_FILE_READ_EXEC = _FS_EXECUTE | _FS_READ_FILE
_DIR_RW = _HANDLED_FS_V1
_FILE_RW = _FS_READ_FILE | _FS_WRITE_FILE

DEFAULT_SENSITIVE_SUBDIRS: tuple[str, ...] = (
    ".ssh",
    ".gnupg",
    ".aws",
    ".netrc",
    ".git-credentials",
    ".config/testforge",
    ".config/vastai",
    ".config/gcloud",
    ".config/gh",
    ".config/cloudflare",
    ".cache/huggingface",
    ".local/share/testforge",
    ".gemini",
)


class SandboxError(RuntimeError):
    """Raised when mandatory OS-level child isolation cannot be enforced (fail closed)."""


class _LandlockRulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _LandlockPathBeneathAttr(ctypes.Structure):
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def _landlock_syscall_ids() -> tuple[int, int, int]:
    arch = platform.machine().lower()
    if arch in ("x86_64", "amd64", "aarch64", "arm64"):
        return (
            _SYS_LANDLOCK_CREATE_RULESET,
            _SYS_LANDLOCK_ADD_RULE,
            _SYS_LANDLOCK_RESTRICT_SELF,
        )
    raise SandboxError(f"Unsupported architecture for Landlock syscalls: {arch}")


def detect_os_sandbox_capabilities() -> dict[str, Any]:
    """Probe kernel/host OS isolation primitives (`unshare` user+mount+pid, Landlock ABI)."""
    unshare_bin = shutil.which("unshare")
    userns_clone: str | None = None
    p_clone = Path("/proc/sys/kernel/unprivileged_userns_clone")
    if p_clone.exists():
        userns_clone = p_clone.read_text(encoding="utf-8", errors="replace").strip()

    landlock_abi = 0
    landlock_errno = 0
    try:
        nr_create, _, _ = _landlock_syscall_ids()
        libc = ctypes.CDLL(None, use_errno=True)
        ver = libc.syscall(
            nr_create, None, ctypes.c_size_t(0), ctypes.c_uint32(_LANDLOCK_CREATE_RULESET_VERSION)
        )
        landlock_errno = ctypes.get_errno()
        if ver >= 1:
            landlock_abi = int(ver)
    except Exception:
        landlock_abi = 0

    return {
        "kernel": platform.release(),
        "machine": platform.machine(),
        "unshare_bin": unshare_bin,
        "unprivileged_userns_clone": userns_clone,
        "landlock_abi": landlock_abi,
        "landlock_errno": landlock_errno,
        "supported": bool(unshare_bin and landlock_abi >= 1),
    }


def _paths_overlap(a: Path, b: Path) -> bool:
    ra = a.expanduser().resolve()
    rb = b.expanduser().resolve()
    return ra == rb or ra in rb.parents or rb in ra.parents


def default_privileged_code_roots(*, runner_root: Path | None = None) -> tuple[Path, ...]:
    """Return privileged runner, gateway, and systemd paths that must stay outside agent-writable repos."""
    pkg_dir = Path(__file__).resolve().parent
    checkout_root = Path(__file__).resolve().parents[3]
    xdg_config = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    roots: list[Path] = [
        pkg_dir,
        checkout_root,
        checkout_root / "scripts",
        checkout_root / "deploy" / "systemd",
        xdg_config / "systemd" / "user",
        Path("/etc/systemd/system"),
    ]
    if runner_root is not None:
        rr = runner_root.expanduser().resolve()
        roots.extend([rr, rr / "src" / "testforge" / "linear_agent", rr / "scripts", rr / "deploy" / "systemd"])
    deduped: list[Path] = []
    seen: set[Path] = set()
    for r in roots:
        res = r.expanduser().resolve()
        if res not in seen:
            seen.add(res)
            deduped.append(res)
    return tuple(deduped)


def assert_disjoint_code_roots(
    repo_dir: Path,
    *,
    privileged_roots: tuple[Path, ...] = (),
    runner_root: Path | None = None,
) -> tuple[Path, ...]:
    """Fail closed if agent-writable `repo_dir` overlaps runner, gateway, or systemd directories."""
    repo_res = repo_dir.expanduser().resolve()
    all_roots = list(default_privileged_code_roots(runner_root=runner_root)) + [
        p.expanduser().resolve() for p in privileged_roots
    ]
    deduped: list[Path] = []
    seen: set[Path] = set()
    for root in all_roots:
        if root not in seen:
            seen.add(root)
            deduped.append(root)
        if _paths_overlap(repo_res, root):
            raise SandboxError(
                f"Agent-writable repo_dir ({repo_res}) overlaps privileged root ({root}); "
                "privileged runner, gateway, and systemd units must reside in a separate read-only checkout."
            )
    return tuple(deduped)


def _collect_sensitive_host_dirs(
    *,
    host_home: Path,
    repo_dir: Path,
    isolated_home: Path,
    extra_overmounts: tuple[Path, ...] = (),
    protect_runtime_paths: tuple[Path, ...] = (),
) -> list[str]:
    targets: list[str] = []
    seen: set[str] = set()
    repo_res = repo_dir.resolve()
    iso_res = isolated_home.resolve()
    protected = [p.resolve() for p in protect_runtime_paths]
    candidates = [host_home / rel for rel in DEFAULT_SENSITIVE_SUBDIRS] + list(extra_overmounts)
    for cand in candidates:
        if not cand.exists() or not cand.is_dir():
            continue
        res = cand.resolve()
        if res == repo_res or res in repo_res.parents or repo_res in res.parents:
            continue
        if res == iso_res or res in iso_res.parents or iso_res in res.parents:
            continue
        if any(_paths_overlap(res, p) and (p == res or res in p.parents) for p in protected):
            continue
        s = str(res)
        if s not in seen:
            seen.add(s)
            targets.append(s)
    return targets


def build_sandboxed_command(
    cmd: list[str],
    *,
    repo_dir: Path,
    isolated_home: Path,
    db_dir: Path | None = None,
    runner_root: Path | None = None,
    privileged_roots: tuple[Path, ...] = (),
    extra_ro_paths: tuple[Path, ...] = (),
) -> list[str]:
    """Wrap `cmd` in `unshare --user --map-root-user --mount --pid --fork --mount-proc` + Landlock launcher.

    Fail closed with `SandboxError` if kernel Landlock ABI >= 1 or `unshare` is unavailable,
    or if `repo_dir` overlaps privileged runner/gateway/systemd directories.
    """
    priv_roots = assert_disjoint_code_roots(
        repo_dir,
        privileged_roots=privileged_roots,
        runner_root=runner_root,
    )
    caps = detect_os_sandbox_capabilities()
    unshare_bin = caps["unshare_bin"]
    if not unshare_bin or caps["landlock_abi"] < 1:
        raise SandboxError(
            "Mandatory OS child sandbox unavailable "
            f"(unshare={unshare_bin!r}, landlock_abi={caps['landlock_abi']}, "
            f"unprivileged_userns_clone={caps['unprivileged_userns_clone']!r})"
        )

    isolated_home.mkdir(parents=True, exist_ok=True)
    os.chmod(isolated_home, 0o700)
    empty_ro_dir = isolated_home / ".empty_ro"
    empty_ro_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(empty_ro_dir, 0o555)
    (isolated_home / "tmp").mkdir(parents=True, exist_ok=True)

    python_runtime_paths = tuple(
        p
        for p in (Path(sys.executable), Path(sys.executable).resolve(), Path(sys.prefix), Path(sys.base_prefix), Path(cmd[0]))
        if p.exists()
    )
    host_home = Path.home()
    extra_overmounts = ((db_dir,) if db_dir is not None else ()) + priv_roots
    overmounts = _collect_sensitive_host_dirs(
        host_home=host_home,
        repo_dir=repo_dir,
        isolated_home=isolated_home,
        extra_overmounts=extra_overmounts,
        protect_runtime_paths=python_runtime_paths,
    )

    ro_paths: list[str] = [
        "/usr",
        "/bin",
        "/sbin",
        "/lib",
        "/lib64",
        "/lib32",
        "/etc",
        "/opt",
        "/proc",
        "/sys",
    ]
    bin_path = Path(cmd[0])
    if bin_path.exists():
        ro_paths.append(str(bin_path))
        resolved_bin = bin_path.resolve()
        ro_paths.append(str(resolved_bin))
    # Allow Python toolchain prefixes without opening up ~/.local/bin or arbitrary home dirs
    for py_path in (Path(sys.executable), Path(sys.executable).resolve(), Path(sys.prefix), Path(sys.base_prefix)):
        if py_path.exists():
            ro_paths.append(str(py_path))
            if py_path.name.startswith("python"):
                ro_paths.append(str(py_path.parent))
    for p in extra_ro_paths:
        if p.exists():
            ro_paths.append(str(p))

    rw_paths: list[str] = [
        str(repo_dir.resolve()),
        str(isolated_home.resolve()),
        "/dev/null",
        "/dev/zero",
        "/dev/full",
        "/dev/urandom",
        "/dev/random",
        "/dev/tty",
        "/dev/pts",
    ]

    policy = {
        "empty_ro_dir": str(empty_ro_dir.resolve()),
        "overmount_dirs": overmounts,
        "ro_paths": sorted(set(ro_paths)),
        "rw_paths": sorted(set(rw_paths)),
    }
    return [
        str(unshare_bin),
        "--user",
        "--map-root-user",
        "--mount",
        "--pid",
        "--fork",
        "--mount-proc",
        sys.executable,
        str(Path(__file__).resolve()),
        "--exec",
        json.dumps(policy, separators=(",", ":")),
        "--",
        *cmd,
    ]


def _apply_mount_masks(empty_ro_dir: str, overmount_dirs: list[str]) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    src = empty_ro_dir.encode("utf-8")
    for target in overmount_dirs:
        tgt_path = Path(target)
        if not tgt_path.exists() or not tgt_path.is_dir():
            continue
        rc = libc.mount(src, target.encode("utf-8"), None, ctypes.c_ulong(_MS_BIND | _MS_REC), None)
        if rc != 0:
            err = ctypes.get_errno()
            raise SandboxError(f"mount --bind over {target!r} failed: errno={err}")


def _apply_landlock(ro_paths: list[str], rw_paths: list[str]) -> None:
    nr_create, nr_add, nr_restrict = _landlock_syscall_ids()
    libc = ctypes.CDLL(None, use_errno=True)

    # Irreversibly forbid ptrace/mem snooping & privilege elevation before loading ruleset
    if libc.prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        raise SandboxError(f"prctl(PR_SET_DUMPABLE, 0) failed: errno={ctypes.get_errno()}")
    if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise SandboxError(f"prctl(PR_SET_NO_NEW_PRIVS, 1) failed: errno={ctypes.get_errno()}")

    attr = _LandlockRulesetAttr(handled_access_fs=_HANDLED_FS_V1)
    rs_fd = libc.syscall(
        nr_create, ctypes.byref(attr), ctypes.c_size_t(ctypes.sizeof(attr)), ctypes.c_uint32(0)
    )
    if rs_fd < 0:
        raise SandboxError(f"landlock_create_ruleset failed: errno={ctypes.get_errno()}")

    try:
        def _add_path(raw_path: str, *, dir_rights: int, file_rights: int) -> None:
            p = Path(raw_path)
            if not p.exists():
                return
            rights = dir_rights if p.is_dir() else (file_rights & _FILE_ONLY_MASK)
            fd = os.open(raw_path, os.O_PATH | os.O_CLOEXEC)
            try:
                pba = _LandlockPathBeneathAttr(allowed_access=rights, parent_fd=fd)
                rc = libc.syscall(
                    nr_add,
                    ctypes.c_int(rs_fd),
                    ctypes.c_int(_LANDLOCK_RULE_PATH_BENEATH),
                    ctypes.byref(pba),
                    ctypes.c_uint32(0),
                )
                if rc != 0:
                    err = ctypes.get_errno()
                    raise SandboxError(f"landlock_add_rule({raw_path!r}) failed: errno={err}")
            finally:
                os.close(fd)

        for ro in ro_paths:
            _add_path(ro, dir_rights=_DIR_READ_EXEC, file_rights=_FILE_READ_EXEC)
        for rw in rw_paths:
            _add_path(rw, dir_rights=_DIR_RW, file_rights=_FILE_RW)

        rc = libc.syscall(nr_restrict, ctypes.c_int(rs_fd), ctypes.c_uint32(0))
        if rc != 0:
            raise SandboxError(f"landlock_restrict_self failed: errno={ctypes.get_errno()}")
    finally:
        os.close(rs_fd)


def _exec_main(argv: list[str]) -> int:
    if len(argv) < 4 or argv[0] != "--exec" or "--" not in argv:
        print("usage: sandbox.py --exec <policy_json> -- <cmd...>", file=sys.stderr)
        return 2
    sep = argv.index("--")
    policy = json.loads(argv[1])
    cmd = argv[sep + 1 :]
    if not cmd:
        print("missing sandboxed command", file=sys.stderr)
        return 2
    _apply_mount_masks(str(policy["empty_ro_dir"]), list(policy.get("overmount_dirs") or []))
    _apply_landlock(list(policy.get("ro_paths") or []), list(policy.get("rw_paths") or []))
    os.execvp(cmd[0], cmd)
    return 127


if __name__ == "__main__":
    raise SystemExit(_exec_main(sys.argv[1:]))
