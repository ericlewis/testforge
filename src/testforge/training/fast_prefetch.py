"""Async bounded batch prefetch queue & `/dev/shm` + NVMe `fast_cache/*.tar.zst` hydrator (HER-30 Stage 1B)."""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import io
import json
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import tarfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Generic, Iterable, Iterator, Literal, TypeVar

try:
    import zstandard as _zstd  # type: ignore[import-not-found]
except ImportError:
    _zstd = None

T = TypeVar("T")
R = TypeVar("R")

DEFAULT_SHM_FAST_CACHE = Path("/dev/shm/herb_fast_cache")
DEFAULT_NVME_FAST_CACHE = Path.home() / ".cache" / "testforge" / "fast_cache"
_EMPTY_SENTINEL = object()


class FastCacheError(RuntimeError):
    """Base error for fast-cache verification and extraction failures."""


class CacheChecksumError(FastCacheError):
    """Raised when an archive SHA-256 digest fails verification."""


class CacheExtractionError(FastCacheError):
    """Raised when extracting `.tar.zst` encounters traversal or corruption."""


class InsufficientCacheSpaceError(FastCacheError):
    """Raised when neither `/dev/shm` nor NVMe fallback has required headroom."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _identity_transform(item: Any) -> Any:
    return item


class BoundedPrefetchQueue(Generic[T, R]):
    """Deterministic FIFO bounded-backpressure async prefetch iterator.

    Eliminates inline synchronous PIL/soundfile/tokenization stalls by computing up to
    `prefetch_size` transformed batches ahead of the consumer while strictly bounding
    in-flight memory and propagating worker exceptions cleanly on consumer access.
    """

    def __init__(
        self,
        items: Iterable[T],
        transform_fn: Callable[[T], R] | None = None,
        *,
        prefetch_size: int = 8,
        max_workers: int = 4,
        executor_type: Literal["thread", "process"] = "thread",
        on_ready_hook: Callable[[R], R] | None = None,
    ) -> None:
        if prefetch_size < 1:
            raise ValueError(f"prefetch_size must be >= 1, got {prefetch_size}")
        if max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}")
        if executor_type not in ("thread", "process"):
            raise ValueError(f"Unsupported executor_type: {executor_type!r}")

        self._iter: Iterator[T] = iter(items)
        self._transform_fn: Callable[[Any], Any] = transform_fn if transform_fn is not None else _identity_transform
        self._on_ready_hook = on_ready_hook
        self.prefetch_size = int(prefetch_size)
        self.max_workers = int(max_workers)
        self.executor_type = executor_type

        self._pending: collections.deque[concurrent.futures.Future[R]] = collections.deque()
        self._exhausted = False
        self._closed = False
        self._submitted_count = 0
        self._yielded_count = 0
        self._peak_in_flight = 0

        if executor_type == "process":
            ctx = multiprocessing.get_context("spawn")
            self._executor: concurrent.futures.Executor = concurrent.futures.ProcessPoolExecutor(
                max_workers=self.max_workers,
                mp_context=ctx,
            )
        else:
            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=self.max_workers,
                thread_name_prefix="testforge-prefetch",
            )

        self._fill_window()

    @property
    def in_flight_count(self) -> int:
        return len(self._pending)

    @property
    def peak_in_flight(self) -> int:
        return self._peak_in_flight

    @property
    def submitted_count(self) -> int:
        return self._submitted_count

    @property
    def yielded_count(self) -> int:
        return self._yielded_count

    def _fill_window(self) -> None:
        while not self._closed and not self._exhausted and len(self._pending) < self.prefetch_size:
            try:
                raw_item = next(self._iter)
            except StopIteration:
                self._exhausted = True
                break
            fut = self._executor.submit(self._transform_fn, raw_item)
            self._pending.append(fut)
            self._submitted_count += 1
            if len(self._pending) > self._peak_in_flight:
                self._peak_in_flight = len(self._pending)

    def __iter__(self) -> Iterator[R]:
        return self

    def __next__(self) -> R:
        if self._closed:
            raise StopIteration
        if not self._pending:
            self._fill_window()
        if not self._pending:
            self.close()
            raise StopIteration

        fut = self._pending.popleft()
        try:
            result = fut.result()
        except Exception:
            self.close()
            raise
        if self._on_ready_hook is not None:
            result = self._on_ready_hook(result)
        self._yielded_count += 1
        # Immediately refill window up to prefetch_size to overlap next CPU transforms with GPU compute
        self._fill_window()
        return result

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        while self._pending:
            fut = self._pending.popleft()
            fut.cancel()
        self._executor.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> BoundedPrefetchQueue[T, R]:
        return self

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.close()


@dataclass(frozen=True)
class FastCacheEntry:
    name: str
    source: str
    sha256: str
    size_bytes: int = 0
    target_subdir: str = ""

    def receipt_name(self) -> str:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", self.name).strip("._-") or "archive"
        return f"{safe}.json"


@dataclass(frozen=True)
class CacheResolution:
    target_root: Path
    storage_tier: str
    free_bytes: int


def sha256_file(path: Path, *, chunk_bytes: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_fast_cache_manifest(manifest_path: Path) -> list[FastCacheEntry]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        items = list(raw.get("archives") or raw.get("entries") or [])
    else:
        raise FastCacheError(f"Unsupported manifest JSON shape in {manifest_path}")

    entries: list[FastCacheEntry] = []
    for item in items:
        if not isinstance(item, dict):
            raise FastCacheError(f"Invalid manifest entry in {manifest_path}: {item!r}")
        name = str(item.get("name") or Path(str(item.get("source") or "")).name).strip()
        source = str(item.get("source") or item.get("url") or "").strip()
        sha = str(item.get("sha256") or "").strip().lower()
        if not name or not source or not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise FastCacheError(f"Manifest entry requires valid name, source, and 64-hex sha256: {item!r}")
        entries.append(
            FastCacheEntry(
                name=name,
                source=source,
                sha256=sha,
                size_bytes=max(0, int(item.get("size_bytes") or 0)),
                target_subdir=str(item.get("target_subdir") or "").strip("/"),
            )
        )
    return entries


def _check_dir_free_bytes(candidate: Path) -> int | None:
    try:
        probe = candidate
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        if not probe.exists():
            return None
        candidate.mkdir(parents=True, exist_ok=True)
        if not os.access(candidate, os.W_OK | os.X_OK):
            return None
        usage = shutil.disk_usage(candidate)
        return int(usage.free)
    except OSError:
        return None


def resolve_fast_cache_root(
    *,
    preferred_root: Path = DEFAULT_SHM_FAST_CACHE,
    fallback_root: Path = DEFAULT_NVME_FAST_CACHE,
    required_bytes: int = 0,
    min_headroom_bytes: int = 64 * 1024 * 1024,
) -> CacheResolution:
    """Prefer `/dev/shm` when headroom suffices; cleanly fall back to NVMe disk otherwise."""
    needed = max(0, int(required_bytes)) + max(0, int(min_headroom_bytes))
    shm_free = _check_dir_free_bytes(preferred_root)
    if shm_free is not None and shm_free >= needed:
        tier = "shm" if str(preferred_root).startswith("/dev/shm") else "preferred"
        return CacheResolution(target_root=preferred_root, storage_tier=tier, free_bytes=shm_free)

    nvme_free = _check_dir_free_bytes(fallback_root)
    if nvme_free is not None and nvme_free >= needed:
        return CacheResolution(target_root=fallback_root, storage_tier="nvme_fallback", free_bytes=nvme_free)

    raise InsufficientCacheSpaceError(
        f"Neither preferred_root={preferred_root} (free={shm_free}) nor fallback_root={fallback_root} "
        f"(free={nvme_free}) satisfies required {needed} bytes."
    )


def _validate_tar_member(member: tarfile.TarInfo, extract_dir: Path) -> None:
    if member.name.startswith("/") or member.name.startswith("\\"):
        raise CacheExtractionError(f"Refusing absolute tar path: {member.name!r}")
    parts = Path(member.name).parts
    if ".." in parts:
        raise CacheExtractionError(f"Refusing path traversal in tar member: {member.name!r}")
    if member.issym() or member.islnk():
        link_parts = Path(member.linkname).parts
        if member.linkname.startswith("/") or ".." in link_parts:
            raise CacheExtractionError(f"Refusing unsafe link target in tar: {member.name!r} -> {member.linkname!r}")
    if not (member.isdir() or member.isreg() or member.issym() or member.islnk()):
        raise CacheExtractionError(f"Refusing unsupported special tar member: {member.name!r}")
    dest = (extract_dir / member.name).resolve()
    root_res = extract_dir.resolve()
    if dest != root_res and root_res not in dest.parents:
        raise CacheExtractionError(f"Tar member escapes extract directory: {member.name!r}")


def safe_extract_tar_zst(archive_path: Path, extract_dir: Path) -> list[str]:
    """Safely stream-decompress `.tar.zst` and extract validated members into `extract_dir`."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []

    zstd_bin = shutil.which("zstd")
    if zstd_bin:
        proc = subprocess.Popen(
            [zstd_bin, "-dc", str(archive_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None and proc.stderr is not None
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|*") as tf:
                for member in tf:
                    _validate_tar_member(member, extract_dir)
                    tf.extract(member, path=extract_dir, set_attrs=False)
                    if member.isreg():
                        extracted.append(member.name)
            rc = proc.wait(timeout=30)
            err = proc.stderr.read().decode("utf-8", errors="replace").strip()
            if rc != 0:
                raise CacheExtractionError(f"zstd decompression failed (rc={rc}): {err}")
            return extracted
        except Exception:
            proc.kill()
            proc.wait(timeout=5)
            raise

    if _zstd is not None:
        dctx = _zstd.ZstdDecompressor()
        with archive_path.open("rb") as raw_f:
            with dctx.stream_reader(raw_f) as reader:
                with tarfile.open(fileobj=reader, mode="r|*") as tf:
                    for member in tf:
                        _validate_tar_member(member, extract_dir)
                        tf.extract(member, path=extract_dir, set_attrs=False)
                        if member.isreg():
                            extracted.append(member.name)
        return extracted

    raise CacheExtractionError("Neither `zstd` CLI nor Python `zstandard` module is available to decompress .tar.zst")


def _default_fetch_archive(source: str, dest: Path) -> None:
    if source.startswith("hf://"):
        hf_bin = shutil.which("hf") or "/venv/main/bin/hf"
        proc = subprocess.run(
            [hf_bin, "buckets", "cp", source, str(dest)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise FastCacheError(f"hf buckets cp failed for {source}: {(proc.stderr or proc.stdout).strip()}")
        return
    src_path = Path(source).expanduser()
    if not src_path.is_file():
        raise FastCacheError(f"Archive source does not exist: {src_path}")
    shutil.copy2(src_path, dest)


def hydrate_fast_cache(
    entries: list[FastCacheEntry] | Path,
    *,
    preferred_root: Path = DEFAULT_SHM_FAST_CACHE,
    fallback_root: Path = DEFAULT_NVME_FAST_CACHE,
    min_headroom_bytes: int = 64 * 1024 * 1024,
    dry_run: bool = False,
    force: bool = False,
    fetcher: Callable[[str, Path], None] = _default_fetch_archive,
) -> dict[str, Any]:
    """Hydrate `fast_cache/*.tar.zst` archives into `/dev/shm` (with NVMe fallback) and SHA-256 receipts."""
    parsed_entries = load_fast_cache_manifest(entries) if isinstance(entries, Path) else list(entries)
    total_archive_bytes = sum(e.size_bytes for e in parsed_entries)
    # Estimate ~2.5x extracted headroom for compressed packs unless size_bytes==0
    estimated_needed = int(total_archive_bytes * 2.5)
    resolution = resolve_fast_cache_root(
        preferred_root=preferred_root,
        fallback_root=fallback_root,
        required_bytes=estimated_needed,
        min_headroom_bytes=min_headroom_bytes,
    )

    receipts_dir = resolution.target_root / ".receipts"
    staging_dir = resolution.target_root / ".staging"
    if not dry_run:
        receipts_dir.mkdir(parents=True, exist_ok=True)
        staging_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for entry in parsed_entries:
        if ".." in Path(entry.target_subdir).parts or entry.target_subdir.startswith("/"):
            raise FastCacheError(f"Invalid target_subdir: {entry.target_subdir!r}")
        extract_dir = resolution.target_root / entry.target_subdir if entry.target_subdir else resolution.target_root
        receipt_path = receipts_dir / entry.receipt_name()

        existing_receipt: dict[str, Any] | None = None
        if receipt_path.is_file():
            try:
                existing_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            except Exception:
                existing_receipt = None

        up_to_date = bool(
            not force
            and existing_receipt is not None
            and existing_receipt.get("sha256") == entry.sha256
            and existing_receipt.get("target_subdir") == entry.target_subdir
            and extract_dir.exists()
        )

        if up_to_date:
            results.append(
                {
                    "name": entry.name,
                    "status": "dry_run_up_to_date" if dry_run else "skipped_up_to_date",
                    "sha256": entry.sha256,
                    "extract_dir": str(extract_dir),
                    "receipt_path": str(receipt_path),
                }
            )
            continue

        if dry_run:
            local_verified: bool | None = None
            if not entry.source.startswith("hf://"):
                local_src = Path(entry.source).expanduser()
                if local_src.is_file():
                    actual_sha = sha256_file(local_src)
                    if actual_sha != entry.sha256:
                        raise CacheChecksumError(
                            f"Dry-run SHA-256 mismatch for {entry.name}: expected {entry.sha256}, got {actual_sha}"
                        )
                    local_verified = True
                else:
                    raise FastCacheError(f"Dry-run missing local archive source: {local_src}")
            results.append(
                {
                    "name": entry.name,
                    "status": "dry_run_would_hydrate",
                    "sha256": entry.sha256,
                    "local_sha256_verified": local_verified,
                    "extract_dir": str(extract_dir),
                    "receipt_path": str(receipt_path),
                }
            )
            continue

        staged_file = staging_dir / f".{entry.name}.{os.getpid()}.tmp"
        try:
            fetcher(entry.source, staged_file)
            actual_sha = sha256_file(staged_file)
            if actual_sha != entry.sha256:
                raise CacheChecksumError(
                    f"SHA-256 mismatch for {entry.name}: expected {entry.sha256}, got {actual_sha}"
                )
            extracted_files = safe_extract_tar_zst(staged_file, extract_dir)
        finally:
            staged_file.unlink(missing_ok=True)

        receipt_payload = {
            "name": entry.name,
            "source": entry.source,
            "sha256": actual_sha,
            "size_bytes": entry.size_bytes,
            "target_subdir": entry.target_subdir,
            "extract_dir": str(extract_dir),
            "storage_tier": resolution.storage_tier,
            "file_count": len(extracted_files),
            "hydrated_at": _utc_now_iso(),
        }
        tmp_rcpt = receipt_path.with_name(f".{receipt_path.name}.{os.getpid()}.tmp")
        tmp_rcpt.write_text(json.dumps(receipt_payload, indent=2) + "\n", encoding="utf-8")
        tmp_rcpt.replace(receipt_path)
        results.append(
            {
                "name": entry.name,
                "status": "hydrated",
                "sha256": actual_sha,
                "file_count": len(extracted_files),
                "extract_dir": str(extract_dir),
                "receipt_path": str(receipt_path),
            }
        )

    return {
        "ok": True,
        "dry_run": bool(dry_run),
        "target_root": str(resolution.target_root),
        "storage_tier": resolution.storage_tier,
        "free_bytes": resolution.free_bytes,
        "archives": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify & hydrate fast_cache .tar.zst archives into /dev/shm or NVMe")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to fast_cache manifest JSON")
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_SHM_FAST_CACHE)
    parser.add_argument("--fallback-dir", type=Path, default=DEFAULT_NVME_FAST_CACHE)
    parser.add_argument("--min-headroom-mb", type=int, default=64)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    try:
        report = hydrate_fast_cache(
            args.manifest,
            preferred_root=args.target_dir,
            fallback_root=args.fallback_dir,
            min_headroom_bytes=max(0, args.min_headroom_mb) * 1024 * 1024,
            dry_run=bool(args.dry_run),
            force=bool(args.force),
        )
    except FastCacheError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2), file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
