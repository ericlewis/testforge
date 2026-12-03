"""Unit tests for testforge.training.fast_prefetch (HER-30 Stage 1B async prefetch & /dev/shm cache hydrator)."""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
import threading
import time
from pathlib import Path

import pytest

from testforge.training.fast_prefetch import (
    BoundedPrefetchQueue,
    CacheChecksumError,
    CacheExtractionError,
    FastCacheEntry,
    InsufficientCacheSpaceError,
    hydrate_fast_cache,
    main as fast_prefetch_main,
    resolve_fast_cache_root,
    sha256_file,
)


def _double_and_tag(x: int) -> dict[str, int]:
    return {"id": x, "val": x * x + 3}


def test_prefetch_queue_matches_sync_order_across_threads_and_processes() -> None:
    items = list(range(30))
    sync_out = [{"id": i, "val": i * i + 3} for i in items]

    def variable_sleep_transform(i: int) -> dict[str, int]:
        # Make even items slower than odd items to prove FIFO order never scrambles
        time.sleep(0.008 if i % 2 == 0 else 0.001)
        return {"id": i, "val": i * i + 3}

    with BoundedPrefetchQueue(items, variable_sleep_transform, prefetch_size=4, max_workers=4, executor_type="thread") as q:
        async_thread_out = list(q)
    assert async_thread_out == sync_out
    assert q.yielded_count == 30
    assert q.peak_in_flight <= 4

    with BoundedPrefetchQueue(items[:12], _double_and_tag, prefetch_size=3, max_workers=2, executor_type="process") as pq:
        async_proc_out = list(pq)
    assert async_proc_out == sync_out[:12]


def test_prefetch_queue_enforces_bounded_memory_backpressure() -> None:
    started_indices: list[int] = []
    lock = threading.Lock()
    release_gate = threading.Event()

    def slow_transform(i: int) -> int:
        with lock:
            started_indices.append(i)
        if i >= 5:
            release_gate.wait(timeout=2.0)
        return i * 10

    q = BoundedPrefetchQueue(range(50), slow_transform, prefetch_size=3, max_workers=3, executor_type="thread")
    try:
        # Wait briefly so background pool runs up to prefetch_size window ONLY
        time.sleep(0.05)
        with lock:
            # At most prefetch_size (3) items may be admitted while consumer has not yielded anything!
            assert len(started_indices) <= 3
        assert q.peak_in_flight <= 3
        assert next(q) == 0
        assert next(q) == 10
        release_gate.set()
        rest = list(q)
        assert rest == [i * 10 for i in range(2, 50)]
        assert q.peak_in_flight <= 3
    finally:
        release_gate.set()
        q.close()


def test_prefetch_queue_teardown_and_exception_propagation() -> None:
    before_threads = threading.active_count()

    class BoomError(RuntimeError):
        pass

    started = []

    def fail_at_five(i: int) -> int:
        started.append(i)
        if i == 5:
            raise BoomError("corrupt sample at 5")
        time.sleep(0.01)
        return i

    with pytest.raises(BoomError, match="corrupt sample at 5"):
        with BoundedPrefetchQueue(range(40), fail_at_five, prefetch_size=4, max_workers=2) as q:
            seen = []
            for item in q:
                seen.append(item)
            assert len(seen) < 40

    # Window bounded -> never touched items far past failure index
    assert max(started) <= 10
    # Threads shut down cleanly without leaking workers
    time.sleep(0.05)
    assert threading.active_count() <= before_threads + 1


def _build_tar_zst(archive_path: Path, files: dict[str, bytes]) -> str:
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        for rel, content in files.items():
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(content)
            tf.addfile(ti, io.BytesIO(content))
    proc = subprocess.run(
        ["zstd", "-q", "-o", str(archive_path), "-"],
        input=tar_buf.getvalue(),
        capture_output=True,
        check=True,
    )
    assert proc.returncode == 0
    return sha256_file(archive_path)


def test_fast_cache_dry_run_hydrate_skip_receipt_and_checksum_rejection(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src_dir = tmp_path / "bucket_fast_cache"
    src_dir.mkdir()
    archive_path = src_dir / "wave4_pack.tar.zst"
    digest = _build_tar_zst(
        archive_path,
        {
            "shards/part-000.txt": b"hello-shard-0\n",
            "shards/part-001.txt": b"hello-shard-1\n",
        },
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": 1,
                "archives": [
                    {
                        "name": "wave4_pack.tar.zst",
                        "source": str(archive_path),
                        "sha256": digest,
                        "size_bytes": archive_path.stat().st_size,
                        "target_subdir": "data_packs/wave4",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    preferred_shm = tmp_path / "mock_shm"
    fallback_nvme = tmp_path / "mock_nvme"

    # 1. --dry-run via CLI verifies SHA-256 without extracting files or writing receipts
    rc = fast_prefetch_main(
        [
            "--manifest",
            str(manifest_path),
            "--target-dir",
            str(preferred_shm),
            "--fallback-dir",
            str(fallback_nvme),
            "--min-headroom-mb",
            "1",
            "--dry-run",
        ]
    )
    assert rc == 0
    dry_report = json.loads(capsys.readouterr().out)
    assert dry_report["dry_run"] is True
    assert dry_report["archives"][0]["status"] == "dry_run_would_hydrate"
    assert dry_report["archives"][0]["local_sha256_verified"] is True
    assert not (preferred_shm / "data_packs" / "wave4" / "shards" / "part-000.txt").exists()

    # 2. Live hydration writes files + SHA-256 receipt
    hyd = hydrate_fast_cache(
        manifest_path,
        preferred_root=preferred_shm,
        fallback_root=fallback_nvme,
        min_headroom_bytes=1024,
    )
    assert hyd["ok"] is True
    assert hyd["archives"][0]["status"] == "hydrated"
    assert (preferred_shm / "data_packs" / "wave4" / "shards" / "part-000.txt").read_bytes() == b"hello-shard-0\n"

    # 3. Second call skips redundant extraction when local receipt SHA-256 matches
    hyd2 = hydrate_fast_cache(
        manifest_path,
        preferred_root=preferred_shm,
        fallback_root=fallback_nvme,
        min_headroom_bytes=1024,
    )
    assert hyd2["archives"][0]["status"] == "skipped_up_to_date"

    # 4. Dry-run after hydration reports dry_run_up_to_date
    dry2 = hydrate_fast_cache(
        manifest_path,
        preferred_root=preferred_shm,
        fallback_root=fallback_nvme,
        min_headroom_bytes=1024,
        dry_run=True,
    )
    assert dry2["archives"][0]["status"] == "dry_run_up_to_date"

    # 5. Tampered checksum fails closed with CacheChecksumError
    bad_entry = FastCacheEntry(
        name="bad.tar.zst",
        source=str(archive_path),
        sha256="0" * 64,
        size_bytes=archive_path.stat().st_size,
        target_subdir="data_packs/bad",
    )
    with pytest.raises(CacheChecksumError, match="SHA-256 mismatch"):
        hydrate_fast_cache(
            [bad_entry],
            preferred_root=preferred_shm,
            fallback_root=fallback_nvme,
            min_headroom_bytes=1024,
        )
    assert not (preferred_shm / "data_packs" / "bad").exists()


def test_fast_cache_nvme_fallback_and_tar_traversal_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    preferred_shm = tmp_path / "small_shm"
    fallback_nvme = tmp_path / "big_nvme"
    preferred_shm.mkdir()
    fallback_nvme.mkdir()

    from types import SimpleNamespace

    def fake_disk_usage(p: Path) -> SimpleNamespace:
        if "small_shm" in str(p):
            return SimpleNamespace(total=1000, used=900, free=100)  # Insufficient headroom
        return SimpleNamespace(total=10_000_000_000, used=1_000_000_000, free=9_000_000_000)

    monkeypatch.setattr("shutil.disk_usage", fake_disk_usage)
    res = resolve_fast_cache_root(
        preferred_root=preferred_shm,
        fallback_root=fallback_nvme,
        required_bytes=10_000,
        min_headroom_bytes=100_000,
    )
    assert res.storage_tier == "nvme_fallback"
    assert res.target_root == fallback_nvme

    with pytest.raises(InsufficientCacheSpaceError):
        resolve_fast_cache_root(
            preferred_root=preferred_shm,
            fallback_root=fallback_nvme,
            required_bytes=100_000_000_000,
            min_headroom_bytes=1024,
        )

    # Path traversal archive MUST fail closed before extracting outside root
    evil_archive = tmp_path / "evil.tar.zst"
    digest = _build_tar_zst(evil_archive, {"../escaped.txt": b"pwned"})
    evil_entry = FastCacheEntry(
        name="evil.tar.zst",
        source=str(evil_archive),
        sha256=digest,
        size_bytes=evil_archive.stat().st_size,
        target_subdir="safe_sub",
    )
    with pytest.raises(CacheExtractionError, match="traversal"):
        hydrate_fast_cache(
            [evil_entry],
            preferred_root=fallback_nvme,
            fallback_root=fallback_nvme,
            min_headroom_bytes=1024,
        )
    assert not (fallback_nvme / "escaped.txt").exists()
