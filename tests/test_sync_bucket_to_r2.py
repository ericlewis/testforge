"""Tests for scripts/sync_bucket_to_r2.py."""

from __future__ import annotations

from pathlib import Path

from sync_bucket_to_r2 import (
    RemoteObject,
    compute_sync_diff,
    load_r2_config,
    parse_hf_bucket_list,
    sync_hf_to_r2,
)


def test_parse_hf_bucket_list_filters_headers_and_dirs() -> None:
    sample = """
        2504  2026-11-24 20:35:52  .gitattributes
     3108362  2026-11-29 20:47:05  ablation_20261129/herb150m_flywheel/accepted_jev_slices.jsonl
           0  2026-11-29 20:47:05  empty_dir/
    """
    parsed = parse_hf_bucket_list(sample)
    assert parsed == [
        RemoteObject(key=".gitattributes", size=2504),
        RemoteObject(
            key="ablation_20261129/herb150m_flywheel/accepted_jev_slices.jsonl",
            size=3108362,
        ),
    ]


def test_compute_sync_diff_skips_exact_matches_and_applies_filters() -> None:
    src = [
        RemoteObject(key="perf/a.json", size=100),
        RemoteObject(key="perf/b.json", size=200),
        RemoteObject(key="ops/_write_probe.txt", size=6),
        RemoteObject(key="stage1/data.parquet", size=999),
    ]
    existing = {"perf/a.json": 100, "perf/b.json": 150}

    to_up, skipped = compute_sync_diff(src, existing)
    assert [o.key for o in skipped] == ["perf/a.json"]
    assert [o.key for o in to_up] == ["perf/b.json", "stage1/data.parquet"]

    to_up_pref, skipped_pref = compute_sync_diff(src, existing, prefix="perf/")
    assert [o.key for o in skipped_pref] == ["perf/a.json"]
    assert [o.key for o in to_up_pref] == ["perf/b.json"]


def test_load_r2_config_from_env_file(tmp_path: Path) -> None:
    env_p = tmp_path / "r2.env"
    env_p.write_text(
        "R2_ACCOUNT_ID=acct123\n"
        "R2_BUCKET=testforge-artifacts\n"
        "R2_ACCESS_KEY_ID=kid\n"
        "R2_SECRET_ACCESS_KEY=sec\n",
        encoding="utf-8",
    )
    cfg = load_r2_config(env_p, env={})
    assert cfg.bucket == "testforge-artifacts"
    assert cfg.endpoint_url == "https://acct123.r2.cloudflarestorage.com"
    assert cfg.access_key_id == "kid"
    assert cfg.secret_access_key == "sec"


def test_sync_hf_to_r2_cleans_stage_and_is_idempotent(tmp_path: Path) -> None:
    class FakePaginator:
        def __init__(self, store: dict[str, bytes]) -> None:
            self._store = store

        def paginate(self, **kwargs):
            pref = kwargs.get("Prefix", "")
            items = [
                {"Key": k, "Size": len(v)}
                for k, v in self._store.items()
                if not pref or k.startswith(pref)
            ]
            return [{"Contents": items}]

    class FakeS3:
        def __init__(self) -> None:
            self.store: dict[str, bytes] = {}

        def get_paginator(self, name: str) -> FakePaginator:
            assert name == "list_objects_v2"
            return FakePaginator(self.store)

    fake_s3 = FakeS3()
    src = [
        RemoteObject(key="perf/one.json", size=5),
        RemoteObject(key="perf/two.json", size=6),
    ]
    stage_dir = tmp_path / "stage"

    def fake_dl(_bin: str, _b: str, key: str, dst: Path) -> None:
        dst.write_bytes(b"hello" if key.endswith("one.json") else b"world!")

    def fake_ul(client: FakeS3, _bucket: str, src_path: Path, key: str, _tcfg) -> None:
        client.store[key] = src_path.read_bytes()

    cfg = load_r2_config(
        None,
        env={
            "R2_ACCOUNT_ID": "acct",
            "R2_BUCKET": "testforge-artifacts",
            "R2_ACCESS_KEY_ID": "k",
            "R2_SECRET_ACCESS_KEY": "s",
        },
    )

    res1 = sync_hf_to_r2(
        cfg=cfg,
        tmp_dir=stage_dir,
        workers=2,
        s3_client=fake_s3,
        list_hf_fn=lambda _b, _id: src,
        download_hf_fn=fake_dl,
        upload_r2_fn=fake_ul,
    )
    assert res1["status"] == "ok"
    assert res1["uploaded"] == 2
    assert res1["error_count"] == 0
    assert list(stage_dir.iterdir()) == []

    # Second run skips everything
    res2 = sync_hf_to_r2(
        cfg=cfg,
        tmp_dir=stage_dir,
        workers=2,
        s3_client=fake_s3,
        list_hf_fn=lambda _b, _id: src,
        download_hf_fn=fake_dl,
        upload_r2_fn=fake_ul,
    )
    assert res2["skipped_exact"] == 2
    assert res2["to_upload"] == 0
    assert res2["uploaded"] == 0
