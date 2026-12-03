import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import ops_board  # noqa: E402


def test_resolve_ops_dir_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "custom_ops"
    monkeypatch.setenv("TESTFORGE_OPS_DIR", str(target))
    assert ops_board.resolve_ops_dir() == target


def test_claim_update_and_release_lifecycle(tmp_path: Path) -> None:
    claim = ops_board.claim_node(tmp_path, "bunny", owner="eval-worker", note="Phase B check", thread="f682d898")
    assert claim["node"] == "bunny"
    assert claim["owner"] == "eval-worker"
    assert claim["thread"] == "f682d898"
    claim_file = tmp_path / "claims" / "bunny.json"
    assert claim_file.is_file()
    loaded = json.loads(claim_file.read_text(encoding="utf-8"))
    assert loaded["note"] == "Phase B check"

    updated = ops_board.claim_node(tmp_path, "bunny", owner="eval-worker", note="Done eval", thread="f682d898")
    assert updated["note"] == "Done eval"

    assert ops_board.release_node(tmp_path, "bunny") is True
    assert not claim_file.exists()
    assert ops_board.release_node(tmp_path, "bunny") is False


@pytest.mark.parametrize("bad_node", ["bolt", "bolt-1", "codex-bolt", "BOLT"])
def test_bolt_nodes_are_strictly_rejected(tmp_path: Path, bad_node: str) -> None:
    with pytest.raises(ValueError, match="forbidden"):
        ops_board.claim_node(tmp_path, bad_node, owner="oops")
    with pytest.raises(ValueError, match="forbidden"):
        ops_board.release_node(tmp_path, bad_node)


def test_post_inbox_and_render(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TESTFORGE_OPS_DIR", str(tmp_path))
    monkeypatch.delenv("ANTIGRAVITY_LS_ADDRESS", raising=False)

    ops_board.claim_node(tmp_path, "vast_63106434", owner="vision", note="Herb-240M-VL", thread="bc6eb8c9")
    ops_board.post_message(tmp_path, "ops-hq", "First broadcast", recipient="all", thread="1b5e4bcb")
    ops_board.post_message(tmp_path, "vision", "GPU 0-7 busy", recipient="ops-hq", thread="bc6eb8c9")
    ops_board.post_message(tmp_path, "reranker", "Phase B active", recipient="all", thread="f682d898")

    all_recent = ops_board.read_inbox(tmp_path, limit=2)
    assert len(all_recent) == 2
    assert all_recent[-1]["from"] == "reranker"

    directed = ops_board.read_inbox(tmp_path, limit=10, recipient="ops-hq")
    assert len(directed) == 1
    assert directed[0]["msg"] == "GPU 0-7 busy"

    board_path = ops_board.render_board(tmp_path)
    text = board_path.read_text(encoding="utf-8")
    assert "## Active Node Claims" in text
    assert "`vast_63106434`" in text
    assert "Herb-240M-VL" in text
    assert "## Recent Messages (last 20)" in text
    assert "Phase B active" in text

    assert ops_board.main(["claim", "bolt-1", "--owner", "x"]) == 2


import json as _json
import multiprocessing as _mp
import threading as _threading
from datetime import datetime as _datetime, timedelta as _timedelta, timezone as _timezone
from typing import Any as _Any

from testforge.ops.leases import (
    HubLeaseClient,
    HubLeaseServer,
    HubLeaseStore,
    LeaseConflictError,
    LeaseOwnershipError,
    LeasePartitionError,
    StaleLeaseError,
)


def _mp_claim_worker(
    db_path_str: str,
    nodes: list[str],
    owner: str,
    host: str,
    barrier: _Any,
    result_queue: _Any,
) -> None:
    store = HubLeaseStore(Path(db_path_str))
    barrier.wait(timeout=10.0)
    try:
        grant = store.claim_group(nodes, owner=owner, host=host, note=f"mp-race:{owner}")
        result_queue.put(("ok", owner, grant.lease_id, list(grant.nodes), grant.fence_token))
    except LeaseConflictError as exc:
        result_queue.put(("conflict", owner, str(exc)))


def test_resolve_ops_dir_fails_closed_when_bucket_unmounted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.delenv("TESTFORGE_OPS_DIR", raising=False)
    monkeypatch.delenv("TESTFORGE_OPS_ALLOW_UNMOUNTED", raising=False)
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    monkeypatch.setattr("os.path.ismount", lambda _p: False)

    with pytest.raises(LeasePartitionError):
        ops_board.resolve_ops_dir()

    assert ops_board.main(["status"]) == 2
    assert ops_board.main(["claim", "bunny", "--owner", "eval"]) == 2
    assert not (fake_home / ".local" / "share" / "testforge" / "ops").exists()
    assert not (fake_home / "bucket" / "ops").exists()

    monkeypatch.setenv("TESTFORGE_OPS_ALLOW_UNMOUNTED", "1")
    fallback = ops_board.resolve_ops_dir()
    assert fallback == fake_home / ".local" / "share" / "testforge" / "ops"


def test_rejects_sqlite_db_inside_bucket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home = tmp_path / "home"
    (fake_home / "bucket" / "ops").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: fake_home)

    with pytest.raises(ValueError, match="bucket"):
        HubLeaseStore(fake_home / "bucket" / "ops" / "fleet.sqlite")

    with pytest.raises(ValueError, match="bucket"):
        HubLeaseStore(tmp_path / "mnt" / "bucket" / "lease.sqlite")


def test_atomic_group_claim_prevents_partial_claims_and_releases_cleanly(tmp_path: Path) -> None:
    db_path = tmp_path / "leases.sqlite"
    ops_dir = tmp_path / "ops"
    store = HubLeaseStore(db_path)

    grant = ops_board.claim_group(
        ops_dir,
        ["banana", "bliss", "buttercup"],
        owner="train-1",
        note="8-spark stage1",
        thread="her30",
        host="banana",
        lease_db=db_path,
    )
    assert grant["nodes"] == ["banana", "bliss", "buttercup"]

    with pytest.raises(LeaseConflictError, match="partial claims prevented"):
        ops_board.claim_group(
            ops_dir,
            ["bubbles", "bliss"],
            owner="train-2",
            note="overlapping contender",
            host="bubbles",
            lease_db=db_path,
        )

    with pytest.raises(ValueError, match="forbidden"):
        store.claim_group(["bubbles", "bolt-1"], owner="bad")

    active_nodes = {r["node"] for r in store.list_active_leases()}
    assert active_nodes == {"banana", "bliss", "buttercup"}
    assert "bubbles" not in active_nodes

    released = ops_board.release_group(
        ops_dir,
        ["banana", "bliss", "buttercup"],
        owner="train-1",
        lease_id=grant["lease_id"],
        fence_token=grant["fence_token"],
        lease_db=db_path,
    )
    assert released == ["banana", "bliss", "buttercup"]
    assert store.list_active_leases() == []


def test_owner_only_renew_release_stale_fence_and_ttl_expiry(tmp_path: Path) -> None:
    db_path = tmp_path / "leases.sqlite"
    store = HubLeaseStore(db_path)
    t0 = _datetime(2026, 12, 3, 2, 0, 0, tzinfo=_timezone.utc)

    grant1 = store.claim_group(["bunny"], owner="alice", host="banana", ttl_seconds=30, now=t0)
    assert grant1.fence_token == 1

    with pytest.raises(LeaseOwnershipError):
        store.renew(["bunny"], owner="bob", lease_id=grant1.lease_id, fence_token=grant1.fence_token, now=t0)

    with pytest.raises(LeaseOwnershipError):
        store.release(["bunny"], owner="bob", lease_id=grant1.lease_id, now=t0)

    with pytest.raises(StaleLeaseError):
        store.renew(["bunny"], owner="alice", lease_id=grant1.lease_id, fence_token=grant1.fence_token + 9, now=t0)

    renewed = store.renew(
        ["bunny"],
        owner="alice",
        lease_id=grant1.lease_id,
        fence_token=grant1.fence_token,
        ttl_seconds=20,
        now=t0 + _timedelta(seconds=5),
    )
    assert renewed["ok"] is True

    t_expired = t0 + _timedelta(seconds=26)
    with pytest.raises(StaleLeaseError):
        store.validate_fence("bunny", owner="alice", lease_id=grant1.lease_id, fence_token=grant1.fence_token, now=t_expired)

    with pytest.raises(StaleLeaseError):
        store.renew(["bunny"], owner="alice", lease_id=grant1.lease_id, fence_token=grant1.fence_token, now=t_expired)

    grant2 = store.claim_group(["bunny"], owner="bob", host="bunny", ttl_seconds=60, now=t_expired)
    assert grant2.fence_token > grant1.fence_token

    with pytest.raises(LeaseOwnershipError):
        store.validate_fence("bunny", owner="alice", lease_id=grant1.lease_id, fence_token=grant1.fence_token, now=t_expired)


def test_multiprocess_overlapping_group_contention_single_winner(tmp_path: Path) -> None:
    db_path = tmp_path / "mp_leases.sqlite"
    store = HubLeaseStore(db_path)

    ctx = _mp.get_context("spawn")
    barrier = ctx.Barrier(4)
    q = ctx.Queue()
    candidates = [
        (["banana", "bliss"], "worker-banana", "banana"),
        (["bliss", "bubbles"], "worker-bubbles", "bubbles"),
        (["bliss", "bunny"], "worker-bunny", "bunny"),
        (["bliss", "buttercup"], "worker-buttercup", "buttercup"),
    ]
    procs = [
        ctx.Process(
            target=_mp_claim_worker,
            args=(str(db_path), nodes, owner, host, barrier, q),
        )
        for nodes, owner, host in candidates
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=15.0)
        assert p.exitcode == 0

    results = [q.get(timeout=2.0) for _ in procs]
    winners = [r for r in results if r[0] == "ok"]
    conflicts = [r for r in results if r[0] == "conflict"]

    assert len(winners) == 1
    assert len(conflicts) == 3

    _, win_owner, win_lease_id, win_nodes, win_fence = winners[0]
    active = store.list_active_leases()
    assert [row["node"] for row in active] == sorted(win_nodes)
    assert all(row["owner"] == win_owner and row["lease_id"] == win_lease_id for row in active)
    assert all(int(row["fence_token"]) == win_fence for row in active)


def test_two_host_http_lease_contention_and_partition_fail_closed(tmp_path: Path) -> None:
    db_path = tmp_path / "http_leases.sqlite"
    store = HubLeaseStore(db_path)
    srv = HubLeaseServer(store, auth_token="hub-secret", host="127.0.0.1", port=0)
    url = srv.start()
    try:
        unauth = HubLeaseClient(url, auth_token="wrong-secret")
        with pytest.raises(ValueError, match="Unauthorized"):
            unauth.claim_group(["banana"], owner="rogue", host="rogue")

        client_a = HubLeaseClient(url, auth_token="hub-secret")
        client_b = HubLeaseClient(url, auth_token="hub-secret")
        barrier = _threading.Barrier(2)
        outcomes: list[tuple[str, Any]] = []
        lock = _threading.Lock()

        def _race(client: HubLeaseClient, nodes: list[str], owner: str, host: str) -> None:
            barrier.wait(timeout=5.0)
            try:
                grant = client.claim_group(nodes, owner=owner, host=host, note=f"host:{host}")
                with lock:
                    outcomes.append(("win", grant))
            except LeaseConflictError as exc:
                with lock:
                    outcomes.append(("conflict", exc))

        t1 = _threading.Thread(target=_race, args=(client_a, ["bliss", "banana"], "host-a", "banana"))
        t2 = _threading.Thread(target=_race, args=(client_b, ["bliss", "buttercup"], "host-b", "buttercup"))
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)

        wins = [x[1] for x in outcomes if x[0] == "win"]
        conflicts = [x[1] for x in outcomes if x[0] == "conflict"]
        assert len(wins) == 1
        assert len(conflicts) == 1

        winner = wins[0]
        winner_client = client_a if winner.owner == "host-a" else client_b
        loser_client = client_b if winner.owner == "host-a" else client_a

        validated = winner_client.validate_fence(
            winner.nodes[0],
            owner=winner.owner,
            lease_id=winner.lease_id,
            fence_token=winner.fence_token,
        )
        assert validated["owner"] == winner.owner

        with pytest.raises(LeaseOwnershipError):
            loser_client.release(list(winner.nodes), owner="attacker", lease_id=winner.lease_id)

        renewed = winner_client.renew(
            list(winner.nodes),
            owner=winner.owner,
            lease_id=winner.lease_id,
            fence_token=winner.fence_token,
            note="extended",
        )
        assert renewed["ok"] is True
    finally:
        srv.stop()

    with pytest.raises(LeasePartitionError):
        client_a.claim_group(["bunny"], owner="host-a", host="banana")
    with pytest.raises(LeasePartitionError):
        client_b.validate_fence("bliss", owner="host-b", lease_id="x", fence_token=1)


def test_cli_claim_group_renew_validate_release_roundtrip(tmp_path: Path, capsys: _Any) -> None:
    ops_dir = tmp_path / "ops"
    db_path = tmp_path / "cli_leases.sqlite"

    rc = ops_board.main(
        [
            "--ops-dir",
            str(ops_dir),
            "--lease-db",
            str(db_path),
            "claim-group",
            "banana",
            "bunny",
            "--owner",
            "ops-lead",
            "--note",
            "nccl-stage0",
        ]
    )
    assert rc == 0
    claim_out = _json.loads(capsys.readouterr().out)
    lease_id = claim_out["lease_id"]
    fence_token = claim_out["fence_token"]

    assert (
        ops_board.main(
            [
                "--ops-dir",
                str(ops_dir),
                "--lease-db",
                str(db_path),
                "claim",
                "banana",
                "--owner",
                "contender",
            ]
        )
        == 2
    )
    capsys.readouterr()

    assert (
        ops_board.main(
            [
                "--ops-dir",
                str(ops_dir),
                "--lease-db",
                str(db_path),
                "validate",
                "banana",
                "--owner",
                "ops-lead",
                "--lease-id",
                lease_id,
                "--fence-token",
                str(fence_token),
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        ops_board.main(
            [
                "--ops-dir",
                str(ops_dir),
                "--lease-db",
                str(db_path),
                "renew",
                "banana",
                "bunny",
                "--owner",
                "ops-lead",
                "--lease-id",
                lease_id,
                "--fence-token",
                str(fence_token),
                "--note",
                "nccl-active",
            ]
        )
        == 0
    )
    capsys.readouterr()

    board_md = (ops_dir / "BOARD.md").read_text(encoding="utf-8")
    assert "Read-Only Snapshot" in board_md
    assert "banana" in board_md and "bunny" in board_md

    assert (
        ops_board.main(
            [
                "--ops-dir",
                str(ops_dir),
                "--lease-db",
                str(db_path),
                "release",
                "banana",
                "bunny",
                "--owner",
                "attacker",
                "--lease-id",
                lease_id,
            ]
        )
        == 2
    )
    capsys.readouterr()

    assert (
        ops_board.main(
            [
                "--ops-dir",
                str(ops_dir),
                "--lease-db",
                str(db_path),
                "release",
                "banana",
                "bunny",
                "--owner",
                "ops-lead",
                "--lease-id",
                lease_id,
                "--fence-token",
                str(fence_token),
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        ops_board.main(
            [
                "--ops-dir",
                str(ops_dir),
                "--lease-db",
                str(db_path),
                "leases",
            ]
        )
        == 0
    )
    leases_out = _json.loads(capsys.readouterr().out)
    assert leases_out == {"ok": True, "leases": []}
