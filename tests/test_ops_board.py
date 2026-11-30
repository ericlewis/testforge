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
