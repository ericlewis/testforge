"""Unit tests for `build_audio_decision_pack.py` (disjointness, firewall, AV/WAV integrity)."""

from __future__ import annotations

from collections import Counter
import json
import sys
from pathlib import Path

from PIL import Image
import pyarrow.parquet as pq

_REPO = Path(__file__).resolve().parent.parent
for _p in (str(_REPO / "src"), str(_REPO / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_audio_decision_pack import build_audio_decision_packs  # noqa: E402


def _write_dummy_firewall(path: Path) -> None:
    fw = {
        "schema_version": "eval_firewall_v1",
        "text_hashes": ["0" * 64],
        "case_ids": ["__dummy_sealed_case__"],
    }
    path.write_text(json.dumps(fw), encoding="utf-8")


def test_build_audio_decision_packs_disjoint_and_firewall_go(tmp_path: Path) -> None:
    fw_path = tmp_path / "eval_firewall_v1.json"
    _write_dummy_firewall(fw_path)
    train_dir = tmp_path / "train"
    eval_dir = tmp_path / "eval"

    summary = build_audio_decision_packs(
        train_out=train_dir,
        eval_out=eval_dir,
        firewall_path=fw_path,
        n_train_per_family=12,
        n_eval_per_family=8,
        seed=20261201,
    )
    assert summary["train_rows"] == 48
    assert summary["eval_rows"] == 32
    assert summary["audio_sha256_train_eval_overlap"] == 0
    assert summary["train_receipt"]["verdict"] == "GO"
    assert summary["eval_receipt"]["verdict"] == "GO"

    eval_tbl = pq.read_table(str(eval_dir / "eval_sealed.parquet")).to_pylist()
    assert len(eval_tbl) == 32
    for row in eval_tbl:
        assert (eval_dir / row["audio_path"]).is_file()
        if row["image_path"] is not None:
            assert (eval_dir / row["image_path"]).is_file()


def _assert_no_shortcuts(rows: list[dict], base_dir: Path) -> None:
    ac_choice = [r for r in rows if r["family"] == "acoustic_signal" and r["task_type"] == "choice"]
    ac_choice_counts = Counter(r["gold_key"] for r in ac_choice)
    assert set(ac_choice_counts) == {"silence", "low_tone", "mid_tone", "high_tone"}
    assert max(ac_choice_counts.values()) - min(ac_choice_counts.values()) <= 1

    ac_noul = [r for r in rows if r["family"] == "acoustic_signal" and r["task_type"] == "noul"]
    ac_noul_counts = Counter(r["gold_key"] for r in ac_noul)
    assert set(ac_noul_counts) == {"true", "false"}
    assert abs(ac_noul_counts["true"] - ac_noul_counts["false"]) <= 1

    pr_choice = [r for r in rows if r["family"] == "prosody_intent" and r["task_type"] == "choice"]
    pr_choice_counts = Counter(r["gold_key"] for r in pr_choice)
    assert set(pr_choice_counts) == {"rising_question", "falling_statement", "monotone", "urgent_alarm"}
    assert max(pr_choice_counts.values()) - min(pr_choice_counts.values()) <= 1

    pr_noul = [r for r in rows if r["family"] == "prosody_intent" and r["task_type"] == "noul"]
    by_q: dict[str, Counter[str]] = {}
    for r in pr_noul:
        by_q.setdefault(r["question"], Counter())[r["gold_key"]] += 1
    assert len(by_q) == 2
    for q_counts in by_q.values():
        assert set(q_counts) == {"true", "false"}
        assert abs(q_counts["true"] - q_counts["false"]) <= 1

    av_noul = [r for r in rows if r["family"] == "av_congruence" and r["task_type"] == "noul"]
    av_counts = Counter(r["gold_key"] for r in av_noul)
    assert set(av_counts) == {"true", "false"}
    assert abs(av_counts["true"] - av_counts["false"]) <= 1

    # Verify visual marker counts and colors are independent of gold_key
    vis_by_label: dict[str, Counter[str]] = {"true": Counter(), "false": Counter()}
    colors_by_label: dict[str, set[tuple[int, int, int]]] = {"true": set(), "false": set()}
    for r in av_noul:
        # infonce_caption: "Image with {n_vis} visual markers paired with {n_aud} audio tone bursts."
        n_vis_tok = r["infonce_caption"].split()[2]
        vis_by_label[r["gold_key"]][n_vis_tok] += 1
        with Image.open(base_dir / r["image_path"]) as im:
            bg = im.getpixel((0, 0))
            px_iter = im.get_flattened_data() if hasattr(im, "get_flattened_data") else im.getdata()
            fg = {px for px in px_iter if px != bg}
            colors_by_label[r["gold_key"]].update(fg)
    for k in ("2", "3", "4", "5"):
        assert abs(vis_by_label["true"][k] - vis_by_label["false"][k]) <= 1
    assert len(colors_by_label["true"] & colors_by_label["false"]) >= 2


def test_audio_decision_packs_anti_shortcut_balance(tmp_path: Path) -> None:
    fw_path = tmp_path / "eval_firewall_v1.json"
    _write_dummy_firewall(fw_path)
    train_dir = tmp_path / "train"
    eval_dir = tmp_path / "eval"

    build_audio_decision_packs(
        train_out=train_dir,
        eval_out=eval_dir,
        firewall_path=fw_path,
        n_train_per_family=64,
        n_eval_per_family=60,
        seed=20261201,
    )
    train_rows = pq.read_table(str(train_dir / "train.parquet")).to_pylist()
    eval_rows = pq.read_table(str(eval_dir / "eval_sealed.parquet")).to_pylist()
    _assert_no_shortcuts(train_rows, train_dir)
    _assert_no_shortcuts(eval_rows, eval_dir)
