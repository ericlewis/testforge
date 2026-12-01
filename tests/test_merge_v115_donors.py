"""Unit tests for the 3-donor v1.1.5 TIES-DSBM merge driver (`scripts/merge_v115_donors.py`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from merge_v115_donors import (  # noqa: E402
    DEFAULT_3DONOR_GRID,
    MergeRecipe,
    resolve_donor_weights,
    run_merge_grid,
)
from testforge.training.dsbm_tournament import (  # noqa: E402
    _load_safetensors_np_pure,
    _save_safetensors_np_pure,
)


def _write_mock_bundle(dst: Path, enc_bias: float, head_bias: float) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "config.json").write_text('{"model_type": "ultrabert"}', encoding="utf-8")
    (dst / "decision_config.json").write_text('{"cal_a": [0, 0, 0], "cal_b": [0, 0, 0]}', encoding="utf-8")
    enc = {
        "embed_tokens.weight": np.full((8, 4), 1.0 + enc_bias, dtype=np.float32),
        "layers.2.attn.weight": np.full((4, 4), 2.0 + enc_bias, dtype=np.float32),
        "layers.10.attn.weight": np.full((4, 4), 3.0 + enc_bias, dtype=np.float32),
        "layers.18.mlp.weight": np.full((4, 4), 4.0 + enc_bias, dtype=np.float32),
    }
    head = {
        "proj.weight": np.full((4, 4), 0.5 + head_bias, dtype=np.float32),
    }
    _save_safetensors_np_pure(enc, dst / "model.safetensors", {k: "F32" for k in enc})
    _save_safetensors_np_pure(head, dst / "joint_head.safetensors", {k: "F32" for k in head})
    return dst


def test_default_grid_weights_valid() -> None:
    assert len(DEFAULT_3DONOR_GRID) == 8
    for rec in DEFAULT_3DONOR_GRID:
        tot = rec.w_h1 + rec.w_h2a + rec.w_h2b
        assert 0.5 <= tot <= 0.95
        assert 0.0 <= rec.lo_alpha <= 0.5
        assert 0.5 <= rec.trim_density <= 1.0
        assert 0.0 <= rec.w_r5_enc <= 0.25


def test_resolve_donor_weights_partial_and_full(tmp_path: Path) -> None:
    rec = DEFAULT_3DONOR_GRID[0]
    p1, p2, p3 = tmp_path / "h1", tmp_path / "h2a", tmp_path / "h2b"
    full = resolve_donor_weights(rec, {"h1": p1, "h2a": p2, "h2b": p3})
    assert len(full) == 3
    assert abs(sum(w for _, w in full) - (rec.w_h1 + rec.w_h2a + rec.w_h2b)) < 1e-5

    partial = resolve_donor_weights(rec, {"h1": p1, "h2a": p2, "h2b": None})
    assert len(partial) == 2
    assert 0.5 <= sum(w for _, w in partial) <= 0.76


def test_3donor_ties_dsbm_layer_split_invariants(tmp_path: Path) -> None:
    anchor = _write_mock_bundle(tmp_path / "anchor", enc_bias=0.0, head_bias=0.0)
    h1 = _write_mock_bundle(tmp_path / "h1", enc_bias=1.0, head_bias=1.0)
    h2a = _write_mock_bundle(tmp_path / "h2a", enc_bias=2.0, head_bias=2.0)
    h2b = _write_mock_bundle(tmp_path / "h2b", enc_bias=3.0, head_bias=3.0)

    rec = MergeRecipe(
        name="test_split_s6",
        w_h1=0.30,
        w_h2a=0.25,
        w_h2b=0.25,
        split_layer=6,
        lo_alpha=0.0,
        trim_density=1.0,
        sign_consensus=True,
        head_anchor_weight=0.50,
    )
    out_root = tmp_path / "merged"
    manifest = run_merge_grid(
        anchor,
        {"h1": h1, "h2a": h2a, "h2b": h2b},
        out_root,
        recipes=(rec,),
    )
    assert (out_root / "merge_manifest.json").is_file()
    assert len(manifest["candidates"]) == 1

    cand_dir = Path(manifest["candidates"][0]["out_dir"])
    merged_enc, _ = _load_safetensors_np_pure(cand_dir / "model.safetensors")
    merged_head, _ = _load_safetensors_np_pure(cand_dir / "joint_head.safetensors")

    # Lower layers (< 6) + embeddings must match anchor bit-exactly when lo_alpha=0.0
    assert np.allclose(merged_enc["embed_tokens.weight"], 1.0)
    assert np.allclose(merged_enc["layers.2.attn.weight"], 2.0)

    # Upper layers (>= 6) must reflect positive consensus task vector: 0.30*1 + 0.25*2 + 0.25*3 = 1.55
    assert np.allclose(merged_enc["layers.10.attn.weight"], 3.0 + 1.55, atol=1e-4)
    assert np.allclose(merged_enc["layers.18.mlp.weight"], 4.0 + 1.55, atol=1e-4)

    # Head uses separate head_anchor_weight=0.50 -> donor sum rescaled from 0.80 -> 0.50 (factor 0.625)
    expected_head = 0.5 + 1.55 * (0.50 / 0.80)
    assert np.allclose(merged_head["proj.weight"], expected_head, atol=1e-4)


def test_r5_asymmetric_encoder_blend_tolerates_stride1_head(tmp_path: Path) -> None:
    """Verifies R5's stride-1 head ([3, 24]) never collides with v1.1.4's stride-2 head ([3, 12])."""
    anchor = _write_mock_bundle(tmp_path / "anchor", enc_bias=0.0, head_bias=0.0)
    h1 = _write_mock_bundle(tmp_path / "h1", enc_bias=0.0, head_bias=0.0)
    r5 = _write_mock_bundle(tmp_path / "r5", enc_bias=10.0, head_bias=99.0)
    # Overwrite R5's joint_head with mismatched stride-1 shape [3, 24]
    r5_head_mismatched = {"scalar_mix.layer_logits": np.ones((3, 24), dtype=np.float32)}
    _save_safetensors_np_pure(r5_head_mismatched, r5 / "joint_head.safetensors", {"scalar_mix.layer_logits": "F32"})

    rec = MergeRecipe(
        name="test_asymcb_r5_10",
        w_h1=0.50,
        w_h2a=0.0,
        w_h2b=0.0,
        split_layer=6,
        w_r5_enc=0.10,
    )
    out_root = tmp_path / "merged_r5"
    manifest = run_merge_grid(anchor, {"h1": h1, "h2a": None, "h2b": None, "r5": r5}, out_root, recipes=(rec,))
    cand_dir = Path(manifest["candidates"][0]["out_dir"])

    enc, _ = _load_safetensors_np_pure(cand_dir / "model.safetensors")
    head, _ = _load_safetensors_np_pure(cand_dir / "joint_head.safetensors")

    # 10% R5 encoder (+10.0 delta) => +1.0 shift on all encoder tensors; head untouched from anchor (0.5)!
    assert np.allclose(enc["layers.10.attn.weight"], 3.0 + 1.0, atol=1e-4)
    assert np.allclose(enc["layers.2.attn.weight"], 2.0 + 1.0, atol=1e-4)
    assert np.allclose(head["proj.weight"], 0.5, atol=1e-5)
    assert "scalar_mix.layer_logits" not in head


def test_dry_run_writes_nothing(tmp_path: Path) -> None:
    out_root = tmp_path / "dry_out"
    manifest = run_merge_grid(
        tmp_path / "anc",
        {"h1": tmp_path / "h1", "h2a": None, "h2b": None},
        out_root,
        recipes=DEFAULT_3DONOR_GRID[:2],
        dry_run=True,
    )
    assert manifest["dry_run"] is True
    assert not out_root.exists()
    assert json.loads(json.dumps(manifest))["candidates"][0]["name"] == DEFAULT_3DONOR_GRID[0].name
