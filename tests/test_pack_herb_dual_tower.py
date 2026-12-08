from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from scripts.pack_herb_dual_tower import (
    main as pack_main,
    pack_herb_dual_tower,
    read_safetensors_meta,
    verify_dual_tower_bundle,
)


def _write_raw_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    cursor = 0
    chunks: list[bytes] = []
    for name in sorted(tensors):
        dtype, shape, payload = tensors[name]
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [cursor, cursor + len(payload)],
        }
        chunks.append(payload)
        cursor += len(payload)
    hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr) % 8)) % 8
    hdr_padded = hdr + b" " * pad
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_padded)))
        fh.write(hdr_padded)
        for ch in chunks:
            fh.write(ch)


def _make_synthetic_sources(root: Path) -> tuple[Path, Path, Path, Path]:
    text_dir = root / "herb_150m"
    eg2_dir = root / "arm_2g"
    eg2_bb_dir = eg2_dir / "backbone"
    eg2_tok_dir = root / "eg2_tok"
    text_dir.mkdir(parents=True)
    eg2_bb_dir.mkdir(parents=True)
    eg2_tok_dir.mkdir(parents=True)

    (text_dir / "config.json").write_text(json.dumps({"model_type": "ultrabert", "hidden_size": 16}), encoding="utf-8")
    (text_dir / "joint_head_config.json").write_text(json.dumps({"kind": "hybrid_sab", "hidden_size": 16}), encoding="utf-8")
    (text_dir / "decision_config.json").write_text(json.dumps({"cal_a": [0.1, 0.2, 0.3], "cal_b": [0.0, 0.0, 0.0]}), encoding="utf-8")
    (text_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0", "model": {"type": "WordLevel"}}), encoding="utf-8")
    (text_dir / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<bos>"}), encoding="utf-8")
    (text_dir / "adapters").mkdir()
    (text_dir / "adapters" / "router_lora.safetensors").write_bytes(b"stub-router-lora")

    _write_raw_safetensors(
        text_dir / "model.safetensors",
        {
            "embed_tokens.weight": ("BF16", [4, 2], b"\x01\x02" * 8),
            "layers.0.self_attn.q_proj.weight": ("BF16", [2, 2], b"\x03\x04" * 4),
        },
    )
    _write_raw_safetensors(
        text_dir / "joint_head.safetensors",
        {
            "q_proj.weight": ("F32", [2, 2], b"\x11\x12\x13\x14" * 4),
            "lin_readout.weight": ("F32", [1, 2], b"\x21\x22\x23\x24" * 2),
        },
    )

    (eg2_dir / "herb_eg2_config.json").write_text(
        json.dumps(
            {
                "model_type": "herb_embeddinggemma2",
                "vision_cal_a": [0.5, 0.5, 0.5],
                "vision_cal_b": [0.0, 0.0, 0.0],
            }
        ),
        encoding="utf-8",
    )
    override_cfg = root / "herb_eg2_config.modality_aware.json"
    override_cfg.write_text(
        json.dumps(
            {
                "model_type": "herb_embeddinggemma2",
                "cal_a": [0.5, 0.39, 1.34],
                "cal_b": [-0.02, 0.0, 0.0],
                "vision_cal_a": [0.0, 0.0, 0.0],
                "vision_cal_b": [0.0, 0.0, 0.0],
                "audio_cal_a": [0.0, 0.0, 0.0],
                "audio_cal_b": [0.0, 0.0, 0.0],
                "omni_cal_a": [0.0, 0.0, 0.0],
                "omni_cal_b": [0.0, 0.0, 0.0],
            }
        ),
        encoding="utf-8",
    )
    (eg2_bb_dir / "config.json").write_text(
        json.dumps({"model_type": "gemma4", "text_config": {"hidden_size": 16}}),
        encoding="utf-8",
    )
    _write_raw_safetensors(
        eg2_bb_dir / "model.safetensors",
        {
            "language_model.embed_tokens.weight": ("BF16", [4, 2], b"\xaa\xbb" * 8),
            "vision_tower.patch.weight": ("BF16", [2, 2], b"\xcc\xdd" * 4),
            "audio_tower.conv.weight": ("F32", [2, 1], b"\x00\x00\x80\x3f" * 2),
        },
    )
    _write_raw_safetensors(
        eg2_dir / "herb_eg2_heads.safetensors",
        {
            "head.q_proj.weight": ("F32", [2, 2], b"\x05\x06\x07\x08" * 4),
            "box_head.ctx_proj.1.weight": ("F32", [2, 2], b"\x09\x0a\x0b\x0c" * 4),
            "logit_scale": ("F32", [1], b"\x00\x00\x40\x40"),
        },
    )
    (eg2_tok_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0", "model": {"type": "BPE"}}), encoding="utf-8")
    (eg2_tok_dir / "tokenizer_config.json").write_text(json.dumps({"pad_token": "<pad>"}), encoding="utf-8")
    return text_dir, eg2_dir, override_cfg, eg2_tok_dir


def test_pack_and_verify_herb_dual_tower_synthetic(tmp_path: Path) -> None:
    text_dir, eg2_dir, override_cfg, eg2_tok_dir = _make_synthetic_sources(tmp_path)
    out_dir = tmp_path / "dual_out"

    rc = pack_main(
        [
            "--text-dir",
            str(text_dir),
            "--eg2-dir",
            str(eg2_dir),
            "--eg2-config-override",
            str(override_cfg),
            "--eg2-tokenizer-dir",
            str(eg2_tok_dir),
            "--output-dir",
            str(out_dir),
            "--verify",
        ]
    )
    assert rc == 0

    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["model_type"] == "herb_dual_tower"
    assert cfg["eg2_config"]["vision_cal_a"] == [0.0, 0.0, 0.0]
    assert cfg["provenance"]["eg2_cal_regime"] == "text_cal_keep_mm_unscaled"
    assert (out_dir / "eg2_tokenizer.json").is_file()
    assert (out_dir / "adapters" / "router_lora.safetensors").read_bytes() == b"stub-router-lora"

    _, hdr = read_safetensors_meta(out_dir / "model.safetensors")
    keys = sorted(k for k in hdr if k != "__metadata__")
    assert keys == [
        "eg2_tower.backbone.audio_tower.conv.weight",
        "eg2_tower.backbone.language_model.embed_tokens.weight",
        "eg2_tower.backbone.vision_tower.patch.weight",
        "eg2_tower.box_head.ctx_proj.1.weight",
        "eg2_tower.head.q_proj.weight",
        "eg2_tower.logit_scale",
        "text_tower.backbone.embed_tokens.weight",
        "text_tower.backbone.layers.0.self_attn.q_proj.weight",
        "text_tower.head.lin_readout.weight",
        "text_tower.head.q_proj.weight",
    ]

    # Tampering one byte inside model.safetensors fails verify_dual_tower_bundle.
    raw = bytearray((out_dir / "model.safetensors").read_bytes())
    raw[-1] ^= 0xFF
    (out_dir / "model.safetensors").write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="Byte payload mismatch"):
        verify_dual_tower_bundle(
            output_dir=out_dir,
            text_dir=text_dir,
            eg2_dir=eg2_dir,
            eg2_config_override=override_cfg,
        )


def test_pack_is_deterministic_byte_identical(tmp_path: Path) -> None:
    text_dir, eg2_dir, override_cfg, eg2_tok_dir = _make_synthetic_sources(tmp_path)
    out_a = tmp_path / "dual_a"
    out_b = tmp_path / "dual_b"
    pack_herb_dual_tower(
        text_dir=text_dir,
        eg2_dir=eg2_dir,
        output_dir=out_a,
        eg2_config_override=override_cfg,
        eg2_tokenizer_dir=eg2_tok_dir,
    )
    pack_herb_dual_tower(
        text_dir=text_dir,
        eg2_dir=eg2_dir,
        output_dir=out_b,
        eg2_config_override=override_cfg,
        eg2_tokenizer_dir=eg2_tok_dir,
    )
    assert (out_a / "model.safetensors").read_bytes() == (out_b / "model.safetensors").read_bytes()
    assert (out_a / "SHA256SUMS.txt").read_text(encoding="utf-8") == (out_b / "SHA256SUMS.txt").read_text(encoding="utf-8")
