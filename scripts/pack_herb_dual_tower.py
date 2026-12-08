#!/usr/bin/env python3
"""Pack a unified single-piece Herb-150M + EG2 arm_2g_modulewise bundle (`herb_dual_tower`).

Outputs ONE self-contained directory containing:
  - `model.safetensors`: non-overlapping prefixed weights:
      * `text_tower.backbone.*` (from Herb-150M `model.safetensors`)
      * `text_tower.head.*` (from Herb-150M `joint_head.safetensors`)
      * `eg2_tower.backbone.*` (from EG2 `backbone/model.safetensors`)
      * `eg2_tower.head.*`, `eg2_tower.box_head.*`, `eg2_tower.logit_scale`, ...
        (from EG2 `herb_eg2_heads.safetensors`)
  - `config.json` (`"model_type": "herb_dual_tower"`, embedding `text_tower_config`,
    `joint_head_config`, `eg2_config`, `eg2_backbone_config`, and `provenance`)
  - `decision_config.json`, `tokenizer.json`, `tokenizer_config.json` (Herb-150M text tower)
  - `eg2_tokenizer.json` (+ optional `eg2_tokenizer_config.json`, `eg2_processor_config.json`)
  - `adapters/` (copied if present in `--text-dir`)
  - `SHA256SUMS.txt`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

_CHUNK_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class TensorSlice:
    src_path: Path
    src_key: str
    dst_key: str
    dtype: str
    shape: list[int]
    data_offset: int
    nbytes: int


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sha256_slice(fh: BinaryIO, offset: int, nbytes: int) -> str:
    fh.seek(offset)
    h = hashlib.sha256()
    rem = nbytes
    while rem > 0:
        chunk = fh.read(min(_CHUNK_BYTES, rem))
        if not chunk:
            raise EOFError(f"Unexpected EOF at offset={offset}, remaining={rem}")
        h.update(chunk)
        rem -= len(chunk)
    return h.hexdigest()


def read_safetensors_meta(path: Path) -> tuple[int, dict[str, Any]]:
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        raw_hdr = fh.read(header_len)
        if len(raw_hdr) != header_len:
            raise ValueError(f"Truncated safetensors header JSON in {path}")
    header = json.loads(raw_hdr.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header in {path}")
    return 8 + header_len, header


def _map_source_tensors(src_path: Path, map_fn: Any) -> list[TensorSlice]:
    data_base, header = read_safetensors_meta(src_path)
    out: list[TensorSlice] = []
    for key, info in header.items():
        if key == "__metadata__":
            continue
        start, end = info["data_offsets"]
        out.append(
            TensorSlice(
                src_path=src_path,
                src_key=key,
                dst_key=map_fn(key),
                dtype=str(info["dtype"]),
                shape=list(info["shape"]),
                data_offset=data_base + int(start),
                nbytes=int(end) - int(start),
            )
        )
    return out


def _map_text_backbone_key(key: str) -> str:
    return f"text_tower.backbone.{key}"


def _map_text_head_key(key: str) -> str:
    clean = key[len("head.") :] if key.startswith("head.") else key
    return f"text_tower.head.{clean}"


def _map_eg2_backbone_key(key: str) -> str:
    return f"eg2_tower.backbone.{key}"


def _map_eg2_head_key(key: str) -> str:
    if key == "logit_scale" or key.startswith(("head.", "box_head.", "span_head.")):
        return f"eg2_tower.{key}"
    return f"eg2_tower.head.{key}"


def _resolve_eg2_tokenizer_files(eg2_dir: Path, eg2_tokenizer_dir: Path | None) -> tuple[Path, Path | None, Path | None]:
    search_dirs: list[Path] = []
    if eg2_tokenizer_dir is not None:
        search_dirs.append(eg2_tokenizer_dir)
    search_dirs.extend([eg2_dir, eg2_dir / "backbone"])

    tok_path: Path | None = None
    tok_dir: Path | None = None
    for d in search_dirs:
        cand = d / "tokenizer.json"
        if cand.is_file():
            tok_path = cand
            tok_dir = d
            break
    if tok_path is None or tok_dir is None:
        searched = ", ".join(str(d / "tokenizer.json") for d in search_dirs)
        raise FileNotFoundError(f"Could not locate EG2 tokenizer.json (searched: {searched})")

    tok_cfg = tok_dir / "tokenizer_config.json"
    proc_cfg = tok_dir / "processor_config.json"
    return (
        tok_path,
        tok_cfg if tok_cfg.is_file() else None,
        proc_cfg if proc_cfg.is_file() else None,
    )


def _infer_cal_regime(eg2_cfg: dict[str, Any]) -> str:
    def _all_zero(v: Any) -> bool:
        return isinstance(v, list) and all(abs(float(x)) == 0.0 for x in v)

    v_zero = _all_zero(eg2_cfg.get("vision_cal_a", [0.0])) and _all_zero(eg2_cfg.get("vision_cal_b", [0.0]))
    a_zero = _all_zero(eg2_cfg.get("audio_cal_a", [0.0])) and _all_zero(eg2_cfg.get("audio_cal_b", [0.0]))
    o_zero = _all_zero(eg2_cfg.get("omni_cal_a", [0.0])) and _all_zero(eg2_cfg.get("omni_cal_b", [0.0]))
    if v_zero and a_zero and o_zero:
        return "text_cal_keep_mm_unscaled"
    return "modality_aware_cal"


def _copy_slice(src_fh: BinaryIO, src_offset: int, nbytes: int, dst_fh: BinaryIO) -> None:
    src_fh.seek(src_offset)
    rem = nbytes
    while rem > 0:
        chunk = src_fh.read(min(_CHUNK_BYTES, rem))
        if not chunk:
            raise EOFError(f"Unexpected EOF copying slice offset={src_offset}, rem={rem}")
        dst_fh.write(chunk)
        rem -= len(chunk)


def write_unified_safetensors(
    slices: list[TensorSlice],
    output_path: Path,
    metadata: dict[str, str],
) -> None:
    sorted_slices = sorted(slices, key=lambda s: s.dst_key)
    seen: set[str] = set()
    header: dict[str, Any] = {"__metadata__": dict(metadata)}
    cursor = 0
    for sl in sorted_slices:
        if sl.dst_key in seen:
            raise ValueError(f"Duplicate dual-tower safetensors key: {sl.dst_key}")
        seen.add(sl.dst_key)
        header[sl.dst_key] = {
            "dtype": sl.dtype,
            "shape": sl.shape,
            "data_offsets": [cursor, cursor + sl.nbytes],
        }
        cursor += sl.nbytes

    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_padded = hdr_bytes + (b" " * pad)

    open_files: dict[Path, BinaryIO] = {}
    tmp_path = output_path.with_suffix(".safetensors.tmp")
    try:
        with tmp_path.open("wb") as out_fh:
            out_fh.write(struct.pack("<Q", len(hdr_padded)))
            out_fh.write(hdr_padded)
            for sl in sorted_slices:
                src_fh = open_files.get(sl.src_path)
                if src_fh is None:
                    src_fh = sl.src_path.open("rb")
                    open_files[sl.src_path] = src_fh
                _copy_slice(src_fh, sl.data_offset, sl.nbytes, out_fh)
        tmp_path.replace(output_path)
    finally:
        for fh in open_files.values():
            fh.close()
        if tmp_path.exists():
            tmp_path.unlink()


def _collect_expected_slices(text_dir: Path, eg2_dir: Path) -> list[TensorSlice]:
    text_bb_path = text_dir / "model.safetensors"
    text_head_path = text_dir / "joint_head.safetensors"
    eg2_bb_path = eg2_dir / "backbone" / "model.safetensors"
    eg2_heads_path = eg2_dir / "herb_eg2_heads.safetensors"
    for p in (text_bb_path, text_head_path, eg2_bb_path, eg2_heads_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required source weights file: {p}")

    slices: list[TensorSlice] = []
    slices.extend(_map_source_tensors(text_bb_path, _map_text_backbone_key))
    slices.extend(_map_source_tensors(text_head_path, _map_text_head_key))
    slices.extend(_map_source_tensors(eg2_bb_path, _map_eg2_backbone_key))
    slices.extend(_map_source_tensors(eg2_heads_path, _map_eg2_head_key))
    return slices


def pack_herb_dual_tower(
    *,
    text_dir: Path,
    eg2_dir: Path,
    output_dir: Path,
    eg2_config_override: Path | None = None,
    eg2_tokenizer_dir: Path | None = None,
    parity_receipt: Path | None = None,
    eg2_cal_regime: str | None = None,
) -> dict[str, Any]:
    """Pack a single-piece `herb_dual_tower` directory from pinned Herb-150M + EG2 sources."""
    for fn in ("config.json", "joint_head_config.json", "tokenizer.json"):
        if not (text_dir / fn).is_file():
            raise FileNotFoundError(f"Missing required Herb-150M file {text_dir / fn}")

    eg2_cfg_path = eg2_config_override if eg2_config_override is not None else (eg2_dir / "herb_eg2_config.json")
    eg2_bb_cfg_path = eg2_dir / "backbone" / "config.json"
    for p in (eg2_cfg_path, eg2_bb_cfg_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required EG2 config file: {p}")

    eg2_tok_path, eg2_tok_cfg_path, eg2_proc_cfg_path = _resolve_eg2_tokenizer_files(eg2_dir, eg2_tokenizer_dir)

    text_cfg = json.loads((text_dir / "config.json").read_text(encoding="utf-8"))
    joint_head_cfg = json.loads((text_dir / "joint_head_config.json").read_text(encoding="utf-8"))
    eg2_cfg = json.loads(eg2_cfg_path.read_text(encoding="utf-8"))
    eg2_bb_cfg = json.loads(eg2_bb_cfg_path.read_text(encoding="utf-8"))

    cal_regime = eg2_cal_regime or _infer_cal_regime(eg2_cfg)
    provenance: dict[str, Any] = {
        "herb_150m_source_dir": str(text_dir),
        "herb_150m_model_sha256": sha256_file(text_dir / "model.safetensors"),
        "herb_150m_joint_head_sha256": sha256_file(text_dir / "joint_head.safetensors"),
        "arm_2g_source_dir": str(eg2_dir),
        "arm_2g_backbone_sha256": sha256_file(eg2_dir / "backbone" / "model.safetensors"),
        "arm_2g_heads_sha256": sha256_file(eg2_dir / "herb_eg2_heads.safetensors"),
        "eg2_cal_regime": cal_regime,
        "eg2_config_sha256": sha256_file(eg2_cfg_path),
        "eg2_tokenizer_sha256": sha256_file(eg2_tok_path),
    }
    if parity_receipt is not None and parity_receipt.is_file():
        provenance["eg2_parity_receipt_path"] = str(parity_receipt)
        provenance["eg2_parity_receipt_sha256"] = sha256_file(parity_receipt)

    output_dir.mkdir(parents=True, exist_ok=True)
    slices = _collect_expected_slices(text_dir, eg2_dir)
    merged_path = output_dir / "model.safetensors"
    write_unified_safetensors(
        slices,
        merged_path,
        metadata={
            "format": "pt",
            "model_type": "herb_dual_tower",
            "tensor_count": str(len(slices)),
            "eg2_cal_regime": cal_regime,
        },
    )

    dual_config = {
        "model_type": "herb_dual_tower",
        "architectures": ["HerbDualTowerForDecisions"],
        "text_tower_config": text_cfg,
        "joint_head_config": joint_head_cfg,
        "eg2_config": eg2_cfg,
        "eg2_backbone_config": eg2_bb_cfg,
        "provenance": provenance,
    }
    (output_dir / "config.json").write_text(json.dumps(dual_config, indent=2) + "\n", encoding="utf-8")

    shutil.copy2(text_dir / "tokenizer.json", output_dir / "tokenizer.json")
    for opt_fn in ("tokenizer_config.json", "decision_config.json"):
        src_opt = text_dir / opt_fn
        if src_opt.is_file():
            shutil.copy2(src_opt, output_dir / opt_fn)

    shutil.copy2(eg2_tok_path, output_dir / "eg2_tokenizer.json")
    if eg2_tok_cfg_path is not None:
        shutil.copy2(eg2_tok_cfg_path, output_dir / "eg2_tokenizer_config.json")
    if eg2_proc_cfg_path is not None:
        shutil.copy2(eg2_proc_cfg_path, output_dir / "eg2_processor_config.json")

    src_adapters = text_dir / "adapters"
    if src_adapters.is_dir():
        dst_adapters = output_dir / "adapters"
        if dst_adapters.exists():
            shutil.rmtree(dst_adapters)
        shutil.copytree(src_adapters, dst_adapters)

    sums_lines: list[str] = []
    for fpath in sorted(p for p in output_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"):
        rel = fpath.relative_to(output_dir).as_posix()
        sums_lines.append(f"{sha256_file(fpath)}  {rel}")
    (output_dir / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    return {
        "output_dir": str(output_dir),
        "model_safetensors_bytes": merged_path.stat().st_size,
        "tensor_count": len(slices),
        "provenance": provenance,
    }


def verify_dual_tower_bundle(
    *,
    output_dir: Path,
    text_dir: Path,
    eg2_dir: Path,
    eg2_config_override: Path | None = None,
) -> dict[str, Any]:
    """Verify tensor count, dtype, shape, and byte-for-byte SHA-256 parity against both sources."""
    merged_path = output_dir / "model.safetensors"
    cfg_path = output_dir / "config.json"
    sums_path = output_dir / "SHA256SUMS.txt"
    for req in (merged_path, cfg_path, sums_path, output_dir / "tokenizer.json", output_dir / "eg2_tokenizer.json"):
        if not req.is_file():
            raise FileNotFoundError(f"Missing packed dual-tower file: {req}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("model_type") != "herb_dual_tower":
        raise ValueError(f"Expected model_type='herb_dual_tower', got {cfg.get('model_type')!r}")
    if eg2_config_override is not None:
        expected_eg2 = json.loads(eg2_config_override.read_text(encoding="utf-8"))
        if cfg.get("eg2_config") != expected_eg2:
            raise ValueError("Packed eg2_config does not match --eg2-config-override")

    expected_slices = _collect_expected_slices(text_dir, eg2_dir)
    merged_base, merged_hdr = read_safetensors_meta(merged_path)
    merged_keys = [k for k in merged_hdr.keys() if k != "__metadata__"]
    if len(merged_keys) != len(expected_slices):
        raise ValueError(f"Tensor count mismatch: packed={len(merged_keys)} vs expected={len(expected_slices)}")

    open_src: dict[Path, BinaryIO] = {}
    verified_bytes = 0
    try:
        with merged_path.open("rb") as merged_fh:
            for sl in expected_slices:
                info = merged_hdr.get(sl.dst_key)
                if info is None:
                    raise KeyError(f"Missing tensor in packed model.safetensors: {sl.dst_key}")
                if str(info["dtype"]) != sl.dtype or list(info["shape"]) != sl.shape:
                    raise ValueError(
                        f"Metadata mismatch for {sl.dst_key}: "
                        f"packed=({info['dtype']}, {info['shape']}) vs src=({sl.dtype}, {sl.shape})"
                    )
                m_start, m_end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                if m_end - m_start != sl.nbytes:
                    raise ValueError(f"Byte length mismatch for {sl.dst_key}")

                src_fh = open_src.get(sl.src_path)
                if src_fh is None:
                    src_fh = sl.src_path.open("rb")
                    open_src[sl.src_path] = src_fh
                src_digest = _sha256_slice(src_fh, sl.data_offset, sl.nbytes)
                dst_digest = _sha256_slice(merged_fh, merged_base + m_start, sl.nbytes)
                if src_digest != dst_digest:
                    raise ValueError(f"Byte payload mismatch for tensor {sl.dst_key} (from {sl.src_key})")
                verified_bytes += sl.nbytes
    finally:
        for fh in open_src.values():
            fh.close()

    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hash, rel = line.split("  ", 1)
        actual_hash = sha256_file(output_dir / rel)
        if actual_hash != expected_hash:
            raise ValueError(f"SHA256SUMS mismatch for {rel}: {actual_hash} != {expected_hash}")

    return {
        "verified": True,
        "tensor_count": len(expected_slices),
        "verified_tensor_bytes": verified_bytes,
        "model_safetensors_bytes": merged_path.stat().st_size,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pack unified single-piece HerbDualTower artifact.")
    p.add_argument("--text-dir", type=Path, required=True, help="Herb-150M v1.1.4 model directory.")
    p.add_argument("--eg2-dir", type=Path, required=True, help="EG2 Omni bundle directory (arm_2g_modulewise).")
    p.add_argument("--output-dir", type=Path, required=True, help="Output single-piece directory.")
    p.add_argument("--eg2-config-override", type=Path, default=None, help="Optional herb_eg2_config.json override.")
    p.add_argument("--eg2-tokenizer-dir", type=Path, default=None, help="Directory holding EG2 tokenizer.json.")
    p.add_argument(
        "--parity-receipt",
        type=Path,
        default=Path("receipts/her16_eg2_cross_runtime_parity/parity_report.json"),
        help="Optional Step 2 parity receipt JSON to hash into provenance.",
    )
    p.add_argument("--eg2-cal-regime", type=str, default=None, help="Optional calibration regime tag.")
    p.add_argument("--verify", action="store_true", help="Verify packed artifact against sources after writing.")
    p.add_argument("--verify-only", action="store_true", help="Skip packing and verify existing --output-dir.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.verify_only:
        res = verify_dual_tower_bundle(
            output_dir=args.output_dir,
            text_dir=args.text_dir,
            eg2_dir=args.eg2_dir,
            eg2_config_override=args.eg2_config_override,
        )
        print(json.dumps(res, indent=2))
        return 0

    pack_res = pack_herb_dual_tower(
        text_dir=args.text_dir,
        eg2_dir=args.eg2_dir,
        output_dir=args.output_dir,
        eg2_config_override=args.eg2_config_override,
        eg2_tokenizer_dir=args.eg2_tokenizer_dir,
        parity_receipt=args.parity_receipt,
        eg2_cal_regime=args.eg2_cal_regime,
    )
    if args.verify:
        pack_res["verification"] = verify_dual_tower_bundle(
            output_dir=args.output_dir,
            text_dir=args.text_dir,
            eg2_dir=args.eg2_dir,
            eg2_config_override=args.eg2_config_override,
        )
    print(json.dumps(pack_res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
