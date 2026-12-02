#!/usr/bin/env python3
"""Offline zero-latency TaskLoRA merger matching `herb-serve` (`TaskLoRALinear`) mathematically.

Merges a domain-tuned `(lora_A, lora_B)` safetensors adapter directly into a base
`herb-150m` / `herb-380m` Hugging Face checkpoint directory using pure NumPy +
safetensors binary framing (no PyTorch or GPU required):

    W_merged = cast_dtype(W_base_f32 + (alpha / rank) * (lora_B_f32 @ lora_A_f32), base_dtype)

The exported directory is an air-gapped drop-in `HF_MODEL_DIR=/repository`
serving checkpoint with 0.00 ms adapter runtime overhead.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
from pathlib import Path
from typing import Any

import numpy as np


_COPY_SUFFIXES = (
    ".json",
    ".txt",
    ".model",
    ".tiktoken",
    ".py",
    ".md",
)

_SKIP_COPY_FILES = {
    "model.safetensors",
    "model.safetensors.index.json",
    "merge_receipt.json",
}


def _bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding = 0x7FFF + ((u32 >> 16) & 1)
    u16 = ((u32 + rounding) >> 16).astype("<u2")
    return u16.tobytes()


def _decode_tensor(raw: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    if dtype == "BF16":
        return _bf16_bytes_to_f32(raw, shape)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype == "F64":
        return np.frombuffer(raw, dtype="<f8").reshape(shape).astype(np.float32)
    raise ValueError(f"Unsupported safetensors float dtype {dtype!r}")


def _encode_tensor(arr: np.ndarray, dtype: str) -> bytes:
    if dtype == "BF16":
        return _f32_to_bf16_bytes(arr)
    if dtype == "F16":
        return np.ascontiguousarray(arr, dtype="<f2").tobytes()
    if dtype == "F32":
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()
    if dtype == "F64":
        return np.ascontiguousarray(arr, dtype="<f8").tobytes()
    raise ValueError(f"Unsupported output dtype {dtype!r}")


def read_safetensors(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Read raw tensor descriptors, bytes, and `__metadata__` from a `.safetensors` file."""
    blob = path.read_bytes()
    if len(blob) < 8:
        raise ValueError(f"Invalid safetensors file (too small): {path}")
    header_len = struct.unpack("<Q", blob[:8])[0]
    header_end = 8 + header_len
    header = json.loads(blob[8:header_end].decode("utf-8"))
    metadata = dict(header.pop("__metadata__", {}) or {})
    data_buf = memoryview(blob)[header_end:]

    tensors: dict[str, dict[str, Any]] = {}
    for name, info in header.items():
        start, end = info["data_offsets"]
        raw = bytes(data_buf[start:end])
        tensors[name] = {
            "dtype": info["dtype"],
            "shape": tuple(int(d) for d in info["shape"]),
            "raw": raw,
        }
    return tensors, metadata


def write_safetensors(
    path: Path,
    tensors: dict[str, dict[str, Any]],
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    """Write deterministic safetensors file from `{name: {dtype, shape, raw}}`."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    offset = 0
    chunks: list[bytes] = []
    for name in sorted(tensors.keys()):
        item = tensors[name]
        raw = bytes(item["raw"])
        end = offset + len(raw)
        header[name] = {
            "dtype": item["dtype"],
            "shape": list(item["shape"]),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    header_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for chunk in chunks:
            fh.write(chunk)


def _extract_lora_pairs(
    adapter_tensors: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    pairs: dict[str, dict[str, Any]] = {}
    for key, tensor in adapter_tensors.items():
        norm = key
        for prefix in ("base_model.model.", "model."):
            if norm.startswith(prefix):
                norm = norm[len(prefix) :]
        target: str | None = None
        side: str | None = None
        for suffix, label in (
            (".lora_A.default.weight", "A"),
            (".lora_A.weight", "A"),
            (".lora_A", "A"),
            (".lora_B.default.weight", "B"),
            (".lora_B.weight", "B"),
            (".lora_B", "B"),
        ):
            if norm.endswith(suffix):
                target = norm[: -len(suffix)]
                side = label
                break
        if target is None or side is None:
            continue
        pairs.setdefault(target, {})[side] = tensor

    incomplete = [k for k, v in pairs.items() if "A" not in v or "B" not in v]
    if incomplete:
        raise ValueError(f"Incomplete LoRA A/B pairs for targets: {incomplete}")
    return pairs


def _resolve_base_weight_key(base_tensors: dict[str, dict[str, Any]], target: str) -> str:
    candidates = [
        f"{target}.weight",
        target,
        f"backbone.{target}.weight",
        f"model.{target}.weight",
        f"{target.removeprefix('backbone.')}.weight" if target.startswith("backbone.") else "",
    ]
    for cand in candidates:
        if cand and cand in base_tensors:
            return cand
    raise KeyError(f"Could not match LoRA target {target!r} to any base weight tensor")


def merge_task_lora_checkpoint(
    *,
    base_dir: Path,
    adapter_path: Path,
    out_dir: Path,
    alpha: float | None = None,
    max_err_tol: float = 2e-2,
) -> dict[str, Any]:
    """Merge a TaskLoRA / DecisionLoRA safetensors adapter into a standalone checkpoint."""
    resolved_adapter_file = (
        adapter_path / "adapter_model.safetensors" if adapter_path.is_dir() else adapter_path
    )
    if not resolved_adapter_file.exists():
        raise FileNotFoundError(f"Adapter safetensors not found: {resolved_adapter_file}")

    cfg_path = (
        (adapter_path if adapter_path.is_dir() else adapter_path.parent) / "adapter_config.json"
    )
    adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

    adapter_tensors, adapter_meta = read_safetensors(resolved_adapter_file)
    pairs = _extract_lora_pairs(adapter_tensors)
    if not pairs:
        raise ValueError(f"No LoRA pairs found in {resolved_adapter_file}")

    index_file = base_dir / "model.safetensors.index.json"
    if index_file.exists():
        idx = json.loads(index_file.read_text(encoding="utf-8"))
        shard_files = sorted({base_dir / fname for fname in idx["weight_map"].values()})
    else:
        single = base_dir / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"Base checkpoint model.safetensors not found in {base_dir}")
        shard_files = [single]

    base_tensors: dict[str, dict[str, Any]] = {}
    base_meta: dict[str, str] = {}
    for shard in shard_files:
        tmap, smeta = read_safetensors(shard)
        base_tensors.update(tmap)
        base_meta.update(smeta)

    resolved_alpha = alpha
    if resolved_alpha is None:
        raw_alpha = adapter_cfg.get("lora_alpha") or adapter_meta.get("lora_alpha")
        if raw_alpha is not None:
            resolved_alpha = float(raw_alpha)

    rng = np.random.default_rng(0)
    merged_layers: list[dict[str, Any]] = []
    worst_abs_err = 0.0

    for target, ab in sorted(pairs.items()):
        weight_key = _resolve_base_weight_key(base_tensors, target)
        w_info = base_tensors[weight_key]
        base_dtype = w_info["dtype"]
        w_f32 = _decode_tensor(w_info["raw"], base_dtype, w_info["shape"])
        a_f32 = _decode_tensor(ab["A"]["raw"], ab["A"]["dtype"], ab["A"]["shape"])
        b_f32 = _decode_tensor(ab["B"]["raw"], ab["B"]["dtype"], ab["B"]["shape"])

        rank = int(a_f32.shape[0])
        if rank <= 0 or b_f32.shape[1] != rank:
            raise ValueError(f"Mismatched rank for {target}: A={a_f32.shape}, B={b_f32.shape}")
        if b_f32.shape[0] != w_f32.shape[0] or a_f32.shape[1] != w_f32.shape[1]:
            raise ValueError(
                f"Shape mismatch merging {target} into {weight_key}: W={w_f32.shape}, A={a_f32.shape}, B={b_f32.shape}"
            )

        layer_alpha = float(resolved_alpha) if resolved_alpha is not None else float(rank)
        scaling = layer_alpha / float(rank)
        w_merged_f32 = w_f32 + scaling * (b_f32 @ a_f32)
        merged_raw = _encode_tensor(w_merged_f32, base_dtype)
        w_stored_f32 = _decode_tensor(merged_raw, base_dtype, w_info["shape"])

        probe_x = rng.standard_normal((2, w_f32.shape[1]), dtype=np.float32) * 0.25
        unmerged_y = probe_x @ w_f32.T + scaling * ((probe_x @ a_f32.T) @ b_f32.T)
        merged_y = probe_x @ w_stored_f32.T
        max_abs_err = float(np.max(np.abs(merged_y - unmerged_y)))
        worst_abs_err = max(worst_abs_err, max_abs_err)
        if max_abs_err > max_err_tol:
            raise RuntimeError(
                f"Equivalence check failed on {weight_key}: max_abs_err={max_abs_err:.6f} > {max_err_tol}"
            )

        base_tensors[weight_key] = {
            "dtype": base_dtype,
            "shape": w_info["shape"],
            "raw": merged_raw,
        }
        merged_layers.append(
            {
                "target": target,
                "weight_key": weight_key,
                "dtype": base_dtype,
                "rank": rank,
                "alpha": layer_alpha,
                "scaling": scaling,
                "max_abs_probe_diff": max_abs_err,
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    for item in base_dir.iterdir():
        if item.is_file() and item.name not in _SKIP_COPY_FILES and item.suffix in _COPY_SUFFIXES:
            shutil.copy2(item, out_dir / item.name)

    base_meta["format"] = base_meta.get("format", "pt")
    base_meta["herb_merged_lora"] = resolved_adapter_file.name
    write_safetensors(out_dir / "model.safetensors", base_tensors, metadata=base_meta)

    receipt = {
        "base_dir": str(base_dir),
        "adapter_file": str(resolved_adapter_file),
        "out_dir": str(out_dir),
        "merged_layer_count": len(merged_layers),
        "worst_abs_probe_diff": worst_abs_err,
        "layers": merged_layers,
    }
    (out_dir / "merge_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge a Herb TaskLoRA checkpoint offline (0 ms runtime tax)")
    parser.add_argument("--base-dir", type=Path, required=True, help="Base HF checkpoint directory")
    parser.add_argument("--adapter", type=Path, required=True, help="LoRA safetensors file or adapter directory")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output merged HF_MODEL_DIR directory")
    parser.add_argument("--alpha", type=float, default=None, help="Override lora_alpha (defaults to adapter_config.json or rank)")
    parser.add_argument("--max-err-tol", type=float, default=2e-2, help="Max probe equivalence error tolerance")
    args = parser.parse_args(argv)

    receipt = merge_task_lora_checkpoint(
        base_dir=args.base_dir,
        adapter_path=args.adapter,
        out_dir=args.out_dir,
        alpha=args.alpha,
        max_err_tol=args.max_err_tol,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
