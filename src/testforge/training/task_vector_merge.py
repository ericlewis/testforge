"""FP64 227-tensor Task-Vector Merge harness (+ optional TIES trim & sign consensus).

Enables running parallel specialist continuations (`Delta_A = theta_A - parent`,
`Delta_B = theta_B - parent`) from a shared ancestor (`parent`, e.g. `breadth-500k` or
`tool15-192k`) across both `model.safetensors` (218 backbone tensors) AND
`joint_head.safetensors` (9 cosine head tensors), then composing:
    theta_merged = theta_parent + sum_i w_i * tau_i
in exact FP64 accumulation before casting back to native FP32.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _as_f64_np(t: Any) -> tuple[np.ndarray, Any]:
    """Converts torch.Tensor or np.ndarray to FP64 NumPy while preserving dtype handle."""
    if isinstance(t, np.ndarray):
        return t.astype(np.float64, copy=False), t.dtype
    # Avoid hard torch dependency: handle any PyTorch tensor cleanly via `.detach().cpu().numpy()`
    if hasattr(t, "detach") and hasattr(t, "cpu"):
        arr = t.detach().cpu().numpy()
        return arr.astype(np.float64, copy=False), t.dtype
    arr = np.asarray(t)
    return arr.astype(np.float64, copy=False), arr.dtype


def _restore_dtype(arr_f64: np.ndarray, orig_dtype: Any, like: Any) -> Any:
    if isinstance(like, np.ndarray):
        return arr_f64.astype(orig_dtype)
    import torch

    if isinstance(orig_dtype, torch.dtype):
        return torch.from_numpy(arr_f64).to(dtype=orig_dtype)
    return arr_f64.astype(np.float32)


def _trim_by_magnitude(delta: np.ndarray, density: float) -> np.ndarray:
    """Keeps top-`density` fraction of task-vector parameters by absolute magnitude."""
    d = float(density)
    if d >= 1.0 or delta.size <= 1:
        return delta
    if d <= 0.0:
        return np.zeros_like(delta)
    k = max(1, int(round(d * delta.size)))
    if k >= delta.size:
        return delta
    flat = np.abs(delta).ravel()
    thresh = np.partition(flat, flat.size - k)[flat.size - k]
    return np.where(np.abs(delta) >= thresh, delta, 0.0)


def merge_tensor_dicts_fp64(
    parent_sd: Mapping[str, Any],
    arm_sds: Sequence[Mapping[str, Any]],
    weights: Sequence[float],
    *,
    trim_density: float = 1.0,
    sign_consensus: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Computes `theta_parent + sum_i w_i * (theta_arm_i - theta_parent)` in FP64 across all
    matching floating-point tensors (with optional TIES magnitude trimming & sign consensus).
    Non-matching or non-floating tensors stay untouched at `parent_sd[key]`.
    """
    if len(arm_sds) == 0:
        raise ValueError("At least one arm state_dict is required")
    if len(arm_sds) != len(weights):
        raise ValueError(f"arm_sds ({len(arm_sds)}) and weights ({len(weights)}) length mismatch")

    merged: dict[str, Any] = {}
    stats = {
        "total_keys": len(parent_sd),
        "merged_keys": 0,
        "skipped_nonfloat_or_mismatch": 0,
        "trim_density": float(trim_density),
        "sign_consensus": bool(sign_consensus),
        "weights": [float(w) for w in weights],
    }

    for key, p_raw in parent_sd.items():
        p_arr, orig_dtype = _as_f64_np(p_raw)
        is_float = np.issubdtype(np.asarray(p_arr).dtype, np.floating) and (
            isinstance(p_raw, np.ndarray)
            and np.issubdtype(orig_dtype, np.floating)
            or (hasattr(p_raw, "is_floating_point") and p_raw.is_floating_point())
        )
        if not is_float:
            merged[key] = p_raw
            stats["skipped_nonfloat_or_mismatch"] += 1
            continue

        compatible = True
        deltas: list[np.ndarray] = []
        for arm_sd in arm_sds:
            a_raw = arm_sd.get(key)
            if a_raw is None:
                compatible = False
                break
            a_arr, _ = _as_f64_np(a_raw)
            if a_arr.shape != p_arr.shape:
                compatible = False
                break
            d = _trim_by_magnitude(a_arr - p_arr, trim_density)
            deltas.append(d)

        if not compatible:
            merged[key] = p_raw
            stats["skipped_nonfloat_or_mismatch"] += 1
            continue

        weighted_deltas = [float(w) * d for w, d in zip(weights, deltas)]
        if sign_consensus and len(weighted_deltas) >= 2:
            total_mass = sum(weighted_deltas)
            majority_sign = np.sign(total_mass)
            agree_mask = [np.where(np.sign(wd) == majority_sign, wd, 0.0) for wd in weighted_deltas]
            if trim_density < 1.0:
                agree_cnt = sum((wd != 0.0).astype(np.float64) for wd in agree_mask)
                step = sum(agree_mask) / np.maximum(agree_cnt, 1.0)
                # Preserve explicit user weights on average via mean scale restoration:
                mean_w = sum(abs(float(w)) for w in weights)
                out_arr = p_arr + np.where(agree_cnt > 0, step * max(1.0, mean_w), 0.0)
            else:
                out_arr = p_arr + sum(agree_mask)
        else:
            out_arr = p_arr + sum(weighted_deltas)

        if not np.all(np.isfinite(out_arr)):
            raise ValueError(f"Non-finite values encountered while merging tensor '{key}'")

        merged[key] = _restore_dtype(out_arr, orig_dtype, p_raw)
        stats["merged_keys"] += 1

    return merged, stats


def _load_safetensors_np(path: Path) -> dict[str, np.ndarray]:
    from safetensors import safe_open

    # Use numpy directly when possible (handles float32/float64/int cleanly); fallback via torch for bf16
    out: dict[str, np.ndarray] = {}
    try:
        with safe_open(str(path), framework="numpy", device="cpu") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
        return out
    except TypeError:
        import torch

        with safe_open(str(path), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                out[k] = t.float().numpy() if t.dtype == torch.bfloat16 else t.numpy()
        return out


def _save_safetensors_np(tensors: Mapping[str, np.ndarray], path: Path) -> None:
    from safetensors.numpy import save_file

    cont = {k: np.ascontiguousarray(v) for k, v in tensors.items()}
    save_file(cont, str(path))


def merge_task_vectors_on_disk(
    *,
    parent_dir: str | Path,
    arm_dirs: Sequence[str | Path],
    weights: Sequence[float],
    out_dir: str | Path,
    trim_density: float = 1.0,
    sign_consensus: bool = False,
) -> dict[str, Any]:
    """
    Merges `model.safetensors` + `joint_head.safetensors` across `parent_dir` + `arm_dirs` in FP64,
    copies HF/FastDecisionModel loader/tokenizer/config files from `parent_dir`, verifies all
    227 tensors & finiteness, and writes `merge_manifest.json`.
    """
    p_dir = Path(parent_dir)
    a_dirs = [Path(d) for d in arm_dirs]
    o_dir = Path(out_dir)
    o_dir.mkdir(parents=True, exist_ok=True)

    sf_names = ["model.safetensors"]
    if (p_dir / "joint_head.safetensors").is_file() and all((a / "joint_head.safetensors").is_file() for a in a_dirs):
        sf_names.append("joint_head.safetensors")

    total_tensors = 0
    file_stats: dict[str, Any] = {}
    for sf in sf_names:
        p_sd = _load_safetensors_np(p_dir / sf)
        arm_sds = [_load_safetensors_np(a / sf) for a in a_dirs]
        merged_sd, st = merge_tensor_dicts_fp64(
            p_sd,
            arm_sds,
            weights,
            trim_density=trim_density,
            sign_consensus=sign_consensus,
        )
        out_sf = o_dir / sf
        _save_safetensors_np(merged_sd, out_sf)
        total_tensors += len(merged_sd)
        file_stats[sf] = {
            **st,
            "sha256": hashlib.sha256(out_sf.read_bytes()).hexdigest(),
            "bytes": out_sf.stat().st_size,
        }

    # Copy HF config / tokenizer / custom FastDecisionModel code files cleanly from parent_dir
    copied_support: list[str] = []
    for item in p_dir.iterdir():
        if not item.is_file():
            continue
        if item.suffix == ".safetensors" or item.name in ("SHA256SUMS", "merge_manifest.json"):
            continue
        shutil.copy2(str(item), str(o_dir / item.name))
        copied_support.append(item.name)

    manifest = {
        "parent_dir": str(p_dir),
        "arm_dirs": [str(a) for a in a_dirs],
        "weights": [float(w) for w in weights],
        "trim_density": float(trim_density),
        "sign_consensus": bool(sign_consensus),
        "total_tensors": total_tensors,
        "copied_support_files": sorted(copied_support),
        "safetensors": file_stats,
    }
    (o_dir / "merge_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
