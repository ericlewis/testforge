"""Encoder-only FP64 weight souping that preserves a chosen seed's unaveraged decision head."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from testforge.training.task_vector_merge import _as_f64_np, _load_safetensors_np, _save_safetensors_np

_HEAD_FILES: tuple[str, ...] = (
    "decision_head.pt",
    "joint_head.safetensors",
    "joint_head_config.json",
)


def _load_backbone_weights(ckpt_dir: Path) -> tuple[dict[str, np.ndarray], list[str], dict[str, str]]:
    """Loads encoder state_dict as NumPy arrays + SHA256s, handling single/sharded safetensors or .bin."""
    single_sf = ckpt_dir / "model.safetensors"
    index_sf = ckpt_dir / "model.safetensors.index.json"
    pt_bin = ckpt_dir / "pytorch_model.bin"

    shas: dict[str, str] = {}
    sd: dict[str, np.ndarray] = {}
    files_read: list[str] = []

    if single_sf.is_file():
        files_read.append("model.safetensors")
        shas["model.safetensors"] = hashlib.sha256(single_sf.read_bytes()).hexdigest()
        sd = _load_safetensors_np(single_sf)
    elif index_sf.is_file():
        idx = json.loads(index_sf.read_text(encoding="utf-8"))
        shards = sorted(set(idx.get("weight_map", {}).values()))
        for s_name in shards:
            sp = ckpt_dir / s_name
            files_read.append(s_name)
            shas[s_name] = hashlib.sha256(sp.read_bytes()).hexdigest()
            sd.update(_load_safetensors_np(sp))
    elif pt_bin.is_file():
        import torch

        files_read.append("pytorch_model.bin")
        shas["pytorch_model.bin"] = hashlib.sha256(pt_bin.read_bytes()).hexdigest()
        raw = torch.load(str(pt_bin), map_location="cpu")
        for k, v in raw.items():
            if hasattr(v, "detach"):
                sd[k] = v.detach().cpu().float().numpy() if v.dtype == torch.bfloat16 else v.detach().cpu().numpy()
            else:
                sd[k] = np.asarray(v)
    else:
        raise FileNotFoundError(f"No model.safetensors, sharded index, or pytorch_model.bin in {ckpt_dir}")

    return sd, files_read, shas


def _is_head_key(name: str) -> bool:
    return name.startswith("head.") or ".head." in name


def _normalize_soup_weights(num_ckpts: int, weights: Sequence[float] | None) -> list[float]:
    if weights is None or len(weights) == 0:
        return [1.0 / num_ckpts] * num_ckpts
    if len(weights) != num_ckpts:
        raise ValueError(f"weights length ({len(weights)}) must match checkpoint_dirs ({num_ckpts})")
    vals = [float(w) for w in weights]
    tot = sum(vals)
    if tot <= 0.0:
        raise ValueError(f"Soup weights must have positive sum, got {vals}")
    return [v / tot for v in vals]


def soup_encoder_only_on_disk(
    checkpoint_dirs: Sequence[str | Path],
    *,
    head_source_index: int = 0,
    weights: Sequence[float] | None = None,
    out_dir: str | Path,
) -> dict[str, Any]:
    """
    Averages ONLY encoder weights across 2+ seed/order checkpoints in FP64 (`sum_i w_i * theta_i`),
    while copying `decision_head.pt` / `joint_head.safetensors` untouched from `checkpoint_dirs[head_source_index]`.
    Never averages cosine/SAB head parameters (`q_proj`, `opt_proj`, `log_scale`, `logit_scale`).
    """
    dirs = [Path(d) for d in checkpoint_dirs]
    if len(dirs) < 2:
        raise ValueError(f"At least 2 checkpoints are required for souping, got {len(dirs)}")
    if not (0 <= head_source_index < len(dirs)):
        raise IndexError(f"head_source_index={head_source_index} out of range for {len(dirs)} checkpoints")

    norm_w = _normalize_soup_weights(len(dirs), weights)
    head_src = dirs[head_source_index]
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    loaded_sds: list[dict[str, np.ndarray]] = []
    source_entries: list[dict[str, Any]] = []
    for i, d in enumerate(dirs):
        sd, files_read, shas = _load_backbone_weights(d)
        loaded_sds.append(sd)
        source_entries.append(
            {
                "index": i,
                "dir": str(d),
                "weight": norm_w[i],
                "is_head_source": (i == head_source_index),
                "backbone_files": files_read,
                "backbone_sha256": shas,
            }
        )

    ref_sd = loaded_sds[head_source_index]
    souped_sd: dict[str, np.ndarray] = {}
    averaged_keys = 0
    preserved_non_avg_keys = 0

    for key, ref_arr in ref_sd.items():
        if _is_head_key(key) or not np.issubdtype(np.asarray(ref_arr).dtype, np.floating):
            souped_sd[key] = ref_arr
            preserved_non_avg_keys += 1
            continue
        if any(key not in sd or sd[key].shape != ref_arr.shape for sd in loaded_sds):
            souped_sd[key] = ref_arr
            preserved_non_avg_keys += 1
            continue

        acc: np.ndarray | None = None
        orig_dtype = np.asarray(ref_arr).dtype
        for w, sd in zip(norm_w, loaded_sds):
            arr_f64, _ = _as_f64_np(sd[key])
            acc = (w * arr_f64) if acc is None else (acc + w * arr_f64)
        assert acc is not None
        if not np.all(np.isfinite(acc)):
            raise ValueError(f"Non-finite souped value for tensor {key!r}")
        souped_sd[key] = acc.astype(orig_dtype)
        averaged_keys += 1

    # Compute L2 distance from souped encoder for each input checkpoint
    for i, sd in enumerate(loaded_sds):
        sq_dist = 0.0
        for key, soup_arr in souped_sd.items():
            if _is_head_key(key) or not np.issubdtype(np.asarray(soup_arr).dtype, np.floating):
                continue
            if key in sd and sd[key].shape == soup_arr.shape:
                d_arr = sd[key].astype(np.float64, copy=False) - soup_arr.astype(np.float64, copy=False)
                sq_dist += float(np.sum(d_arr * d_arr))
        source_entries[i]["l2_distance_from_soup"] = round(math.sqrt(sq_dist), 6)

    out_sf = out_p / "model.safetensors"
    _save_safetensors_np(souped_sd, out_sf)
    out_sf_sha = hashlib.sha256(out_sf.read_bytes()).hexdigest()

    # Copy configs, tokenizer, custom code & UNTOUCHED head weights exclusively from head_src
    preserved_head_files: dict[str, dict[str, Any]] = {}
    copied_files: list[str] = []
    skip_names = {"model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "SHA256SUMS", "soup_manifest.json", "merge_manifest.json"}
    for item in sorted(head_src.iterdir()):
        if not item.is_file():
            continue
        if item.name in skip_names or (item.name.startswith("model-") and item.name.endswith(".safetensors")):
            continue
        dst = out_p / item.name
        shutil.copy2(str(item), str(dst))
        copied_files.append(item.name)
        if item.name in _HEAD_FILES:
            preserved_head_files[item.name] = {
                "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(),
                "bytes": dst.stat().st_size,
            }

    manifest = {
        "kind": "encoder_only_soup",
        "head_averaged": False,
        "head_source_index": int(head_source_index),
        "head_source_dir": str(head_src),
        "weights": norm_w,
        "averaged_backbone_tensors": averaged_keys,
        "preserved_non_avg_tensors": preserved_non_avg_keys,
        "output_model_safetensors": {
            "path": str(out_sf),
            "sha256": out_sf_sha,
            "bytes": out_sf.stat().st_size,
        },
        "preserved_head_files": preserved_head_files,
        "copied_files_from_head_source": copied_files,
        "sources": source_entries,
    }
    (out_p / "soup_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
