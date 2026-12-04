#!/usr/bin/env python3
"""WiSE-FT / N-way FP64 weight-space checkpoint soup helper for `HerbEmbeddingGemma2`."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Sequence

import torch
from safetensors.torch import load_file, save_file


def soup_eg2_checkpoints(
    ckpt_dirs: Sequence[Path],
    weights: Sequence[float],
    out_dir: Path,
    *,
    reset_calibration: bool = True,
) -> Path:
    """Linearly interpolate EG2 checkpoints in FP64 preserving native storage dtypes (`bf16`/`fp32`)."""
    if not ckpt_dirs or len(ckpt_dirs) != len(weights):
        raise ValueError("ckpt_dirs and weights must be non-empty and have matching lengths.")
    w_sum = float(sum(float(w) for w in weights))
    if w_sum <= 0.0:
        raise ValueError(f"Soup weights must sum to > 0, got {weights!r}")
    norm_w = [float(w) / w_sum for w in weights]

    dirs = [Path(d).expanduser().resolve() for d in ckpt_dirs]
    out = Path(out_dir).expanduser().resolve()
    if out.exists():
        shutil.rmtree(out)
    (out / "backbone").mkdir(parents=True, exist_ok=True)

    base = dirs[0]
    for cfg_name in ("backbone/config.json", "herb_eg2_config.json"):
        src = base / cfg_name
        if src.is_file():
            shutil.copy2(src, out / cfg_name)

    if reset_calibration and (out / "herb_eg2_config.json").is_file():
        cfg = json.loads((out / "herb_eg2_config.json").read_text(encoding="utf-8"))
        cfg["cal_a"] = [0.0, 0.0, 0.0]
        cfg["cal_b"] = [0.0, 0.0, 0.0]
        (out / "herb_eg2_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    for rel in ("herb_eg2_heads.safetensors", "backbone/model.safetensors"):
        state_dicts = [load_file(str(d / rel), device="cpu") for d in dirs]
        keys = list(state_dicts[0].keys())
        merged: dict[str, torch.Tensor] = {}
        for k in keys:
            t0 = state_dicts[0][k]
            if not t0.is_floating_point() or not torch.isfinite(t0).all():
                merged[k] = t0.clone()
                continue
            acc = torch.zeros_like(t0, dtype=torch.float64)
            for w_i, sd in zip(norm_w, state_dicts):
                if k not in sd or sd[k].shape != t0.shape:
                    raise ValueError(f"Key/shape mismatch for {rel}:{k}")
                if abs(w_i) > 0.0:
                    acc.add_(sd[k].to(dtype=torch.float64), alpha=w_i)
            merged[k] = acc.to(dtype=t0.dtype).contiguous()
        save_file(merged, str(out / rel))

    receipt = {
        "checkpoints": [str(d) for d in dirs],
        "weights": norm_w,
        "reset_calibration": bool(reset_calibration),
    }
    (out / "soup_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    ap.add_argument("--weights", nargs="+", type=float, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--keep-calibration", action="store_true")
    args = ap.parse_args(argv)

    out = soup_eg2_checkpoints(
        args.checkpoints,
        args.weights,
        args.out_dir,
        reset_calibration=not args.keep_calibration,
    )
    print(f"[wise_ft_eg2] Wrote souped EG2 checkpoint -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
