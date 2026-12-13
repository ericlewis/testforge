#!/usr/bin/env python3
"""Weight-by-weight FP64 model soup utility for `HerbV2DualEncoder` and `Herb-150M` checkpoints."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Sequence

import torch
from safetensors.torch import load_file, save_file


def soup_bundles(
    dirs: Sequence[Path],
    out_dir: Path,
    *,
    weights: Sequence[float] | None = None,
    out_dtype: str = "float32",
) -> Path:
    """Average `model.safetensors` weights across `dirs` in FP64 and copy tokenizer/config."""
    if not dirs:
        raise ValueError("Need at least 1 checkpoint directory to soup")
    w = [1.0 / len(dirs)] * len(dirs) if weights is None else list(weights)
    if len(w) != len(dirs):
        raise ValueError("weights length must match dirs length")
    s = sum(w)
    if s <= 0:
        raise ValueError("weights sum must be positive")
    w = [x / s for x in w]

    acc: dict[str, torch.Tensor] = {}
    dtypes: dict[str, torch.dtype] = {}
    keys_ref: list[str] | None = None
    for d, wt in zip(dirs, w):
        sd = load_file(str(Path(d) / "model.safetensors"))
        if keys_ref is None:
            keys_ref = sorted(sd.keys())
        elif sorted(sd.keys()) != keys_ref:
            raise ValueError(f"Tensor key mismatch in {d}")
        for k, t in sd.items():
            if k not in acc:
                dtypes[k] = t.dtype
                acc[k] = t.to(dtype=torch.float64) * float(wt)
            else:
                acc[k] += t.to(dtype=torch.float64) * float(wt)

    out_dir.mkdir(parents=True, exist_ok=True)
    target_dtype = torch.bfloat16 if out_dtype == "bfloat16" else torch.float32
    final_sd: dict[str, torch.Tensor] = {}
    for k, t64 in acc.items():
        if not k.startswith("encoder.") or dtypes[k] == torch.float32:
            final_sd[k] = t64.to(dtype=torch.float32).contiguous()
        else:
            final_sd[k] = t64.to(dtype=target_dtype).contiguous()
    save_file(final_sd, str(out_dir / "model.safetensors"))

    src0 = Path(dirs[0])
    for fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if (src0 / fn).exists():
            shutil.copy2(src0 / fn, out_dir / fn)

    # Record soup provenance into config.json if present.
    cfg_path = out_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg.setdefault("herb_v2_dual", {})["soup_sources"] = [str(d) for d in dirs]
        cfg["herb_v2_dual"]["soup_weights"] = w
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    return out_dir


def main() -> int:
    ap = argparse.ArgumentParser(description="FP64 weight-averaging soup utility.")
    ap.add_argument("--inputs", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    args = ap.parse_args()
    out = soup_bundles(args.inputs, args.out, weights=args.weights, out_dtype=args.dtype)
    print(json.dumps({"out": str(out), "sources": [str(x) for x in args.inputs]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
