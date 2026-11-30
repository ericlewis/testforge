"""DSBM Donor Arm Roster, FP32 Depth-Stratified Basin Merging, and Two-Stage Selection.

Upgrades the 8-GPU autoresearch daemon tournament to prevent raw specialist
overfitting on Stage-1 ``check`` (n=901) and ``language``/``arts`` drift on
Stage-2 ``fixed-1k`` and full DI 0.3 ``suite-0.3``:
  1. ``build_daemon_arm_specs``: 8-GPU donor roster with gentle LLRD (0.70..0.76),
     conservative push43/opt3-calibrated LRs, long-context 2048 coverage, balanced
     domain specialists, and ``soup=0.0`` so DSBM retains full anchor control.
  2. ``dsbm_merge`` / ``dsbm_merge_state_dicts``: FP32-accumulated Depth-Stratified
     Basin Merge with lower-layer & embedding freeze/interpolation, separate
     ``head_donors`` anchor preservation, and optional ``wise_alpha`` linear
     anchor interpolation. Works with PyTorch/safetensors on GPU rigs and falls
     back cleanly to pure-NumPy safetensors I/O when PyTorch is absent.
  3. ``generate_dsbm_sweep_specs``: Cross-domain multi-specialist + broad/longctx
     sweep covering safe high-anchor regimes (0.60, 0.70, 0.80), deeper split
     layers (12, 14, 16), head-anchor preservation (0.60..0.75), and WiSE blends.
  4. ``select_stage2_shortlist``, ``passes_fixed1k_gate``, and
     ``choose_stage2_winner``: Stricter Stage-1 filtering, per-area floors
     (``max_area_drop=0.003`` + negative-area-sum cap), and DSBM preference.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_SPECIALIST_SUBSETS: frozenset[str] = frozenset({"arts_know", "lang_nli", "tools_retr"})
_LOWER_EMBED_MARKERS: tuple[str, ...] = (
    "embed_tokens.",
    "embed_ngrams.",
    "embeddings.",
)
_SKIP_COPY_FILES: frozenset[str] = frozenset(
    {
        "model.safetensors",
        "joint_head.safetensors",
        "decision_head.pt",
        "SHA256SUMS",
        "dsbm_manifest.json",
    }
)

_NP_TO_ST_DTYPE: dict[np.dtype[Any], str] = {
    np.dtype(np.float32): "F32",
    np.dtype(np.float64): "F64",
    np.dtype(np.float16): "F16",
    np.dtype(np.int64): "I64",
    np.dtype(np.int32): "I32",
    np.dtype(np.int16): "I16",
    np.dtype(np.int8): "I8",
    np.dtype(np.uint8): "U8",
    np.dtype(np.uint16): "U16",
    np.dtype(np.uint32): "U32",
    np.dtype(np.bool_): "BOOL",
}
_ST_TO_NP_DTYPE: dict[str, np.dtype[Any]] = {v: k for k, v in _NP_TO_ST_DTYPE.items()}


@dataclass(frozen=True)
class DSBMSweepSpec:
    """Configuration for a single DSBM merge candidate in Phase C."""

    name: str
    donors: list[tuple[Path, float]]
    split_layer: int
    lo_alpha: float
    head_donors: list[tuple[Path, float]] | None = None
    wise_alpha: float | None = None
    anchor_weight: float = 0.0
    head_anchor_weight: float = 0.0
    strategy: str = ""
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serializes the spec into JSON-friendly primitives."""
        return {
            "name": self.name,
            "donors": [(str(p), float(w)) for p, w in self.donors],
            "split_layer": int(self.split_layer),
            "lo_alpha": float(self.lo_alpha),
            "head_donors": (
                [(str(p), float(w)) for p, w in self.head_donors]
                if self.head_donors is not None
                else None
            ),
            "wise_alpha": float(self.wise_alpha) if self.wise_alpha is not None else None,
            "anchor_weight": float(self.anchor_weight),
            "head_anchor_weight": float(self.head_anchor_weight),
            "strategy": self.strategy,
            "rationale": self.rationale,
        }


# -----------------------------------------------------------------------------
# 1. Upgraded 8-GPU Donor Arm Roster
# -----------------------------------------------------------------------------


def build_daemon_arm_specs(
    *,
    lr_scale: float = 1.0,
    steps_scale: float = 1.0,
) -> list[dict[str, Any]]:
    """Builds the calibrated 8-GPU donor arm roster (all ``soup=0.0``).

    Calibrated from Waves 1-6 and ``push43``/``opt3`` diagnostics:
    - Conservative encoder LR (3.8e-6..6.0e-6) and head LR (3.0e-5..4.2e-5)
      to prevent ``language`` and ``arts`` drift.
    - Gentle LLRD (0.70..0.76) preserving lower-layer representations.
    - Full-mix ``all`` + long-context ``2048`` + ``arts_know``, ``lang_nli``,
      ``tools_retr``, and ``jev_only`` specialists for cross-domain DSBM.
    """
    lrs = float(lr_scale)
    sts = float(steps_scale)
    if not (math.isfinite(lrs) and lrs > 0.0):
        raise ValueError(f"lr_scale must be positive finite, got {lr_scale}")
    if not (math.isfinite(sts) and sts > 0.0):
        raise ValueError(f"steps_scale must be positive finite, got {steps_scale}")

    base_specs: list[dict[str, Any]] = [
        {
            "name": "all_gentle_llrd76_s140",
            "subset": "all",
            "steps": 140,
            "batch_size": 16,
            "grad_accum": 1,
            "max_seq_len": 1024,
            "enc_lr": 5.0e-6,
            "head_lr": 3.5e-5,
            "llrd": 0.76,
            "upsample": 0.25,
            "soup": 0.0,
            "seed_off": 1,
        },
        {
            "name": "all_balanced_s160",
            "subset": "all",
            "steps": 160,
            "batch_size": 16,
            "grad_accum": 1,
            "max_seq_len": 1024,
            "enc_lr": 6.0e-6,
            "head_lr": 4.0e-5,
            "llrd": 0.72,
            "upsample": 0.30,
            "soup": 0.0,
            "seed_off": 2,
        },
        {
            "name": "all_longctx_2048_s120",
            "subset": "all",
            "steps": 120,
            "batch_size": 8,
            "grad_accum": 2,
            "max_seq_len": 2048,
            "enc_lr": 4.8e-6,
            "head_lr": 3.2e-5,
            "llrd": 0.75,
            "upsample": 0.30,
            "soup": 0.0,
            "seed_off": 3,
        },
        {
            "name": "all_conservative_head_s120",
            "subset": "all",
            "steps": 120,
            "batch_size": 16,
            "grad_accum": 1,
            "max_seq_len": 1024,
            "enc_lr": 3.8e-6,
            "head_lr": 4.2e-5,
            "llrd": 0.70,
            "upsample": 0.25,
            "soup": 0.0,
            "seed_off": 4,
        },
        {
            "name": "arts_know_spec_s120",
            "subset": "arts_know",
            "steps": 120,
            "batch_size": 8,
            "grad_accum": 2,
            "max_seq_len": 1536,
            "enc_lr": 5.5e-6,
            "head_lr": 3.5e-5,
            "llrd": 0.72,
            "upsample": 0.30,
            "soup": 0.0,
            "seed_off": 5,
        },
        {
            "name": "lang_nli_spec_s120",
            "subset": "lang_nli",
            "steps": 120,
            "batch_size": 8,
            "grad_accum": 2,
            "max_seq_len": 1536,
            "enc_lr": 4.8e-6,
            "head_lr": 3.0e-5,
            "llrd": 0.75,
            "upsample": 0.28,
            "soup": 0.0,
            "seed_off": 6,
        },
        {
            "name": "tools_retr_spec_s120",
            "subset": "tools_retr",
            "steps": 120,
            "batch_size": 8,
            "grad_accum": 2,
            "max_seq_len": 1536,
            "enc_lr": 5.5e-6,
            "head_lr": 3.5e-5,
            "llrd": 0.72,
            "upsample": 0.30,
            "soup": 0.0,
            "seed_off": 7,
        },
        {
            "name": "jev_pure_s120",
            "subset": "jev_only",
            "steps": 120,
            "batch_size": 8,
            "grad_accum": 2,
            "max_seq_len": 1536,
            "enc_lr": 5.2e-6,
            "head_lr": 3.6e-5,
            "llrd": 0.74,
            "upsample": 0.30,
            "soup": 0.0,
            "seed_off": 8,
        },
    ]

    scaled: list[dict[str, Any]] = []
    for sp in base_specs:
        row = dict(sp)
        row["steps"] = max(1, int(round(sp["steps"] * sts)))
        row["enc_lr"] = float(sp["enc_lr"]) * lrs
        row["head_lr"] = float(sp["head_lr"]) * lrs
        scaled.append(row)
    return scaled


DAEMON_ARM_SPECS: list[dict[str, Any]] = build_daemon_arm_specs()


# -----------------------------------------------------------------------------
# 2. DSBM Merging (FP32 Accumulation, Head Donors, Optional WiSE Anchor Blend)
# -----------------------------------------------------------------------------


def _extract_layer_idx(key: str) -> int | None:
    parts = key.split(".")
    for idx, part in enumerate(parts[:-1]):
        if part == "layers":
            try:
                return int(parts[idx + 1])
            except ValueError:
                return None
    return None


def _is_lower_layer_key(key: str, split_layer: int) -> bool:
    li = _extract_layer_idx(key)
    if li is not None:
        return li < split_layer
    return key.startswith(_LOWER_EMBED_MARKERS) or any(
        f".{marker}" in key for marker in _LOWER_EMBED_MARKERS
    )


def _validate_merge_weights(
    donors: Sequence[tuple[Any, float]],
    label: str,
) -> tuple[list[tuple[Any, float]], float]:
    cleaned: list[tuple[Any, float]] = []
    total = 0.0
    for item, weight in donors:
        w = float(weight)
        if not math.isfinite(w) or w < 0.0:
            raise ValueError(f"{label} weight must be non-negative finite, got {weight}")
        cleaned.append((item, w))
        total += w
    if total > 1.0 + 1e-6:
        raise ValueError(f"{label} weights sum > 1.0: {total:.6f}")
    w_anc = max(0.0, 1.0 - total)
    return cleaned, w_anc


def _load_safetensors_np_pure(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Pure-Python/NumPy safetensors reader supporting standard dtypes + BF16."""
    with path.open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        header = json.loads(f.read(header_len).decode("utf-8"))
        payload = f.read()

    tensors: dict[str, np.ndarray] = {}
    st_dtypes: dict[str, str] = {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        dt_code = str(meta["dtype"])
        shape = tuple(int(x) for x in meta["shape"])
        start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        raw_bytes = payload[start:end]
        st_dtypes[key] = dt_code
        if dt_code == "BF16":
            u16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape)
            tensors[key] = ((u16.astype(np.uint32)) << 16).view(np.float32)
        else:
            np_dt = _ST_TO_NP_DTYPE.get(dt_code)
            if np_dt is None:
                raise ValueError(f"Unsupported safetensors dtype {dt_code!r} for {key!r}")
            tensors[key] = np.frombuffer(raw_bytes, dtype=np_dt).reshape(shape).copy()
    return tensors, st_dtypes


def _save_safetensors_np_pure(
    tensors: Mapping[str, np.ndarray],
    path: Path,
    st_dtypes: Mapping[str, str] | None = None,
) -> None:
    """Pure-Python/NumPy safetensors writer with 8-byte header alignment."""
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for key in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[key])
        target_code = st_dtypes.get(key) if st_dtypes is not None else None
        if target_code == "BF16":
            u32 = arr.astype(np.float32, copy=False).view(np.uint32)
            raw = (u32 >> 16).astype(np.uint16).tobytes()
            dt_code = "BF16"
        else:
            dt_code = _NP_TO_ST_DTYPE.get(arr.dtype)
            if dt_code is None:
                raise ValueError(f"Unsupported numpy dtype {arr.dtype} for {key!r}")
            raw = arr.tobytes()
        end = offset + len(raw)
        header[key] = {
            "dtype": dt_code,
            "shape": list(arr.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad_len = (-len(header_bytes)) % 8
    if pad_len:
        header_bytes += b" " * pad_len

    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)
    os.replace(tmp_path, path)


def dsbm_merge_state_dicts(
    anchor_enc: Mapping[str, np.ndarray],
    donors_enc: Sequence[tuple[Mapping[str, np.ndarray], float]],
    *,
    split_layer: int = 12,
    lo_alpha: float = 0.0,
    anchor_head: Mapping[str, np.ndarray] | None = None,
    head_donors: Sequence[tuple[Mapping[str, np.ndarray], float]] | None = None,
    wise_alpha: float | None = None,
    apply_wise_to_head: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    """In-memory FP32 DSBM merge on NumPy state dicts.

    Upper encoder layers (``layer >= split_layer`` and final norms) receive
    ``w_anc * anchor + sum_i w_i * donor_i``; lower layers (``layer < split_layer``
    and embeddings) receive ``(1 - lo_alpha) * anchor + lo_alpha * donor_mean``.
    If ``wise_alpha`` is set, linearly shrinks the merged tensor toward
    ``anchor`` via ``(1 - wise_alpha) * anchor + wise_alpha * merged``.
    """
    if split_layer < 0:
        raise ValueError(f"split_layer must be >= 0, got {split_layer}")
    lo_a = float(lo_alpha)
    if not (0.0 <= lo_a <= 1.0):
        raise ValueError(f"lo_alpha must lie in [0, 1], got {lo_alpha}")
    wa: float | None = None
    if wise_alpha is not None:
        wa = float(wise_alpha)
        if not (0.0 <= wa <= 1.0):
            raise ValueError(f"wise_alpha must lie in [0, 1], got {wise_alpha}")

    clean_donors, w_anc = _validate_merge_weights(donors_enc, "Encoder donor")
    tot_don_w = sum(w for _, w in clean_donors)

    merged_enc: dict[str, np.ndarray] = {}
    for key, ta in anchor_enc.items():
        ta_arr = np.asarray(ta)
        if not np.issubdtype(ta_arr.dtype, np.floating):
            merged_enc[key] = ta_arr.copy()
            continue

        ta_f32 = ta_arr.astype(np.float32, copy=False)
        if _is_lower_layer_key(key, split_layer):
            if lo_a == 0.0 or tot_don_w <= 1e-12:
                val = ta_f32.copy()
            else:
                don_mean = np.zeros_like(ta_f32, dtype=np.float32)
                for de, w in clean_donors:
                    if w > 0.0:
                        don_mean += np.asarray(de[key], dtype=np.float32) * np.float32(w / tot_don_w)
                val = np.float32(1.0 - lo_a) * ta_f32 + np.float32(lo_a) * don_mean
        else:
            val = np.float32(w_anc) * ta_f32
            for de, w in clean_donors:
                if w > 0.0:
                    val += np.float32(w) * np.asarray(de[key], dtype=np.float32)

        if wa is not None:
            val = np.float32(1.0 - wa) * ta_f32 + np.float32(wa) * val

        if not np.all(np.isfinite(val)):
            raise ValueError(f"Non-finite merged encoder tensor for {key!r}")
        merged_enc[key] = val.astype(ta_arr.dtype)

    merged_head: dict[str, np.ndarray] | None = None
    if anchor_head is not None:
        if head_donors is None:
            raise ValueError("head_donors must be provided when anchor_head is given")
        clean_head_donors, w_head_anc = _validate_merge_weights(head_donors, "Head donor")
        merged_head = {}
        for key, ta in anchor_head.items():
            ta_arr = np.asarray(ta)
            if not np.issubdtype(ta_arr.dtype, np.floating):
                merged_head[key] = ta_arr.copy()
                continue
            ta_f32 = ta_arr.astype(np.float32, copy=False)
            val = np.float32(w_head_anc) * ta_f32
            for dh, w in clean_head_donors:
                if w > 0.0:
                    val += np.float32(w) * np.asarray(dh[key], dtype=np.float32)
            if wa is not None and apply_wise_to_head:
                val = np.float32(1.0 - wa) * ta_f32 + np.float32(wa) * val
            if not np.all(np.isfinite(val)):
                raise ValueError(f"Non-finite merged head tensor for {key!r}")
            merged_head[key] = val.astype(np.float32)

    return merged_enc, merged_head


def _dsbm_merge_with_torch(
    anc_dir: Path,
    clean_donors: list[tuple[Path, float]],
    w_anc: float,
    clean_head_donors: list[tuple[Path, float]],
    w_head_anc: float,
    split_layer: int,
    lo_a: float,
    wa: float | None,
    apply_wise_to_head: bool,
    out_p: Path,
) -> bool:
    """Runs DSBM merge with safetensors.torch + torch if installed; returns False if unavailable."""
    try:
        import torch
        from safetensors.torch import load_file, save_file
    except ImportError:
        return False

    anc_enc = load_file(str(anc_dir / "model.safetensors"), device="cpu")
    don_encs = [(load_file(str(d / "model.safetensors"), device="cpu"), float(w)) for d, w in clean_donors]
    tot_don_w = sum(w for _, w in clean_donors)

    merged_enc: dict[str, torch.Tensor] = {}
    for k, ta in anc_enc.items():
        if not ta.is_floating_point():
            merged_enc[k] = ta.clone()
            continue
        ta_f32 = ta.float()
        if _is_lower_layer_key(k, split_layer):
            if lo_a == 0.0 or tot_don_w <= 1e-12:
                val = ta_f32.clone()
            else:
                don_mean = torch.zeros_like(ta_f32, dtype=torch.float32)
                for de, w in don_encs:
                    if w > 0.0:
                        don_mean += de[k].float() * (w / tot_don_w)
                val = (1.0 - lo_a) * ta_f32 + lo_a * don_mean
        else:
            val = w_anc * ta_f32
            for de, w in don_encs:
                if w > 0.0:
                    val += w * de[k].float()
        if wa is not None:
            val = (1.0 - wa) * ta_f32 + wa * val
        if not bool(torch.isfinite(val).all().item()):
            raise ValueError(f"Non-finite merged encoder tensor for {k!r}")
        merged_enc[k] = val.to(dtype=ta.dtype)
    save_file(merged_enc, str(out_p / "model.safetensors"))

    anc_jh_path = anc_dir / "joint_head.safetensors"
    anc_pt_path = anc_dir / "decision_head.pt"
    if anc_jh_path.is_file():
        anc_head = load_file(str(anc_jh_path), device="cpu")
        don_heads = [(load_file(str(d / "joint_head.safetensors"), device="cpu"), float(w)) for d, w in clean_head_donors]
        merged_head: dict[str, torch.Tensor] = {}
        for k, ta in anc_head.items():
            if not ta.is_floating_point():
                merged_head[k] = ta.clone()
                continue
            ta_f32 = ta.float()
            val = w_head_anc * ta_f32
            for dh, w in don_heads:
                if w > 0.0:
                    val += w * dh[k].float()
            if wa is not None and apply_wise_to_head:
                val = (1.0 - wa) * ta_f32 + wa * val
            if not bool(torch.isfinite(val).all().item()):
                raise ValueError(f"Non-finite merged head tensor for {k!r}")
            merged_head[k] = val.to(dtype=torch.float32)
        save_file(merged_head, str(out_p / "joint_head.safetensors"))
        torch.save(merged_head, str(out_p / "decision_head.pt"))
    elif anc_pt_path.is_file():
        anc_head = torch.load(str(anc_pt_path), map_location="cpu", weights_only=True)
        don_heads = [
            (torch.load(str(d / "decision_head.pt"), map_location="cpu", weights_only=True), float(w))
            for d, w in clean_head_donors
        ]
        merged_head = {}
        for k, ta in anc_head.items():
            if not ta.is_floating_point():
                merged_head[k] = ta.clone()
                continue
            ta_f32 = ta.float()
            val = w_head_anc * ta_f32
            for dh, w in don_heads:
                if w > 0.0:
                    val += w * dh[k].float()
            if wa is not None and apply_wise_to_head:
                val = (1.0 - wa) * ta_f32 + wa * val
            merged_head[k] = val.to(dtype=torch.float32)
        torch.save(merged_head, str(out_p / "decision_head.pt"))

    return True


def dsbm_merge(
    anchor_dir: str | Path,
    donors: Sequence[tuple[str | Path, float]],
    split_layer: int,
    lo_alpha: float,
    out_dir: str | Path,
    head_donors: Sequence[tuple[str | Path, float]] | None = None,
    *,
    wise_alpha: float | None = None,
    apply_wise_to_head: bool = True,
) -> Path:
    """Depth-Stratified Basin Merge preserving lower encoder layers, embeddings & head calibration.

    Args:
        anchor_dir: Anchor checkpoint directory (contains ``model.safetensors``).
        donors: Sequence of ``(donor_ckpt_dir, weight)`` pairs for encoder merge.
        split_layer: Layer index below which weights stay anchored/interpolated by ``lo_alpha``.
        lo_alpha: Lower-layer donor blend factor in ``[0.0, 1.0]`` (0.0 = exact anchor freeze).
        out_dir: Output checkpoint directory.
        head_donors: Optional separate ``(donor_ckpt_dir, weight)`` pairs for decision head;
            defaults to ``donors`` when omitted.
        wise_alpha: Optional linear WiSE interpolation factor ``[0.0, 1.0]`` blending the
            DSBM result back toward ``anchor_dir`` (``(1 - wise_alpha)*anchor + wise_alpha*dsbm``).
        apply_wise_to_head: Whether ``wise_alpha`` also applies to the head (default True).
    """
    if split_layer < 0:
        raise ValueError(f"split_layer must be >= 0, got {split_layer}")
    lo_a = float(lo_alpha)
    if not (0.0 <= lo_a <= 1.0):
        raise ValueError(f"lo_alpha must lie in [0, 1], got {lo_alpha}")
    wa: float | None = None
    if wise_alpha is not None:
        wa = float(wise_alpha)
        if not (0.0 <= wa <= 1.0):
            raise ValueError(f"wise_alpha must lie in [0, 1], got {wise_alpha}")

    anc_dir = Path(anchor_dir)
    out_p = Path(out_dir)
    clean_donors = [(Path(d), float(w)) for d, w in donors]
    clean_donors, w_anc = _validate_merge_weights(clean_donors, "Donor")
    raw_head_donors = clean_donors if head_donors is None else [(Path(d), float(w)) for d, w in head_donors]
    clean_head_donors, w_head_anc = _validate_merge_weights(raw_head_donors, "Head donor")

    if not (anc_dir / "model.safetensors").is_file():
        raise FileNotFoundError(f"Missing model.safetensors in anchor_dir: {anc_dir}")

    out_p.mkdir(parents=True, exist_ok=True)
    for item in anc_dir.iterdir():
        if item.is_file() and item.name not in _SKIP_COPY_FILES:
            shutil.copy2(item, out_p / item.name)

    used_torch = _dsbm_merge_with_torch(
        anc_dir,
        clean_donors,
        w_anc,
        clean_head_donors,
        w_head_anc,
        split_layer,
        lo_a,
        wa,
        apply_wise_to_head,
        out_p,
    )
    if not used_torch:
        anc_enc, enc_dtypes = _load_safetensors_np_pure(anc_dir / "model.safetensors")
        don_encs = [(_load_safetensors_np_pure(d / "model.safetensors")[0], w) for d, w in clean_donors]

        anc_jh_path = anc_dir / "joint_head.safetensors"
        anc_head: dict[str, np.ndarray] | None = None
        head_dtypes: dict[str, str] | None = None
        don_heads: list[tuple[dict[str, np.ndarray], float]] | None = None
        if anc_jh_path.is_file():
            anc_head, head_dtypes = _load_safetensors_np_pure(anc_jh_path)
            don_heads = [(_load_safetensors_np_pure(d / "joint_head.safetensors")[0], w) for d, w in clean_head_donors]

        merged_enc, merged_head = dsbm_merge_state_dicts(
            anc_enc,
            don_encs,
            split_layer=split_layer,
            lo_alpha=lo_a,
            anchor_head=anc_head,
            head_donors=don_heads,
            wise_alpha=wa,
            apply_wise_to_head=apply_wise_to_head,
        )
        _save_safetensors_np_pure(merged_enc, out_p / "model.safetensors", st_dtypes=enc_dtypes)
        if merged_head is not None:
            _save_safetensors_np_pure(merged_head, out_p / "joint_head.safetensors", st_dtypes=head_dtypes)

    manifest = {
        "anchor_dir": str(anc_dir),
        "split_layer": int(split_layer),
        "lo_alpha": lo_a,
        "wise_alpha": wa,
        "apply_wise_to_head": bool(apply_wise_to_head),
        "anchor_weight": round(w_anc, 6),
        "head_anchor_weight": round(w_head_anc, 6),
        "donors": [(str(p), w) for p, w in clean_donors],
        "head_donors": [(str(p), w) for p, w in clean_head_donors],
        "backend": "torch" if used_torch else "numpy_pure",
    }
    (out_p / "dsbm_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_p


# -----------------------------------------------------------------------------
# 3. Cross-Domain & High-Anchor DSBM Sweep Generation
# -----------------------------------------------------------------------------


def _infer_subset_from_name(name: str) -> str:
    low = name.lower()
    if "arts_know" in low or "arts" in low or "know" in low:
        return "arts_know"
    if "lang_nli" in low or "lang" in low or "nli" in low:
        return "lang_nli"
    if "tools_retr" in low or "tool" in low or "retr" in low:
        return "tools_retr"
    if "jev" in low:
        return "jev_only"
    return "all"


def _arm_role(arm: Mapping[str, Any]) -> str:
    spec = arm.get("spec") if isinstance(arm.get("spec"), Mapping) else {}
    subset = str(spec.get("subset") or arm.get("subset") or _infer_subset_from_name(str(arm.get("name", ""))))
    max_seq = int(spec.get("max_seq_len") or arm.get("max_seq_len") or 1024)
    name_low = str(arm.get("name", "")).lower()
    if subset == "all" and (max_seq >= 2048 or "longctx" in name_low or "2048" in name_low):
        return "longctx"
    return subset


def _normalize_arm_record(
    arm: Mapping[str, Any],
    base_check_overall: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    ckpt_raw = arm.get("ckpt_dir")
    if not ckpt_raw:
        return None
    ov = arm.get("check_overall") if isinstance(arm.get("check_overall"), Mapping) else {}
    nll = float(ov.get("soft_nll", 0.0)) if ov else 0.0
    acc = float(ov.get("accuracy", 0.0)) if ov else 0.0
    ece = float(ov.get("ece", 0.0)) if ov else 0.0

    if "check_gain" in arm:
        check_gain = float(arm["check_gain"])
    elif base_check_overall is not None and "soft_nll" in base_check_overall:
        check_gain = float(base_check_overall["soft_nll"]) - nll
    else:
        check_gain = -nll

    if "ece_delta" in arm:
        ece_delta = float(arm["ece_delta"])
    elif base_check_overall is not None and "ece" in base_check_overall:
        ece_delta = ece - float(base_check_overall["ece"])
    else:
        ece_delta = 0.0

    if "acc_delta" in arm:
        acc_delta = float(arm["acc_delta"])
    elif base_check_overall is not None and "accuracy" in base_check_overall:
        acc_delta = acc - float(base_check_overall["accuracy"])
    else:
        acc_delta = 0.0

    if not (math.isfinite(check_gain) and math.isfinite(ece_delta) and math.isfinite(acc_delta)):
        return None

    return {
        "name": str(arm.get("name") or Path(str(ckpt_raw)).name),
        "ckpt_dir": Path(str(ckpt_raw)),
        "role": _arm_role(arm),
        "check_gain": round(check_gain, 6),
        "ece_delta": round(ece_delta, 6),
        "acc_delta": round(acc_delta, 6),
    }


def _collapse_and_scale_donors(
    weighted_arms: Sequence[tuple[Mapping[str, Any], float]],
    target_total_weight: float,
) -> list[tuple[Path, float]]:
    """Merges duplicate ckpt_dirs and scales weights exactly to ``target_total_weight``."""
    raw_sum = sum(max(0.0, float(w)) for _, w in weighted_arms)
    if raw_sum <= 0.0 or target_total_weight <= 0.0:
        return []
    merged: dict[Path, float] = {}
    order: list[Path] = []
    for arm, w in weighted_arms:
        if w <= 0.0:
            continue
        p = Path(arm["ckpt_dir"])
        scaled = float(w) * (target_total_weight / raw_sum)
        if p not in merged:
            merged[p] = scaled
            order.append(p)
        else:
            merged[p] += scaled

    out: list[tuple[Path, float]] = [(p, round(merged[p], 6)) for p in order]
    residual = round(target_total_weight - sum(w for _, w in out), 6)
    if out and abs(residual) > 0.0:
        max_idx = max(range(len(out)), key=lambda i: out[i][1])
        p_max, w_max = out[max_idx]
        out[max_idx] = (p_max, round(max(0.0, w_max + residual), 6))
    return [(p, w) for p, w in out if w > 0.0]


def generate_dsbm_sweep_specs(
    arm_results: Sequence[Mapping[str, Any]],
    *,
    base_check_overall: Mapping[str, Any] | None = None,
    max_ece_delta: float = 0.015,
    min_acc_delta: float = -0.010,
    max_specs: int = 10,
) -> list[DSBMSweepSpec]:
    """Generates a cross-domain, high-anchor DSBM sweep from raw arm results.

    Unlike naive top-2 ``check`` merging (which overfits ``tools_retr``/``arts_know``
    and bleeds ``language``), this selects the healthiest donor per domain
    (``arts_know``, ``lang_nli``, ``tools_retr``, ``all``/``longctx``, ``jev_only``)
    and constructs cross-domain merges across safe anchor weights (0.60, 0.70,
    0.80), higher split layers (12, 14, 16), strong head-anchor preservation
    (0.60..0.75), and linear WiSE anchor interpolation.
    """
    records = [
        rec
        for r in arm_results
        if (rec := _normalize_arm_record(r, base_check_overall)) is not None
    ]
    if not records:
        return []

    healthy = [
        r
        for r in records
        if r["ece_delta"] <= max_ece_delta and r["acc_delta"] >= min_acc_delta
    ]
    non_catastrophic = [
        r for r in records if r["ece_delta"] <= 0.05 and r["acc_delta"] >= -0.05
    ]
    pool = healthy or non_catastrophic or records

    def _rank_key(r: Mapping[str, Any]) -> tuple[float, float, float]:
        return (float(r["check_gain"]), -float(r["ece_delta"]), float(r["acc_delta"]))

    ranked_pool = sorted(pool, key=_rank_key, reverse=True)

    best_by_role: dict[str, dict[str, Any]] = {}
    for role in ("arts_know", "lang_nli", "tools_retr", "longctx", "all", "jev_only"):
        role_healthy = [r for r in healthy if r["role"] == role]
        role_any = [r for r in pool if r["role"] == role]
        cands = role_healthy or role_any
        if cands:
            best_by_role[role] = max(cands, key=_rank_key)

    broad_arm = (
        best_by_role.get("all")
        or best_by_role.get("longctx")
        or best_by_role.get("jev_only")
        or ranked_pool[0]
    )

    # Cross-domain donor group: arts_know + lang_nli + tools_retr + broad
    xdom_4_arms: list[tuple[dict[str, Any], float]] = []
    for role, rel_w in (
        ("arts_know", 1.0),
        ("lang_nli", 1.0),
        ("tools_retr", 1.0),
    ):
        if role in best_by_role:
            xdom_4_arms.append((best_by_role[role], rel_w))
    xdom_4_arms.append((broad_arm, 1.0))

    # Balanced head donors: anchor-preserving preference toward broad/lang/arts
    head_base_arms: list[tuple[dict[str, Any], float]] = [(broad_arm, 1.5)]
    if "longctx" in best_by_role and best_by_role["longctx"]["ckpt_dir"] != broad_arm["ckpt_dir"]:
        head_base_arms.append((best_by_role["longctx"], 1.0))
    if "lang_nli" in best_by_role:
        head_base_arms.append((best_by_role["lang_nli"], 0.8))
    if "arts_know" in best_by_role:
        head_base_arms.append((best_by_role["arts_know"], 0.7))

    # Broad-only group (all + longctx + jev_only)
    broad_group: list[tuple[dict[str, Any], float]] = []
    for role, rel_w in (("all", 1.2), ("longctx", 1.0), ("jev_only", 0.8)):
        if role in best_by_role:
            broad_group.append((best_by_role[role], rel_w))
    if not broad_group:
        broad_group.append((ranked_pool[0], 1.0))

    # 3-specialist cross-domain group
    spec3_arms: list[tuple[dict[str, Any], float]] = [
        (best_by_role[r], 1.0)
        for r in ("arts_know", "lang_nli", "tools_retr")
        if r in best_by_role
    ]

    # Top-2 diverse (different roles if possible)
    top0 = ranked_pool[0]
    top1 = next(
        (r for r in ranked_pool[1:] if r["role"] != top0["role"] and r["ckpt_dir"] != top0["ckpt_dir"]),
        ranked_pool[1] if len(ranked_pool) > 1 else None,
    )

    specs: list[DSBMSweepSpec] = []
    seen_sigs: set[tuple[Any, ...]] = set()

    def _add_spec(
        name: str,
        donor_arms: Sequence[tuple[dict[str, Any], float]],
        anchor_w: float,
        split_layer: int,
        lo_alpha: float,
        head_anchor_w: float,
        head_arms: Sequence[tuple[dict[str, Any], float]] | None = None,
        wise_alpha: float | None = None,
        strategy: str = "",
        rationale: str = "",
    ) -> None:
        donors = _collapse_and_scale_donors(donor_arms, 1.0 - anchor_w)
        if not donors:
            return
        h_arms = donor_arms if head_arms is None else head_arms
        h_donors = _collapse_and_scale_donors(h_arms, 1.0 - head_anchor_w)
        sig = (
            tuple((str(p), round(w, 4)) for p, w in donors),
            int(split_layer),
            round(lo_alpha, 4),
            tuple((str(p), round(w, 4)) for p, w in h_donors),
            round(wise_alpha, 4) if wise_alpha is not None else None,
        )
        if sig in seen_sigs:
            return
        seen_sigs.add(sig)
        eff_anc = round(1.0 - sum(w for _, w in donors), 6)
        eff_head_anc = round(1.0 - sum(w for _, w in h_donors), 6)
        specs.append(
            DSBMSweepSpec(
                name=name,
                donors=donors,
                split_layer=int(split_layer),
                lo_alpha=float(lo_alpha),
                head_donors=h_donors,
                wise_alpha=wise_alpha,
                anchor_weight=eff_anc,
                head_anchor_weight=eff_head_anc,
                strategy=strategy,
                rationale=rationale,
            )
        )

    # 1. Cross-domain 4-way @ anc=0.60, split=12, lo=0.0, head_anc=0.65
    _add_spec(
        "dsbm_xdom4_s12_lo0_anc60",
        xdom_4_arms,
        anchor_w=0.60,
        split_layer=12,
        lo_alpha=0.0,
        head_anchor_w=0.65,
        head_arms=head_base_arms,
        strategy="cross_domain_4way",
        rationale="Cross-domain 4-way (arts_know+lang_nli+tools_retr+broad) at anc=0.60, split=12.",
    )
    # 2. High-anchor cross-domain @ anc=0.70, split=14, lo=0.0, head_anc=0.70
    _add_spec(
        "dsbm_xdom4_s14_lo0_anc70",
        xdom_4_arms,
        anchor_w=0.70,
        split_layer=14,
        lo_alpha=0.0,
        head_anchor_w=0.70,
        head_arms=head_base_arms,
        strategy="safe_high_anchor",
        rationale="Safe high-anchor anc=0.70, split=14, head_anc=0.70 preventing language/arts drift.",
    )
    # 3. Ultra-safe high-anchor @ anc=0.80, split=14, lo=0.0, head_anc=0.75
    _add_spec(
        "dsbm_xdom4_s14_lo0_anc80",
        xdom_4_arms,
        anchor_w=0.80,
        split_layer=14,
        lo_alpha=0.0,
        head_anchor_w=0.75,
        head_arms=head_base_arms,
        strategy="safe_high_anchor",
        rationale="Ultra-safe high-anchor anc=0.80, split=14, head_anc=0.75.",
    )
    # 3b. Conservative high-anchor @ anc=0.85, split=14, lo=0.0, head_anc=0.85
    _add_spec(
        "dsbm_xdom4_s14_lo0_anc85",
        xdom_4_arms,
        anchor_w=0.85,
        split_layer=14,
        lo_alpha=0.0,
        head_anchor_w=0.85,
        head_arms=head_base_arms,
        strategy="safe_high_anchor",
        rationale="Conservative high-anchor anc=0.85, split=14, head_anc=0.85.",
    )
    # 3c. Minimal-drift high-anchor @ anc=0.90, split=16, lo=0.0, head_anc=0.90
    _add_spec(
        "dsbm_xdom4_s16_lo0_anc90",
        xdom_4_arms,
        anchor_w=0.90,
        split_layer=16,
        lo_alpha=0.0,
        head_anchor_w=0.90,
        head_arms=head_base_arms,
        strategy="safe_high_anchor",
        rationale="Minimal-drift high-anchor anc=0.90, split=16, head_anc=0.90.",
    )
    # 4. Deep split=16 with gentle lower adaptation & strong head anchor
    _add_spec(
        "dsbm_xdom4_s16_lo05_anc60_head70",
        xdom_4_arms,
        anchor_w=0.60,
        split_layer=16,
        lo_alpha=0.05,
        head_anchor_w=0.70,
        head_arms=head_base_arms,
        strategy="deep_split_head_anchor",
        rationale="Split layer 16 with lo_alpha=0.05 and strong head anchor 0.70.",
    )
    # 5. Broad + longctx + jev_only calibrated merge (zero specialist bias)
    _add_spec(
        "dsbm_broad_longctx_s12_lo0_anc60",
        broad_group,
        anchor_w=0.60,
        split_layer=12,
        lo_alpha=0.0,
        head_anchor_w=0.65,
        head_arms=broad_group,
        strategy="broad_all_longctx",
        rationale="Full-mix + long-context 2048 + Jev blend without narrow specialist drift.",
    )
    # 6. Cross-domain 3-specialist @ split=16, anc=0.65, broad head anchor 0.70
    if len(spec3_arms) >= 2:
        _add_spec(
            "dsbm_spec3_s16_lo0_anc65",
            spec3_arms,
            anchor_w=0.65,
            split_layer=16,
            lo_alpha=0.0,
            head_anchor_w=0.70,
            head_arms=head_base_arms,
            strategy="cross_domain_3spec",
            rationale="Balanced 3-domain specialists with split=16 and broad head anchor 0.70.",
        )
    # 7. WiSE linear anchor blend over anc=0.50 cross-domain DSBM (effective anchor=0.625)
    _add_spec(
        "dsbm_xdom_wise_s12_lo08_anc50_w75",
        xdom_4_arms,
        anchor_w=0.50,
        split_layer=12,
        lo_alpha=0.08,
        head_anchor_w=0.60,
        head_arms=head_base_arms,
        wise_alpha=0.75,
        strategy="wise_anchor_blend",
        rationale="Wave-6-style lo_alpha=0.08 anc=0.50 stabilized via wise_alpha=0.75.",
    )
    # 8. Diverse top-2 (enforcing cross-role pairing)
    if top1 is not None:
        _add_spec(
            "dsbm_diverse2_s12_lo08_anc60",
            [(top0, 1.0), (top1, 1.0)],
            anchor_w=0.60,
            split_layer=12,
            lo_alpha=0.08,
            head_anchor_w=0.65,
            head_arms=[(top0, 1.0), (broad_arm, 1.0)],
            strategy="diverse_top2",
            rationale="Top-2 cross-role donors at anc=0.60, split=12, lo_alpha=0.08.",
        )

    return specs[: max(1, int(max_specs))]


# -----------------------------------------------------------------------------
# 4. Stage-1 Shortlist & Stage-2 Promotion Gate
# -----------------------------------------------------------------------------


def _is_specialist_candidate(cand: Mapping[str, Any]) -> bool:
    subset = str(cand.get("subset") or (cand.get("spec") or {}).get("subset") or "")
    if subset in _SPECIALIST_SUBSETS:
        return True
    name_low = str(cand.get("name", "")).lower()
    return any(tok in name_low for tok in ("arts_know_spec", "lang_nli_spec", "tools_retr_spec"))


def select_stage2_shortlist(
    candidates: Sequence[Mapping[str, Any]],
    *,
    max_total: int = 4,
    max_dsbm: int = 3,
    max_raw: int = 1,
    max_ece_delta: float = 0.006,
    min_acc_delta: float = -0.003,
    min_dsbm_check_gain: float = -0.002,
    min_raw_check_gain: float = 0.001,
    allow_raw_specialists: bool = False,
) -> list[dict[str, Any]]:
    """Selects Stage-2 ``fixed-1k`` candidates with strict calibration & DSBM priority.

    By default excludes narrow raw specialist arms (which overfit Stage-1 ``check``
    and regress on ``fixed-1k`` / ``suite-0.3``) and reserves slots for both top
    ``check_gain`` DSBM merges and high-anchor safe DSBM merges (``anchor >= 0.65``).
    """
    healthy = [
        dict(c)
        for c in candidates
        if float(c.get("ece_delta", 0.0)) <= max_ece_delta
        and float(c.get("acc_delta", 0.0)) >= min_acc_delta
    ]
    if not healthy:
        return []

    dsbm_pool = sorted(
        [
            c
            for c in healthy
            if c.get("kind") == "dsbm"
            and float(c.get("check_gain", -999.0)) >= min_dsbm_check_gain
        ],
        key=lambda x: (-float(x.get("check_gain", 0.0)), float(x.get("ece_delta", 0.0))),
    )

    dsbm_short: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    if dsbm_pool and max_dsbm > 0:
        # Guarantee at least one safe high-anchor / cross-domain DSBM slot if eligible
        high_anc = [
            c
            for c in dsbm_pool
            if float(c.get("anchor_weight", 0.0)) >= 0.65
            or "anc70" in str(c.get("name", ""))
            or "anc80" in str(c.get("name", ""))
            or "wise" in str(c.get("name", ""))
        ]
        high_anc_names = {str(h.get("name", "")) for h in high_anc}
        for c in dsbm_pool:
            if len(dsbm_short) >= max_dsbm:
                break
            if (
                max_dsbm >= 2
                and len(dsbm_short) == max_dsbm - 1
                and high_anc
                and not any(str(x.get("name", "")) in high_anc_names for x in dsbm_short)
            ):
                pick = high_anc[0]
            else:
                pick = c
            name = str(pick.get("name", ""))
            if name not in seen_names:
                dsbm_short.append(pick)
                seen_names.add(name)

    raw_pool = sorted(
        [
            c
            for c in healthy
            if c.get("kind") == "raw_arm"
            and float(c.get("check_gain", -999.0)) >= min_raw_check_gain
            and (allow_raw_specialists or not _is_specialist_candidate(c))
        ],
        key=lambda x: (-float(x.get("check_gain", 0.0)), float(x.get("ece_delta", 0.0))),
    )
    raw_short = raw_pool[: max(0, int(max_raw))]

    combined = dsbm_short + raw_short
    return combined[: max(0, int(max_total))]


def _passes_di03_gate(
    cand: Mapping[str, Any],
    cur: Mapping[str, Any],
    *,
    min_skill_gain: float,
    max_area_drop: float,
    max_neg_area_sum: float,
    area_floors: Mapping[str, float] | None = None,
    pass_label: str = "promoted",
) -> tuple[bool, float, dict[str, float], str]:
    skill_gain = round(float(cand["balanced_skill"]) - float(cur["balanced_skill"]), 3)
    cur_areas = cur.get("areas") or {}
    cand_areas = cand.get("areas") or {}

    area_deltas: dict[str, float] = {}
    worst_drop = 0.0
    worst_area = ""
    neg_area_sum = 0.0

    for area_name, cur_val in cur_areas.items():
        if area_name not in cand_areas:
            cand_v = 0.0
        else:
            cand_v = float(cand_areas[area_name])
        delta = round(cand_v - float(cur_val), 4)
        area_deltas[str(area_name)] = delta
        if delta < worst_drop:
            worst_drop = delta
            worst_area = str(area_name)
        if delta < 0.0:
            neg_area_sum += abs(delta)

    if skill_gain < min_skill_gain - 1e-9:
        return (
            False,
            skill_gain,
            area_deltas,
            f"skill_gain {skill_gain:+.3f} < +{min_skill_gain:.2f}",
        )
    if worst_drop < -float(max_area_drop) - 1e-9:
        return (
            False,
            skill_gain,
            area_deltas,
            f"area {worst_area} dropped {worst_drop:+.4f} (< -{max_area_drop:.3f})",
        )
    if area_floors:
        for area_name, floor_delta in area_floors.items():
            if area_name in area_deltas and area_deltas[area_name] < float(floor_delta) - 1e-9:
                return (
                    False,
                    skill_gain,
                    area_deltas,
                    f"area {area_name} delta {area_deltas[area_name]:+.4f} < floor {float(floor_delta):+.4f}",
                )
    if neg_area_sum > float(max_neg_area_sum) + 1e-9:
        return (
            False,
            skill_gain,
            area_deltas,
            f"cumulative area drop {neg_area_sum:.4f} > max_neg_area_sum {max_neg_area_sum:.4f}",
        )
    return (
        True,
        skill_gain,
        area_deltas,
        f"{pass_label} +{skill_gain:.3f} (min_area_delta={worst_drop:+.4f})",
    )


def passes_fixed1k_gate(
    cand: Mapping[str, Any],
    cur: Mapping[str, Any],
    *,
    min_skill_gain: float = 0.05,
    max_area_drop: float = 0.003,
    max_neg_area_sum: float = 0.006,
    area_floors: Mapping[str, float] | None = None,
) -> tuple[bool, float, dict[str, float], str]:
    """Evaluates Stage-2 ``fixed-1k`` candidate against strict skill & per-area floors.

    Returns ``(passed, skill_gain, area_deltas, message)``.
    """
    return _passes_di03_gate(
        cand,
        cur,
        min_skill_gain=min_skill_gain,
        max_area_drop=max_area_drop,
        max_neg_area_sum=max_neg_area_sum,
        area_floors=area_floors,
        pass_label="promoted",
    )


def passes_full_di03_gate(
    cand: Mapping[str, Any],
    best_full: Mapping[str, Any],
    *,
    min_skill_gain: float = 0.01,
    max_area_drop: float = 0.005,
    max_neg_area_sum: float = 0.010,
    area_floors: Mapping[str, float] | None = None,
) -> tuple[bool, float, dict[str, float], str]:
    """Evaluates full official DI 0.3 ``suite-0.3`` candidate against best_full floors.

    Returns ``(passed, skill_gain, area_deltas, message)``.
    """
    return _passes_di03_gate(
        cand,
        best_full,
        min_skill_gain=min_skill_gain,
        max_area_drop=max_area_drop,
        max_neg_area_sum=max_neg_area_sum,
        area_floors=area_floors,
        pass_label="full_gate_passed",
    )


def choose_stage2_winner(
    stage2_evals: Sequence[Mapping[str, Any]],
    *,
    dsbm_preference_margin: float = 0.10,
) -> dict[str, Any] | None:
    """Chooses the winning Stage-2 candidate with DSBM preference & area-balance tiebreak."""
    passing = [dict(ev) for ev in stage2_evals if bool(ev.get("passed"))]
    if not passing:
        return None

    def _score_tuple(ev: Mapping[str, Any]) -> tuple[float, float, float, float]:
        fx = ev.get("fixed1k") or {}
        skill = float(fx.get("balanced_skill", 0.0))
        deltas = list((ev.get("area_deltas") or {}).values())
        min_d = min(deltas) if deltas else 0.0
        sum_d = sum(deltas) if deltas else 0.0
        ece_pen = abs(float(ev.get("ece_delta", 0.0)))
        return (skill, min_d, sum_d, -ece_pen)

    dsbm_pass = [ev for ev in passing if ev.get("kind") == "dsbm"]
    raw_pass = [ev for ev in passing if ev.get("kind") != "dsbm"]
    best_dsbm = max(dsbm_pass, key=_score_tuple) if dsbm_pass else None
    best_raw = max(raw_pass, key=_score_tuple) if raw_pass else None

    if best_dsbm is None:
        return best_raw
    if best_raw is None:
        return best_dsbm

    dsbm_skill = float((best_dsbm.get("fixed1k") or {}).get("balanced_skill", 0.0))
    raw_skill = float((best_raw.get("fixed1k") or {}).get("balanced_skill", 0.0))
    if dsbm_skill >= raw_skill - float(dsbm_preference_margin):
        return best_dsbm
    return best_raw


__all__ = [
    "DAEMON_ARM_SPECS",
    "DSBMSweepSpec",
    "build_daemon_arm_specs",
    "choose_stage2_winner",
    "dsbm_merge",
    "dsbm_merge_state_dicts",
    "generate_dsbm_sweep_specs",
    "passes_fixed1k_gate",
    "passes_full_di03_gate",
    "select_stage2_shortlist",
]
