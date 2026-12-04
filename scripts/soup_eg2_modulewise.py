#!/usr/bin/env python3
"""Module-wise grafting & TIES/WiSE-FT weight soup builder for `HerbEmbeddingGemma2`.

Separates modality-exclusive encoders and localization parameters from the shared
language trunk and decision head:
  - Modality-exclusive (`vision_tower.*`, `audio_tower.*`, `embed_vision.*`,
    `embed_audio.*`, `multi_modal_projector.*`, `box_head.*`): 100% grafted from
    the multimodal checkpoint (`--mm-ckpt`), preventing text-only KD dilution.
  - Shared language trunk (`language_model.*`): merged via `--mode alpha_lm`
    or `--mode ties_lm`.
  - Shared decision head (`head.*`, `span_head.*`, `logit_scale`): controlled
    explicitly via `--head-mode` (`mm_keep` -> `lm_only_graft` control;
    `match_lm` / `alpha` / `text_keep` -> `lm_plus_head_graft` arm).

Writes durable `hf://` source URIs + SHA-256 digests into `soup_manifest.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from safetensors.torch import load_file, save_file

MODALITY_EXCLUSIVE_BACKBONE_PREFIXES: tuple[str, ...] = (
    "vision_tower.",
    "audio_tower.",
    "embed_vision.",
    "embed_audio.",
    "multi_modal_projector.",
)
AUDIO_BACKBONE_PREFIXES: tuple[str, ...] = ("audio_tower.", "embed_audio.")
SHARED_LM_PREFIXES: tuple[str, ...] = ("language_model.",)
MODALITY_EXCLUSIVE_HEAD_PREFIXES: tuple[str, ...] = ("box_head.",)
SHARED_HEAD_PREFIXES: tuple[str, ...] = ("head.", "span_head.")
SHARED_HEAD_EXACT: frozenset[str] = frozenset({"logit_scale"})


def is_audio_backbone_tensor(rel_file: str, key: str) -> bool:
    """Return True if ``key`` belongs to audio encoders/projectors in ``backbone/model.safetensors``."""
    if rel_file != "backbone/model.safetensors":
        return False
    norm_key = key[len("backbone.") :] if key.startswith("backbone.") else key
    return norm_key.startswith(AUDIO_BACKBONE_PREFIXES)


def sha256_file(path: Path, *, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file using streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def collect_ckpt_digests(ckpt_dir: Path) -> dict[str, str]:
    """Return relative-path -> SHA-256 digests for standard EG2 checkpoint artifacts."""
    rels = (
        "backbone/config.json",
        "backbone/model.safetensors",
        "herb_eg2_config.json",
        "herb_eg2_heads.safetensors",
    )
    out: dict[str, str] = {}
    for rel in rels:
        p = ckpt_dir / rel
        if p.is_file():
            out[rel] = sha256_file(p)
    return out


def classify_eg2_tensor(rel_file: str, key: str) -> str:
    """Partition each EG2 checkpoint tensor into `modality_exclusive`, `shared_lm`, or `shared_head`."""
    norm_key = key[len("backbone.") :] if key.startswith("backbone.") else key
    if rel_file == "backbone/model.safetensors":
        if norm_key.startswith(MODALITY_EXCLUSIVE_BACKBONE_PREFIXES):
            return "modality_exclusive"
        if norm_key.startswith(SHARED_LM_PREFIXES):
            return "shared_lm"
        raise ValueError(f"Unclassified tensor key {key!r} in {rel_file}")
    if rel_file == "herb_eg2_heads.safetensors":
        if key.startswith(MODALITY_EXCLUSIVE_HEAD_PREFIXES):
            return "modality_exclusive"
        if key.startswith(SHARED_HEAD_PREFIXES) or key in SHARED_HEAD_EXACT:
            return "shared_head"
        raise ValueError(f"Unclassified tensor key {key!r} in {rel_file}")
    raise ValueError(f"Unsupported safetensors file {rel_file!r}")


def _trim_by_magnitude_fp64(delta: torch.Tensor, density: float) -> torch.Tensor:
    """Keep top `density` fraction by absolute magnitude in FP64 (TIES trimming step)."""
    if density >= 1.0 or delta.numel() <= 1:
        return delta
    if density <= 0.0:
        return torch.zeros_like(delta)
    flat = delta.abs().reshape(-1)
    k = max(1, min(flat.numel(), int(round(float(density) * flat.numel()))))
    if k >= flat.numel():
        return delta
    # Exact kth largest threshold via kthvalue (1-indexed smallest).
    thresh = torch.kthvalue(flat, flat.numel() - k + 1).values
    return torch.where(delta.abs() >= thresh, delta, torch.zeros_like(delta))


def merge_tensor_alpha(
    text_t: torch.Tensor,
    mm_t: torch.Tensor,
    *,
    alpha_mm: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute FP64 linear interpolation `(1 - alpha_mm) * text + alpha_mm * mm`."""
    if not text_t.is_floating_point() or not mm_t.is_floating_point():
        return (mm_t if float(alpha_mm) >= 0.5 else text_t).clone()
    if not torch.isfinite(text_t).all() or not torch.isfinite(mm_t).all():
        raise ValueError("Encountered non-finite tensor weight during alpha merge.")
    a = float(alpha_mm)
    merged = (1.0 - a) * text_t.to(torch.float64) + a * mm_t.to(torch.float64)
    return merged.to(dtype=out_dtype)


def merge_tensor_ties(
    base_t: torch.Tensor,
    text_t: torch.Tensor,
    mm_t: torch.Tensor,
    *,
    lambda_text: float,
    lambda_mm: float,
    trim_density: float = 0.80,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, int]:
    """Compute TIES-style sign-resolved task arithmetic relative to `base_t` in FP64.

    1. Compute deltas `delta_text = text - base`, `delta_mm = mm - base`.
    2. Trim small magnitude deltas per task to `trim_density`.
    3. Elect consensus sign `sign(lambda_text * d_text + lambda_mm * d_mm)`.
    4. Keep only trimmed entries agreeing in sign with the elected consensus and add
       `base + lambda_text * aligned_text + lambda_mm * aligned_mm`.

    Returns `(merged_tensor, sign_conflict_count)`.
    """
    if not text_t.is_floating_point() or not mm_t.is_floating_point() or not base_t.is_floating_point():
        return text_t.clone(), 0
    if not (torch.isfinite(base_t).all() and torch.isfinite(text_t).all() and torch.isfinite(mm_t).all()):
        raise ValueError("Encountered non-finite tensor weight during TIES merge.")

    b64 = base_t.to(torch.float64)
    d_text = _trim_by_magnitude_fp64(text_t.to(torch.float64) - b64, trim_density)
    d_mm = _trim_by_magnitude_fp64(mm_t.to(torch.float64) - b64, trim_density)

    weighted_sum = float(lambda_text) * d_text + float(lambda_mm) * d_mm
    elected_sign = torch.sign(weighted_sum)
    sign_text = torch.sign(d_text)
    sign_mm = torch.sign(d_mm)

    conflicts = int(((sign_text * sign_mm) < 0).sum().item())
    keep_text = (elected_sign != 0) & (sign_text == elected_sign)
    keep_mm = (elected_sign != 0) & (sign_mm == elected_sign)

    merged = b64 + float(lambda_text) * torch.where(keep_text, d_text, torch.zeros_like(d_text))
    merged = merged + float(lambda_mm) * torch.where(keep_mm, d_mm, torch.zeros_like(d_mm))
    return merged.to(dtype=out_dtype), conflicts


def _average_text_state_dicts(
    text_dirs: Sequence[Path],
    text_weights: Sequence[float],
    rel_file: str,
) -> dict[str, torch.Tensor]:
    """Form FP64 weighted average over one or more text checkpoints preserving `dirs[0]` dtype."""
    w_sum = float(sum(float(w) for w in text_weights))
    if w_sum <= 0.0:
        raise ValueError(f"text_weights must sum to > 0, got {text_weights!r}")
    norm_w = [float(w) / w_sum for w in text_weights]
    sds = [load_file(str(d / rel_file), device="cpu") for d in text_dirs]
    if len(sds) == 1:
        return sds[0]
    out: dict[str, torch.Tensor] = {}
    for k, t0 in sds[0].items():
        if not t0.is_floating_point():
            out[k] = t0.clone()
            continue
        acc = torch.zeros_like(t0, dtype=torch.float64)
        for w_i, sd in zip(norm_w, sds):
            if k not in sd or sd[k].shape != t0.shape:
                raise KeyError(f"Shape/key mismatch across text checkpoints for {rel_file}:{k}")
            acc.add_(sd[k].to(torch.float64), alpha=w_i)
        out[k] = acc.to(dtype=t0.dtype)
    return out


def _resolve_out_dtype(requested: str, text_t: torch.Tensor, mm_t: torch.Tensor) -> torch.dtype:
    mode = str(requested).strip().lower()
    if mode == "auto":
        return text_t.dtype
    if mode == "mm":
        return mm_t.dtype
    if mode in ("bf16", "bfloat16"):
        return torch.bfloat16
    if mode in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"Unsupported out_dtype: {requested!r}")


def _validate_durable_uris(uris: Sequence[str], *, require_durable: bool) -> None:
    if not require_durable:
        return
    for u in uris:
        if not str(u).startswith("hf://"):
            raise ValueError(f"Manifest URI must be durable hf:// URI (got {u!r}).")


def _merge_lm_tensor(
    t_t: torch.Tensor,
    m_t: torch.Tensor,
    b_t: torch.Tensor | None,
    *,
    rel: str,
    key: str,
    mode_norm: str,
    alpha_mm_lm: float,
    ties_lambda_text: float,
    ties_lambda_mm: float,
    ties_trim_density: float,
    target_dt: torch.dtype,
) -> tuple[torch.Tensor, int]:
    """Merge a shared LM-style tensor via alpha interpolation or TIES."""
    if mode_norm == "alpha_lm":
        return merge_tensor_alpha(t_t, m_t, alpha_mm=float(alpha_mm_lm), out_dtype=target_dt), 0
    if b_t is None or b_t.shape != t_t.shape:
        raise ValueError(f"Base shape mismatch on {rel}:{key}: base={None if b_t is None else tuple(b_t.shape)} vs text={tuple(t_t.shape)}")
    return merge_tensor_ties(
        b_t,
        t_t,
        m_t,
        lambda_text=float(ties_lambda_text),
        lambda_mm=float(ties_lambda_mm),
        trim_density=float(ties_trim_density),
        out_dtype=target_dt,
    )


def _merge_policy_tensor(
    policy: str,
    t_t: torch.Tensor,
    m_t: torch.Tensor,
    b_t: torch.Tensor | None,
    *,
    rel: str,
    key: str,
    mode_norm: str,
    alpha_mm_lm: float,
    alpha_mm_policy: float,
    ties_lambda_text: float,
    ties_lambda_mm: float,
    ties_trim_density: float,
    target_dt: torch.dtype,
) -> tuple[torch.Tensor, int]:
    """Resolve `mm_keep`, `text_keep`, `alpha`, or `match_lm` merge policy for head/audio groups."""
    if policy == "mm_keep":
        return (m_t.to(dtype=target_dt).clone() if m_t.is_floating_point() else m_t.clone()), 0
    if policy == "text_keep":
        return (t_t.to(dtype=target_dt).clone() if t_t.is_floating_point() else t_t.clone()), 0
    if policy == "alpha":
        return merge_tensor_alpha(t_t, m_t, alpha_mm=float(alpha_mm_policy), out_dtype=target_dt), 0
    return _merge_lm_tensor(
        t_t,
        m_t,
        b_t,
        rel=rel,
        key=key,
        mode_norm=mode_norm,
        alpha_mm_lm=alpha_mm_lm,
        ties_lambda_text=ties_lambda_text,
        ties_lambda_mm=ties_lambda_mm,
        ties_trim_density=ties_trim_density,
        target_dt=target_dt,
    )


def _paths_overlap(a: Path, b: Path) -> bool:
    """Return True if resolved paths ``a`` and ``b`` are equal or in a parent-child relation."""
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def _assert_disjoint_output_dir(out: Path, inputs: Sequence[tuple[str, Path]]) -> None:
    """Reject ``out`` if it equals, contains, or lies inside any source checkpoint dir."""
    for label, src in inputs:
        if _paths_overlap(out, src):
            raise ValueError(
                f"Output directory {out} overlaps with input {label} directory {src}; "
                "use a disjoint output directory."
            )


def _validate_output_destination(out: Path) -> None:
    """Reject non-directory targets or concrete directories before any staging/moves occur."""
    if (out.exists() or out.is_symlink()) and not out.is_dir():
        raise ValueError(f"Output destination exists and is not a directory: {out}")
    if out.exists() and not out.is_symlink():
        raise ValueError(
            "Output destination exists as a concrete directory; remove it or pass a fresh "
            f"path/symlink pointer for atomic versioned publishing: {out}"
        )


def _finalize_staged_dir(stage_dir: Path, out: Path) -> Path:
    """Publish ``stage_dir`` into an immutable sibling dir and atomically swap symlink ``out``."""
    import os
    import time
    import uuid

    _validate_output_destination(out)
    stamp = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    versioned_dir = out.parent / f".{out.name}.v.{stamp}"
    tmp_link = out.parent / f".{out.name}.ptr.{stamp}"
    os.chmod(stage_dir, 0o755)
    stage_dir.rename(versioned_dir)
    try:
        os.symlink(versioned_dir.name, tmp_link)
        os.replace(tmp_link, out)
    except Exception:
        if tmp_link.is_symlink() or tmp_link.exists():
            tmp_link.unlink(missing_ok=True)
        if versioned_dir.exists():
            shutil.rmtree(versioned_dir, ignore_errors=True)
        raise
    return versioned_dir


def _effective_policy_alpha(policy: str, *, mode_norm: str, alpha_mm_lm: float, alpha_mm_policy: float) -> float | None:
    if policy == "mm_keep":
        return 1.0
    if policy == "text_keep":
        return 0.0
    if policy == "alpha":
        return float(alpha_mm_policy)
    return float(alpha_mm_lm) if mode_norm == "alpha_lm" else None


def build_modulewise_soup(
    *,
    text_ckpts: Sequence[Path],
    text_weights: Sequence[float] | None,
    mm_ckpt: Path,
    out_dir: Path,
    mode: str = "alpha_lm",
    alpha_mm_lm: float = 0.0,
    head_mode: str = "mm_keep",
    alpha_mm_head: float = 1.0,
    audio_mode: str = "mm_keep",
    alpha_mm_audio: float = 1.0,
    base_ckpt: Path | None = None,
    ties_lambda_text: float = 1.0,
    ties_lambda_mm: float = 0.15,
    ties_trim_density: float = 0.80,
    out_dtype: str = "auto",
    reset_calibration: bool = True,
    text_uris: Sequence[str] | None = None,
    mm_uri: str | None = None,
    base_uri: str | None = None,
    require_durable_uris: bool = False,
    arm_label: str | None = None,
) -> dict[str, Any]:
    """Merge EG2 checkpoints with 100% vision/box graft and configurable LM, head, and audio policies."""
    if not text_ckpts:
        raise ValueError("At least one --text-ckpt is required.")
    t_dirs = [Path(p).expanduser().resolve() for p in text_ckpts]
    t_weights = list(text_weights) if text_weights is not None else [1.0 / len(t_dirs)] * len(t_dirs)
    if len(t_weights) != len(t_dirs):
        raise ValueError("text_weights length must match text_ckpts length.")

    m_dir = Path(mm_ckpt).expanduser().resolve()
    b_dir = Path(base_ckpt).expanduser().resolve() if base_ckpt is not None else None
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("alpha_lm", "ties_lm"):
        raise ValueError(f"Unsupported mode: {mode!r}")
    if mode_norm == "ties_lm" and b_dir is None:
        raise ValueError("--base-ckpt is required when --mode ties_lm.")

    valid_policies = ("mm_keep", "match_lm", "alpha", "text_keep")
    h_mode = str(head_mode).strip().lower()
    if h_mode not in valid_policies:
        raise ValueError(f"Unsupported head_mode: {head_mode!r}")
    a_mode = str(audio_mode).strip().lower()
    if a_mode not in valid_policies:
        raise ValueError(f"Unsupported audio_mode: {audio_mode!r}")

    eff_text_uris = list(text_uris) if text_uris else [str(d) for d in t_dirs]
    if len(eff_text_uris) != len(t_dirs):
        raise ValueError("text_uris length must match text_ckpts length.")
    eff_mm_uri = mm_uri if mm_uri else str(m_dir)
    eff_base_uri = base_uri if base_uri else (str(b_dir) if b_dir is not None else None)
    check_uris = eff_text_uris + [eff_mm_uri] + ([eff_base_uri] if eff_base_uri is not None else [])
    _validate_durable_uris(check_uris, require_durable=require_durable_uris)

    import os

    raw_abs = Path(os.path.abspath(Path(out_dir).expanduser()))
    out = (raw_abs.parent.resolve() / raw_abs.name) if raw_abs.name else raw_abs.resolve()
    input_checks: list[tuple[str, Path]] = [(f"text_ckpt[{idx}]", d) for idx, d in enumerate(t_dirs)]
    input_checks.append(("mm_ckpt", m_dir))
    if b_dir is not None:
        input_checks.append(("base_ckpt", b_dir))
    _assert_disjoint_output_dir(out, input_checks)
    if out.is_symlink():
        _assert_disjoint_output_dir(out.resolve(), input_checks)
    _validate_output_destination(out)

    out.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{out.name}.staging.", dir=str(out.parent)))
    try:
        (stage_dir / "backbone").mkdir(parents=True, exist_ok=True)

        # Preserve structural backbone & EG2 config from the multimodal checkpoint so box/audio/vision specs stay intact.
        for cfg_name in ("backbone/config.json", "herb_eg2_config.json"):
            src_cfg = m_dir / cfg_name if (m_dir / cfg_name).is_file() else t_dirs[0] / cfg_name
            if src_cfg.is_file():
                shutil.copy2(src_cfg, stage_dir / cfg_name)

        if reset_calibration and (stage_dir / "herb_eg2_config.json").is_file():
            cfg_obj = json.loads((stage_dir / "herb_eg2_config.json").read_text(encoding="utf-8"))
            cfg_obj["cal_a"] = [0.0, 0.0, 0.0]
            cfg_obj["cal_b"] = [0.0, 0.0, 0.0]
            (stage_dir / "herb_eg2_config.json").write_text(json.dumps(cfg_obj, indent=2) + "\n", encoding="utf-8")

        partition_counts = {"modality_exclusive": 0, "shared_lm": 0, "shared_head": 0}
        ties_conflict_elements = 0

        for rel in ("herb_eg2_heads.safetensors", "backbone/model.safetensors"):
            sd_text = _average_text_state_dicts(t_dirs, t_weights, rel)
            sd_mm = load_file(str(m_dir / rel), device="cpu")
            sd_base = load_file(str(b_dir / rel), device="cpu") if b_dir is not None else None

            # Iterate union in mm order, ensuring every key matches shape between sources.
            keys = list(sd_mm.keys())
            if set(keys) != set(sd_text.keys()):
                missing_t = sorted(set(keys) - set(sd_text.keys()))
                extra_t = sorted(set(sd_text.keys()) - set(keys))
                raise KeyError(f"Key mismatch in {rel}: missing_in_text={missing_t[:5]}, extra_in_text={extra_t[:5]}")

            merged_sd: dict[str, torch.Tensor] = {}
            for k in keys:
                t_t = sd_text[k]
                m_t = sd_mm[k]
                if t_t.shape != m_t.shape:
                    raise ValueError(f"Shape mismatch on {rel}:{k}: text={tuple(t_t.shape)} vs mm={tuple(m_t.shape)}")
                target_dt = _resolve_out_dtype(out_dtype, t_t, m_t)
                group = classify_eg2_tensor(rel, k)
                partition_counts[group] += 1
                b_t = sd_base[k] if sd_base is not None else None

                if group == "modality_exclusive":
                    if is_audio_backbone_tensor(rel, k):
                        val, n_conf = _merge_policy_tensor(
                            a_mode,
                            t_t,
                            m_t,
                            b_t,
                            rel=rel,
                            key=k,
                            mode_norm=mode_norm,
                            alpha_mm_lm=float(alpha_mm_lm),
                            alpha_mm_policy=float(alpha_mm_audio),
                            ties_lambda_text=float(ties_lambda_text),
                            ties_lambda_mm=float(ties_lambda_mm),
                            ties_trim_density=float(ties_trim_density),
                            target_dt=target_dt,
                        )
                        merged_sd[k] = val
                        ties_conflict_elements += n_conf
                    else:
                        merged_sd[k] = m_t.to(dtype=target_dt).clone() if m_t.is_floating_point() else m_t.clone()
                    continue

                if group == "shared_head":
                    val, n_conf = _merge_policy_tensor(
                        h_mode,
                        t_t,
                        m_t,
                        b_t,
                        rel=rel,
                        key=k,
                        mode_norm=mode_norm,
                        alpha_mm_lm=float(alpha_mm_lm),
                        alpha_mm_policy=float(alpha_mm_head),
                        ties_lambda_text=float(ties_lambda_text),
                        ties_lambda_mm=float(ties_lambda_mm),
                        ties_trim_density=float(ties_trim_density),
                        target_dt=target_dt,
                    )
                    merged_sd[k] = val
                    ties_conflict_elements += n_conf
                    continue

                val, n_conf = _merge_lm_tensor(
                    t_t,
                    m_t,
                    b_t,
                    rel=rel,
                    key=k,
                    mode_norm=mode_norm,
                    alpha_mm_lm=float(alpha_mm_lm),
                    ties_lambda_text=float(ties_lambda_text),
                    ties_lambda_mm=float(ties_lambda_mm),
                    ties_trim_density=float(ties_trim_density),
                    target_dt=target_dt,
                )
                merged_sd[k] = val
                ties_conflict_elements += n_conf

            save_file(merged_sd, str(stage_dir / rel))

        arm_type = "lm_only_graft" if h_mode == "mm_keep" else "lm_plus_head_graft"
        text_sources = [
            {
                "uri": uri,
                "weight": round(float(w) / float(sum(t_weights)), 6),
                "sha256": collect_ckpt_digests(d),
            }
            for uri, w, d in zip(eff_text_uris, t_weights, t_dirs)
        ]
        manifest: dict[str, Any] = {
            "schema_version": "eg2_modulewise_soup_v1",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "arm_label": arm_label or out.name,
            "arm_type": arm_type,
            "mode": mode_norm,
            "head_mode": h_mode,
            "audio_mode": a_mode,
            "alpha_mm_lm": float(alpha_mm_lm) if mode_norm == "alpha_lm" else None,
            "alpha_mm_head": _effective_policy_alpha(h_mode, mode_norm=mode_norm, alpha_mm_lm=alpha_mm_lm, alpha_mm_policy=alpha_mm_head),
            "alpha_mm_audio": _effective_policy_alpha(a_mode, mode_norm=mode_norm, alpha_mm_lm=alpha_mm_lm, alpha_mm_policy=alpha_mm_audio),
            "ties": {
                "lambda_text": float(ties_lambda_text),
                "lambda_mm": float(ties_lambda_mm),
                "trim_density": float(ties_trim_density),
                "sign_conflict_elements": int(ties_conflict_elements),
            }
            if mode_norm == "ties_lm"
            else None,
            "out_dtype": out_dtype,
            "reset_calibration": bool(reset_calibration),
            "partition_tensor_counts": partition_counts,
            "sources": {
                "text_checkpoints": text_sources,
                "mm_checkpoint": {"uri": eff_mm_uri, "sha256": collect_ckpt_digests(m_dir)},
                "base_checkpoint": {"uri": eff_base_uri, "sha256": collect_ckpt_digests(b_dir)} if b_dir is not None else None,
            },
            "output_sha256": collect_ckpt_digests(stage_dir),
        }
        (stage_dir / "soup_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        _finalize_staged_dir(stage_dir, out)
        return manifest
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text-ckpt", type=Path, nargs="+", required=True, help="One or more text-KD checkpoints.")
    p.add_argument("--text-weight", type=float, nargs="+", default=None, help="Optional weights matching --text-ckpt.")
    p.add_argument("--mm-ckpt", type=Path, required=True, help="Multimodal source checkpoint (e.g. c2_mm_step600).")
    p.add_argument("--base-ckpt", type=Path, default=None, help="Shared ancestor base checkpoint for --mode ties_lm.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--arm-label", type=str, default=None)
    p.add_argument("--mode", type=str, default="alpha_lm", choices=("alpha_lm", "ties_lm"))
    p.add_argument("--alpha-mm-lm", type=float, default=0.0, help="MM blend weight for language_model.* in alpha_lm.")
    p.add_argument(
        "--head-mode",
        type=str,
        default="mm_keep",
        choices=("mm_keep", "match_lm", "alpha", "text_keep"),
        help="Control policy for HybridSetAttentionHead (`head.*`, `span_head.*`, `logit_scale`).",
    )
    p.add_argument("--alpha-mm-head", type=float, default=1.0, help="MM blend weight for head when --head-mode alpha.")
    p.add_argument(
        "--audio-mode",
        type=str,
        default="mm_keep",
        choices=("mm_keep", "match_lm", "alpha", "text_keep"),
        help="Control policy for audio_tower.* and embed_audio.* (vision/box stay 100%% MM).",
    )
    p.add_argument("--alpha-mm-audio", type=float, default=1.0, help="MM blend weight for audio when --audio-mode alpha.")
    p.add_argument("--ties-lambda-text", type=float, default=1.0)
    p.add_argument("--ties-lambda-mm", type=float, default=0.15)
    p.add_argument("--ties-trim-density", type=float, default=0.80)
    p.add_argument("--out-dtype", type=str, default="auto", choices=("auto", "mm", "bf16", "fp32"))
    p.add_argument("--keep-calibration", action="store_true", help="Preserve MM config cal_a/cal_b instead of zeroing.")
    p.add_argument("--text-uri", type=str, nargs="+", default=None, help="Durable hf:// URI(s) for text checkpoints.")
    p.add_argument("--mm-uri", type=str, default=None, help="Durable hf:// URI for mm checkpoint.")
    p.add_argument("--base-uri", type=str, default=None, help="Durable hf:// URI for base checkpoint.")
    p.add_argument("--require-durable-uris", action="store_true", help="Reject non-hf:// URIs in soup_manifest.json.")
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    manifest = build_modulewise_soup(
        text_ckpts=args.text_ckpt,
        text_weights=args.text_weight,
        mm_ckpt=args.mm_ckpt,
        out_dir=args.out_dir,
        mode=args.mode,
        alpha_mm_lm=float(args.alpha_mm_lm),
        head_mode=args.head_mode,
        alpha_mm_head=float(args.alpha_mm_head),
        audio_mode=args.audio_mode,
        alpha_mm_audio=float(args.alpha_mm_audio),
        base_ckpt=args.base_ckpt,
        ties_lambda_text=float(args.ties_lambda_text),
        ties_lambda_mm=float(args.ties_lambda_mm),
        ties_trim_density=float(args.ties_trim_density),
        out_dtype=args.out_dtype,
        reset_calibration=not bool(args.keep_calibration),
        text_uris=args.text_uri,
        mm_uri=args.mm_uri,
        base_uri=args.base_uri,
        require_durable_uris=bool(args.require_durable_uris),
        arm_label=args.arm_label,
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
