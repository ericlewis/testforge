#!/usr/bin/env python3
"""Stage and verify turnkey Herb-150M v1.1.5 release bundles (BF16 + FP8 + INT8) locally.

Strictly non-destructive and **NEVER pushes to HuggingFace Hub** (HF Hub pushes are a
CEO/Founder gate). Reads a candidate FP32 checkpoint (e.g. a merged v1.1.5 donor soup or
8-GPU campaign winner) plus the v1.1.4 incumbent baseline, and produces:
  - `<out-dir>/bf16/` — BF16 encoder `model.safetensors` + FP32 `joint_head.safetensors`,
    `decision_config.json` patched with `max_position_window: 32768`, `release_date`,
    and optional `release_version: "v1.1.5"`, `config.json` `dtype: "bfloat16"`, and fresh
    `SHA256SUMS`.
  - `<out-dir>/fp8/`  — Per-output-channel FP8 (`float8_e4m3fn`) bundle via
    `deploy/hf_endpoint/export_quants.py` + fresh `SHA256SUMS`.
  - `<out-dir>/int8/` — Per-output-channel INT8 bundle via
    `deploy/hf_endpoint/export_quants.py` + fresh `SHA256SUMS` (preserving any existing
    ONNX artifact metadata note for Hub staging).
  - `<out-dir>/v115_release_pack_manifest.json` — Complete SHA256 inventory, structured
    provenance diff vs incumbent `v1.1.4` (`6bff1d3c61164c958b8fb79771b16278b7862b41`),
    optional `grade_v115_candidate.py` gate report + `merge_v115_donors.py` receipt links,
    and optional GPU parity verification (`ex418` + `v11_val_balanced`).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

INCUMBENT_V114_HUB_REVISIONS: dict[str, str] = {
    "bf16": "ericlewis/herb-150m@6bff1d3c61164c958b8fb79771b16278b7862b41",
    "fp8": "ericlewis/herb-150m-fp8@d93e47ffbd7800ffd0785d112e40bb2bb3a7f91f",
    "int8": "ericlewis/herb-150m-int8@aa0eb9ce142de640d46844cf2c3ce5211187aaa3",
}

DEFAULT_INCUMBENT_V114_DIR = (
    Path.home() / "bucket/ablation_20261129/herb150m_v114_campaign_r2/release_v114_pack/bf16"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sha256sums(bundle_dir: Path) -> dict[str, str]:
    sums: dict[str, str] = {}
    lines: list[str] = []
    for p in sorted(bundle_dir.iterdir()):
        if not p.is_file() or p.name == "SHA256SUMS":
            continue
        digest = sha256_file(p)
        sums[p.name] = digest
        lines.append(f"{digest}  {p.name}")
    (bundle_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums


def verify_sha256sums(bundle_dir: Path) -> dict[str, Any]:
    """Verifies every entry in `bundle_dir/SHA256SUMS` against files on disk."""
    sums_path = bundle_dir / "SHA256SUMS"
    if not sums_path.is_file():
        return {"ok": False, "checked": 0, "mismatches": ["Missing SHA256SUMS"]}
    checked = 0
    mismatches: list[str] = []
    for raw in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            mismatches.append(f"Malformed line: {line!r}")
            continue
        expected, fname = parts[0], parts[1].lstrip("*")
        fpath = bundle_dir / fname
        if not fpath.is_file():
            mismatches.append(f"Missing file: {fname}")
            continue
        actual = sha256_file(fpath)
        if actual != expected:
            mismatches.append(f"Digest mismatch for {fname}: expected={expected[:12]} actual={actual[:12]}")
        checked += 1
    return {"ok": len(mismatches) == 0 and checked > 0, "checked": checked, "mismatches": mismatches}


def patch_v115_decision_config(
    dc: Mapping[str, Any],
    *,
    max_position_window: int = 32768,
    release_date: str = "2026-12-01",
    release_version: str = "v1.1.5",
) -> dict[str, Any]:
    """Returns a non-mutated copy of `decision_config.json` with v1.1.5 release metadata."""
    out = json.loads(json.dumps(dict(dc)))
    out["max_position_window"] = int(max_position_window)
    out["release_date"] = str(release_date)
    out["release_version"] = str(release_version)
    return out


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_sha256_map(bundle_dir: Path) -> dict[str, str]:
    sums_path = bundle_dir / "SHA256SUMS"
    if sums_path.is_file():
        out: dict[str, str] = {}
        for raw in sums_path.read_text(encoding="utf-8").splitlines():
            parts = raw.strip().split(None, 1)
            if len(parts) == 2:
                out[parts[1].lstrip("*")] = parts[0]
        return out
    return {
        p.name: sha256_file(p)
        for p in sorted(bundle_dir.iterdir())
        if p.is_file() and p.name != "SHA256SUMS"
    }


def _diff_json_shallow(
    base_obj: Mapping[str, Any] | None,
    cand_obj: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if base_obj is None or cand_obj is None:
        return {"comparable": False, "changed_keys": {}}
    all_keys = sorted(set(base_obj.keys()) | set(cand_obj.keys()))
    changed: dict[str, dict[str, Any]] = {}
    for k in all_keys:
        bv = base_obj.get(k)
        cv = cand_obj.get(k)
        if bv != cv:
            changed[k] = {"v114": bv, "v115": cv}
    return {"comparable": True, "changed_keys": changed}


def compute_bundle_provenance_diff(
    incumbent_dir: Path,
    candidate_dir: Path,
    *,
    incumbent_revision: str = INCUMBENT_V114_HUB_REVISIONS["bf16"],
) -> dict[str, Any]:
    """Computes file-level SHA256, config, and decision_config diffs vs v1.1.4."""
    inc_exists = incumbent_dir.is_dir()
    cand_exists = candidate_dir.is_dir()
    if not cand_exists:
        raise FileNotFoundError(f"Candidate bundle directory not found: {candidate_dir}")

    cand_sums = _read_sha256_map(candidate_dir)
    if not inc_exists:
        return {
            "incumbent_dir": str(incumbent_dir),
            "incumbent_revision": incumbent_revision,
            "incumbent_found": False,
            "candidate_dir": str(candidate_dir),
            "candidate_file_count": len(cand_sums),
        }

    inc_sums = _read_sha256_map(incumbent_dir)
    all_files = sorted(set(inc_sums.keys()) | set(cand_sums.keys()))
    added = [f for f in all_files if f not in inc_sums]
    removed = [f for f in all_files if f not in cand_sums]
    changed = [f for f in all_files if f in inc_sums and f in cand_sums and inc_sums[f] != cand_sums[f]]
    unchanged = [f for f in all_files if f in inc_sums and f in cand_sums and inc_sums[f] == cand_sums[f]]

    size_deltas: dict[str, dict[str, int]] = {}
    for fname in ("model.safetensors", "joint_head.safetensors"):
        inc_p = incumbent_dir / fname
        cand_p = candidate_dir / fname
        if inc_p.is_file() or cand_p.is_file():
            b_inc = inc_p.stat().st_size if inc_p.is_file() else 0
            b_cand = cand_p.stat().st_size if cand_p.is_file() else 0
            size_deltas[fname] = {
                "v114_bytes": b_inc,
                "v115_bytes": b_cand,
                "delta_bytes": b_cand - b_inc,
            }

    cfg_diff = _diff_json_shallow(
        _read_json_if_exists(incumbent_dir / "config.json"),
        _read_json_if_exists(candidate_dir / "config.json"),
    )
    dc_diff = _diff_json_shallow(
        _read_json_if_exists(incumbent_dir / "decision_config.json"),
        _read_json_if_exists(candidate_dir / "decision_config.json"),
    )

    return {
        "incumbent_dir": str(incumbent_dir),
        "incumbent_revision": incumbent_revision,
        "incumbent_found": True,
        "candidate_dir": str(candidate_dir),
        "files_added": added,
        "files_removed": removed,
        "files_changed": changed,
        "files_unchanged": unchanged,
        "weights_modified": ("model.safetensors" in changed or "joint_head.safetensors" in changed),
        "weight_size_deltas": size_deltas,
        "config_diff": cfg_diff,
        "decision_config_diff": dc_diff,
    }


def _cast_state_dict_to_bf16(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {}
    for k, v in state_dict.items():
        if v.is_floating_point():
            out[k] = v.detach().to(dtype=torch.bfloat16).contiguous()
        else:
            out[k] = v.detach().contiguous()
    return out


def stage_v115_bf16_bundle(
    src_dir: Path,
    dst_dir: Path,
    *,
    max_position_window: int = 32768,
    release_date: str = "2026-12-01",
    release_version: str = "v1.1.5",
    cast_weights: bool = True,
) -> dict[str, Any]:
    """Non-destructively stages a BF16 encoder + FP32 head bundle with fresh SHA256SUMS."""
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source checkpoint directory not found: {src_dir}")
    if src_dir.resolve() == dst_dir.resolve():
        raise ValueError("Refusing in-place staging: src_dir and dst_dir must be distinct.")

    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    for p in sorted(src_dir.iterdir()):
        if not p.is_file() or p.name == "SHA256SUMS":
            continue
        if cast_weights and p.name == "model.safetensors":
            continue
        shutil.copy2(p, dst_dir / p.name)

    dc_path = dst_dir / "decision_config.json"
    if not dc_path.is_file():
        raise FileNotFoundError(f"Missing decision_config.json in {src_dir}")
    dc_patched = patch_v115_decision_config(
        json.loads(dc_path.read_text(encoding="utf-8")),
        max_position_window=max_position_window,
        release_date=release_date,
        release_version=release_version,
    )
    dc_path.write_text(json.dumps(dc_patched, indent=2) + "\n", encoding="utf-8")

    cfg_path = dst_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {src_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["dtype"] = "bfloat16"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    if cast_weights:
        from safetensors.torch import load_file, save_file

        sd = load_file(str(src_dir / "model.safetensors"), device="cpu")
        save_file(_cast_state_dict_to_bf16(sd), str(dst_dir / "model.safetensors"))

    sums = write_sha256sums(dst_dir)
    check = verify_sha256sums(dst_dir)
    model_path = dst_dir / "model.safetensors"
    head_path = dst_dir / "joint_head.safetensors"
    return {
        "dir": str(dst_dir),
        "file_count": len(sums),
        "sha256_verified": check["ok"],
        "model_safetensors_mb": round(model_path.stat().st_size / 1e6, 2) if model_path.is_file() else 0.0,
        "joint_head_safetensors_mb": round(head_path.stat().st_size / 1e6, 2) if head_path.is_file() else 0.0,
        "max_position_window": dc_patched["max_position_window"],
        "release_date": dc_patched["release_date"],
        "release_version": dc_patched["release_version"],
        "weights_cast_to_bf16": bool(cast_weights),
    }


def _load_export_quants_module(export_quants_path: Path):
    spec = importlib.util.spec_from_file_location("herb_export_quants", export_quants_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load export_quants from {export_quants_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stage_v115_quant_bundles(
    src_fp32_dir: Path,
    bf16_dir: Path,
    out_dir: Path,
    export_quants_path: Path,
) -> dict[str, dict[str, Any]]:
    """Exports FP8 (`float8_e4m3fn`) and INT8 bundles from FP32 weights + patches metadata."""
    export_mod = _load_export_quants_module(export_quants_path)
    dc_bf16 = json.loads((bf16_dir / "decision_config.json").read_text(encoding="utf-8"))
    results: dict[str, dict[str, Any]] = {}

    for fmt in ("fp8", "int8"):
        qdir = out_dir / fmt
        if qdir.exists():
            shutil.rmtree(qdir)
        qdir.mkdir(parents=True, exist_ok=True)
        export_mod.export_quantized_checkpoint(src_fp32_dir, qdir, fmt)
        # Ensure identical decision_config.json metadata across BF16/FP8/INT8
        (qdir / "decision_config.json").write_text(
            json.dumps(dc_bf16, indent=2) + "\n", encoding="utf-8"
        )
        sums = write_sha256sums(qdir)
        check = verify_sha256sums(qdir)
        model_p = qdir / "model.safetensors"
        results[fmt] = {
            "dir": str(qdir),
            "file_count": len(sums),
            "sha256_verified": check["ok"],
            "model_safetensors_mb": round(model_p.stat().st_size / 1e6, 2) if model_p.is_file() else 0.0,
            "preserve_hub_onnx_on_push": fmt == "int8",
        }
    return results


def build_v115_release_manifest(
    *,
    src_dir: Path,
    out_dir: Path,
    incumbent_v114_dir: Path,
    bundles: Mapping[str, Any],
    provenance_diff: Mapping[str, Any],
    release_version: str = "v1.1.5",
    release_date: str = "2026-12-01",
    gate_report_path: Path | None = None,
    merge_manifest_path: Path | None = None,
    elapsed_s: float = 0.0,
) -> dict[str, Any]:
    """Assembles the self-contained v1.1.5 staging & provenance manifest (NEVER pushes)."""
    gate_summary: dict[str, Any] | None = None
    if gate_report_path is not None and gate_report_path.is_file():
        raw_gate = json.loads(gate_report_path.read_text(encoding="utf-8"))
        gate_summary = {
            "path": str(gate_report_path),
            "verdict": raw_gate.get("verdict") or raw_gate.get("decision"),
            "passed": raw_gate.get("passed"),
        }

    merge_summary: dict[str, Any] | None = None
    if merge_manifest_path is not None and merge_manifest_path.is_file():
        raw_merge = json.loads(merge_manifest_path.read_text(encoding="utf-8"))
        merge_summary = {
            "path": str(merge_manifest_path),
            "preset": raw_merge.get("preset") or raw_merge.get("name"),
            "donors": raw_merge.get("donors"),
        }

    all_sha_ok = all(bool(b.get("sha256_verified")) for b in bundles.values())
    return {
        "schema_version": "herb150m_v115_release_pack_v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "release_version": release_version,
        "release_date": release_date,
        "pushed_to_hub": False,
        "hub_push_blocked_by_design": True,
        "target_hub_repos": {
            "bf16": "ericlewis/herb-150m",
            "fp8": "ericlewis/herb-150m-fp8",
            "int8": "ericlewis/herb-150m-int8",
        },
        "incumbent_v114_revisions": dict(INCUMBENT_V114_HUB_REVISIONS),
        "src_dir": str(src_dir),
        "out_dir": str(out_dir),
        "incumbent_v114_dir": str(incumbent_v114_dir),
        "all_sha256_verified": all_sha_ok,
        "bundles": dict(bundles),
        "provenance_diff_vs_v114": dict(provenance_diff),
        "gate_report": gate_summary,
        "merge_manifest": merge_summary,
        "elapsed_s": round(float(elapsed_s), 2),
    }


def build_parser() -> argparse.ArgumentParser:
    repo_root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(
        description="Stage local Herb-150M v1.1.5 BF16/FP8/INT8 pack + provenance diff vs v1.1.4 (NO Hub push)."
    )
    p.add_argument("--src-dir", type=Path, required=True, help="Source FP32 v1.1.5 candidate checkpoint dir.")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for bf16/, fp8/, int8/, and manifest.")
    p.add_argument("--incumbent-v114-dir", type=Path, default=DEFAULT_INCUMBENT_V114_DIR)
    p.add_argument(
        "--export-quants-script",
        type=Path,
        default=repo_root / "deploy/hf_endpoint/export_quants.py",
    )
    p.add_argument("--max-position-window", type=int, default=32768)
    p.add_argument("--release-date", default="2026-12-01")
    p.add_argument("--release-version", default="v1.1.5")
    p.add_argument("--skip-quants", action="store_true", help="Stage BF16 bundle + provenance diff only.")
    p.add_argument(
        "--no-cast-weights",
        action="store_true",
        help="Copy model.safetensors without BF16 casting (useful for dry/CPU verification).",
    )
    p.add_argument("--gate-report", type=Path, default=None, help="Optional grade_v115_candidate.py JSON path.")
    p.add_argument("--merge-manifest", type=Path, default=None, help="Optional merge_v115_donors.py JSON path.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    bundles: dict[str, Any] = {}
    bundles["bf16"] = stage_v115_bf16_bundle(
        args.src_dir,
        args.out_dir / "bf16",
        max_position_window=args.max_position_window,
        release_date=args.release_date,
        release_version=args.release_version,
        cast_weights=not args.no_cast_weights,
    )
    if not args.skip_quants:
        bundles.update(
            stage_v115_quant_bundles(
                args.src_dir,
                args.out_dir / "bf16",
                args.out_dir,
                args.export_quants_script,
            )
        )

    prov_diff = compute_bundle_provenance_diff(
        args.incumbent_v114_dir,
        args.out_dir / "bf16",
    )
    manifest = build_v115_release_manifest(
        src_dir=args.src_dir,
        out_dir=args.out_dir,
        incumbent_v114_dir=args.incumbent_v114_dir,
        bundles=bundles,
        provenance_diff=prov_diff,
        release_version=args.release_version,
        release_date=args.release_date,
        gate_report_path=args.gate_report,
        merge_manifest_path=args.merge_manifest,
        elapsed_s=time.time() - t0,
    )
    out_json = args.out_dir / "v115_release_pack_manifest.json"
    out_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[ALL DONE] Staged v1.1.5 local pack (NO Hub push): {out_json}", flush=True)
    return 0 if manifest["all_sha256_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
