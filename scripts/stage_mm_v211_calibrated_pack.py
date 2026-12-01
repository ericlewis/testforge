#!/usr/bin/env python3
"""Stage and verify calibrated Herb-240M-VL v2.1.1 and Herb-Omni v2.1.1 bundles locally.

Applies verified FP64 thermometer calibration patches from
`~/bucket/calibration/mm_v21_calibration_20261201/` onto non-destructive copies of the
v2.1 BF16 & FP8 staged bundles (`r1_vl_archive_20261130` & `r3_omni_archive_20261130`),
enforcing the `#38` Audio OOD calibration guardrail (no `T < 1` over-sharpening on
`audio_cal_a` unless explicitly overridden), refreshes `SHA256SUMS`, and writes a
verification receipt. Never pushes to HuggingFace Hub unless `--push` is explicitly set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Mapping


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


def _validate_cal3(vec: Any, name: str) -> list[float]:
    if not isinstance(vec, list) or len(vec) != 3:
        raise ValueError(f"{name} must be a 3-element list, got {vec!r}")
    out = [float(x) for x in vec]
    for v in out:
        if not math.isfinite(v) or abs(v) > 2.5001:
            raise ValueError(f"{name} contains out-of-range/non-finite value: {out!r}")
    return [round(v, 6) for v in out]


def apply_mm_calibration_patch(
    cfg: Mapping[str, Any],
    patch: Mapping[str, Any],
    *,
    is_omni: bool,
    release_date: str = "2026-12-01",
    enforce_audio_t_ge_1: bool = True,
    enforce_omni_t_ge_1: bool = True,
    inherit_vision_noul_from_text: bool = True,
    inherit_score_from_text: bool = True,
    clamp_vision_cal_a_min: float | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Returns `(patched_config, guardrail_notes)` without mutating `cfg`."""
    out = json.loads(json.dumps(cfg))
    notes: list[str] = []

    dc = dict(out.get("decision_config") or {})
    if "decision_config.cal_a" in patch:
        dc["cal_a"] = _validate_cal3(patch["decision_config.cal_a"], "decision_config.cal_a")
    if "decision_config.cal_b" in patch:
        dc["cal_b"] = _validate_cal3(patch["decision_config.cal_b"], "decision_config.cal_b")
    dc["release_date"] = str(release_date)
    out["decision_config"] = dc

    text_cal_a = _validate_cal3(dc["cal_a"], "decision_config.cal_a") if "cal_a" in dc else None
    text_cal_b = _validate_cal3(dc["cal_b"], "decision_config.cal_b") if "cal_b" in dc else None

    if "vision_cal_a" in patch and "vision_cal_b" in patch:
        va = _validate_cal3(patch["vision_cal_a"], "vision_cal_a")
        vb = _validate_cal3(patch["vision_cal_b"], "vision_cal_b")
        # #151 OOD fix 1: inherit text cal_a[2]/cal_b[2] for vision noul (POPE-only fit regresses unseen MME)
        if inherit_vision_noul_from_text and text_cal_a is not None and text_cal_b is not None:
            notes.append(
                f"Vision noul guardrail (#151): inherited text cal_a[2]={text_cal_a[2]} "
                f"(was POPE-fit {va[2]}) & cal_b[2]={text_cal_b[2]} to protect unseen MME"
            )
            va[2] = text_cal_a[2]
            vb[2] = text_cal_b[2]
        # #151 OOD fix 2: prevent silent score ([1]) uncalibrated drop when [0] disables text fallback
        if inherit_score_from_text and text_cal_a is not None and text_cal_b is not None:
            if abs(va[1]) < 1e-9 and abs(vb[1]) < 1e-9:
                va[1] = text_cal_a[1]
                vb[1] = text_cal_b[1]
                notes.append(
                    f"Vision score fallback fix (#151): inherited text cal_a[1]={text_cal_a[1]}, cal_b[1]={text_cal_b[1]}"
                )
        if clamp_vision_cal_a_min is not None:
            floor = float(clamp_vision_cal_a_min)
            if not math.isfinite(floor):
                raise ValueError(f"clamp_vision_cal_a_min must be finite, got {clamp_vision_cal_a_min!r}")
            if any(v < floor - 1e-6 for v in va):
                clamped = [round(max(floor, v), 6) for v in va]
                notes.append(
                    f"Vision guardrail triggered (a={va} < {floor}); clamped to {clamped} to protect OOD vision noul/choice calibration"
                )
                va = clamped
        out["vision_cal_a"] = va
        out["vision_cal_b"] = vb

    if is_omni:
        if "audio_cal_a" in patch and "audio_cal_b" in patch:
            aa = _validate_cal3(patch["audio_cal_a"], "audio_cal_a")
            ab = _validate_cal3(patch["audio_cal_b"], "audio_cal_b")
            # #38 guardrail: reject audio T < 1 over-sharpening (a < 0) on active primitives
            if enforce_audio_t_ge_1 and any(v < -1e-6 for v in aa):
                notes.append(
                    f"Audio guardrail triggered (a={aa} has T<1); clamping negative entries to 0.0 to protect OOD ADB-v0"
                )
                aa = [max(0.0, v) for v in aa]
            if inherit_score_from_text and text_cal_a is not None and text_cal_b is not None:
                if abs(aa[1]) < 1e-9 and abs(ab[1]) < 1e-9:
                    aa[1] = text_cal_a[1]
                    ab[1] = text_cal_b[1]
                    notes.append(
                        f"Audio score fallback fix (#151): inherited text cal_a[1]={text_cal_a[1]}, cal_b[1]={text_cal_b[1]}"
                    )
            out["audio_cal_a"] = aa
            out["audio_cal_b"] = ab

        if "omni_cal_a" in patch and "omni_cal_b" in patch:
            oa = _validate_cal3(patch["omni_cal_a"], "omni_cal_a")
            ob = _validate_cal3(patch["omni_cal_b"], "omni_cal_b")
            # #151 OOD fix 2: clamp omni_cal_a < 0 (T < 1) -> 0.0
            if enforce_omni_t_ge_1 and any(v < -1e-6 for v in oa):
                notes.append(
                    f"Omni guardrail triggered (#151, a={oa} has T<1); clamping negative entries to 0.0"
                )
                oa = [max(0.0, v) for v in oa]
            if inherit_score_from_text and text_cal_a is not None and text_cal_b is not None:
                if abs(oa[1]) < 1e-9 and abs(ob[1]) < 1e-9:
                    oa[1] = text_cal_a[1]
                    ob[1] = text_cal_b[1]
                    notes.append(
                        f"Omni score fallback fix (#151): inherited text cal_a[1]={text_cal_a[1]}, cal_b[1]={text_cal_b[1]}"
                    )
            out["omni_cal_a"] = oa
            out["omni_cal_b"] = ob

    return out, notes


def stage_single_bundle(
    src_dir: Path,
    dst_dir: Path,
    patch: Mapping[str, Any],
    *,
    is_omni: bool,
    release_date: str = "2026-12-01",
    enforce_audio_t_ge_1: bool = True,
    enforce_omni_t_ge_1: bool = True,
    inherit_vision_noul_from_text: bool = True,
    inherit_score_from_text: bool = True,
    clamp_vision_cal_a_min: float | None = None,
) -> dict[str, Any]:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    for p in sorted(src_dir.iterdir()):
        if not p.is_file() or p.name == "SHA256SUMS":
            continue
        shutil.copy2(p, dst_dir / p.name)

    cfg_path = dst_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    patched_cfg, notes = apply_mm_calibration_patch(
        cfg,
        patch,
        is_omni=is_omni,
        release_date=release_date,
        enforce_audio_t_ge_1=enforce_audio_t_ge_1,
        enforce_omni_t_ge_1=enforce_omni_t_ge_1,
        inherit_vision_noul_from_text=inherit_vision_noul_from_text,
        inherit_score_from_text=inherit_score_from_text,
        clamp_vision_cal_a_min=clamp_vision_cal_a_min,
    )
    cfg_path.write_text(json.dumps(patched_cfg, indent=2) + "\n", encoding="utf-8")
    sums = write_sha256sums(dst_dir)

    return {
        "src_dir": str(src_dir),
        "dst_dir": str(dst_dir),
        "file_count": len(sums),
        "model_safetensors_mb": round((dst_dir / "model.safetensors").stat().st_size / 1e6, 2),
        "applied_calibration": {
            "cal_a": patched_cfg["decision_config"]["cal_a"],
            "cal_b": patched_cfg["decision_config"]["cal_b"],
            "vision_cal_a": patched_cfg.get("vision_cal_a"),
            "vision_cal_b": patched_cfg.get("vision_cal_b"),
            "audio_cal_a": patched_cfg.get("audio_cal_a") if is_omni else None,
            "audio_cal_b": patched_cfg.get("audio_cal_b") if is_omni else None,
            "omni_cal_a": patched_cfg.get("omni_cal_a") if is_omni else None,
            "omni_cal_b": patched_cfg.get("omni_cal_b") if is_omni else None,
        },
        "guardrail_notes": notes,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage calibrated VL v2.1.1 & Omni v2.1.1 bundles locally.")
    ap.add_argument("--bucket-dir", type=Path, default=Path.home() / "bucket")
    ap.add_argument(
        "--cal-dir",
        type=Path,
        default=Path.home() / "bucket/calibration/mm_v21_calibration_20261201",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path.home() / "bucket/calibration/mm_v211_calibrated_pack",
    )
    ap.add_argument("--release-date", default="2026-12-01")
    ap.add_argument("--no-audio-guardrail", action="store_true")
    ap.add_argument("--no-omni-guardrail", action="store_true")
    ap.add_argument("--no-inherit-vision-noul", action="store_true")
    ap.add_argument("--no-inherit-score", action="store_true")
    ap.add_argument(
        "--clamp-vision-cal-a-min",
        type=float,
        default=None,
        help="Optional lower bound on vision_cal_a entries (e.g. 0.0 to enforce T>=1.0 on vision noul/choice).",
    )
    ap.add_argument("--push", action="store_true", help="Push staged v2.1.1 bundles to private HF repos (requires explicit approval).")
    ap.add_argument("--tag", default="v2.1.1")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    enforce_audio = not args.no_audio_guardrail
    enforce_omni = not args.no_omni_guardrail
    inherit_vision_noul = not args.no_inherit_vision_noul
    inherit_score = not args.no_inherit_score
    clamp_vision = args.clamp_vision_cal_a_min

    vl_receipt = json.loads((args.cal_dir / "vl_v21_calibration_receipt.json").read_text(encoding="utf-8"))
    omni_receipt = json.loads((args.cal_dir / "omni_v21_calibration_receipt.json").read_text(encoding="utf-8"))

    bundles = {
        "vl_bf16": stage_single_bundle(
            args.bucket_dir / "r1_vl_archive_20261130/stage_vl_v21_bf16",
            args.out_dir / "vl_bf16",
            vl_receipt["config_patch"],
            is_omni=False,
            release_date=args.release_date,
            enforce_audio_t_ge_1=enforce_audio,
            enforce_omni_t_ge_1=enforce_omni,
            inherit_vision_noul_from_text=inherit_vision_noul,
            inherit_score_from_text=inherit_score,
            clamp_vision_cal_a_min=clamp_vision,
        ),
        "vl_fp8": stage_single_bundle(
            args.bucket_dir / "r1_vl_archive_20261130/stage_vl_v21_fp8",
            args.out_dir / "vl_fp8",
            vl_receipt["config_patch"],
            is_omni=False,
            release_date=args.release_date,
            enforce_audio_t_ge_1=enforce_audio,
            enforce_omni_t_ge_1=enforce_omni,
            inherit_vision_noul_from_text=inherit_vision_noul,
            inherit_score_from_text=inherit_score,
            clamp_vision_cal_a_min=clamp_vision,
        ),
        "omni_bf16": stage_single_bundle(
            args.bucket_dir / "r3_omni_archive_20261130/stage_omni_v21_bf16",
            args.out_dir / "omni_bf16",
            omni_receipt["config_patch"],
            is_omni=True,
            release_date=args.release_date,
            enforce_audio_t_ge_1=enforce_audio,
            enforce_omni_t_ge_1=enforce_omni,
            inherit_vision_noul_from_text=inherit_vision_noul,
            inherit_score_from_text=inherit_score,
            clamp_vision_cal_a_min=clamp_vision,
        ),
        "omni_fp8": stage_single_bundle(
            args.bucket_dir / "r3_omni_archive_20261130/stage_omni_v21_fp8",
            args.out_dir / "omni_fp8",
            omni_receipt["config_patch"],
            is_omni=True,
            release_date=args.release_date,
            enforce_audio_t_ge_1=enforce_audio,
            enforce_omni_t_ge_1=enforce_omni,
            inherit_vision_noul_from_text=inherit_vision_noul,
            inherit_score_from_text=inherit_score,
            clamp_vision_cal_a_min=clamp_vision,
        ),
    }

    push_receipts: dict[str, Any] = {}
    if args.push:
        from huggingface_hub import CommitOperationAdd, HfApi

        api = HfApi()
        repo_map = {
            "vl_bf16": "ericlewis/herb-240m-vl",
            "vl_fp8": "ericlewis/herb-240m-vl-fp8",
            "omni_bf16": "ericlewis/herb-omni",
            "omni_fp8": "ericlewis/herb-omni-fp8",
        }
        for key, repo_id in repo_map.items():
            bdir = args.out_dir / key
            ops = [
                CommitOperationAdd(path_in_repo=p.name, path_or_fileobj=str(p))
                for p in sorted(bdir.iterdir())
                if p.is_file()
            ]
            cinfo = api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                operations=ops,
                commit_message=f"Apply verified FP64 multimodal thermometer calibration ({args.tag})",
            )
            oid = getattr(cinfo, "oid", None)
            api.create_tag(repo_id=repo_id, repo_type="model", tag=args.tag, revision=oid, exist_ok=True)
            push_receipts[key] = {
                "repo_id": repo_id,
                "commit_oid": oid,
                "commit_url": str(getattr(cinfo, "commit_url", "")),
                "tag": args.tag,
                "files_pushed": len(ops),
            }

    manifest = {
        "version": args.tag,
        "cal_dir": str(args.cal_dir),
        "out_dir": str(args.out_dir),
        "enforce_audio_t_ge_1": enforce_audio,
        "enforce_omni_t_ge_1": enforce_omni,
        "inherit_vision_noul_from_text": inherit_vision_noul,
        "inherit_score_from_text": inherit_score,
        "clamp_vision_cal_a_min": clamp_vision,
        "pushed_to_hub": bool(args.push),
        "push_receipts": push_receipts,
        "bundles": bundles,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_json = args.out_dir / "v211_calibrated_pack_manifest.json"
    out_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[ALL DONE] Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
