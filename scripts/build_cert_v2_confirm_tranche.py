#!/usr/bin/env python3
"""Build untouched HER-26 Confirmation Tranche (`cert_suite_v2_confirm`) with strict 0-overlap audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_real_box_cert_v2 import _load_refcocoplus_val_test_rows, build_real_box_cert_v2_from_rows  # noqa: E402
from build_realworld_multimodal_v2 import _load_parquet_rows, build_realworld_multimodal_v2_from_sources  # noqa: E402
from diag_eg2_stage2_c import build_dense_needle_grid  # noqa: E402
from testforge.eval.eval_firewall import bytes_sha256, text_fingerprint  # noqa: E402
from testforge.eval.multi_image_box_bench import generate_multi_image_box_suite  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def _collect_manifest_exclusions(paths: Sequence[Path]) -> tuple[set[str], set[str], set[str], set[str]]:
    coco_ids: set[str] = set()
    case_ids: set[str] = set()
    img_hashes: set[str] = set()
    text_fps: set[str] = set()
    for p in paths:
        if not Path(p).is_file():
            continue
        for r in _read_jsonl(Path(p)):
            for k in ("coco_image_id", "exemplar_coco_image_id"):
                if r.get(k):
                    coco_ids.add(str(r[k]))
            for k in ("case_id", "item_id", "id", "rec_id"):
                if r.get(k):
                    case_ids.add(str(r[k]))
            for k in ("scene_raw_sha256", "scene_rgb_sha256", "exemplar_raw_sha256", "image_raw_sha256", "image_rgb_sha256"):
                if r.get(k):
                    img_hashes.add(str(r[k]))
            if r.get("question") and r.get("state"):
                fp = text_fingerprint(f"{r.get('question')}\n{r.get('state')}")
                if fp:
                    text_fps.add(fp)
    return coco_ids, case_ids, img_hashes, text_fps


def _resolve_rel_image(raw_path: str, manifest_path: Path) -> Path:
    p = Path(str(raw_path or ""))
    if p.is_file():
        return p
    alt = manifest_path.parent / "images" / p.name
    if alt.is_file():
        return alt
    raise FileNotFoundError(f"Cannot resolve image {raw_path!r} relative to {manifest_path}")


def _collect_scene_file_hashes(manifest_path: Path) -> tuple[set[str], set[str], set[str]]:
    rows = _read_jsonl(manifest_path) if manifest_path.is_file() else []
    cids = {str(r["case_id"]) for r in rows if r.get("case_id")}
    sc_shas: set[str] = set()
    ex_shas: set[str] = set()
    for r in rows:
        sp = _resolve_rel_image(str(r.get("scene_path") or ""), manifest_path)
        sc_shas.add(bytes_sha256(sp.read_bytes()))
        ep = _resolve_rel_image(str(r.get("exemplar_path") or ""), manifest_path)
        ex_shas.add(bytes_sha256(ep.read_bytes()))
    return cids, sc_shas, ex_shas


def build_confirm_tranche(
    *,
    out_dir: Path,
    cert_v2_dir: Path,
    sealed_box_dir: Path,
    firewall_path: Path,
    rbg_train_jsonl: Path | None,
    fixed1k_path: Path | None,
    eval_cal_dir: Path | None,
    hf_hub_cache: Path,
    model_path: Path,
    seed: int = 20261231,
    needle_seed: int = 20261399,
) -> dict[str, Any]:
    """Build reserved untouched `cert_suite_v2_confirm` tranche & cross-panel 0-overlap receipt."""
    from transformers import AutoProcessor

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cert_v2_dir = Path(cert_v2_dir)
    sealed_box_dir = Path(sealed_box_dir)

    existing_manifests = [
        cert_v2_dir / "real_box_cert_v2" / "manifest_cert_v2.jsonl",
        cert_v2_dir / "realworld_multimodal_v2" / "manifest.jsonl",
        cert_v2_dir / "multi_image_box_cert_v2" / "manifest_cert_v2.jsonl",
        cert_v2_dir / "needle_32k_cert_v2_manifest.jsonl",
        sealed_box_dir / "manifest_sealed_v1.jsonl",
        sealed_box_dir / "manifest_dev_cal_v2.jsonl",
    ]
    ex_coco, ex_ids, ex_imgs, ex_text_fps = _collect_manifest_exclusions(existing_manifests)

    # 1. Real scene confirmation panel (160+320 unique COCO scenes, zero overlap with cert_v2 or train)
    ref_rows = _load_refcocoplus_val_test_rows(hf_hub_cache)
    rbox_dir = out_dir / "real_box_cert_v2_confirm"
    rbox_rec = build_real_box_cert_v2_from_rows(
        rows=ref_rows,
        out_dir=rbox_dir,
        firewall_path=firewall_path,
        rbg_train_jsonl=rbg_train_jsonl,
        sealed_box_dir=sealed_box_dir,
        fixed1k_path=fixed1k_path,
        realworld_v2_dir=cert_v2_dir / "realworld_multimodal_v2",
        extra_excluded_coco_ids=ex_coco,
        extra_excluded_image_hashes=ex_imgs,
        n_present=160,
        n_absent_hard=160,
        n_absent_cross=160,
        seed=seed,
    )
    rbox_rows = _read_jsonl(rbox_dir / "manifest_cert_v2.jsonl")
    rbox_coco = {str(r["coco_image_id"]) for r in rbox_rows}
    rbox_imgs = {str(r[k]) for r in rbox_rows for k in ("scene_raw_sha256", "scene_rgb_sha256", "exemplar_raw_sha256") if r.get(k)}

    # 2. Real-world multimodal confirmation panel (160 paired items, zero overlap with cert_v2 or real_box)
    hub = Path(hf_hub_cache).expanduser()
    rw_dir = out_dir / "realworld_multimodal_v2_confirm"
    rw_rec = build_realworld_multimodal_v2_from_sources(
        out_dir=rw_dir,
        firewall_path=firewall_path,
        mme_rows=_load_parquet_rows(sorted(hub.glob("datasets--lmms-lab--MME/snapshots/*/data/test-*.parquet"))),
        mmstar_rows=_load_parquet_rows(sorted(hub.glob("datasets--Lin-Chen--MMStar/snapshots/*/mmstar.parquet"))),
        chartqa_val_rows=_load_parquet_rows(sorted(hub.glob("datasets--HuggingFaceM4--ChartQA/snapshots/*/data/val-*.parquet"))),
        chartqa_test_rows=_load_parquet_rows(sorted(hub.glob("datasets--HuggingFaceM4--ChartQA/snapshots/*/data/test-*.parquet"))),
        textvqa_val_rows=_load_parquet_rows(
            sorted(hub.glob("datasets--lmms-lab--textvqa/snapshots/*/data/validation-*.parquet")),
            columns=["image_id", "question_id", "question", "image", "answers", "ocr_tokens"],
        ),
        per_source=40,
        seed=seed,
        fixed1k_path=fixed1k_path,
        eval_cal_dir=eval_cal_dir,
        extra_excluded_image_hashes=ex_imgs | rbox_imgs,
        extra_excluded_ids=ex_ids,
    )
    rw_rows = _read_jsonl(rw_dir / "manifest.jsonl")
    rw_ids = {str(r["item_id"]) for r in rw_rows}
    rw_imgs = {str(r[k]) for r in rw_rows for k in ("image_raw_sha256", "image_rgb_sha256") if r.get(k)}

    # 3. Procedural multi-image box confirmation panel (200+200, unseen seed & split)
    mib_dir = out_dir / "multi_image_box_cert_v2_confirm"
    mib_cases = generate_multi_image_box_suite(mib_dir, n_present=200, n_absent=200, seed=seed, split="cert_v2_confirm")
    mib_man = mib_dir / "manifest_cert_v2_confirm.jsonl"
    mib_sha = (mib_dir / "manifest_cert_v2_confirm.sha256").read_text(encoding="utf-8").strip()
    mib_cids, mib_sc_shas, _ = _collect_scene_file_hashes(mib_man)
    _, s150_sc_shas, _ = _collect_scene_file_hashes(sealed_box_dir / "manifest_sealed_v1.jsonl")
    dev_manifest = sealed_box_dir / "manifest_dev_cal_v2.jsonl"
    if dev_manifest.is_file():
        _, dev_sc_shas, _ = _collect_scene_file_hashes(dev_manifest)
    else:
        with tempfile.TemporaryDirectory() as td:
            generate_multi_image_box_suite(Path(td) / "dev_cal_v2", n_present=120, n_absent=30, seed=20261209, split="dev_cal_v2")
            _, dev_sc_shas, _ = _collect_scene_file_hashes(Path(td) / "dev_cal_v2" / "manifest_dev_cal_v2.jsonl")
    _, cv2_sc_shas, _ = _collect_scene_file_hashes(cert_v2_dir / "multi_image_box_cert_v2" / "manifest_cert_v2.jsonl")

    # 4. Needle-in-haystack 32k confirmation manifest (240 items, unseen seed)
    processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=True)
    needle_items = build_dense_needle_grid(
        processor,
        lengths=(2048, 8192, 16384, 32768),
        num_positions=20,
        examples_per_pos=3,
        split="eval",
        seed=needle_seed,
    )
    needle_man = out_dir / "needle_32k_confirm_manifest.jsonl"
    needle_payload = "\n".join(json.dumps(x, ensure_ascii=False) for x in needle_items) + "\n"
    needle_man.write_text(needle_payload, encoding="utf-8")
    needle_sha = hashlib.sha256(needle_payload.encode("utf-8")).hexdigest()
    (out_dir / "needle_32k_confirm_manifest.sha256").write_text(needle_sha + "\n", encoding="utf-8")
    needle_fps = {text_fingerprint(f"{x['question']}\n{x['state']}") for x in needle_items if text_fingerprint(f"{x['question']}\n{x['state']}")}

    cross_audit = {
        "real_box_vs_existing_coco_ids": len(rbox_coco & ex_coco),
        "real_box_vs_existing_image_hashes": len(rbox_imgs & ex_imgs),
        "realworld_vs_existing_ids": len(rw_ids & ex_ids),
        "realworld_vs_existing_image_hashes": len(rw_imgs & (ex_imgs | rbox_imgs)),
        "multi_image_vs_sealed150_scene_sha256": len(mib_sc_shas & s150_sc_shas),
        "multi_image_vs_devcal_scene_sha256": len(mib_sc_shas & dev_sc_shas),
        "multi_image_vs_certv2_scene_sha256": len(mib_sc_shas & cv2_sc_shas),
        "multi_image_vs_existing_ids": len(mib_cids & ex_ids),
        "needle_vs_existing_prompt_fps": len(needle_fps & ex_text_fps),
    }
    all_zero = all(v == 0 for v in cross_audit.values())
    verdict = "FULL_GO_ZERO_OVERLAP" if (rbox_rec["verdict"] == "GO" and rw_rec["verdict"] == "GO" and all_zero) else "BLOCKED"

    receipt = {
        "schema_version": "cert_suite_v2_confirm_manifest_receipt_v1",
        "panel_role": "RESERVED_UNTOUCHED_CONFIRMATION_TRANCHE",
        "verdict": verdict,
        "seed": seed,
        "needle_seed": needle_seed,
        "real_box_cert_v2_confirm": {
            "manifest_path": str(rbox_dir / "manifest_cert_v2.jsonl"),
            "manifest_sha256": rbox_rec["manifest_sha256"],
            "total_cases": rbox_rec["total_cases"],
            "n_present": rbox_rec["n_present"],
            "n_absent_unique_scenes": rbox_rec["n_absent"],
            "unique_coco_scene_ids": rbox_rec["unique_coco_scene_ids"],
            "source_split_counts": rbox_rec["source_split_counts"],
        },
        "realworld_multimodal_v2_confirm": {
            "manifest_path": str(rw_dir / "manifest.jsonl"),
            "manifest_sha256": rw_rec["manifest_sha256"],
            "total_items": rw_rec["total_items"],
            "unique_image_raw_sha256": rw_rec["unique_image_raw_sha256"],
            "source_counts": rw_rec["source_counts"],
        },
        "multi_image_box_cert_v2_confirm": {
            "manifest_path": str(mib_man),
            "manifest_sha256": mib_sha,
            "total_cases": len(mib_cases),
            "n_present": sum(1 for c in mib_cases if c.present),
            "n_absent_unique_scenes": sum(1 for c in mib_cases if not c.present),
            "unique_scene_sha256": len(mib_sc_shas),
        },
        "needle_32k_confirm_manifest": {
            "manifest_path": str(needle_man),
            "manifest_sha256": needle_sha,
            "total_items": len(needle_items),
            "lengths": [2048, 8192, 16384, 32768],
            "positions_per_length": 20,
        },
        "cross_tranche_zero_overlap_audit": cross_audit,
    }
    (out_dir / "cert_v2_confirm_manifest_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build untouched HER-26 cert_suite_v2_confirm tranche.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cert-v2-dir", type=Path, required=True)
    ap.add_argument("--sealed-box-dir", type=Path, required=True)
    ap.add_argument("--firewall", type=Path, required=True)
    ap.add_argument("--rbg-train-jsonl", type=Path, default=None)
    ap.add_argument("--fixed1k", type=Path, default=None)
    ap.add_argument("--eval-cal-dir", type=Path, default=None)
    ap.add_argument("--hf-hub-cache", type=Path, default=Path("~/.cache/huggingface/hub").expanduser())
    ap.add_argument("--model-path", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--needle-seed", type=int, default=20261399)
    args = ap.parse_args(argv)

    rec = build_confirm_tranche(
        out_dir=args.out_dir,
        cert_v2_dir=args.cert_v2_dir,
        sealed_box_dir=args.sealed_box_dir,
        firewall_path=args.firewall,
        rbg_train_jsonl=args.rbg_train_jsonl,
        fixed1k_path=args.fixed1k,
        eval_cal_dir=args.eval_cal_dir,
        hf_hub_cache=args.hf_hub_cache,
        model_path=args.model_path,
        seed=args.seed,
        needle_seed=args.needle_seed,
    )
    print(json.dumps(rec, indent=2), flush=True)
    return 0 if rec["verdict"] == "FULL_GO_ZERO_OVERLAP" else 1


if __name__ == "__main__":
    raise SystemExit(main())
