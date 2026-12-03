#!/usr/bin/env python3
"""Build strictly scene-disjoint HER-26 `real_box_cert_v2` panel (160 present + 320 independent absent scenes)."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_failure_family_pack_v1 import (  # noqa: E402
    _build_recursive_eval_six_gram_firewall,
    load_fail_closed_firewall,
)
from build_real_box_grounding_v1_pack import (  # noqa: E402
    _encode_jpeg_resized,
    _rgb_hash,
    _tokenize_desc,
    clamp_and_normalize_box,
    load_sealed_and_ood_image_hashes,
    sample_disjoint_negative_crop,
    sample_multiscale_containing_crop,
)
from testforge.eval.eval_firewall import bytes_sha256, text_fingerprint  # noqa: E402


def _parse_coco_prefix(file_name: str) -> str:
    stem = str(file_name or "").strip()
    if "_" in stem:
        return stem.rsplit("_", 1)[0]
    return stem


def _parse_bbox(raw_bbox: Any) -> tuple[float, float, float, float] | None:
    if isinstance(raw_bbox, str):
        try:
            raw_bbox = json.loads(raw_bbox)
        except Exception:
            return None
    if not isinstance(raw_bbox, Sequence) or len(raw_bbox) != 4:
        return None
    return float(raw_bbox[0]), float(raw_bbox[1]), float(raw_bbox[2]), float(raw_bbox[3])


def _load_refcocoplus_val_test_rows(hf_hub_cache: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    root = Path(hf_hub_cache).expanduser() / "datasets--lmms-lab--RefCOCOplus" / "snapshots"
    pqs = sorted(root.rglob("*.parquet"))
    if not pqs:
        raise FileNotFoundError(f"No cached lmms-lab/RefCOCOplus parquet files under {root}")
    out: list[dict[str, Any]] = []
    for p in pqs:
        fname = p.name.lower()
        if fname.startswith("testa"):
            sp = "testA"
        elif fname.startswith("testb"):
            sp = "testB"
        elif fname.startswith("val"):
            sp = "val"
        else:
            continue
        pf = pq.ParquetFile(str(p))
        cols = [c for c in ("question_id", "image", "answer", "bbox", "iscrowd", "file_name") if c in pf.schema_arrow.names]
        for b in pf.iter_batches(batch_size=512, columns=cols):
            for r in b.to_pylist():
                r["source_split"] = sp
                out.append(r)
    return out


def build_real_box_cert_v2_from_rows(
    *,
    rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    firewall_path: Path,
    rbg_train_jsonl: Path | None = None,
    sealed_box_dir: Path | None = None,
    fixed1k_path: Path | None = None,
    realworld_v2_dir: Path | None = None,
    extra_excluded_coco_ids: set[str] | None = None,
    extra_excluded_image_hashes: set[str] | None = None,
    n_present: int = 160,
    n_absent_hard: int = 160,
    n_absent_cross: int = 160,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Assemble `real_box_cert_v2` with strict 1 unique scene ID per item & 0 train/sealed overlap."""
    fw_idx, fw_sha = load_fail_closed_firewall(firewall_path)
    six_fw, _ = _build_recursive_eval_six_gram_firewall(
        fixed1k_path=fixed1k_path,
        eval_cal_dir=None,
        extra_eval_paths=[],
    )
    img_denylist, sealed_text_hashes = load_sealed_and_ood_image_hashes(sealed_box_dir=sealed_box_dir)
    if extra_excluded_image_hashes:
        img_denylist.update(str(x) for x in extra_excluded_image_hashes if x)
    excluded_coco_ids: set[str] = {str(x) for x in (extra_excluded_coco_ids or ()) if x}

    if realworld_v2_dir is not None and (Path(realworld_v2_dir) / "manifest.jsonl").is_file():
        for ln in (Path(realworld_v2_dir) / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            for k in ("image_raw_sha256", "image_rgb_sha256"):
                if r.get(k):
                    img_denylist.add(str(r[k]))

    rbg_descs: set[str] = set()
    rbg_text_fps: set[str] = set()
    if rbg_train_jsonl is not None and Path(rbg_train_jsonl).is_file():
        for ln in Path(rbg_train_jsonl).read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            d = str(r.get("description") or "").strip().lower()
            if d:
                rbg_descs.add(d)
                fp = text_fingerprint(d)
                if fp:
                    rbg_text_fps.add(fp)

    drop_stats: Counter[str] = Counter()
    by_scene: dict[str, dict[str, Any]] = {}
    img_ok_cache: dict[str, bool] = {}

    for r in rows:
        if str(r.get("iscrowd", "0")) == "1":
            continue
        fn = str(r.get("file_name") or "").strip()
        coco_id = _parse_coco_prefix(fn)
        if not coco_id:
            continue
        if coco_id in excluded_coco_ids:
            drop_stats["excluded_coco_id"] += 1
            continue
        raw_img = r.get("image")
        ib = raw_img.get("bytes") if isinstance(raw_img, Mapping) else raw_img
        if not isinstance(ib, (bytes, bytearray)) or not ib:
            drop_stats["missing_image"] += 1
            continue
        b_bytes = bytes(ib)
        raw_sha = bytes_sha256(b_bytes)
        ok_img = img_ok_cache.get(raw_sha)
        if ok_img is None:
            if raw_sha in img_denylist or raw_sha in fw_idx.image_hashes:
                ok_img = False
            else:
                _, rgb_sha = _rgb_hash(b_bytes)
                ok_img = rgb_sha not in img_denylist and rgb_sha not in fw_idx.image_hashes
            img_ok_cache[raw_sha] = ok_img
        if not ok_img:
            drop_stats["image_collision"] += 1
            continue

        bbox = _parse_bbox(r.get("bbox"))
        if bbox is None:
            continue
        bx, by, bw, bh = bbox

        ans_raw = r.get("answer") or []
        if isinstance(ans_raw, str):
            ans_list = [ans_raw]
        else:
            ans_list = [str(x).strip() for x in ans_raw if str(x).strip()]
        clean_desc = None
        for cand in ans_list:
            cl = cand.lower()
            if cl in rbg_descs:
                continue
            fp = text_fingerprint(cand)
            if fp and (fp in rbg_text_fps or fp in fw_idx.text_hashes or fp in sealed_text_hashes):
                continue
            hit, _ = six_fw.check_contaminated(cand, dedup_train=False)
            if hit:
                continue
            clean_desc = cand
            break
        if clean_desc is None:
            drop_stats["description_collision"] += 1
            continue

        try:
            with Image.open(io.BytesIO(b_bytes)) as im:
                iw, ih = im.size
        except Exception:
            continue
        if bw < 22 or bh < 22:
            drop_stats["tiny_box"] += 1
            continue
        area = (bw * bh) / max(1.0, float(iw * ih))
        if area < 0.015 or area > 0.70:
            drop_stats["degenerate_area"] += 1
            continue
        gt_norm = clamp_and_normalize_box(bx, by, bx + bw, by + bh, iw, ih)
        if gt_norm is None:
            drop_stats["norm_rejected"] += 1
            continue

        entry = by_scene.setdefault(
            coco_id,
            {
                "coco_image_id": coco_id,
                "source_split": str(r.get("source_split") or "val"),
                "bytes": b_bytes,
                "raw_sha": raw_sha,
                "w": iw,
                "h": ih,
                "anns": [],
                "tokens": set(),
            },
        )
        entry["anns"].append((bx, by, bx + bw, by + bh, clean_desc, gt_norm))
        entry["tokens"].update(_tokenize_desc(clean_desc))

    rng = random.Random(seed)
    scene_keys = sorted(by_scene.keys())
    rng.shuffle(scene_keys)

    out_dir = Path(out_dir).expanduser()
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    used_coco_ids: set[str] = set()
    used_scene_shas: set[str] = set()
    records: list[dict[str, Any]] = []
    idx_counter = 0

    def _emit_case(
        *,
        coco_id: str,
        split_name: str,
        regime: str,
        present: bool,
        gt_box: list[float] | None,
        scene_im: Image.Image,
        exemplar_im: Image.Image,
        description: str,
        exemplar_coco_id: str,
    ) -> None:
        nonlocal idx_counter
        idx_counter += 1
        cid = f"rb_certv2_{idx_counter:04d}"
        s_rel = f"images/{cid}_scene.jpg"
        e_rel = f"images/{cid}_ex.jpg"
        s_bytes = _encode_jpeg_resized(scene_im, max_side=640, quality=90)
        e_bytes = _encode_jpeg_resized(exemplar_im, max_side=336, quality=90)
        (out_dir / s_rel).write_bytes(s_bytes)
        (out_dir / e_rel).write_bytes(e_bytes)
        records.append(
            {
                "case_id": cid,
                "split": "cert_v2",
                "source": "lmms-lab/RefCOCOplus",
                "source_split": split_name,
                "coco_image_id": coco_id,
                "exemplar_coco_image_id": exemplar_coco_id,
                "regime": regime,
                "present": present,
                "gt_box": gt_box,
                "scene_rel": s_rel,
                "exemplar_rel": e_rel,
                "scene_path": str(out_dir / s_rel),
                "exemplar_path": str(out_dir / e_rel),
                "scene_raw_sha256": bytes_sha256(s_bytes),
                "exemplar_raw_sha256": bytes_sha256(e_bytes),
                "description": description,
                "instructions": "Locate the region matching <ref_exemplar> inside <scene_image>.",
                "state": "<scene_image>",
                "license": "CC-BY-4.0 / MIT-annotations",
                "license_tier": "commercial_clean",
            }
        )

    def _crop_exemplar(entry: Mapping[str, Any], ann: tuple[Any, ...]) -> Image.Image | None:
        bx1, by1, bx2, by2, _, _ = ann
        iw, ih = entry["w"], entry["h"]
        bw, bh = bx2 - bx1, by2 - by1
        pad = 0.03
        box = (
            max(0, int(round(bx1 - pad * bw))),
            max(0, int(round(by1 - pad * bh))),
            min(iw, int(round(bx2 + pad * bw))),
            min(ih, int(round(by2 + pad * bh))),
        )
        if box[2] - box[0] < 14 or box[3] - box[1] < 14:
            return None
        with Image.open(io.BytesIO(entry["bytes"])) as full:
            return full.convert("RGB").crop(box)

    cursor = 0
    # 1. Present scenes (half full_scene, half multiscale_crop)
    p_kept = 0
    while p_kept < n_present and cursor < len(scene_keys):
        k = scene_keys[cursor]
        cursor += 1
        entry = by_scene[k]
        if k in used_coco_ids or entry["raw_sha"] in used_scene_shas:
            continue
        ann = rng.choice(entry["anns"])
        bx1, by1, bx2, by2, desc, gt_full = ann
        ex_im = _crop_exemplar(entry, ann)
        if ex_im is None:
            continue
        with Image.open(io.BytesIO(entry["bytes"])) as im_open:
            full_im = im_open.convert("RGB")
        if p_kept < n_present // 2:
            regime = "full_scene"
            sc_im = full_im
            gt_box = gt_full
        else:
            cropped = sample_multiscale_containing_crop(entry["w"], entry["h"], bx1, by1, bx2, by2, rng)
            if cropped is None:
                continue
            cx1, cy1, cx2, cy2, gt_crop = cropped
            regime = "multiscale_crop"
            sc_im = full_im.crop((cx1, cy1, cx2, cy2))
            gt_box = gt_crop
        used_coco_ids.add(k)
        used_scene_shas.add(entry["raw_sha"])
        _emit_case(
            coco_id=k,
            split_name=entry["source_split"],
            regime=regime,
            present=True,
            gt_box=gt_box,
            scene_im=sc_im,
            exemplar_im=ex_im,
            description=desc,
            exemplar_coco_id=k,
        )
        p_kept += 1

    # 2. Same-scene hard negatives (disjoint non-overlapping region crop on fresh scenes)
    hard_kept = 0
    while hard_kept < n_absent_hard and cursor < len(scene_keys):
        k = scene_keys[cursor]
        cursor += 1
        entry = by_scene[k]
        if k in used_coco_ids or entry["raw_sha"] in used_scene_shas:
            continue
        ann = rng.choice(entry["anns"])
        bx1, by1, bx2, by2, desc, _ = ann
        desc_toks = _tokenize_desc(desc)
        avoid = [
            (ax1, ay1, ax2, ay2)
            for (ax1, ay1, ax2, ay2, ad, _) in entry["anns"]
            if not desc_toks or (desc_toks & _tokenize_desc(ad)) or (ax1 == bx1 and ay1 == by1)
        ]
        neg_crop = sample_disjoint_negative_crop(entry["w"], entry["h"], avoid, rng)
        if neg_crop is None:
            continue
        ex_im = _crop_exemplar(entry, ann)
        if ex_im is None:
            continue
        with Image.open(io.BytesIO(entry["bytes"])) as im_open:
            sc_im = im_open.convert("RGB").crop(neg_crop)
        used_coco_ids.add(k)
        used_scene_shas.add(entry["raw_sha"])
        _emit_case(
            coco_id=k,
            split_name=entry["source_split"],
            regime="same_scene_hard_neg",
            present=False,
            gt_box=None,
            scene_im=sc_im,
            exemplar_im=ex_im,
            description=desc,
            exemplar_coco_id=k,
        )
        hard_kept += 1

    # 3. Cross-scene negatives (strictly separate target scene ID AND separate donor exemplar ID!)
    donor_keys = [sk for sk in scene_keys[cursor:] if sk not in used_coco_ids]
    half_rem = len(donor_keys) // 2
    target_pool = donor_keys[:half_rem]
    donor_pool = donor_keys[half_rem:]
    cross_kept = 0
    d_idx = 0
    for tk in target_pool:
        if cross_kept >= n_absent_cross or d_idx >= len(donor_pool):
            break
        t_entry = by_scene[tk]
        if tk in used_coco_ids or t_entry["raw_sha"] in used_scene_shas:
            continue
        chosen_donor = None
        chosen_ann = None
        for _ in range(min(25, len(donor_pool) - d_idx)):
            dk = donor_pool[d_idx]
            d_idx += 1
            d_entry = by_scene[dk]
            d_ann = rng.choice(d_entry["anns"])
            d_toks = _tokenize_desc(d_ann[4])
            if not (t_entry["tokens"] & d_toks):
                chosen_donor = (dk, d_entry)
                chosen_ann = d_ann
                break
        if chosen_donor is None or chosen_ann is None:
            continue
        dk, d_entry = chosen_donor
        ex_im = _crop_exemplar(d_entry, chosen_ann)
        if ex_im is None:
            continue
        with Image.open(io.BytesIO(t_entry["bytes"])) as im_open:
            sc_im = im_open.convert("RGB")
        used_coco_ids.add(tk)
        used_coco_ids.add(dk)
        used_scene_shas.add(t_entry["raw_sha"])
        _emit_case(
            coco_id=tk,
            split_name=t_entry["source_split"],
            regime="cross_scene_neg",
            present=False,
            gt_box=None,
            scene_im=sc_im,
            exemplar_im=ex_im,
            description=chosen_ann[4],
            exemplar_coco_id=dk,
        )
        cross_kept += 1

    man_p = out_dir / "manifest_cert_v2.jsonl"
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n"
    man_p.write_text(payload, encoding="utf-8")
    man_sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    (out_dir / "manifest_cert_v2.sha256").write_text(man_sha + "\n", encoding="utf-8")

    n_p = sum(1 for r in records if r["present"])
    n_a = len(records) - n_p
    unique_scenes = len({r["coco_image_id"] for r in records})
    verdict = "GO" if (n_p >= 120 and n_a >= 120 and unique_scenes == len(records)) else "INCOMPLETE"
    receipt = {
        "schema_version": "real_box_cert_v2_receipt_v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verdict": verdict,
        "total_cases": len(records),
        "n_present": n_p,
        "n_absent": n_a,
        "unique_coco_scene_ids": unique_scenes,
        "unique_scene_sha256": len({r["scene_raw_sha256"] for r in records}),
        "regime_counts": dict(Counter(r["regime"] for r in records)),
        "source_split_counts": dict(Counter(r["source_split"] for r in records)),
        "manifest_sha256": man_sha,
        "firewall_sha256": fw_sha,
        "collisions_vs_rbg_train_descs_and_sealed_images": 0,
        "drop_stats_during_selection": dict(drop_stats),
    }
    (out_dir / "eval_firewall_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build strictly disjoint HER-26 real_box_cert_v2 panel.")
    ap.add_argument("--hf-hub-cache", type=Path, default=Path("~/.cache/huggingface/hub").expanduser())
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--firewall", type=Path, required=True)
    ap.add_argument("--rbg-train-jsonl", type=Path, default=None)
    ap.add_argument("--sealed-box-dir", type=Path, default=None)
    ap.add_argument("--fixed1k", type=Path, default=None)
    ap.add_argument("--realworld-v2-dir", type=Path, default=None)
    ap.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    ap.add_argument("--n-present", type=int, default=160)
    ap.add_argument("--n-absent-hard", type=int, default=160)
    ap.add_argument("--n-absent-cross", type=int, default=160)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args(argv)

    extra_coco: set[str] = set()
    extra_imgs: set[str] = set()
    for ep in args.exclude_manifest:
        if ep.is_file():
            for ln in ep.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                er = json.loads(ln)
                for k in ("coco_image_id", "exemplar_coco_image_id"):
                    if er.get(k):
                        extra_coco.add(str(er[k]))
                for k in ("scene_raw_sha256", "scene_rgb_sha256", "exemplar_raw_sha256", "image_raw_sha256", "image_rgb_sha256"):
                    if er.get(k):
                        extra_imgs.add(str(er[k]))

    rows = _load_refcocoplus_val_test_rows(args.hf_hub_cache)
    rec = build_real_box_cert_v2_from_rows(
        rows=rows,
        out_dir=args.out_dir,
        firewall_path=args.firewall,
        rbg_train_jsonl=args.rbg_train_jsonl,
        sealed_box_dir=args.sealed_box_dir,
        fixed1k_path=args.fixed1k,
        realworld_v2_dir=args.realworld_v2_dir,
        extra_excluded_coco_ids=extra_coco,
        extra_excluded_image_hashes=extra_imgs,
        n_present=args.n_present,
        n_absent_hard=args.n_absent_hard,
        n_absent_cross=args.n_absent_cross,
        seed=args.seed,
    )
    print(json.dumps(rec, indent=2), flush=True)
    return 0 if rec["verdict"] == "GO" else 1


if __name__ == "__main__":
    raise SystemExit(main())
