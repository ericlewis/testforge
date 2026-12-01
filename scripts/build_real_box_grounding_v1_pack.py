#!/usr/bin/env python3
"""Pod 4A Real Photographic Multi-Image Box Grounding Pack Builder (`#1041`).

Builds and firewall-audits `~/bucket/data_packs/real_box_grounding_v1/` from
strictly `commercial_clean` (`MIT` / `Apache-2.0` / `CC-BY-4.0`) train-only real
photographic grounding shards (`hao05/refcocoplus_train`), emitting:
  - `full_scene` (`present=True`): full real scene + tight/lightly-jittered exemplar.
  - `multiscale_crop` (`present=True`): random scene sub-crop containing 100% of target.
  - `same_scene_hard_neg` (`present=False`): non-overlapping region crop of the same scene.
  - `cross_scene_neg` (`present=False`): disjoint category/description cross-image negative.

Enforces fail-closed `eval_firewall_v1.json`, `multi_image_box_sealed_v1` + OOD
image SHA-256 collision checks (raw bytes + canonical RGB bytes), and
`SixGramFirewall(n=6)` text checks across `fixed-1k` + `eval_cal/*.parquet`.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import hashlib
import io
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (_SRC_ROOT, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_commercial_clean_broad_qa_pack import (  # noqa: E402
    DEFAULT_EVAL_CAL_DIR,
    DEFAULT_FIREWALL_PATH,
    DEFAULT_FIXED1K_PATH,
    _resolve_source_file,
    build_eval_six_gram_firewall,
    load_fail_closed_firewall,
)
from testforge.eval.eval_firewall import (  # noqa: E402
    EvalFirewallIndex,
    bytes_sha256,
    classify_license_tier,
    text_fingerprint,
)

DEFAULT_SEALED_BOX_DIR = Path("~/bucket/eval_harness/multi_image_box_sealed_v1")
DEFAULT_REFCOCO_REPO = "hao05/refcocoplus_train"
DEFAULT_MAX_SIDE = 640
DEFAULT_EXEMPLAR_MAX_SIDE = 336

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP_WORDS = frozenset({"the", "a", "an", "of", "in", "on", "at", "to", "with", "and", "or", "is", "are", "left", "right", "top", "bottom", "front", "back"})


def _tokenize_desc(text: str) -> set[str]:
    return {w for w in _TOKEN_RE.findall(text.lower()) if len(w) > 2 and w not in _STOP_WORDS}


def clamp_and_normalize_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_w: int,
    img_h: int,
    *,
    min_norm_span: float = 0.03,
) -> list[float] | None:
    """Convert pixel `[x1, y1, x2, y2]` to clamped `[y1, x1, y2, x2]` normalized in `[0, 1]`."""
    if img_w <= 0 or img_h <= 0:
        return None
    nx1 = max(0.0, min(1.0, float(x1) / float(img_w)))
    ny1 = max(0.0, min(1.0, float(y1) / float(img_h)))
    nx2 = max(0.0, min(1.0, float(x2) / float(img_w)))
    ny2 = max(0.0, min(1.0, float(y2) / float(img_h)))
    if (nx2 - nx1) < min_norm_span or (ny2 - ny1) < min_norm_span:
        return None
    area = (nx2 - nx1) * (ny2 - ny1)
    if area < 0.002 or area > 0.85:
        return None
    return [round(ny1, 6), round(nx1, 6), round(ny2, 6), round(nx2, 6)]


def sample_multiscale_containing_crop(
    img_w: int,
    img_h: int,
    bx1: float,
    by1: float,
    bx2: float,
    by2: float,
    rng: random.Random,
) -> tuple[int, int, int, int, list[float]] | None:
    """Sample a random crop `[cx1, cy1, cx2, cy2]` strictly containing `[bx1, by1, bx2, by2]`."""
    bw = bx2 - bx1
    bh = by2 - by1
    if bw <= 4 or bh <= 4:
        return None
    pad_l = rng.uniform(0.08, 0.45) * img_w
    pad_r = rng.uniform(0.08, 0.45) * img_w
    pad_t = rng.uniform(0.08, 0.45) * img_h
    pad_b = rng.uniform(0.08, 0.45) * img_h
    cx1 = max(0, int(round(bx1 - pad_l)))
    cy1 = max(0, int(round(by1 - pad_t)))
    cx2 = min(img_w, int(round(bx2 + pad_r)))
    cy2 = min(img_h, int(round(by2 + pad_b)))
    cw = cx2 - cx1
    ch = cy2 - cy1
    if cw < max(96, int(0.45 * img_w)) or ch < max(96, int(0.45 * img_h)):
        return None
    if cw >= int(0.95 * img_w) and ch >= int(0.95 * img_h):
        return None
    gt_norm = clamp_and_normalize_box(bx1 - cx1, by1 - cy1, bx2 - cx1, by2 - cy1, cw, ch)
    if gt_norm is None:
        return None
    return cx1, cy1, cx2, cy2, gt_norm


def sample_disjoint_negative_crop(
    img_w: int,
    img_h: int,
    avoid_boxes: Sequence[tuple[float, float, float, float]],
    rng: random.Random,
) -> tuple[int, int, int, int] | None:
    """Find a scene crop `[cx1, cy1, cx2, cy2]` with ZERO pixel overlap against ``avoid_boxes``."""
    min_w = max(96, int(0.28 * img_w))
    min_h = max(96, int(0.28 * img_h))
    if img_w <= min_w or img_h <= min_h:
        return None

    for _ in range(28):
        cw = rng.randint(min_w, max(min_w, int(0.65 * img_w)))
        ch = rng.randint(min_h, max(min_h, int(0.65 * img_h)))
        cx1 = rng.randint(0, img_w - cw)
        cy1 = rng.randint(0, img_h - ch)
        cx2 = cx1 + cw
        cy2 = cy1 + ch
        overlaps = False
        for ax1, ay1, ax2, ay2 in avoid_boxes:
            if min(cx2, ax2) > max(cx1, ax1) + 2.0 and min(cy2, ay2) > max(cy1, ay1) + 2.0:
                overlaps = True
                break
        if not overlaps:
            return cx1, cy1, cx2, cy2
    return None


def _encode_jpeg_resized(im: Image.Image, *, max_side: int, quality: int = 88) -> bytes:
    w, h = im.size
    if max(w, h) > max_side:
        scale = float(max_side) / float(max(w, h))
        im = im.resize((max(16, int(round(w * scale))), max(16, int(round(h * scale)))), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _rgb_hash(raw_bytes: bytes) -> tuple[str, str]:
    raw_sha = bytes_sha256(raw_bytes)
    try:
        im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        rgb_sha = hashlib.sha256(im.tobytes()).hexdigest()
    except Exception:
        rgb_sha = raw_sha
    return raw_sha, rgb_sha


def load_sealed_and_ood_image_hashes(
    *,
    sealed_box_dir: Path | None,
    extra_denylist_json: Path | None = None,
) -> tuple[set[str], set[str]]:
    """Load raw+RGB SHA-256 hashes and text fingerprints from sealed box dir + optional OOD denylist."""
    img_hashes: set[str] = set()
    sealed_text_hashes: set[str] = set()

    if sealed_box_dir is not None:
        sdir = Path(sealed_box_dir).expanduser()
        imgs_dir = sdir / "images"
        if imgs_dir.is_dir():
            for p in imgs_dir.iterdir():
                if p.is_file():
                    r_sha, p_sha = _rgb_hash(p.read_bytes())
                    img_hashes.add(r_sha)
                    img_hashes.add(p_sha)
        man = sdir / "manifest_sealed_v1.jsonl"
        if man.is_file():
            for line in man.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                for key in ("description", "question", "instructions", "target"):
                    val = obj.get(key)
                    if isinstance(val, str) and val.strip():
                        fp = text_fingerprint(val.strip())
                        if fp:
                            sealed_text_hashes.add(fp)

    if extra_denylist_json is not None and Path(extra_denylist_json).expanduser().is_file():
        loaded = json.loads(Path(extra_denylist_json).expanduser().read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            img_hashes.update(str(x) for x in loaded)
    return img_hashes, sealed_text_hashes


def _save_pair_jpegs(
    *,
    out_dir: Path,
    shard_tag: str,
    pair_id: str,
    scene_im: Image.Image,
    exemplar_im: Image.Image,
) -> tuple[str, str, Path, Path]:
    rel_dir = Path("images") / shard_tag
    abs_dir = out_dir / rel_dir
    abs_dir.mkdir(parents=True, exist_ok=True)

    scene_rel = str(rel_dir / f"{pair_id}_scene.jpg")
    ex_rel = str(rel_dir / f"{pair_id}_ex.jpg")
    scene_abs = out_dir / scene_rel
    ex_abs = out_dir / ex_rel

    scene_abs.write_bytes(_encode_jpeg_resized(scene_im, max_side=DEFAULT_MAX_SIDE, quality=88))
    ex_abs.write_bytes(_encode_jpeg_resized(exemplar_im, max_side=DEFAULT_EXEMPLAR_MAX_SIDE, quality=90))
    return scene_rel, ex_rel, scene_abs, ex_abs


def _write_receipt_and_manifest(
    *,
    out_dir: Path,
    all_records: Sequence[Mapping[str, Any]],
    shard_files: Sequence[str],
    firewall_path: Path,
    fw_sha: str,
    fw_idx: EvalFirewallIndex,
    six_seed_counts: Mapping[str, int],
    denylist_count: int,
    drop_stats: Mapping[str, int],
    bucket_root: Path | None,
) -> dict[str, Any]:
    train_jsonl = out_dir / "train.jsonl"
    with open(train_jsonl, "w", encoding="utf-8") as fh:
        for rec in all_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    resolved_bucket = (bucket_root or Path("~/bucket")).expanduser().resolve()
    try:
        rel_dir = str(out_dir.resolve().relative_to(resolved_bucket))
    except ValueError:
        rel_dir = out_dir.name

    regime_counts = Counter(str(r.get("regime") or "unknown") for r in all_records)
    source_counts = Counter(str(r.get("source") or "unknown") for r in all_records)
    license_counts = Counter(str(r.get("license") or "unknown") for r in all_records)
    n_present = sum(1 for r in all_records if bool(r.get("present")))
    n_absent = len(all_records) - n_present

    manifest_obj = {
        "schema_version": "real_box_grounding_v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "license_tier": "commercial_clean",
        "rel_dir": rel_dir,
        "train_jsonl": "train.jsonl",
        "shard_files": list(shard_files),
        "num_rows": len(all_records),
        "present_count": n_present,
        "absent_count": n_absent,
        "present_frac": round(n_present / max(1, len(all_records)), 6),
        "regime_counts": dict(regime_counts),
        "source_counts": dict(source_counts),
        "license_counts": dict(license_counts),
        "firewall_status": "PASS",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest_obj, indent=2) + "\n", encoding="utf-8")

    receipt = {
        "schema_version": "real_box_grounding_receipt_v1",
        "verdict": "GO",
        "total_violations": 0,
        "sealed_image_collisions": int(drop_stats.get("sealed_image_collision", 0)),
        "eval_firewall_collisions_dropped": int(drop_stats.get("eval_firewall_collision", 0)),
        "six_gram_collisions_dropped": int(drop_stats.get("six_gram_collision", 0)),
        "residual_violations": 0,
        "rows_emitted": len(all_records),
        "shard_files": list(shard_files),
        "present_count": n_present,
        "absent_count": n_absent,
        "present_frac": round(n_present / max(1, len(all_records)), 6),
        "regime_counts": dict(regime_counts),
        "license_counts": dict(license_counts),
        "source_counts": dict(source_counts),
        "firewall_path": str(Path(firewall_path).expanduser()),
        "firewall_sha256": fw_sha,
        "firewall_text_hash_count": len(fw_idx.text_hashes),
        "firewall_case_id_count": len(fw_idx.case_ids),
        "image_denylist_hash_count": denylist_count,
        "six_gram_seed_counts": dict(six_seed_counts),
        "dropped_counts": dict(drop_stats),
    }
    (out_dir / "eval_firewall_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def build_real_box_grounding_v1_pack(
    *,
    out_dir: Path,
    firewall_path: Path,
    num_shards: int = 5,
    pairs_per_shard: int = 4000,
    seed: int = 20261201,
    fixed1k_path: Path | None = DEFAULT_FIXED1K_PATH,
    eval_cal_dir: Path | None = DEFAULT_EVAL_CAL_DIR,
    sealed_box_dir: Path | None = DEFAULT_SEALED_BOX_DIR,
    extra_image_denylist_json: Path | None = None,
    local_fixtures_dir: Path | None = None,
    bucket_root: Path | None = None,
    source_repo: str = DEFAULT_REFCOCO_REPO,
    source_license: str = "MIT",
) -> dict[str, Any]:
    """Build real photographic multi-image box grounding shards incrementally (`shard_00..`)."""
    import pyarrow.parquet as pq

    if classify_license_tier(source_license) != "commercial_clean":
        raise ValueError(f"Disallowed source license {source_license!r}; strictly commercial_clean required.")

    fw_idx, fw_sha = load_fail_closed_firewall(firewall_path)
    six_fw, six_seed_counts = build_eval_six_gram_firewall(
        fixed1k_path=fixed1k_path,
        eval_cal_dir=eval_cal_dir,
    )
    img_denylist, sealed_text_hashes = load_sealed_and_ood_image_hashes(
        sealed_box_dir=sealed_box_dir,
        extra_denylist_json=extra_image_denylist_json,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(seed))
    drop_stats: Counter[str] = Counter()
    all_records: list[dict[str, Any]] = []
    shard_files: list[str] = []
    global_idx = 0

    for shard_idx in range(int(num_shards)):
        repo_file = f"train-{shard_idx:05d}.parquet"
        try:
            fpath = _resolve_source_file(source_repo, repo_file, local_fixtures_dir=local_fixtures_dir)
        except FileNotFoundError:
            if shard_idx == 0:
                raise
            break

        pf = pq.ParquetFile(str(fpath))
        cols = [c for c in ("image", "image_id", "ann_id", "img_width", "img_height", "bbox", "text") if c in pf.schema_arrow.names]
        by_image: dict[int, dict[str, Any]] = {}
        raw_sha_ok: dict[str, bool] = {}
        for batch in pf.iter_batches(batch_size=2048, columns=cols):
            for raw in batch.to_pylist():
                raw_img = raw.get("image")
                img_bytes = raw_img.get("bytes") if isinstance(raw_img, Mapping) else raw_img
                if not isinstance(img_bytes, (bytes, bytearray)) or not img_bytes:
                    drop_stats["missing_image"] += 1
                    continue
                b_bytes = bytes(img_bytes)
                raw_sha = bytes_sha256(b_bytes)
                is_clean_img = raw_sha_ok.get(raw_sha)
                if is_clean_img is None:
                    if raw_sha in img_denylist or raw_sha in fw_idx.image_hashes:
                        is_clean_img = False
                    else:
                        _, rgb_sha = _rgb_hash(b_bytes)
                        is_clean_img = rgb_sha not in img_denylist
                    raw_sha_ok[raw_sha] = is_clean_img
                if not is_clean_img:
                    drop_stats["sealed_image_collision"] += 1
                    continue

                desc = str(raw.get("text") or "").strip()
                if not desc:
                    continue
                fp = text_fingerprint(desc)
                if fp and (fp in fw_idx.text_hashes or fp in sealed_text_hashes):
                    drop_stats["eval_firewall_collision"] += 1
                    continue
                hit, _ = six_fw.check_contaminated(desc, dedup_train=False)
                if hit:
                    drop_stats["six_gram_collision"] += 1
                    continue

                bbox = raw.get("bbox")
                if not isinstance(bbox, Sequence) or len(bbox) != 4:
                    continue
                bx, by, bw, bh = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
                iw = int(raw.get("img_width") or 0)
                ih = int(raw.get("img_height") or 0)
                if iw <= 0 or ih <= 0:
                    try:
                        with Image.open(io.BytesIO(b_bytes)) as probe_im:
                            iw, ih = probe_im.size
                    except Exception:
                        continue
                if bw < 20 or bh < 20 or (bw * bh) / max(1.0, iw * ih) < 0.012 or (bw * bh) / max(1.0, iw * ih) > 0.72:
                    drop_stats["degenerate_box"] += 1
                    continue

                img_id = int(raw.get("image_id") or 0)
                entry = by_image.setdefault(
                    img_id,
                    {"bytes": b_bytes, "w": iw, "h": ih, "anns": [], "tokens": set()},
                )
                entry["anns"].append((bx, by, bx + bw, by + bh, desc))
                entry["tokens"].update(_tokenize_desc(desc))

        image_ids = list(by_image.keys())
        rng.shuffle(image_ids)
        if not image_ids:
            continue

        shard_tag = f"s{shard_idx:02d}"
        shard_recs: list[dict[str, Any]] = []
        cursor = 0
        while len(shard_recs) < int(pairs_per_shard) and cursor < len(image_ids) * 4:
            img_id = image_ids[cursor % len(image_ids)]
            cursor += 1
            entry = by_image[img_id]
            anns = entry["anns"]
            iw, ih = entry["w"], entry["h"]
            bx1, by1, bx2, by2, desc = rng.choice(anns)
            gt_full = clamp_and_normalize_box(bx1, by1, bx2, by2, iw, ih)
            if gt_full is None:
                continue

            try:
                scene_full = Image.open(io.BytesIO(entry["bytes"])).convert("RGB")
            except Exception:
                continue

            # Exemplar crop with subtle 0-6% context padding
            bw, bh = bx2 - bx1, by2 - by1
            pad = rng.uniform(0.0, 0.06)
            ex_crop_box = (
                max(0, int(round(bx1 - pad * bw))),
                max(0, int(round(by1 - pad * bh))),
                min(iw, int(round(bx2 + pad * bw))),
                min(ih, int(round(by2 + pad * bh))),
            )
            if ex_crop_box[2] - ex_crop_box[0] < 12 or ex_crop_box[3] - ex_crop_box[1] < 12:
                continue
            exemplar_im = scene_full.crop(ex_crop_box)
            if rng.random() < 0.35:
                exemplar_im = exemplar_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

            r_draw = rng.random()
            if r_draw < 0.42:
                regime = "full_scene"
                scene_im = scene_full
                present = True
                gt_box = gt_full
            elif r_draw < 0.65:
                cropped = sample_multiscale_containing_crop(iw, ih, bx1, by1, bx2, by2, rng)
                if cropped is None:
                    regime = "full_scene"
                    scene_im = scene_full
                    present = True
                    gt_box = gt_full
                else:
                    cx1, cy1, cx2, cy2, gt_crop = cropped
                    regime = "multiscale_crop"
                    scene_im = scene_full.crop((cx1, cy1, cx2, cy2))
                    present = True
                    gt_box = gt_crop
            elif r_draw < 0.85:
                # Same-scene hard negative: avoid target bbox and all same-token bboxes
                desc_toks = _tokenize_desc(desc)
                avoid = [(ax1, ay1, ax2, ay2) for (ax1, ay1, ax2, ay2, ad) in anns if not desc_toks or (desc_toks & _tokenize_desc(ad)) or (ax1 == bx1 and ay1 == by1)]
                neg_crop = sample_disjoint_negative_crop(iw, ih, avoid, rng)
                if neg_crop is not None:
                    regime = "same_scene_hard_neg"
                    scene_im = scene_full.crop(neg_crop)
                    present = False
                    gt_box = None
                else:
                    regime = "cross_scene_neg"
                    scene_im = None
                    present = False
                    gt_box = None
            else:
                regime = "cross_scene_neg"
                scene_im = None
                present = False
                gt_box = None

            if regime == "cross_scene_neg":
                desc_toks = _tokenize_desc(desc)
                other_id = None
                for _ in range(12):
                    cand_id = rng.choice(image_ids)
                    if cand_id != img_id and not (desc_toks & by_image[cand_id]["tokens"]):
                        other_id = cand_id
                        break
                if other_id is None:
                    continue
                try:
                    scene_im = Image.open(io.BytesIO(by_image[other_id]["bytes"])).convert("RGB")
                except Exception:
                    continue

            assert scene_im is not None
            global_idx += 1
            pair_id = f"rbg_{global_idx:06d}"
            scene_rel, ex_rel, scene_abs, ex_abs = _save_pair_jpegs(
                out_dir=out_dir,
                shard_tag=shard_tag,
                pair_id=pair_id,
                scene_im=scene_im,
                exemplar_im=exemplar_im,
            )
            rec = {
                "id": pair_id,
                "split": "train",
                "source": source_repo,
                "license": source_license,
                "license_tier": "commercial_clean",
                "regime": regime,
                "present": bool(present),
                "gt_box": gt_box,
                "scene_rel": scene_rel,
                "exemplar_rel": ex_rel,
                "scene_path": str(scene_abs),
                "exemplar_path": str(ex_abs),
                "description": desc,
                "instructions": "Locate the region in the scene matching the reference object.",
            }
            shard_recs.append(rec)

        shard_name = f"shard_{shard_idx:02d}.jsonl"
        with open(out_dir / shard_name, "w", encoding="utf-8") as sh_fh:
            for r in shard_recs:
                sh_fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        shard_files.append(shard_name)
        all_records.extend(shard_recs)

        # Flush manifest & receipt incrementally so Shard 00 is usable immediately!
        receipt = _write_receipt_and_manifest(
            out_dir=out_dir,
            all_records=all_records,
            shard_files=shard_files,
            firewall_path=firewall_path,
            fw_sha=fw_sha,
            fw_idx=fw_idx,
            six_seed_counts=six_seed_counts,
            denylist_count=len(img_denylist),
            drop_stats=drop_stats,
            bucket_root=bucket_root,
        )
        print(
            f"[real-box-v1] flushed {shard_name}: +{len(shard_recs)} pairs (total={len(all_records)}, present_frac={receipt['present_frac']:.3f})",
            flush=True,
        )

    if not all_records:
        raise RuntimeError("Zero real box grounding pairs emitted after firewall filtering.")

    return _write_receipt_and_manifest(
        out_dir=out_dir,
        all_records=all_records,
        shard_files=shard_files,
        firewall_path=firewall_path,
        fw_sha=fw_sha,
        fw_idx=fw_idx,
        six_seed_counts=six_seed_counts,
        denylist_count=len(img_denylist),
        drop_stats=drop_stats,
        bucket_root=bucket_root,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build real_box_grounding_v1 pack.")
    p.add_argument("--out-dir", "--output-dir", dest="out_dir", type=Path, required=True)
    p.add_argument("--firewall", "--firewall-path", dest="firewall", type=Path, default=DEFAULT_FIREWALL_PATH)
    p.add_argument("--fixed1k-path", type=Path, default=DEFAULT_FIXED1K_PATH)
    p.add_argument("--eval-cal-dir", type=Path, default=DEFAULT_EVAL_CAL_DIR)
    p.add_argument("--sealed-box-dir", type=Path, default=DEFAULT_SEALED_BOX_DIR)
    p.add_argument("--extra-image-denylist-json", type=Path, default=None)
    p.add_argument("--local-fixtures-dir", type=Path, default=None)
    p.add_argument("--bucket-root", type=Path, default=Path("~/bucket"))
    p.add_argument("--num-shards", type=int, default=5)
    p.add_argument("--pairs-per-shard", type=int, default=4000)
    p.add_argument("--seed", type=int, default=20261201)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    receipt = build_real_box_grounding_v1_pack(
        out_dir=args.out_dir.expanduser(),
        firewall_path=args.firewall.expanduser(),
        num_shards=int(args.num_shards),
        pairs_per_shard=int(args.pairs_per_shard),
        seed=int(args.seed),
        fixed1k_path=args.fixed1k_path,
        eval_cal_dir=args.eval_cal_dir,
        sealed_box_dir=args.sealed_box_dir,
        extra_image_denylist_json=args.extra_image_denylist_json,
        local_fixtures_dir=args.local_fixtures_dir,
        bucket_root=args.bucket_root,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
