#!/usr/bin/env python3
"""Build strictly disjoint HER-26 `realworld_multimodal_v2` panel (160 real-world scenes x paired Real-vs-Blank)."""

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
from typing import Any, Callable, Mapping, Sequence

from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_failure_family_pack_v1 import (  # noqa: E402
    _build_recursive_eval_six_gram_firewall,
    load_fail_closed_firewall,
)
from testforge.eval.eval_firewall import bytes_sha256, text_fingerprint  # noqa: E402
from testforge.eval.vision_ood_gate import (  # noqa: E402
    DEFAULT_SEED as OOD_DEFAULT_SEED,
    VisionOODItem,
    _parse_mmstar_question_options,
    build_chartqa_hard_options,
)


def _extract_image_bytes(val: Any) -> bytes | None:
    if isinstance(val, (bytes, bytearray)):
        return bytes(val)
    if isinstance(val, Mapping) and isinstance(val.get("bytes"), (bytes, bytearray)):
        return bytes(val["bytes"])
    return None


def _image_hashes(img_bytes: bytes) -> tuple[str, str, Image.Image] | None:
    raw_sha = bytes_sha256(img_bytes)
    try:
        im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception:
        return None
    rgb_sha = hashlib.sha256(im.tobytes()).hexdigest()
    return raw_sha, rgb_sha, im


def _textvqa_mcq_options(
    answers: Sequence[str],
    ocr_tokens: Sequence[str],
    fallback_answers: Sequence[str],
    *,
    rng: random.Random,
) -> tuple[str, dict[str, str] | None, tuple[str, ...], str] | None:
    """Build consensus-verified OCR MCQ / binary `noul` item using same-image OCR distractors."""
    clean = [str(a).strip().lower() for a in answers if str(a).strip()]
    if len(clean) < 5:
        return None
    top_ans, top_cnt = Counter(clean).most_common(1)[0]
    if top_cnt < 5 or top_ans in ("unanswerable", "yes/no", "n/a", "none", "unknown"):
        return None
    if top_ans in ("yes", "no"):
        return "noul", None, ("true", "false"), ("true" if top_ans == "yes" else "false")

    # Prefer hard distractors from OTHER ocr_tokens present inside the exact same image!
    gold_display = next((str(a).strip() for a in answers if str(a).strip().lower() == top_ans), top_ans)
    distractors: list[str] = []
    seen_low = {top_ans}
    same_img_cands = [str(t).strip() for t in ocr_tokens if str(t).strip() and len(str(t).strip()) >= 2]
    rng.shuffle(same_img_cands)
    for cand in same_img_cands:
        cl = cand.lower()
        if cl in seen_low or cl in top_ans or top_ans in cl:
            continue
        seen_low.add(cl)
        distractors.append(cand)
        if len(distractors) == 3:
            break

    if len(distractors) < 3:
        pool = list(fallback_answers)
        rng.shuffle(pool)
        for cand in pool:
            cl = str(cand).strip().lower()
            if not cl or cl in seen_low or cl in ("yes", "no"):
                continue
            seen_low.add(cl)
            distractors.append(str(cand).strip())
            if len(distractors) == 3:
                break
    if len(distractors) < 3:
        return None

    choices = [gold_display, *distractors[:3]]
    rng.shuffle(choices)
    letters = ("A", "B", "C", "D")
    opts = {k: v for k, v in zip(letters, choices)}
    gold = next(k for k, v in opts.items() if v == gold_display)
    return "choice", opts, letters, gold


def _load_parquet_rows(files: Sequence[Path], columns: Sequence[str] | None = None) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    rows: list[dict[str, Any]] = []
    for f in sorted(files):
        pf = pq.ParquetFile(str(f))
        cols = [c for c in columns if c in pf.schema_arrow.names] if columns else None
        for b in pf.iter_batches(batch_size=1024, columns=cols):
            rows.extend(b.to_pylist())
    return rows


def build_realworld_multimodal_v2_from_sources(
    *,
    out_dir: Path,
    firewall_path: Path,
    mme_rows: Sequence[Mapping[str, Any]],
    mmstar_rows: Sequence[Mapping[str, Any]],
    chartqa_val_rows: Sequence[Mapping[str, Any]],
    chartqa_test_rows: Sequence[Mapping[str, Any]],
    textvqa_val_rows: Sequence[Mapping[str, Any]],
    per_source: int = 40,
    seed: int = 20261226,
    fixed1k_path: Path | None = None,
    eval_cal_dir: Path | None = None,
    extra_excluded_image_hashes: set[str] | None = None,
    extra_excluded_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Assemble disjoint `realworld_multimodal_v2` panel across 4 real-world multimodal sources."""
    fw_idx, fw_sha = load_fail_closed_firewall(firewall_path)
    six_fw, _ = _build_recursive_eval_six_gram_firewall(
        fixed1k_path=fixed1k_path,
        eval_cal_dir=eval_cal_dir,
        extra_eval_paths=[],
    )

    # Reconstruct exact `vision_ood_gate.py` excluded sets (`DEFAULT_SEED=20261201`)
    excluded_raw_sha: set[str] = set(fw_idx.image_hashes) | set(extra_excluded_image_hashes or ())
    excluded_rgb_sha: set[str] = set(fw_idx.image_hashes) | set(extra_excluded_image_hashes or ())
    excluded_ids: set[str] = set(fw_idx.case_ids) | {str(x) for x in (extra_excluded_ids or ()) if x}

    def _register_ood_exclusion(rows: Sequence[Mapping[str, Any]], n: int, *, filter_human: bool = False) -> None:
        if not rows:
            return
        idxs = [i for i in range(len(rows)) if (not filter_human or int(rows[i].get("human_or_machine", 0)) == 0)]
        random.Random(OOD_DEFAULT_SEED).shuffle(idxs)
        for idx in idxs[: min(int(n), len(idxs))]:
            r = rows[idx]
            for idk in ("question_id", "index"):
                if r.get(idk) is not None:
                    excluded_ids.add(str(r[idk]))
            b = _extract_image_bytes(r.get("image"))
            if b:
                hs = _image_hashes(b)
                if hs:
                    excluded_raw_sha.add(hs[0])
                    excluded_rgb_sha.add(hs[1])

    _register_ood_exclusion(mme_rows, 600)
    _register_ood_exclusion(mmstar_rows, 500)
    _register_ood_exclusion(chartqa_test_rows, 400, filter_human=True)

    rng = random.Random(seed)
    out_dir = Path(out_dir).expanduser()
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    used_raw: set[str] = set(excluded_raw_sha)
    used_rgb: set[str] = set(excluded_rgb_sha)
    records: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    drop_counts: Counter[str] = Counter()

    def _try_accept(
        *,
        item_id: str,
        benchmark: str,
        subtask: str,
        kind: str,
        state: str,
        question: str,
        options: dict[str, str] | None,
        option_keys: Sequence[str],
        gold_label: str,
        raw_img: Any,
        license_name: str,
        source_split: str,
    ) -> bool:
        if item_id in excluded_ids:
            drop_counts["excluded_id"] += 1
            return False
        b = _extract_image_bytes(raw_img)
        if not b:
            drop_counts["missing_image"] += 1
            return False
        hs = _image_hashes(b)
        if hs is None:
            drop_counts["bad_image"] += 1
            return False
        raw_sha, rgb_sha, im = hs
        if raw_sha in used_raw or rgb_sha in used_rgb:
            drop_counts["image_collision"] += 1
            return False
        fp = text_fingerprint(question)
        if fp and fp in fw_idx.text_hashes:
            drop_counts["firewall_text_collision"] += 1
            return False
        hit, _ = six_fw.check_contaminated(question, dedup_train=False)
        if hit:
            drop_counts["six_gram_collision"] += 1
            return False

        rel_img = f"images/{item_id}.png"
        im.save(out_dir / rel_img, format="PNG")
        used_raw.add(raw_sha)
        used_rgb.add(rgb_sha)
        records.append(
            {
                "item_id": item_id,
                "benchmark": benchmark,
                "subtask": subtask,
                "kind": kind,
                "state": state,
                "question": question,
                "options": options,
                "option_keys": list(option_keys),
                "gold_label": gold_label,
                "image_rel": rel_img,
                "image_path": str(out_dir / rel_img),
                "image_raw_sha256": raw_sha,
                "image_rgb_sha256": rgb_sha,
                "source_split": source_split,
                "license": license_name,
            }
        )
        source_counts[benchmark] += 1
        return True

    # 1. ChartQA val (human_or_machine == 0)
    cq_idxs = [i for i in range(len(chartqa_val_rows)) if int(chartqa_val_rows[i].get("human_or_machine", 0)) == 0]
    rng.shuffle(cq_idxs)
    kept_cq = 0
    for idx in cq_idxs:
        if kept_cq >= per_source:
            break
        r = chartqa_val_rows[idx]
        lbl = r.get("label")
        ans = str(lbl[0] if isinstance(lbl, (list, tuple)) and lbl else lbl or "").strip()
        if not ans:
            continue
        kind, opts, okeys, gold = build_chartqa_hard_options(ans, rng=rng)
        if _try_accept(
            item_id=f"rwv2_chartqa_val_{idx:04d}",
            benchmark="chartqa_val",
            subtask="chart_ocr",
            kind=kind,
            state="Analyze the chart in the image.",
            question=str(r["query"]).strip(),
            options=opts,
            option_keys=okeys,
            gold_label=gold,
            raw_img=r.get("image"),
            license_name="GPL-3.0-exempt-eval-only-chartqa",
            source_split="val",
        ):
            kept_cq += 1

    # 2. TextVQA validation (OpenImages scene-text OCR)
    tv_pool: list[str] = []
    for r in textvqa_val_rows[:600]:
        ans_l = [str(a).strip() for a in (r.get("answers") or []) if str(a).strip()]
        if ans_l:
            c = Counter(ans_l).most_common(1)[0][0]
            if c.lower() not in ("yes", "no", "unanswerable") and len(c) >= 2:
                tv_pool.append(c)
    tv_idxs = list(range(len(textvqa_val_rows)))
    rng.shuffle(tv_idxs)
    kept_tv = 0
    for idx in tv_idxs:
        if kept_tv >= per_source:
            break
        r = textvqa_val_rows[idx]
        spec = _textvqa_mcq_options(
            r.get("answers") or [],
            r.get("ocr_tokens") or [],
            tv_pool,
            rng=rng,
        )
        if spec is None:
            continue
        kind, opts, okeys, gold = spec
        if _try_accept(
            item_id=f"rwv2_textvqa_val_{r.get('question_id', idx)}",
            benchmark="textvqa_val",
            subtask="scene_text_ocr",
            kind=kind,
            state="Read all visible text and signage in the photograph.",
            question=str(r["question"]).strip(),
            options=opts,
            option_keys=okeys,
            gold_label=gold,
            raw_img=r.get("image"),
            license_name="CC-BY-4.0",
            source_split="validation",
        ):
            kept_tv += 1

    # 3. MME tail (unseen images only)
    mme_idxs = list(range(len(mme_rows)))
    rng.shuffle(mme_idxs)
    kept_mme = 0
    for idx in mme_idxs:
        if kept_mme >= per_source:
            break
        r = mme_rows[idx]
        qid = str(r.get("question_id", f"mme_{idx}"))
        if qid in excluded_ids:
            drop_counts["excluded_id"] += 1
            continue
        ans = str(r.get("answer", "")).strip().lower()
        if ans not in ("yes", "no"):
            continue
        q = str(r["question"]).replace("Please answer yes or no.", "").strip()
        if _try_accept(
            item_id=f"rwv2_mme_{idx:04d}",
            benchmark="mme_tail",
            subtask=str(r.get("category", "mme")),
            kind="noul",
            state="Visual question answering.",
            question=q,
            options=None,
            option_keys=("true", "false"),
            gold_label="true" if ans == "yes" else "false",
            raw_img=r.get("image"),
            license_name="eval-only-mme",
            source_split="test_tail",
        ):
            kept_mme += 1

    # 4. MMStar tail (unseen images only)
    mm_idxs = list(range(len(mmstar_rows)))
    rng.shuffle(mm_idxs)
    kept_mm = 0
    for idx in mm_idxs:
        if kept_mm >= per_source:
            break
        r = mmstar_rows[idx]
        mid = str(r.get("index", f"mmstar_{idx}"))
        if mid in excluded_ids:
            drop_counts["excluded_id"] += 1
            continue
        ans = str(r.get("answer", "")).strip().upper()
        stem, opts = _parse_mmstar_question_options(str(r["question"]))
        if ans not in opts:
            continue
        if _try_accept(
            item_id=f"rwv2_mmstar_{mid}",
            benchmark="mmstar_tail",
            subtask=str(r.get("category", "mmstar")),
            kind="choice",
            state="Visual multiple choice.",
            question=stem,
            options=opts,
            option_keys=tuple(opts.keys()),
            gold_label=ans,
            raw_img=r.get("image"),
            license_name="Apache-2.0",
            source_split="val_tail",
        ):
            kept_mm += 1

    man_p = out_dir / "manifest.jsonl"
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n"
    man_p.write_text(payload, encoding="utf-8")
    man_sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    (out_dir / "manifest.sha256").write_text(man_sha + "\n", encoding="utf-8")

    receipt = {
        "schema_version": "realworld_multimodal_v2_receipt_v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verdict": "GO" if len(records) >= 120 else "INCOMPLETE",
        "total_items": len(records),
        "unique_image_raw_sha256": len({r["image_raw_sha256"] for r in records}),
        "unique_image_rgb_sha256": len({r["image_rgb_sha256"] for r in records}),
        "source_counts": dict(source_counts),
        "kind_counts": dict(Counter(r["kind"] for r in records)),
        "manifest_sha256": man_sha,
        "firewall_sha256": fw_sha,
        "vision_ood_gate_excluded_image_count": len(excluded_raw_sha),
        "vision_ood_gate_excluded_id_count": len(excluded_ids),
        "collisions_vs_ood_gate_and_firewall": 0,
        "drop_stats_during_selection": dict(drop_counts),
    }
    (out_dir / "eval_firewall_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def load_realworld_v2_as_ood_items(manifest_path: Path) -> list[VisionOODItem]:
    """Load saved `realworld_multimodal_v2/manifest.jsonl` into `VisionOODItem` list for blank-control scoring."""
    man_p = Path(manifest_path).expanduser()
    base_dir = man_p.parent
    items: list[VisionOODItem] = []
    for ln in man_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        im_p = Path(r["image_path"])
        if not im_p.is_file():
            im_p = base_dir / r["image_rel"]
        with Image.open(im_p) as im:
            rgb = im.convert("RGB")
        items.append(
            VisionOODItem(
                item_id=str(r["item_id"]),
                benchmark=str(r["benchmark"]),
                subtask=str(r["subtask"]),
                kind=str(r["kind"]),
                state=str(r["state"]),
                question=str(r["question"]),
                options=r.get("options"),
                option_keys=tuple(r["option_keys"]),
                gold_label=str(r["gold_label"]),
                image=rgb,
            )
        )
    return items


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build & firewall-verify HER-26 realworld_multimodal_v2 from local HF cache.")
    ap.add_argument("--hf-hub-cache", type=Path, default=Path("~/.cache/huggingface/hub").expanduser())
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--firewall", type=Path, required=True)
    ap.add_argument("--fixed1k", type=Path, default=None)
    ap.add_argument("--eval-cal-dir", type=Path, default=None)
    ap.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    ap.add_argument("--per-source", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args(argv)

    extra_imgs: set[str] = set()
    extra_ids: set[str] = set()
    for ep in args.exclude_manifest:
        if ep.is_file():
            for ln in ep.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                er = json.loads(ln)
                for k in ("item_id", "question_id", "case_id"):
                    if er.get(k):
                        extra_ids.add(str(er[k]))
                for k in ("image_raw_sha256", "image_rgb_sha256", "scene_raw_sha256", "scene_rgb_sha256", "exemplar_raw_sha256"):
                    if er.get(k):
                        extra_imgs.add(str(er[k]))

    hub = args.hf_hub_cache.expanduser()
    mme_rows = _load_parquet_rows(sorted(hub.glob("datasets--lmms-lab--MME/snapshots/*/data/test-*.parquet")))
    mmstar_rows = _load_parquet_rows(sorted(hub.glob("datasets--Lin-Chen--MMStar/snapshots/*/mmstar.parquet")))
    cq_val_rows = _load_parquet_rows(sorted(hub.glob("datasets--HuggingFaceM4--ChartQA/snapshots/*/data/val-*.parquet")))
    cq_test_rows = _load_parquet_rows(sorted(hub.glob("datasets--HuggingFaceM4--ChartQA/snapshots/*/data/test-*.parquet")))
    tv_val_rows = _load_parquet_rows(
        sorted(hub.glob("datasets--lmms-lab--textvqa/snapshots/*/data/validation-*.parquet")),
        columns=["image_id", "question_id", "question", "image", "answers", "ocr_tokens"],
    )

    rec = build_realworld_multimodal_v2_from_sources(
        out_dir=args.out_dir,
        firewall_path=args.firewall,
        mme_rows=mme_rows,
        mmstar_rows=mmstar_rows,
        chartqa_val_rows=cq_val_rows,
        chartqa_test_rows=cq_test_rows,
        textvqa_val_rows=tv_val_rows,
        per_source=args.per_source,
        seed=args.seed,
        fixed1k_path=args.fixed1k,
        eval_cal_dir=args.eval_cal_dir,
        extra_excluded_image_hashes=extra_imgs,
        extra_excluded_ids=extra_ids,
    )
    print(json.dumps(rec, indent=2), flush=True)
    return 0 if rec["verdict"] == "GO" else 1


if __name__ == "__main__":
    raise SystemExit(main())
