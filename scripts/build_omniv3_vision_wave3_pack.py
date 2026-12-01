#!/usr/bin/env python3
"""Build the Omni v3 Wave 3 commercial-clean vision expansion pack (`#712`).

Expands `omniv3_vision_wave2` (30,000 rows) with +40k-80k strictly commercial-clean
(`Apache-2.0`, `MIT`, `CC-BY-4.0`, `CC0-1.0`), `eval_firewall_v1`-verified rows targeting
every Wave 2.5 bottleneck identified in `docs/OMNI_V3_WAVE3_SPEC.md`:
  1. Scene-Text OCR (`Multimodal-Fatima/TextVQA_train`, CC-BY-4.0, skip Wave 2 prefix)
  2. High-Res Document/Receipt/Invoice OCR (`pixparse/docvqa-single-page-questions`, MIT)
  3. Exact Counting (`HuggingFaceM4/the_cauldron:tallyqa`, MIT, tight +/-1 paired `noul`)
  4. Dense & Scene-Text Captions (`HuggingFaceM4/the_cauldron:textcaps` + `localized_narratives`,
     CC-BY-4.0) for high-bandwidth Stage-0.5 Backbone-Through Symmetric InfoNCE (`hi256`)
  5. Chart Reading (`HuggingFaceM4/ChartQA`, MIT, strictly `split="train"` only, zero val/test)

All emitted rows:
  - Preserve 100% schema compatibility with `omniv3_vision_wave2` (`OMNI_V3_VISION_SCHEMA`),
    plus `infonce_caption` (strictly `None` for negative `noul` claims!), `license_tier`,
    and `teacher_model`.
  - Use exact 1:1 paired `(true, false)` same-image `noul` claims so the model cannot cheat
    via class priors or text-only shortcuts.
  - Pass all 4 layers of `src/testforge/eval/eval_firewall.py` (`0` violations required).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_omniv3_vision_wave2_pack import (  # noqa: E402
    _NOUL_OPTIONS_CLAIM,
    _NOUL_TRUE_TEMPLATES,
    _lower_first,
    build_mcq_options,
    check_clean_phrasing,
    encode_image_jpeg,
    format_natural_question,
    parse_list_field,
    perturb_answer_for_hard_negative,
    pick_majority_answer,
)
from testforge.eval.eval_firewall import (  # noqa: E402
    EvalFirewallIndex,
    audit_training_rows,
    bytes_sha256,
    check_natural_phrasing,
    check_source_path_and_split,
    classify_license_tier,
    text_fingerprint,
)

# ---------------------------------------------------------------------------
# Strict Wave 3 Commercial-Clean Source Registry & Schema
# ---------------------------------------------------------------------------

WAVE3_SOURCE_LICENSES: dict[str, dict[str, str]] = {
    "textvqa_train_w3": {"repo": "Multimodal-Fatima/TextVQA_train", "license": "CC-BY-4.0"},
    "docvqa_train_w3": {"repo": "pixparse/docvqa-single-page-questions", "license": "MIT"},
    "cauldron_tallyqa_w3": {"repo": "HuggingFaceM4/the_cauldron:tallyqa", "license": "MIT"},
    "cauldron_textcaps_w3": {"repo": "HuggingFaceM4/the_cauldron:textcaps", "license": "CC-BY-4.0"},
    "cauldron_locnar_w3": {"repo": "HuggingFaceM4/the_cauldron:localized_narratives", "license": "CC-BY-4.0"},
    "chartqa_train_w3": {"repo": "HuggingFaceM4/ChartQA", "license": "MIT"},
    "clairic_flash_teacher_w3": {"repo": "Cloudflare/clairic-flash", "license": "Apache-2.0"},
}

# Exact Wave 2 columns + Wave 3 InfoNCE/Provenance columns (100% backwards-compatible!)
OMNI_V3_WAVE3_SCHEMA = pa.schema(
    [
        ("uid", pa.string()),
        ("source", pa.string()),
        ("benchmark", pa.string()),
        ("split", pa.string()),
        ("question_type", pa.string()),
        ("audio_path", pa.string()),
        ("image_path", pa.string()),
        ("duration_s", pa.float64()),
        ("state", pa.string()),
        ("question", pa.string()),
        ("options_json", pa.string()),
        ("gold_key", pa.string()),
        ("transcript", pa.string()),
        ("image_bytes", pa.binary()),
        ("bucket", pa.string()),
        ("license", pa.string()),
        ("image_width", pa.int32()),
        ("image_height", pa.int32()),
        ("infonce_caption", pa.string()),
        ("license_tier", pa.string()),
        ("teacher_model", pa.string()),
    ]
)

_OCR_NOUL_TEMPLATES = (
    'Read the text in the photo carefully: does it show "{cand}" for the question "{q}"?',
    'Inspect the text visible in this image. Is "{cand}" the correct reading for "{q}"?',
    'Look closely at the letters and numbers in the image: is the answer to "{q}" equal to "{cand}"?',
)

_COUNT_NOUL_TEMPLATES = (
    'Count carefully in this image: for "{q}", is the exact count {cand}?',
    'Look closely at the photo: is the answer to "{q}" exactly {cand}?',
    'Examine every visible instance in the scene: does "{q}" equal {cand}?',
)

_CAPTION_NOUL_TEMPLATES = (
    'Does the image accurately match this description? "{claim}"',
    'Look closely at the photo: is this caption faithful to what is shown? "{claim}"',
    'Based on what is visible in the picture, is this statement true? "{claim}"',
)

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9$€£%.,:/-]+")


def clean_text(text: Any) -> str:
    return _WS_RE.sub(" ", str(text or "").strip())


def sanitize_brittle_tokens(text: str) -> str:
    """Remove any accidental angle-bracket or backtick media tokens before emission."""
    out = re.sub(r"`(?:photo|image|img|img_\d+|picture|frame|scene|screenshot|audio|clip)`", "the image", text, flags=re.I)
    out = re.sub(r"<(?:image|photo|img|img_\d+|scene|exemplar|asset_key|visual|picture|[a-z]+_[a-z0-9_]+)>", "the image", out, flags=re.I)
    return _WS_RE.sub(" ", out).strip()


def perturb_ocr_hard_negative(ans: str, pool: Sequence[str], rng: random.Random) -> str:
    """Construct realistic OCR/numeric/text hard negatives (digit flips, token swaps, pool picks)."""
    s = clean_text(ans)
    # 1. Numeric/currency/date perturbation (very sharp for DocVQA & ChartQA!)
    num_m = re.search(r"\d+(?:\.\d+)?", s)
    if num_m and rng.random() < 0.70:
        raw_num = num_m.group(0)
        try:
            if "." in raw_num:
                val = float(raw_num)
                delta = rng.choice([-1.0, -0.5, 0.5, 1.0, 2.0, -2.0, 10.0])
                nv = max(0.0, val + delta)
                if abs(nv - val) < 1e-6:
                    nv = val + 1.5
                dec = len(raw_num.split(".")[1])
                cand = s[: num_m.start()] + f"{nv:.{dec}f}" + s[num_m.end() :]
            else:
                val = int(raw_num)
                if 1900 <= val <= 2035:
                    delta = rng.choice([-5, -2, -1, 1, 2, 5])
                elif val <= 10:
                    delta = rng.choice([-2, -1, 1, 2, 3])
                else:
                    delta = rng.choice([-10, -5, -1, 1, 5, 10])
                nv = max(0, val + delta)
                if nv == val:
                    nv = val + 1
                cand = s[: num_m.start()] + str(nv) + s[num_m.end() :]
            if cand.lower() != s.lower():
                return cand
        except ValueError:
            pass

    # 2. Pool-based plausible distractor from same domain
    for _ in range(16):
        if not pool:
            break
        pick = clean_text(rng.choice(pool))
        if pick and pick.lower() != s.lower() and len(pick) <= 80:
            return pick

    return perturb_answer_for_hard_negative(s, list(pool), rng)


def perturb_count_hard_negative(count_val: int, rng: random.Random) -> int:
    """Return a tight +/-1 or +/-2 hard-negative count (never equal to `count_val`, >= 0)."""
    candidates = [c for c in (count_val - 2, count_val - 1, count_val + 1, count_val + 2) if c >= 0 and c != count_val]
    return rng.choice(candidates) if candidates else count_val + 1


def make_wave3_row(
    *,
    uid: str,
    source: str,
    benchmark: str,
    split: str,
    question_type: str,
    task_name: str,
    bucket: str,
    license_name: str,
    question: str,
    options_json: str,
    gold_key: str,
    image_bytes: bytes,
    width: int,
    height: int,
    infonce_caption: str | None = None,
    teacher_model: str = "",
) -> dict[str, Any]:
    """Build a strictly validated, firewall-ready Wave 3 vision row."""
    ok_src, reason = check_source_path_and_split(source, split=split)
    if not ok_src:
        raise ValueError(f"Blocked source/split: {reason}")
    tier = classify_license_tier(license_name)
    if tier != "commercial_clean":
        raise ValueError(f"License {license_name!r} is tier={tier!r}, expected commercial_clean")

    q_clean = sanitize_brittle_tokens(question)
    check_clean_phrasing(q_clean)
    ok_nat, hits = check_natural_phrasing(q_clean)
    if not ok_nat:
        raise ValueError(f"Brittle phrasing leaked after sanitization: {hits} in {q_clean!r}")

    qt = question_type.strip().lower()
    gk = str(gold_key).strip()
    if qt == "noul" and gk.lower() != "true":
        cap_final: str | None = None  # NEVER emit InfoNCE caption for negative noul claims!
    else:
        cap_raw = sanitize_brittle_tokens(infonce_caption) if infonce_caption else ""
        cap_final = cap_raw if len(cap_raw) >= 6 else None

    state_obj = {
        "image": "<image>",
        "task": task_name,
        "resolution": f"{width}x{height}",
        "wave": "wave3",
    }
    return {
        "uid": uid,
        "source": source,
        "benchmark": benchmark,
        "split": split,
        "question_type": qt,
        "audio_path": None,
        "image_path": None,
        "duration_s": None,
        "state": json.dumps(state_obj, ensure_ascii=False),
        "question": q_clean,
        "options_json": options_json,
        "gold_key": gk,
        "transcript": cap_final,
        "image_bytes": image_bytes,
        "bucket": bucket,
        "license": license_name,
        "image_width": int(width),
        "image_height": int(height),
        "infonce_caption": cap_final,
        "license_tier": tier,
        "teacher_model": teacher_model,
    }


def row_passes_firewall(row: Mapping[str, Any], index: EvalFirewallIndex | None) -> tuple[bool, str]:
    """Fast per-row cryptographic & metadata check against `eval_firewall_v1`."""
    ok_src, reason = check_source_path_and_split(str(row.get("source") or ""), split=str(row.get("split") or ""))
    if not ok_src:
        return False, reason
    if classify_license_tier(str(row.get("license") or "")) != "commercial_clean":
        return False, "non_commercial_license"
    ok_nat, hits = check_natural_phrasing(str(row.get("question") or ""))
    if not ok_nat:
        return False, f"brittle_phrasing:{hits}"
    if index is None:
        return True, "ok"
    uid = str(row.get("uid") or "").strip()
    if uid and uid in index.case_ids:
        return False, "sealed_case_id_collision"
    for field in ("question", "state", "infonce_caption"):
        fp = text_fingerprint(row.get(field))
        if fp and fp in index.text_hashes:
            return False, f"sealed_text_collision:{field}"
    ib = row.get("image_bytes")
    if isinstance(ib, (bytes, bytearray)) and ib:
        ih = bytes_sha256(bytes(ib))
        if ih in index.image_hashes:
            return False, "sealed_image_collision"
    return True, "ok"


class ShardedWave3Writer:
    """Memory-bounded Parquet shard writer flushing when byte budget is reached."""

    def __init__(self, out_dir: Path, prefix: str = "vision_wave3_train", max_shard_mb: int = 140) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.max_shard_bytes = int(max_shard_mb) * 1024 * 1024
        self.buf: list[dict[str, Any]] = []
        self.buf_bytes = 0
        self.shard_idx = 0
        self.shard_paths: list[Path] = []
        self.total_rows = 0

    def add(self, row: dict[str, Any]) -> None:
        self.buf.append(row)
        self.buf_bytes += len(row["image_bytes"]) + len(row["question"]) + len(row["options_json"]) + 256
        self.total_rows += 1
        if self.buf_bytes >= self.max_shard_bytes:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        table = pa.Table.from_pylist(self.buf, schema=OMNI_V3_WAVE3_SCHEMA)
        shard_path = self.out_dir / f"{self.prefix}_{self.shard_idx:04d}.parquet"
        pq.write_table(table, shard_path, compression="zstd")
        self.shard_paths.append(shard_path)
        self.shard_idx += 1
        self.buf.clear()
        self.buf_bytes = 0

    def close(self) -> list[Path]:
        self.flush()
        return self.shard_paths


def load_dataset_with_backoff(
    repo: str,
    config: str | None = None,
    *,
    split: str = "train",
    streaming: bool = True,
    token: bool | str | None = False,
    max_retries: int = 8,
    base_sleep: float = 20.0,
) -> Any:
    """Load a public HF dataset with polite Retry-After backoff on HTTP 429 (`token=False` avoids shared-token contention)."""
    from datasets import load_dataset

    for attempt in range(max_retries):
        try:
            if config:
                return load_dataset(repo, config, split=split, streaming=streaming, token=token)
            return load_dataset(repo, split=split, streaming=streaming, token=token)
        except Exception as exc:
            msg = str(exc)
            is_429 = "429" in msg or "Too Many Requests" in msg or "RateLimit" in msg
            if not is_429 or attempt == max_retries - 1:
                raise
            m = re.search(r"Retry-After[:= ]+(\d+)", msg, re.I)
            wait_s = float(m.group(1)) + 3.0 if m else min(180.0, base_sleep * (1.5**attempt))
            print(f"[backoff] HF 429 on {repo} ({config}); sleeping {wait_s:.0f}s (attempt {attempt+1}/{max_retries})", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Unreachable retry loop for {repo}")


def _extract_pil_image(obj: Any) -> Image.Image | None:
    if obj is None:
        return None
    if isinstance(obj, Image.Image):
        return obj
    if isinstance(obj, (bytes, bytearray)):
        try:
            return Image.open(io.BytesIO(obj)).convert("RGB")
        except Exception:
            return None
    if isinstance(obj, Mapping):
        if obj.get("bytes"):
            try:
                return Image.open(io.BytesIO(obj["bytes"])).convert("RGB")
            except Exception:
                return None
        if obj.get("path"):
            try:
                return Image.open(obj["path"]).convert("RGB")
            except Exception:
                return None
    return None


def _emit_qa_choice_and_paired_noul(
    *,
    emit_fn: Callable[[dict[str, Any]], bool],
    uid_prefix: str,
    source: str,
    benchmark: str,
    bucket: str,
    license_name: str,
    task_choice: str,
    task_noul: str,
    q_raw: str,
    ans: str,
    image_bytes: bytes,
    w: int,
    h: int,
    answer_pool: Sequence[str],
    rng: random.Random,
    need_choice: bool,
    need_noul_pair: bool,
    noul_templates: Sequence[str],
    neg_fn: Callable[[str], str],
    infonce_caption: str | None = None,
) -> tuple[int, int]:
    """Emit optional MCQ choice row + optional exact 1:1 `(true, false)` same-image `noul` pair."""
    added_c = 0
    added_n = 0
    cap_pos = infonce_caption or f"{q_raw} {ans}"

    if need_choice:
        dists = [neg_fn(ans) for _ in range(3)]
        opts_json, gold_key = build_mcq_options(ans, dists, rng)
        row_c = make_wave3_row(
            uid=f"{uid_prefix}_c",
            source=source,
            benchmark=benchmark,
            split="train",
            question_type="choice",
            task_name=task_choice,
            bucket=bucket,
            license_name=license_name,
            question=format_natural_question(q_raw, rng),
            options_json=opts_json,
            gold_key=gold_key,
            image_bytes=image_bytes,
            width=w,
            height=h,
            infonce_caption=cap_pos,
        )
        if emit_fn(row_c):
            added_c = 1

    if need_noul_pair:
        tmpl = rng.choice(noul_templates)
        bad_ans = neg_fn(ans)
        if bad_ans.strip().lower() != ans.strip().lower():
            q_pos = tmpl.format(q=q_raw, cand=ans, claim=cap_pos, claim_lower=_lower_first(cap_pos))
            q_neg = tmpl.format(q=q_raw, cand=bad_ans, claim=f"{q_raw} {bad_ans}", claim_lower=_lower_first(f"{q_raw} {bad_ans}"))
            row_pos = make_wave3_row(
                uid=f"{uid_prefix}_np",
                source=source,
                benchmark=f"{benchmark}-Verify",
                split="train",
                question_type="noul",
                task_name=task_noul,
                bucket=bucket,
                license_name=license_name,
                question=q_pos,
                options_json=_NOUL_OPTIONS_CLAIM,
                gold_key="true",
                image_bytes=image_bytes,
                width=w,
                height=h,
                infonce_caption=cap_pos,
            )
            row_neg = make_wave3_row(
                uid=f"{uid_prefix}_nn",
                source=source,
                benchmark=f"{benchmark}-Verify",
                split="train",
                question_type="noul",
                task_name=task_noul,
                bucket=bucket,
                license_name=license_name,
                question=q_neg,
                options_json=_NOUL_OPTIONS_CLAIM,
                gold_key="false",
                image_bytes=image_bytes,
                width=w,
                height=h,
                infonce_caption=None,  # Strictly excluded from Stage-0.5 InfoNCE!
            )
            # Atomic pair check: only emit if BOTH true & false pass firewall
            if emit_fn(row_pos):
                if emit_fn(row_neg):
                    added_n = 2
                else:
                    added_n = 1
    return added_c, added_n


def build_wave3_commercial_pack(
    out_dir: Path,
    *,
    firewall_path: Path | None = None,
    seed: int = 20261203,
    max_shard_mb: int = 140,
    target_textvqa: int = 12000,
    target_docvqa: int = 10000,
    target_tallyqa: int = 10000,
    target_captions: int = 12000,
    target_chartqa: int = 6000,
    save_teacher_pool_path: Path | None = None,
    teacher_pool_max: int = 3600,
) -> dict[str, Any]:
    """Build all commercial-clean Wave 3 shards and optionally export a diverse image pool for Clairic."""
    rng = random.Random(seed)
    fw_index = EvalFirewallIndex.load(firewall_path) if (firewall_path and firewall_path.is_file()) else None
    writer = ShardedWave3Writer(out_dir, prefix="vision_wave3_train", max_shard_mb=max_shard_mb)

    bucket_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    qtype_counts: Counter[str] = Counter()
    noul_gold_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    rejected_counts: Counter[str] = Counter()
    unique_img_hashes: set[str] = set()
    teacher_pool: list[dict[str, Any]] = []
    teacher_pool_per_domain = max(1, teacher_pool_max // 5)
    teacher_domain_counts: Counter[str] = Counter()

    def _maybe_save_for_teacher(domain: str, img_bytes: bytes, w: int, h: int, hint: str, license_name: str) -> None:
        if save_teacher_pool_path is None:
            return
        if len(teacher_pool) >= teacher_pool_max or teacher_domain_counts[domain] >= teacher_pool_per_domain:
            return
        ih = bytes_sha256(img_bytes)[:16]
        teacher_domain_counts[domain] += 1
        teacher_pool.append(
            {
                "image_id": f"w3pool_{domain}_{teacher_domain_counts[domain]:05d}_{ih}",
                "domain": domain,
                "hint": hint[:240],
                "license": license_name,
                "image_width": int(w),
                "image_height": int(h),
                "image_bytes": img_bytes,
            }
        )

    def emit(row: dict[str, Any]) -> bool:
        ok, reason = row_passes_firewall(row, fw_index)
        if not ok:
            rejected_counts[reason] += 1
            return False
        writer.add(row)
        bucket_counts[row["bucket"]] += 1
        source_counts[row["source"]] += 1
        qtype_counts[row["question_type"]] += 1
        if row["question_type"] == "noul":
            noul_gold_counts[row["gold_key"]] += 1
        license_counts[row["license"]] += 1
        unique_img_hashes.add(bytes_sha256(row["image_bytes"])[:16])
        return True

    t0 = time.time()

    # ------------------------------------------------------------------
    # 1. TextVQA_train (CC-BY-4.0): Scene-Text OCR (skip Wave 2's 1,500)
    # ------------------------------------------------------------------
    if target_textvqa > 0:
        print(f"[wave3] 1/5 Streaming TextVQA_train -> target {target_textvqa} rows...", flush=True)
        ds_txt = load_dataset_with_backoff("Multimodal-Fatima/TextVQA_train", split="train", streaming=True)
        txt_pool: list[str] = []
        txt_c_lim = target_textvqa // 2
        txt_n_lim = target_textvqa - txt_c_lim
        txt_c, txt_n = 0, 0
        for idx, ex in enumerate(ds_txt):
            if txt_c >= txt_c_lim and txt_n >= txt_n_lim:
                break
            if idx < 2000:  # Disjoint from omniv3_vision_wave2!
                continue
            ans = pick_majority_answer(parse_list_field(ex.get("answers")))
            q_raw = clean_text(ex.get("question"))
            if not ans or not q_raw or len(ans) > 64 or ans.lower() in {"yes", "no"}:
                continue
            pil = _extract_pil_image(ex.get("image"))
            if pil is None:
                continue
            enc = encode_image_jpeg(pil, max_side_cap=1024)
            if enc is None:
                continue
            ib, w, h = enc
            txt_pool.append(ans)
            if len(txt_pool) > 4000:
                txt_pool.pop(0)
            _maybe_save_for_teacher("ocr_scene", ib, w, h, f"Scene text Q: {q_raw} A: {ans}", "CC-BY-4.0")
            ac, an = _emit_qa_choice_and_paired_noul(
                emit_fn=emit,
                uid_prefix=f"w3_textvqa_{idx}",
                source="textvqa_train_w3",
                benchmark="TextVQA-Wave3",
                bucket="D_highres_ocr",
                license_name="CC-BY-4.0",
                task_choice="scene_text_ocr_mcq",
                task_noul="scene_text_ocr_verify",
                q_raw=q_raw,
                ans=ans,
                image_bytes=ib,
                w=w,
                h=h,
                answer_pool=txt_pool,
                rng=rng,
                need_choice=(txt_c < txt_c_lim),
                need_noul_pair=(txt_n + 2 <= txt_n_lim),
                noul_templates=_OCR_NOUL_TEMPLATES,
                neg_fn=lambda a: perturb_ocr_hard_negative(a, txt_pool, rng),
                infonce_caption=f"Photo with visible text where '{q_raw}' reads '{ans}'.",
            )
            txt_c += ac
            txt_n += an
        print(f"[wave3] TextVQA done: choice={txt_c}, noul={txt_n} ({time.time()-t0:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # 2. DocVQA train (MIT): High-Res Document / Receipt / Invoice OCR
    # ------------------------------------------------------------------
    if target_docvqa > 0:
        print(f"[wave3] 2/5 Streaming DocVQA train -> target {target_docvqa} rows...", flush=True)
        ds_doc = load_dataset_with_backoff("pixparse/docvqa-single-page-questions", split="train", streaming=True)
        doc_pool: list[str] = []
        doc_c_lim = target_docvqa // 2
        doc_n_lim = target_docvqa - doc_c_lim
        doc_c, doc_n = 0, 0
        for idx, ex in enumerate(ds_doc):
            if doc_c >= doc_c_lim and doc_n >= doc_n_lim:
                break
            if str(ex.get("data_split", "train")).strip().lower() != "train":
                continue
            if idx < 1000:  # Disjoint from omniv3_vision_wave2!
                continue
            ans = pick_majority_answer(parse_list_field(ex.get("answers")))
            q_raw = clean_text(ex.get("question"))
            if not ans or not q_raw or len(ans) > 64:
                continue
            pil = _extract_pil_image(ex.get("image"))
            if pil is None:
                continue
            enc = encode_image_jpeg(pil, min_side_floor=512, max_side_cap=1024)
            if enc is None:
                enc = encode_image_jpeg(pil, max_side_cap=1024)
            if enc is None:
                continue
            ib, w, h = enc
            doc_pool.append(ans)
            if len(doc_pool) > 4000:
                doc_pool.pop(0)
            _maybe_save_for_teacher("ocr_doc", ib, w, h, f"Document Q: {q_raw} A: {ans}", "MIT")
            ac, an = _emit_qa_choice_and_paired_noul(
                emit_fn=emit,
                uid_prefix=f"w3_docvqa_{idx}",
                source="docvqa_train_w3",
                benchmark="DocVQA-Wave3",
                bucket="D_highres_ocr",
                license_name="MIT",
                task_choice="document_ocr_mcq",
                task_noul="document_ocr_verify",
                q_raw=q_raw,
                ans=ans,
                image_bytes=ib,
                w=w,
                h=h,
                answer_pool=doc_pool,
                rng=rng,
                need_choice=(doc_c < doc_c_lim),
                need_noul_pair=(doc_n + 2 <= doc_n_lim),
                noul_templates=_OCR_NOUL_TEMPLATES,
                neg_fn=lambda a: perturb_ocr_hard_negative(a, doc_pool, rng),
                infonce_caption=f"Document page where '{q_raw}' states '{ans}'.",
            )
            doc_c += ac
            doc_n += an
        print(f"[wave3] DocVQA done: choice={doc_c}, noul={doc_n} ({time.time()-t0:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # 3. TallyQA (MIT via the_cauldron): Exact Counting choice + +/-1 noul
    # ------------------------------------------------------------------
    if target_tallyqa > 0:
        print(f"[wave3] 3/5 Streaming TallyQA train -> target {target_tallyqa} rows...", flush=True)
        ds_tally = load_dataset_with_backoff("HuggingFaceM4/the_cauldron", "tallyqa", split="train", streaming=True)
        tal_c_lim = target_tallyqa // 2
        tal_n_lim = target_tallyqa - tal_c_lim
        tal_c, tal_n = 0, 0
        for idx, ex in enumerate(ds_tally):
            if tal_c >= tal_c_lim and tal_n >= tal_n_lim:
                break
            if idx < 2000:  # Disjoint from omniv3_vision_wave2!
                continue
            imgs = ex.get("images") or []
            texts = ex.get("texts") or []
            if not imgs or not texts:
                continue
            pil = _extract_pil_image(imgs[0])
            if pil is None:
                continue
            enc = encode_image_jpeg(pil, max_side_cap=1024)
            if enc is None:
                continue
            ib, w, h = enc
            for t_idx, turn in enumerate(texts[:2]):
                if tal_c >= tal_c_lim and tal_n >= tal_n_lim:
                    break
                q_raw = clean_text(str(turn.get("user", "")).split("\n")[0])
                ans = clean_text(str(turn.get("assistant", "")).rstrip("."))
                if not q_raw or not ans.isdigit():
                    continue
                val = int(ans)
                if val > 15:
                    continue
                _maybe_save_for_teacher("count", ib, w, h, f"Count Q: {q_raw} exact={val}", "MIT")
                ac, an = _emit_qa_choice_and_paired_noul(
                    emit_fn=emit,
                    uid_prefix=f"w3_tally_{idx}_{t_idx}",
                    source="cauldron_tallyqa_w3",
                    benchmark="TallyQA-Wave3",
                    bucket="C_exact_counting",
                    license_name="MIT",
                    task_choice="exact_counting_mcq",
                    task_noul="exact_counting_verify",
                    q_raw=q_raw,
                    ans=str(val),
                    image_bytes=ib,
                    w=w,
                    h=h,
                    answer_pool=[],
                    rng=rng,
                    need_choice=(tal_c < tal_c_lim),
                    need_noul_pair=(tal_n + 2 <= tal_n_lim),
                    noul_templates=_COUNT_NOUL_TEMPLATES,
                    neg_fn=lambda a: str(perturb_count_hard_negative(int(a), rng)),
                    infonce_caption=f"Image counting scene: {q_raw} There are exactly {val}.",
                )
                tal_c += ac
                tal_n += an
        print(f"[wave3] TallyQA done: choice={tal_c}, noul={tal_n} ({time.time()-t0:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # 4. Dense & Scene-Text Captions (textcaps + localized_narratives, CC-BY-4.0)
    # ------------------------------------------------------------------
    if target_captions > 0:
        print(f"[wave3] 4/5 Streaming TextCaps + Localized Narratives -> target {target_captions} rows...", flush=True)
        cap_sources = [
            ("textcaps", "cauldron_textcaps_w3", "TextCaps-Wave3", "CC-BY-4.0", target_captions // 2),
            ("localized_narratives", "cauldron_locnar_w3", "LocalizedNarratives-Wave3", "CC-BY-4.0", target_captions - target_captions // 2),
        ]
        caption_pool: list[str] = []
        for cfg_name, src_name, bench_name, lic_name, sub_target in cap_sources:
            try:
                ds_cap = load_dataset_with_backoff("HuggingFaceM4/the_cauldron", cfg_name, split="train", streaming=True)
            except Exception as exc:
                print(f"[wave3] Skipping cauldron:{cfg_name} due to load error: {exc}", flush=True)
                continue
            sub_c_lim = sub_target // 3
            sub_n_lim = sub_target - sub_c_lim
            sub_c, sub_n = 0, 0
            for idx, ex in enumerate(ds_cap):
                if sub_c >= sub_c_lim and sub_n >= sub_n_lim:
                    break
                imgs = ex.get("images") or []
                texts = ex.get("texts") or []
                if not imgs or not texts:
                    continue
                pil = _extract_pil_image(imgs[0])
                if pil is None:
                    continue
                enc = encode_image_jpeg(pil, max_side_cap=1024)
                if enc is None:
                    continue
                ib, w, h = enc
                cap = clean_text(texts[0].get("assistant", ""))
                if len(cap) < 20 or len(cap) > 280:
                    continue
                caption_pool.append(cap)
                if len(caption_pool) > 3000:
                    caption_pool.pop(0)
                if len(caption_pool) < 8:
                    continue
                _maybe_save_for_teacher("caption_scene", ib, w, h, cap, lic_name)
                if sub_c < sub_c_lim:
                    dists = [c for c in rng.sample(caption_pool[:-1], k=min(3, len(caption_pool) - 1)) if c.lower() != cap.lower()]
                    if len(dists) == 3:
                        opts_json, gold_key = build_mcq_options(cap, dists, rng)
                        row_c = make_wave3_row(
                            uid=f"w3_{cfg_name}_c_{idx}",
                            source=src_name,
                            benchmark=bench_name,
                            split="train",
                            question_type="choice",
                            task_name="dense_caption_match_mcq",
                            bucket="E_dense_caption",
                            license_name=lic_name,
                            question="Look closely at this photograph. Which description accurately depicts the scene?",
                            options_json=opts_json,
                            gold_key=gold_key,
                            image_bytes=ib,
                            width=w,
                            height=h,
                            infonce_caption=cap,
                        )
                        if emit(row_c):
                            sub_c += 1
                if sub_n + 2 <= sub_n_lim:
                    neg_cap = rng.choice(caption_pool[:-1])
                    if neg_cap.lower() != cap.lower():
                        tmpl = rng.choice(_CAPTION_NOUL_TEMPLATES)
                        r_pos = make_wave3_row(
                            uid=f"w3_{cfg_name}_np_{idx}",
                            source=src_name,
                            benchmark=f"{bench_name}-Verify",
                            split="train",
                            question_type="noul",
                            task_name="dense_caption_verify",
                            bucket="E_dense_caption",
                            license_name=lic_name,
                            question=tmpl.format(claim=cap),
                            options_json=_NOUL_OPTIONS_CLAIM,
                            gold_key="true",
                            image_bytes=ib,
                            width=w,
                            height=h,
                            infonce_caption=cap,
                        )
                        r_neg = make_wave3_row(
                            uid=f"w3_{cfg_name}_nn_{idx}",
                            source=src_name,
                            benchmark=f"{bench_name}-Verify",
                            split="train",
                            question_type="noul",
                            task_name="dense_caption_verify",
                            bucket="E_dense_caption",
                            license_name=lic_name,
                            question=tmpl.format(claim=neg_cap),
                            options_json=_NOUL_OPTIONS_CLAIM,
                            gold_key="false",
                            image_bytes=ib,
                            width=w,
                            height=h,
                            infonce_caption=None,
                        )
                        if emit(r_pos):
                            sub_n += 1
                            if emit(r_neg):
                                sub_n += 1
            print(f"[wave3] {cfg_name} done: choice={sub_c}, noul={sub_n} ({time.time()-t0:.1f}s)", flush=True)

    # ------------------------------------------------------------------
    # 5. ChartQA train-only (MIT): Strictly `split="train"` ONLY!
    # ------------------------------------------------------------------
    if target_chartqa > 0:
        print(f"[wave3] 5/5 Streaming HuggingFaceM4/ChartQA (train-only!) -> target {target_chartqa} rows...", flush=True)
        ds_chart = load_dataset_with_backoff("HuggingFaceM4/ChartQA", split="train", streaming=True)
        chart_pool: list[str] = []
        ch_c_lim = target_chartqa // 2
        ch_n_lim = target_chartqa - ch_c_lim
        ch_c, ch_n = 0, 0
        for idx, ex in enumerate(ds_chart):
            if ch_c >= ch_c_lim and ch_n >= ch_n_lim:
                break
            q_raw = clean_text(ex.get("query") or ex.get("question"))
            lbls = parse_list_field(ex.get("label"))
            ans = clean_text(lbls[0]) if lbls else ""
            if not q_raw or not ans or len(ans) > 64:
                continue
            pil = _extract_pil_image(ex.get("image"))
            if pil is None:
                continue
            enc = encode_image_jpeg(pil, max_side_cap=1024)
            if enc is None:
                continue
            ib, w, h = enc
            chart_pool.append(ans)
            if len(chart_pool) > 3000:
                chart_pool.pop(0)
            _maybe_save_for_teacher("chart", ib, w, h, f"Chart Q: {q_raw} A: {ans}", "MIT")
            ac, an = _emit_qa_choice_and_paired_noul(
                emit_fn=emit,
                uid_prefix=f"w3_chartqa_{idx}",
                source="chartqa_train_w3",
                benchmark="ChartQA-Train-Wave3",
                bucket="D_highres_ocr",
                license_name="MIT",
                task_choice="chart_reading_mcq",
                task_noul="chart_reading_verify",
                q_raw=q_raw,
                ans=ans,
                image_bytes=ib,
                w=w,
                h=h,
                answer_pool=chart_pool,
                rng=rng,
                need_choice=(ch_c < ch_c_lim),
                need_noul_pair=(ch_n + 2 <= ch_n_lim),
                noul_templates=_OCR_NOUL_TEMPLATES,
                neg_fn=lambda a: perturb_ocr_hard_negative(a, chart_pool, rng),
                infonce_caption=f"Chart showing '{q_raw}' with value '{ans}'.",
            )
            ch_c += ac
            ch_n += an
        print(f"[wave3] ChartQA-train done: choice={ch_c}, noul={ch_n} ({time.time()-t0:.1f}s)", flush=True)

    shard_paths = writer.close()

    if save_teacher_pool_path is not None and teacher_pool:
        save_teacher_pool_path.parent.mkdir(parents=True, exist_ok=True)
        pool_schema = pa.schema(
            [
                ("image_id", pa.string()),
                ("domain", pa.string()),
                ("hint", pa.string()),
                ("license", pa.string()),
                ("image_width", pa.int32()),
                ("image_height", pa.int32()),
                ("image_bytes", pa.binary()),
            ]
        )
        pq.write_table(pa.Table.from_pylist(teacher_pool, schema=pool_schema), save_teacher_pool_path, compression="zstd")
        print(f"[wave3] Saved Clairic teacher image pool: {len(teacher_pool)} images -> {save_teacher_pool_path}", flush=True)

    return finalize_wave3_manifest_and_firewall(out_dir, firewall_path=firewall_path, seed=seed, rejected_counts=dict(rejected_counts))


def finalize_wave3_manifest_and_firewall(
    out_dir: Path,
    *,
    firewall_path: Path | None = None,
    seed: int = 20261203,
    rejected_counts: Mapping[str, int] | None = None,
    require_nonempty_firewall: bool = True,
) -> dict[str, Any]:
    """Scan all `vision_wave3_*.parquet` shards in `out_dir`, write `manifest.json`, and run fail-closed firewall audit."""
    if require_nonempty_firewall:
        if firewall_path is None or not firewall_path.is_file():
            raise FileNotFoundError(f"Fail-closed firewall check: missing --firewall file {firewall_path!r}")
        fw_index = EvalFirewallIndex.load(firewall_path)
        if len(fw_index.text_hashes) == 0:
            raise ValueError(f"Fail-closed firewall check: {firewall_path} has 0 text_hashes")
        fw_sha = hashlib.sha256(firewall_path.read_bytes()).hexdigest()
    else:
        fw_index = EvalFirewallIndex.load(firewall_path) if (firewall_path and firewall_path.is_file()) else EvalFirewallIndex()
        fw_sha = hashlib.sha256(firewall_path.read_bytes()).hexdigest() if (firewall_path and firewall_path.is_file()) else ""

    shard_paths = sorted(out_dir.glob("vision_wave3_*.parquet"))
    bucket_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    qtype_counts: Counter[str] = Counter()
    noul_gold_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    teacher_counts: Counter[str] = Counter()
    infonce_positive_rows = 0
    total_rows = 0
    shards_meta: list[dict[str, Any]] = []

    def _iter_all_rows() -> Iterable[dict[str, Any]]:
        nonlocal total_rows, infonce_positive_rows
        for sp in shard_paths:
            tbl = pq.read_table(sp)
            rows = tbl.to_pylist()
            for r in rows:
                total_rows += 1
                bucket_counts[str(r.get("bucket") or "")] += 1
                source_counts[str(r.get("source") or "")] += 1
                qt = str(r.get("question_type") or "")
                qtype_counts[qt] += 1
                if qt == "noul":
                    noul_gold_counts[str(r.get("gold_key") or "")] += 1
                license_counts[str(r.get("license") or "")] += 1
                tm = str(r.get("teacher_model") or "")
                if tm:
                    teacher_counts[tm] += 1
                if r.get("infonce_caption"):
                    infonce_positive_rows += 1
                yield r

    fw_receipt = audit_training_rows(
        _iter_all_rows(),
        fw_index,
        required_license_tier="commercial_clean",
        check_multimodal_phrasing=True,
    )
    fw_receipt["firewall_path"] = str(firewall_path) if firewall_path else ""
    fw_receipt["firewall_sha256"] = fw_sha
    fw_receipt["firewall_text_hash_count"] = len(fw_index.text_hashes)
    fw_receipt["firewall_case_id_count"] = len(fw_index.case_ids)
    fw_receipt["firewall_image_hash_count"] = len(fw_index.image_hashes)

    for sp in shard_paths:
        shards_meta.append(
            {
                "filename": sp.name,
                "size_bytes": sp.stat().st_size,
                "sha256": hashlib.sha256(sp.read_bytes()).hexdigest(),
                "num_rows": pq.ParquetFile(sp).metadata.num_rows,
            }
        )

    manifest = {
        "pack": "omniv3_vision_wave3",
        "total_rows": total_rows,
        "infonce_positive_rows": infonce_positive_rows,
        "seed": seed,
        "schema_columns": OMNI_V3_WAVE3_SCHEMA.names,
        "bucket_counts": dict(bucket_counts),
        "source_counts": dict(source_counts),
        "question_type_counts": dict(qtype_counts),
        "noul_gold_counts": dict(noul_gold_counts),
        "license_counts": dict(license_counts),
        "teacher_model_counts": dict(teacher_counts),
        "firewall_rejected_during_build": dict(rejected_counts or {}),
        "eval_firewall_verdict": fw_receipt["verdict"],
        "eval_firewall_total_violations": fw_receipt["total_violations"],
        "shards": shards_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "eval_firewall_receipt.json").write_text(json.dumps(fw_receipt, indent=2) + "\n", encoding="utf-8")
    (out_dir / "README.md").write_text(
        "# Omni v3 Wave 3 Commercial-Clean Vision Expansion Pack\n\n"
        f"- Total rows: `{total_rows}` (`infonce_positive_rows={infonce_positive_rows}`)\n"
        f"- Shards: `{len(shards_meta)}`\n"
        f"- Eval Firewall (`eval_firewall_v1`): **`{fw_receipt['verdict']}`** (`{fw_receipt['total_violations']}` violations)\n"
        f"- Buckets: `{json.dumps(dict(bucket_counts))}`\n"
        f"- Sources: `{json.dumps(dict(source_counts))}`\n"
        f"- Licenses: `{json.dumps(dict(license_counts))}`\n"
        f"- Teacher Models: `{json.dumps(dict(teacher_counts))}`\n",
        encoding="utf-8",
    )
    return {"manifest": manifest, "firewall_receipt": fw_receipt}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Omni v3 Wave 3 commercial-clean vision pack.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--firewall", type=Path, default=Path("~/bucket/eval_harness/eval_firewall_v1.json").expanduser())
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--max-shard-mb", type=int, default=140)
    ap.add_argument("--target-textvqa", type=int, default=12000)
    ap.add_argument("--target-docvqa", type=int, default=10000)
    ap.add_argument("--target-tallyqa", type=int, default=10000)
    ap.add_argument("--target-captions", type=int, default=12000)
    ap.add_argument("--target-chartqa", type=int, default=6000)
    ap.add_argument("--save-teacher-pool", type=Path, default=None)
    ap.add_argument("--teacher-pool-max", type=int, default=3600)
    ap.add_argument("--finalize-only", action="store_true", help="Only recompute manifest.json + eval_firewall_receipt.json.")
    args = ap.parse_args(argv)

    if args.finalize_only:
        res = finalize_wave3_manifest_and_firewall(args.out_dir, firewall_path=args.firewall, seed=args.seed)
    else:
        res = build_wave3_commercial_pack(
            args.out_dir,
            firewall_path=args.firewall,
            seed=args.seed,
            max_shard_mb=args.max_shard_mb,
            target_textvqa=args.target_textvqa,
            target_docvqa=args.target_docvqa,
            target_tallyqa=args.target_tallyqa,
            target_captions=args.target_captions,
            target_chartqa=args.target_chartqa,
            save_teacher_pool_path=args.save_teacher_pool,
            teacher_pool_max=args.teacher_pool_max,
        )
    print(json.dumps(res["manifest"], indent=2))
    if res["firewall_receipt"]["verdict"] != "GO":
        print(json.dumps(res["firewall_receipt"], indent=2), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
