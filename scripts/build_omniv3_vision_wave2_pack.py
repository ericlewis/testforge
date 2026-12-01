#!/usr/bin/env python3
"""Build the Omni v3 Wave 2 real-world vision training pack.

Generates a self-contained, commercially permissive, zero-leakage multimodal
training dataset matching the `omni_train_v2.parquet` schema (plus embedded
`image_bytes`, `bucket`, `license`, `image_width`, `image_height`) across four
real-world buckets:
  - Bucket A (~40%): General real-image VQA & 4-way MCQ (`choice`)
  - Bucket B (~30%): Balanced 50/50 binary vision `noul` & contrastive claim verification
  - Bucket C (~20%): Fine-grained physical attribute, color, count & defect inspection
  - Bucket D (~10%): High-resolution (512-1024px) detail & dense scene/document reading
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFilter

# ---------------------------------------------------------------------------
# Strict License & Zero-Leakage Guards
# ---------------------------------------------------------------------------

ALLOWED_LICENSES = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "CC-BY-4.0",
        "CC0-1.0",
        "BSD-3-Clause",
        "BSD-2-Clause",
        "Public-Domain",
    }
)

FORBIDDEN_LICENSE_TOKENS = (
    "cc-by-sa",
    "cc-by-nc",
    "non-commercial",
    "nc-sa",
    "gated",
    "odc-by",  # Prefer CC-BY-4.0 / Apache-2.0 / MIT only
)

FORBIDDEN_SPLIT_TOKENS = (
    "val",
    "validation",
    "test",
    "testdev",
    "dev",
    "mme",
    "mmstar",
    "chartqa",
    "ocrbench",
    "gqa-verify",
    "multi_image_box_sealed_v1",
)

FORBIDDEN_PHRASING_PATTERNS = (
    re.compile(r"`photo`", re.IGNORECASE),
    re.compile(r"`image`", re.IGNORECASE),
    re.compile(r"<asset_key>", re.IGNORECASE),
    re.compile(r"<scene_image>", re.IGNORECASE),
    re.compile(r"<ref_exemplar>", re.IGNORECASE),
    re.compile(r"<image>", re.IGNORECASE),
)

SOURCE_LICENSES: dict[str, str] = {
    "aokvqa_train": "Apache-2.0",
    "cauldron_vqav2": "CC-BY-4.0",
    "cauldron_tallyqa": "MIT",
    "cauldron_visual7w": "MIT",
    "vizwiz_train": "CC-BY-4.0",
    "textvqa_train": "CC-BY-4.0",
    "docvqa_train": "MIT",
    "synthetic_defect_overlay_real": "CC-BY-4.0",
}

BUCKET_WEIGHTS: dict[str, float] = {
    "A_general_vqa": 0.40,
    "B_binary_noul": 0.30,
    "C_fine_grained_defect": 0.20,
    "D_highres_detail": 0.10,
}

# Exact omni_train_v2.parquet columns + self-contained vision columns
OMNI_V3_VISION_SCHEMA = pa.schema(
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
    ]
)

_CHOICE_PREFIXES = (
    "Look closely at the photo: {q}",
    "Based on this picture, {q_lower}",
    "Examine the image and answer: {q}",
    "From what is visible in the image, {q_lower}",
    "Inspecting the scene shown, {q_lower}",
    "{q}",
)

_NOUL_TRUE_TEMPLATES = (
    "Does the image support this statement? \"{claim}\"",
    "Look closely at the photo: is the following claim accurate? \"{claim}\"",
    "Based on this picture, is it true that {claim_lower}",
    "Is the following description supported by what is shown in the image? \"{claim}\"",
)

_NOUL_OPTIONS_CLAIM = json.dumps(
    {
        "false": "No, the image does not support this statement.",
        "true": "Yes, the image supports this statement.",
    },
    ensure_ascii=False,
)

_NOUL_OPTIONS_DEFECT = json.dumps(
    {
        "false": "No, the surface appears intact without visible damage.",
        "true": "Yes, visible surface damage or blemish is present.",
    },
    ensure_ascii=False,
)

_COLOR_WORDS = (
    "red",
    "blue",
    "green",
    "yellow",
    "black",
    "white",
    "brown",
    "gray",
    "grey",
    "orange",
    "pink",
    "purple",
    "silver",
    "gold",
)

_FALLBACK_DISTRACTORS = (
    "none of the above",
    "cannot be determined from the image",
    "not visible in the photo",
    "unknown",
    "other",
    "multiple items",
)

_DEFECT_SEVERITY_OPTIONS = (
    "Intact surface with no visible damage",
    "Minor hairline scratch or light scuff",
    "Moderate surface stain, smudge, or glare",
    "Severe crack or shatter fracture",
)


def validate_license_and_split(source: str, license_name: str, split_name: str) -> None:
    """Enforces strict permissive license allowlist and zero eval-split leakage."""
    lic_lower = license_name.strip().lower()
    for bad in FORBIDDEN_LICENSE_TOKENS:
        if bad in lic_lower:
            raise ValueError(f"Forbidden license token '{bad}' in {source}: {license_name}")
    if license_name not in ALLOWED_LICENSES:
        raise ValueError(f"License '{license_name}' for {source} not in allowlist {sorted(ALLOWED_LICENSES)}")

    sp_lower = split_name.strip().lower()
    src_lower = source.strip().lower()
    for bad_sp in FORBIDDEN_SPLIT_TOKENS:
        if re.search(rf"(^|[_\-/]){re.escape(bad_sp)}($|[_\-/])", sp_lower) or bad_sp in src_lower:
            raise ValueError(f"Zero-leakage guard blocked split/source: source={source!r}, split={split_name!r}")


def check_clean_phrasing(text: str) -> None:
    """Rejects literal backtick or angle-bracket asset placeholders."""
    for pat in FORBIDDEN_PHRASING_PATTERNS:
        if pat.search(text):
            raise ValueError(f"Forbidden literal placeholder {pat.pattern} in text: {text!r}")


def _lower_first(s: str) -> str:
    s = s.strip()
    if not s:
        return s
    if len(s) > 1 and s[0].isupper() and s[1].isupper():
        return s
    return s[0].lower() + s[1:]


def format_natural_question(question: str, rng: random.Random) -> str:
    """Wraps a raw VQA question in varied, natural multimodal phrasing."""
    q = " ".join(question.strip().split())
    if not q:
        return "What is shown in this image?"
    tmpl = rng.choice(_CHOICE_PREFIXES)
    out = tmpl.format(q=q, q_lower=_lower_first(q))
    check_clean_phrasing(out)
    return out


def parse_list_field(raw: Any) -> list[str]:
    """Parses a stringified or native list of answers cleanly."""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    s = str(raw).strip()
    if not s:
        return []
    if s.startswith("["):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple)):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            pass
    return [s]


def pick_majority_answer(answers: Sequence[str]) -> str | None:
    """Selects the most frequent non-trivial answer."""
    cleaned = [
        a.strip().rstrip(".")
        for a in answers
        if a and a.strip().lower() not in {"", "unanswerable", "unsuitable", "n/a", "none"}
    ]
    if not cleaned:
        return None
    counts = Counter(a.lower() for a in cleaned)
    best_lower, _ = counts.most_common(1)[0]
    for a in cleaned:
        if a.lower() == best_lower:
            return a
    return cleaned[0]


def encode_image_jpeg(
    img: Image.Image,
    *,
    min_side_floor: int | None = None,
    max_side_cap: int = 1024,
    quality: int = 88,
) -> tuple[bytes, int, int] | None:
    """Converts PIL image to RGB JPEG bytes, enforcing resolution bounds."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    if w <= 0 or h <= 0:
        return None
    if min_side_floor is not None and min(w, h) < min_side_floor:
        return None
    max_dim = max(w, h)
    if max_dim > max_side_cap:
        scale = max_side_cap / float(max_dim)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        if min_side_floor is not None and min(nw, nh) < min_side_floor:
            return None
        img = img.resize((nw, nh), Image.Resampling.LANCZOS)
        w, h = img.size
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue(), w, h


def apply_programmatic_defect(
    img: Image.Image,
    defect_type: str,
    severity: str,
    rng: random.Random,
) -> Image.Image:
    """Applies realistic hairline cracks, scratches, stains, or glare/blur to a real photo."""
    base = img.convert("RGB").copy()
    w, h = base.size
    sev_scale = {"minor": 0.45, "moderate": 0.75, "severe": 1.0}[severity]

    if defect_type == "crack":
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        n_branches = 2 if severity == "minor" else (5 if severity == "moderate" else 9)
        cx = rng.randint(int(w * 0.2), int(w * 0.8))
        cy = rng.randint(int(h * 0.2), int(h * 0.8))
        for _ in range(n_branches):
            px, py = cx, cy
            steps = rng.randint(8, 18)
            ang = rng.uniform(0, 2 * np.pi)
            for _s in range(steps):
                ang += rng.uniform(-0.45, 0.45)
                step_len = rng.uniform(0.03, 0.08) * min(w, h) * sev_scale
                nx = max(0, min(w - 1, int(px + np.cos(ang) * step_len)))
                ny = max(0, min(h - 1, int(py + np.sin(ang) * step_len)))
                width = 1 if severity == "minor" else (2 if severity == "moderate" else 3)
                draw.line([(px, py), (nx, ny)], fill=(25, 25, 28, int(190 * sev_scale)), width=width)
                draw.line([(px + 1, py + 1), (nx + 1, ny + 1)], fill=(235, 235, 240, int(130 * sev_scale)), width=1)
                px, py = nx, ny
        base = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")

    elif defect_type == "scratch":
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        n_scratches = 3 if severity == "minor" else (8 if severity == "moderate" else 15)
        for _ in range(n_scratches):
            x0 = rng.randint(int(w * 0.1), int(w * 0.9))
            y0 = rng.randint(int(h * 0.1), int(h * 0.9))
            length = rng.uniform(0.12, 0.35) * min(w, h) * sev_scale
            ang = rng.uniform(-0.8, 0.8)
            x1 = max(0, min(w - 1, int(x0 + np.cos(ang) * length)))
            y1 = max(0, min(h - 1, int(y0 + np.sin(ang) * length)))
            draw.line([(x0, y0), (x1, y1)], fill=(240, 238, 225, int(165 * sev_scale)), width=1 if severity == "minor" else 2)
        base = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")

    elif defect_type == "stain":
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        n_blobs = 2 if severity == "minor" else (4 if severity == "moderate" else 7)
        for _ in range(n_blobs):
            rx = int(rng.uniform(0.05, 0.14) * min(w, h) * sev_scale)
            ry = int(rng.uniform(0.04, 0.12) * min(w, h) * sev_scale)
            cx = rng.randint(rx, max(rx + 1, w - rx))
            cy = rng.randint(ry, max(ry + 1, h - ry))
            tint = rng.choice([(85, 62, 38), (110, 95, 70), (65, 75, 55)])
            draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(*tint, int(135 * sev_scale)))
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=max(2, int(6 * sev_scale))))
        base = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")

    else:  # glare / smudge
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        rx = int(rng.uniform(0.10, 0.22) * min(w, h) * sev_scale)
        ry = int(rng.uniform(0.08, 0.18) * min(w, h) * sev_scale)
        cx = rng.randint(rx, max(rx + 1, w - rx))
        cy = rng.randint(ry, max(ry + 1, h - ry))
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(255, 250, 235, int(170 * sev_scale)))
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=max(4, int(14 * sev_scale))))
        base = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")

    return base


def build_mcq_options(
    gold_answer: str,
    distractors: Sequence[str],
    rng: random.Random,
) -> tuple[str, str]:
    """Builds a 4-way `options_json` dict and returns `(options_json, gold_key)`."""
    gold_clean = " ".join(gold_answer.strip().split())
    seen = {gold_clean.lower()}
    chosen_dist: list[str] = []
    for d in distractors:
        dc = " ".join(str(d).strip().split())
        if dc and dc.lower() not in seen:
            seen.add(dc.lower())
            chosen_dist.append(dc)
            if len(chosen_dist) == 3:
                break
    for fb in _FALLBACK_DISTRACTORS:
        if len(chosen_dist) == 3:
            break
        if fb.lower() not in seen:
            seen.add(fb.lower())
            chosen_dist.append(fb)
    all_opts = [gold_clean] + chosen_dist[:3]
    rng.shuffle(all_opts)
    gold_idx = all_opts.index(gold_clean)
    opts_dict = {f"opt_{i}": opt for i, opt in enumerate(all_opts)}
    return json.dumps(opts_dict, ensure_ascii=False), f"opt_{gold_idx}"


def make_vision_row(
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
) -> dict[str, Any]:
    """Constructs a validated row matching `OMNI_V3_VISION_SCHEMA`."""
    validate_license_and_split(source, license_name, split)
    check_clean_phrasing(question)
    check_clean_phrasing(options_json)
    if question_type not in {"choice", "noul"}:
        raise ValueError(f"Invalid question_type: {question_type}")
    state_str = json.dumps(
        {"image": "[image]", "task": task_name, "bucket": bucket},
        ensure_ascii=False,
    )
    check_clean_phrasing(state_str)
    return {
        "uid": uid,
        "source": source,
        "benchmark": benchmark,
        "split": split,
        "question_type": question_type,
        "audio_path": "",
        "image_path": "",
        "duration_s": 0.0,
        "state": state_str,
        "question": question,
        "options_json": options_json,
        "gold_key": gold_key,
        "transcript": "",
        "image_bytes": image_bytes,
        "bucket": bucket,
        "license": license_name,
        "image_width": int(width),
        "image_height": int(height),
    }


def perturb_answer_for_hard_negative(answer: str, pool: Sequence[str], rng: random.Random) -> str:
    """Generates a plausible hard-negative answer (swapped number/color/pool item)."""
    ans_l = answer.strip().lower()
    if ans_l.isdigit():
        val = int(ans_l)
        delta = rng.choice([-2, -1, 1, 2, 3])
        cand = max(0, val + delta)
        if cand == val:
            cand = val + 1
        return str(cand)
    if ans_l in _COLOR_WORDS:
        other_colors = [c for c in _COLOR_WORDS if c != ans_l]
        return rng.choice(other_colors)
    if ans_l in {"yes", "no"}:
        return "no" if ans_l == "yes" else "yes"
    cands = [p for p in pool if p.strip().lower() != ans_l]
    if cands:
        return rng.choice(cands)
    return "something else"


def _parse_visual7w_turn(user_text: str, assistant_text: str) -> tuple[str, list[str], int] | None:
    """Parses Visual7W formatted turn into `(question, choices, gold_idx)`."""
    m_ans = re.search(r"Answer:\s*([A-D])", assistant_text.strip(), re.IGNORECASE)
    if not m_ans:
        return None
    gold_letter = m_ans.group(1).upper()
    gold_idx = ord(gold_letter) - ord("A")
    lines = [ln.strip() for ln in user_text.splitlines() if ln.strip()]
    q_line = ""
    choices: list[str] = []
    for ln in lines:
        if ln.lower().startswith("question:"):
            q_line = ln.split(":", 1)[1].strip()
        elif re.match(r"^[A-D]\.\s+", ln):
            choices.append(re.sub(r"^[A-D]\.\s+", "", ln).strip())
    if not q_line or len(choices) < 4 or not (0 <= gold_idx < len(choices)):
        return None
    return q_line, choices[:4], gold_idx


@dataclass
class ShardedParquetWriter:
    """Streams rows into bounded-size Parquet shards to keep hub RAM low."""

    out_dir: Path
    max_shard_bytes: int = 140 * 1024 * 1024
    flush_batch_rows: int = 500
    shard_paths: list[Path] = field(default_factory=list)
    _buffer: list[dict[str, Any]] = field(default_factory=list)
    _writer: pq.ParquetWriter | None = None
    _current_path: Path | None = None
    _current_bytes: int = 0
    total_rows: int = 0

    def _open_new_shard(self) -> None:
        if self._writer is not None:
            self._writer.close()
        idx = len(self.shard_paths)
        path = self.out_dir / f"vision_wave2_train_{idx:04d}.parquet"
        self._writer = pq.ParquetWriter(path, OMNI_V3_VISION_SCHEMA, compression="zstd")
        self._current_path = path
        self._current_bytes = 0
        self.shard_paths.append(path)

    def add(self, row: dict[str, Any]) -> None:
        self._buffer.append(row)
        self._current_bytes += len(row["image_bytes"]) + 512
        self.total_rows += 1
        if len(self._buffer) >= self.flush_batch_rows:
            self.flush()

    def flush(self) -> None:
        if not self._buffer:
            return
        if self._writer is None or self._current_bytes >= self.max_shard_bytes:
            self._open_new_shard()
        assert self._writer is not None
        table = pa.Table.from_pylist(self._buffer, schema=OMNI_V3_VISION_SCHEMA)
        self._writer.write_table(table)
        self._buffer.clear()

    def close(self) -> list[Path]:
        self.flush()
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        return self.shard_paths


def compute_bucket_targets(total_rows: int) -> dict[str, int]:
    """Computes exact integer row targets per bucket summing to `total_rows`."""
    targets = {k: int(round(total_rows * w)) for k, w in BUCKET_WEIGHTS.items()}
    diff = total_rows - sum(targets.values())
    targets["A_general_vqa"] += diff
    return targets


# ---------------------------------------------------------------------------
# Streaming Dataset Collectors
# ---------------------------------------------------------------------------


def collect_pack(
    out_dir: Path,
    *,
    target_rows: int = 30000,
    seed: int = 20261201,
    max_shard_mb: int = 180,
) -> dict[str, Any]:
    """Streams permissive HF vision datasets and materializes the Wave 2 pack."""
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    targets = compute_bucket_targets(target_rows)
    writer = ShardedParquetWriter(out_dir, max_shard_bytes=max_shard_mb * 1024 * 1024)

    bucket_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    qtype_counts: Counter[str] = Counter()
    noul_gold_counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()

    def emit(row: dict[str, Any]) -> None:
        writer.add(row)
        bucket_counts[row["bucket"]] += 1
        source_counts[row["source"]] += 1
        qtype_counts[row["question_type"]] += 1
        license_counts[row["license"]] += 1
        if row["question_type"] == "noul":
            noul_gold_counts[row["gold_key"]] += 1
        if writer.total_rows % 2000 == 0:
            print(f"[progress] {writer.total_rows}/{target_rows} rows | buckets={dict(bucket_counts)}", flush=True)

    # Pools for cross-image negatives & hard distractors
    answer_pool: list[str] = []
    claim_pool: list[tuple[str, str]] = []  # (question, answer)
    real_img_pool: list[tuple[bytes, int, int]] = []  # bounded reservoir for defect overlays

    # 1. A-OKVQA train (Apache-2.0): Bucket A + Bucket B
    aok_target_a = int(targets["A_general_vqa"] * 0.30)
    aok_target_b = int(targets["B_binary_noul"] * 0.30)
    ds_aok = load_dataset("HuggingFaceM4/A-OKVQA", split="train", streaming=True)
    aok_a, aok_b = 0, 0
    for idx, ex in enumerate(ds_aok):
        if aok_a >= aok_target_a and aok_b >= aok_target_b:
            break
        enc = encode_image_jpeg(ex["image"], max_side_cap=1024)
        if enc is None:
            continue
        img_bytes, w, h = enc
        choices = [str(c).strip() for c in (ex.get("choices") or [])]
        g_idx = int(ex.get("correct_choice_idx", -1))
        q_raw = str(ex.get("question") or "").strip()
        if len(choices) < 4 or not (0 <= g_idx < len(choices)) or not q_raw:
            continue
        gold_ans = choices[g_idx]
        answer_pool.append(gold_ans)
        if len(answer_pool) > 4000:
            answer_pool.pop(0)
        if len(real_img_pool) < 600:
            real_img_pool.append((img_bytes, w, h))

        if aok_a < aok_target_a:
            opts_json, gold_key = build_mcq_options(
                gold_ans, [c for i, c in enumerate(choices) if i != g_idx], rng
            )
            emit(
                make_vision_row(
                    uid=f"w2_aok_a_{idx}",
                    source="aokvqa_train",
                    benchmark="A-OKVQA",
                    split="train",
                    question_type="choice",
                    task_name="real_image_vqa_mcq",
                    bucket="A_general_vqa",
                    license_name=SOURCE_LICENSES["aokvqa_train"],
                    question=format_natural_question(q_raw, rng),
                    options_json=opts_json,
                    gold_key=gold_key,
                    image_bytes=img_bytes,
                    width=w,
                    height=h,
                )
            )
            aok_a += 1

        if aok_b < aok_target_b:
            is_true = (aok_b % 2 == 0)
            cand_ans = gold_ans if is_true else rng.choice([c for i, c in enumerate(choices) if i != g_idx])
            claim = f"For '{q_raw}', the correct answer is '{cand_ans}'."
            q_txt = rng.choice(_NOUL_TRUE_TEMPLATES).format(claim=claim, claim_lower=_lower_first(claim))
            emit(
                make_vision_row(
                    uid=f"w2_aok_b_{idx}",
                    source="aokvqa_train",
                    benchmark="A-OKVQA-Verify",
                    split="train",
                    question_type="noul",
                    task_name="binary_vision_claim_verify",
                    bucket="B_binary_noul",
                    license_name=SOURCE_LICENSES["aokvqa_train"],
                    question=q_txt,
                    options_json=_NOUL_OPTIONS_CLAIM,
                    gold_key="true" if is_true else "false",
                    image_bytes=img_bytes,
                    width=w,
                    height=h,
                )
            )
            aok_b += 1

    # 2. the_cauldron visual7w (MIT): Bucket A + Bucket B
    v7w_target_a = int(targets["A_general_vqa"] * 0.25)
    v7w_target_b = int(targets["B_binary_noul"] * 0.25)
    ds_v7w = load_dataset("HuggingFaceM4/the_cauldron", "visual7w", split="train", streaming=True)
    v7w_a, v7w_b = 0, 0
    for idx, ex in enumerate(ds_v7w):
        if v7w_a >= v7w_target_a and v7w_b >= v7w_target_b:
            break
        imgs = ex.get("images") or []
        texts = ex.get("texts") or []
        if not imgs or not texts:
            continue
        enc = encode_image_jpeg(imgs[0], max_side_cap=1024)
        if enc is None:
            continue
        img_bytes, w, h = enc
        if len(real_img_pool) < 900:
            real_img_pool.append((img_bytes, w, h))
        parsed = _parse_visual7w_turn(str(texts[0].get("user", "")), str(texts[0].get("assistant", "")))
        if parsed is None:
            continue
        q_raw, choices, g_idx = parsed
        gold_ans = choices[g_idx]

        if v7w_a < v7w_target_a:
            opts_json, gold_key = build_mcq_options(
                gold_ans, [c for i, c in enumerate(choices) if i != g_idx], rng
            )
            emit(
                make_vision_row(
                    uid=f"w2_v7w_a_{idx}",
                    source="cauldron_visual7w",
                    benchmark="Visual7W",
                    split="train",
                    question_type="choice",
                    task_name="real_image_vqa_mcq",
                    bucket="A_general_vqa",
                    license_name=SOURCE_LICENSES["cauldron_visual7w"],
                    question=format_natural_question(q_raw, rng),
                    options_json=opts_json,
                    gold_key=gold_key,
                    image_bytes=img_bytes,
                    width=w,
                    height=h,
                )
            )
            v7w_a += 1

        if v7w_b < v7w_target_b:
            is_true = (v7w_b % 2 == 0)
            cand_ans = gold_ans if is_true else rng.choice([c for i, c in enumerate(choices) if i != g_idx])
            claim = f"The answer to '{q_raw}' is '{cand_ans}'."
            q_txt = rng.choice(_NOUL_TRUE_TEMPLATES).format(claim=claim, claim_lower=_lower_first(claim))
            emit(
                make_vision_row(
                    uid=f"w2_v7w_b_{idx}",
                    source="cauldron_visual7w",
                    benchmark="Visual7W-Verify",
                    split="train",
                    question_type="noul",
                    task_name="binary_vision_claim_verify",
                    bucket="B_binary_noul",
                    license_name=SOURCE_LICENSES["cauldron_visual7w"],
                    question=q_txt,
                    options_json=_NOUL_OPTIONS_CLAIM,
                    gold_key="true" if is_true else "false",
                    image_bytes=img_bytes,
                    width=w,
                    height=h,
                )
            )
            v7w_b += 1

    # 3. the_cauldron vqav2 (CC-BY-4.0): Bucket A + Bucket B + Bucket C (color/attribute)
    vqa_target_a = targets["A_general_vqa"] - aok_a - v7w_a
    # Leave room for VizWiz in Bucket A
    viz_reserve_a = int(targets["A_general_vqa"] * 0.16)
    vqa_target_a = max(0, vqa_target_a - viz_reserve_a)
    vqa_target_b = targets["B_binary_noul"] - aok_b - v7w_b
    vqa_target_c_attr = int(targets["C_fine_grained_defect"] * 0.25)

    ds_vqa = load_dataset("HuggingFaceM4/the_cauldron", "vqav2", split="train", streaming=True)
    vqa_a, vqa_b, vqa_c = 0, 0, 0
    for idx, ex in enumerate(ds_vqa):
        if vqa_a >= vqa_target_a and vqa_b >= vqa_target_b and vqa_c >= vqa_target_c_attr:
            break
        imgs = ex.get("images") or []
        texts = ex.get("texts") or []
        if not imgs or not texts:
            continue
        enc = encode_image_jpeg(imgs[0], max_side_cap=1024)
        if enc is None:
            continue
        img_bytes, w, h = enc
        if len(real_img_pool) < 1500:
            real_img_pool.append((img_bytes, w, h))

        for t_idx, turn in enumerate(texts):
            q_raw = str(turn.get("user", "")).split("\n")[0].strip()
            ans = str(turn.get("assistant", "")).strip().rstrip(".")
            if not q_raw or not ans or len(ans) > 60:
                continue
            answer_pool.append(ans)
            if len(answer_pool) > 5000:
                answer_pool.pop(0)
            claim_pool.append((q_raw, ans))
            if len(claim_pool) > 2000:
                claim_pool.pop(0)

            q_low = q_raw.lower()
            is_attr = any(tok in q_low for tok in ("color", "colour", "material", "made of", "wearing", "shape"))

            if is_attr and vqa_c < vqa_target_c_attr and ans.lower() not in {"yes", "no"}:
                dists = [perturb_answer_for_hard_negative(ans, answer_pool, rng) for _ in range(3)]
                opts_json, gold_key = build_mcq_options(ans, dists, rng)
                emit(
                    make_vision_row(
                        uid=f"w2_vqa_c_{idx}_{t_idx}",
                        source="cauldron_vqav2",
                        benchmark="VQAv2-Attr",
                        split="train",
                        question_type="choice",
                        task_name="fine_grained_attribute_mcq",
                        bucket="C_fine_grained_defect",
                        license_name=SOURCE_LICENSES["cauldron_vqav2"],
                        question=format_natural_question(q_raw, rng),
                        options_json=opts_json,
                        gold_key=gold_key,
                        image_bytes=img_bytes,
                        width=w,
                        height=h,
                    )
                )
                vqa_c += 1
            elif vqa_a < vqa_target_a and ans.lower() not in {"yes", "no"}:
                dists = [perturb_answer_for_hard_negative(ans, answer_pool, rng) for _ in range(3)]
                opts_json, gold_key = build_mcq_options(ans, dists, rng)
                emit(
                    make_vision_row(
                        uid=f"w2_vqa_a_{idx}_{t_idx}",
                        source="cauldron_vqav2",
                        benchmark="VQAv2-MCQ",
                        split="train",
                        question_type="choice",
                        task_name="real_image_vqa_mcq",
                        bucket="A_general_vqa",
                        license_name=SOURCE_LICENSES["cauldron_vqav2"],
                        question=format_natural_question(q_raw, rng),
                        options_json=opts_json,
                        gold_key=gold_key,
                        image_bytes=img_bytes,
                        width=w,
                        height=h,
                    )
                )
                vqa_a += 1
            elif vqa_b < vqa_target_b:
                is_true = (vqa_b % 2 == 0)
                if is_true:
                    claim = f"In this photo, '{q_raw}' has answer '{ans}'."
                else:
                    # Mix swapped-answer and cross-image mismatch negatives
                    if len(claim_pool) > 10 and (vqa_b % 4 == 3):
                        other_q, other_a = rng.choice(claim_pool[:-1])
                        claim = f"In this photo, '{other_q}' has answer '{other_a}'."
                    else:
                        bad_ans = perturb_answer_for_hard_negative(ans, answer_pool, rng)
                        claim = f"In this photo, '{q_raw}' has answer '{bad_ans}'."
                q_txt = rng.choice(_NOUL_TRUE_TEMPLATES).format(claim=claim, claim_lower=_lower_first(claim))
                emit(
                    make_vision_row(
                        uid=f"w2_vqa_b_{idx}_{t_idx}",
                        source="cauldron_vqav2",
                        benchmark="VQAv2-Verify",
                        split="train",
                        question_type="noul",
                        task_name="binary_vision_claim_verify",
                        bucket="B_binary_noul",
                        license_name=SOURCE_LICENSES["cauldron_vqav2"],
                        question=q_txt,
                        options_json=_NOUL_OPTIONS_CLAIM,
                        gold_key="true" if is_true else "false",
                        image_bytes=img_bytes,
                        width=w,
                        height=h,
                    )
                )
                vqa_b += 1

    # 4. the_cauldron tallyqa (MIT): Bucket C counting (choice + 50/50 noul)
    tally_target_c = int(targets["C_fine_grained_defect"] * 0.25)
    ds_tally = load_dataset("HuggingFaceM4/the_cauldron", "tallyqa", split="train", streaming=True)
    tally_c = 0
    for idx, ex in enumerate(ds_tally):
        if tally_c >= tally_target_c:
            break
        imgs = ex.get("images") or []
        texts = ex.get("texts") or []
        if not imgs or not texts:
            continue
        enc = encode_image_jpeg(imgs[0], max_side_cap=1024)
        if enc is None:
            continue
        img_bytes, w, h = enc
        for t_idx, turn in enumerate(texts):
            if tally_c >= tally_target_c:
                break
            q_raw = str(turn.get("user", "")).split("\n")[0].strip()
            ans = str(turn.get("assistant", "")).strip().rstrip(".")
            if not q_raw or not ans.isdigit():
                continue
            if tally_c % 2 == 0:
                val = int(ans)
                dists = [str(max(0, val + d)) for d in (-1, 1, 2) if max(0, val + d) != val]
                opts_json, gold_key = build_mcq_options(ans, dists, rng)
                emit(
                    make_vision_row(
                        uid=f"w2_tally_c_{idx}_{t_idx}",
                        source="cauldron_tallyqa",
                        benchmark="TallyQA",
                        split="train",
                        question_type="choice",
                        task_name="fine_grained_counting_mcq",
                        bucket="C_fine_grained_defect",
                        license_name=SOURCE_LICENSES["cauldron_tallyqa"],
                        question=format_natural_question(q_raw, rng),
                        options_json=opts_json,
                        gold_key=gold_key,
                        image_bytes=img_bytes,
                        width=w,
                        height=h,
                    )
                )
            else:
                is_true = ((tally_c // 2) % 2 == 0)
                cand = ans if is_true else perturb_answer_for_hard_negative(ans, [], rng)
                claim = f"For '{q_raw}', the exact count is {cand}."
                q_txt = rng.choice(_NOUL_TRUE_TEMPLATES).format(claim=claim, claim_lower=_lower_first(claim))
                emit(
                    make_vision_row(
                        uid=f"w2_tally_noul_{idx}_{t_idx}",
                        source="cauldron_tallyqa",
                        benchmark="TallyQA-Verify",
                        split="train",
                        question_type="noul",
                        task_name="fine_grained_counting_verify",
                        bucket="C_fine_grained_defect",
                        license_name=SOURCE_LICENSES["cauldron_tallyqa"],
                        question=q_txt,
                        options_json=_NOUL_OPTIONS_CLAIM,
                        gold_key="true" if is_true else "false",
                        image_bytes=img_bytes,
                        width=w,
                        height=h,
                    )
                )
            tally_c += 1

    # 5. VizWiz_train (CC-BY-4.0): remaining Bucket A + high-res Bucket D
    viz_target_a = targets["A_general_vqa"] - (aok_a + v7w_a + vqa_a)
    viz_target_d = int(targets["D_highres_detail"] * 0.27)
    ds_viz = load_dataset("Multimodal-Fatima/VizWiz_train", split="train", streaming=True)
    viz_a, viz_d = 0, 0
    for idx, ex in enumerate(ds_viz):
        if viz_a >= viz_target_a and viz_d >= viz_target_d:
            break
        if str(ex.get("answerable", "1")) != "1":
            continue
        ans = pick_majority_answer(parse_list_field(ex.get("answers")))
        q_raw = str(ex.get("question") or "").strip()
        if not ans or not q_raw or len(ans) > 60:
            continue
        answer_pool.append(ans)
        if len(answer_pool) > 5000:
            answer_pool.pop(0)

        pil_img = ex["image"]
        if viz_d < viz_target_d and min(pil_img.size) >= 512:
            enc_hr = encode_image_jpeg(pil_img, min_side_floor=512, max_side_cap=1024)
            if enc_hr is not None:
                ib, w, h = enc_hr
                dists = [perturb_answer_for_hard_negative(ans, answer_pool, rng) for _ in range(3)]
                opts_json, gold_key = build_mcq_options(ans, dists, rng)
                emit(
                    make_vision_row(
                        uid=f"w2_viz_d_{idx}",
                        source="vizwiz_train",
                        benchmark="VizWiz-HighRes",
                        split="train",
                        question_type="choice",
                        task_name="highres_phone_photo_reading",
                        bucket="D_highres_detail",
                        license_name=SOURCE_LICENSES["vizwiz_train"],
                        question=format_natural_question(q_raw, rng),
                        options_json=opts_json,
                        gold_key=gold_key,
                        image_bytes=ib,
                        width=w,
                        height=h,
                    )
                )
                viz_d += 1
                continue

        if viz_a < viz_target_a:
            enc = encode_image_jpeg(pil_img, max_side_cap=1024)
            if enc is None:
                continue
            ib, w, h = enc
            if len(real_img_pool) < 1800:
                real_img_pool.append((ib, w, h))
            dists = [perturb_answer_for_hard_negative(ans, answer_pool, rng) for _ in range(3)]
            opts_json, gold_key = build_mcq_options(ans, dists, rng)
            emit(
                make_vision_row(
                    uid=f"w2_viz_a_{idx}",
                    source="vizwiz_train",
                    benchmark="VizWiz",
                    split="train",
                    question_type="choice",
                    task_name="real_image_vqa_mcq",
                    bucket="A_general_vqa",
                    license_name=SOURCE_LICENSES["vizwiz_train"],
                    question=format_natural_question(q_raw, rng),
                    options_json=opts_json,
                    gold_key=gold_key,
                    image_bytes=ib,
                    width=w,
                    height=h,
                )
            )
            viz_a += 1

    # 6. Bucket C remaining: Realistic Defect & Surface Inspection on Real Photos (50/50 intact vs damaged)
    defect_target_c = targets["C_fine_grained_defect"] - (vqa_c + tally_c)
    defect_types = ("crack", "scratch", "stain", "glare")
    severities = ("minor", "moderate", "severe")
    for i in range(defect_target_c):
        raw_bytes, _, _ = real_img_pool[i % len(real_img_pool)]
        pil_base = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        if i % 2 == 0:
            # 50/50 intact vs damaged noul
            is_damaged = ((i // 2) % 2 == 1)
            if is_damaged:
                dt = defect_types[i % len(defect_types)]
                sev = severities[(i // 4) % len(severities)]
                pil_out = apply_programmatic_defect(pil_base, dt, sev, rng)
            else:
                pil_out = pil_base
            enc = encode_image_jpeg(pil_out, max_side_cap=1024)
            assert enc is not None
            ib, w, h = enc
            q_txt = rng.choice(
                (
                    "Inspect the surface in this photo closely: is there any visible crack, scratch, stain, or glare damage?",
                    "Does this image show visible surface damage or blemish?",
                    "Look closely at the photo: are there signs of physical wear, cracking, or staining?",
                )
            )
            emit(
                make_vision_row(
                    uid=f"w2_defect_noul_{i}",
                    source="synthetic_defect_overlay_real",
                    benchmark="RealSurfaceDefect-Verify",
                    split="train",
                    question_type="noul",
                    task_name="fine_grained_defect_noul",
                    bucket="C_fine_grained_defect",
                    license_name=SOURCE_LICENSES["synthetic_defect_overlay_real"],
                    question=q_txt,
                    options_json=_NOUL_OPTIONS_DEFECT,
                    gold_key="true" if is_damaged else "false",
                    image_bytes=ib,
                    width=w,
                    height=h,
                )
            )
        else:
            # 4-way severity/condition classification choice
            cond_idx = (i // 2) % 4
            if cond_idx == 0:
                pil_out = pil_base
            else:
                dt = ("scratch", "stain", "crack")[cond_idx - 1]
                sev = ("minor", "moderate", "severe")[cond_idx - 1]
                pil_out = apply_programmatic_defect(pil_base, dt, sev, rng)
            enc = encode_image_jpeg(pil_out, max_side_cap=1024)
            assert enc is not None
            ib, w, h = enc
            gold_opt = _DEFECT_SEVERITY_OPTIONS[cond_idx]
            dists = [o for j, o in enumerate(_DEFECT_SEVERITY_OPTIONS) if j != cond_idx]
            opts_json, gold_key = build_mcq_options(gold_opt, dists, rng)
            emit(
                make_vision_row(
                    uid=f"w2_defect_sev_{i}",
                    source="synthetic_defect_overlay_real",
                    benchmark="RealSurfaceDefect-Severity",
                    split="train",
                    question_type="choice",
                    task_name="fine_grained_defect_severity",
                    bucket="C_fine_grained_defect",
                    license_name=SOURCE_LICENSES["synthetic_defect_overlay_real"],
                    question="Examine the surface condition in this photo. Which description best matches what you see?",
                    options_json=opts_json,
                    gold_key=gold_key,
                    image_bytes=ib,
                    width=w,
                    height=h,
                )
            )

    # 7. Bucket D remaining: High-Res (>= 512px) TextVQA_train (CC-BY-4.0) + DocVQA train (MIT)
    txt_target_d = int(targets["D_highres_detail"] * 0.50)
    ds_txt = load_dataset("Multimodal-Fatima/TextVQA_train", split="train", streaming=True)
    txt_d = 0
    for idx, ex in enumerate(ds_txt):
        if txt_d >= txt_target_d:
            break
        enc_hr = encode_image_jpeg(ex["image"], min_side_floor=512, max_side_cap=1024)
        if enc_hr is None:
            continue
        ib, w, h = enc_hr
        ans = pick_majority_answer(parse_list_field(ex.get("answers")))
        q_raw = str(ex.get("question") or "").strip()
        if not ans or not q_raw or len(ans) > 60:
            continue
        answer_pool.append(ans)
        if len(answer_pool) > 5000:
            answer_pool.pop(0)
        dists = [perturb_answer_for_hard_negative(ans, answer_pool, rng) for _ in range(3)]
        opts_json, gold_key = build_mcq_options(ans, dists, rng)
        emit(
            make_vision_row(
                uid=f"w2_textvqa_d_{idx}",
                source="textvqa_train",
                benchmark="TextVQA-HighRes",
                split="train",
                question_type="choice",
                task_name="highres_scene_text_reading",
                bucket="D_highres_detail",
                license_name=SOURCE_LICENSES["textvqa_train"],
                question=format_natural_question(q_raw, rng),
                options_json=opts_json,
                gold_key=gold_key,
                image_bytes=ib,
                width=w,
                height=h,
            )
        )
        txt_d += 1

    doc_target_d = targets["D_highres_detail"] - (viz_d + txt_d)
    ds_doc = load_dataset("pixparse/docvqa-single-page-questions", split="train", streaming=True)
    doc_d = 0
    for idx, ex in enumerate(ds_doc):
        if doc_d >= doc_target_d:
            break
        if str(ex.get("data_split", "train")).strip().lower() != "train":
            continue
        enc_hr = encode_image_jpeg(ex["image"], min_side_floor=512, max_side_cap=1024)
        if enc_hr is None:
            continue
        ib, w, h = enc_hr
        ans = pick_majority_answer(parse_list_field(ex.get("answers")))
        q_raw = str(ex.get("question") or "").strip()
        if not ans or not q_raw or len(ans) > 60:
            continue
        dists = [perturb_answer_for_hard_negative(ans, answer_pool, rng) for _ in range(3)]
        opts_json, gold_key = build_mcq_options(ans, dists, rng)
        emit(
            make_vision_row(
                uid=f"w2_docvqa_d_{idx}",
                source="docvqa_train",
                benchmark="DocVQA-HighRes",
                split="train",
                question_type="choice",
                task_name="highres_document_reading",
                bucket="D_highres_detail",
                license_name=SOURCE_LICENSES["docvqa_train"],
                question=format_natural_question(q_raw, rng),
                options_json=opts_json,
                gold_key=gold_key,
                image_bytes=ib,
                width=w,
                height=h,
            )
        )
        doc_d += 1

    shard_paths = writer.close()
    shards_meta = []
    for sp in shard_paths:
        sha = hashlib.sha256(sp.read_bytes()).hexdigest()
        shards_meta.append(
            {
                "filename": sp.name,
                "size_bytes": sp.stat().st_size,
                "sha256": sha,
            }
        )

    manifest = {
        "pack": "omniv3_vision_wave2",
        "total_rows": writer.total_rows,
        "seed": seed,
        "schema_columns": OMNI_V3_VISION_SCHEMA.names,
        "bucket_counts": dict(bucket_counts),
        "source_counts": dict(source_counts),
        "question_type_counts": dict(qtype_counts),
        "noul_gold_counts": dict(noul_gold_counts),
        "license_counts": dict(license_counts),
        "source_licenses": {k: SOURCE_LICENSES[k] for k in source_counts},
        "shards": shards_meta,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out_dir / "README.md").write_text(
        "# Omni v3 Wave 2 Real-World Vision Data Pack\n\n"
        f"- Total rows: `{writer.total_rows}`\n"
        f"- Shards: `{len(shards_meta)}`\n"
        f"- Buckets: `{json.dumps(dict(bucket_counts))}`\n"
        f"- Licenses: `{json.dumps(dict(license_counts))}`\n"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Omni v3 Wave 2 real-world vision data pack.")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/omniv3_vision_wave2_build"))
    parser.add_argument("--target-rows", type=int, default=26000)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--max-shard-mb", type=int, default=140)
    args = parser.parse_args()
    manifest = collect_pack(
        args.out_dir,
        target_rows=args.target_rows,
        seed=args.seed,
        max_shard_mb=args.max_shard_mb,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
