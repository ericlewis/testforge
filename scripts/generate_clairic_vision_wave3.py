#!/usr/bin/env python3
"""Generate Apache-2.0 Cloudflare/clairic-flash (9B) Multimodal Teacher Pairs for Wave 3 (`#712`).

Runs batched BF16 inference on a free DGX Spark (`NVIDIA GB10`, $0/hr) over commercial-clean
images (real OCR scenes, documents, exact-counting scenes, charts, and real photos with/without
fine-grained physical defects) to produce +10k-20k exact 1:1 balanced `(true, false)` same-image
`noul` verification pairs + rich positive `infonce_caption` strings.

Every pair is strictly converted via `src/testforge/data/clairic_teacher.py::convert_clairic_vision_noul_pair`,
validated through `eval_firewall_v1` (`0` violations), and written to Wave-3-schema Parquet shards
(`vision_wave3_clairic_*.parquet`).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import pyarrow.parquet as pq
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_omniv3_vision_wave2_pack import (  # noqa: E402
    apply_programmatic_defect,
    encode_image_jpeg,
)
from build_omniv3_vision_wave3_pack import (  # noqa: E402
    ShardedWave3Writer,
    finalize_wave3_manifest_and_firewall,
    make_wave3_row,
    row_passes_firewall,
)
from testforge.data.clairic_teacher import (  # noqa: E402
    convert_clairic_vision_noul_pair,
    parse_clairic_json_output,
)
from testforge.eval.eval_firewall import EvalFirewallIndex  # noqa: E402

_DOMAIN_PROMPTS: dict[str, str] = {
    "ocr_scene": (
        "Inspect ONLY what is actually visible in this image: signs, labels, words, numbers, and objects. "
        "Output STRICT JSON only (no markdown) with keys: "
        '"caption" (one concise factual sentence citing exact visible text), '
        '"pairs": a list of 3 distinct objects each with "positive_claim" (specific TRUE statement about '
        'exact visible text, sign, number, or object) and "negative_claim" (plausible FALSE statement '
        "altering a visible word, number, color, or sign text)."
    ),
    "ocr_doc": (
        "Inspect ONLY what is visibly printed in this document/receipt/invoice: dates, amounts, headers, stamps, names. "
        "Output STRICT JSON only with keys: "
        '"caption" (one concise factual sentence summarizing key visible text), '
        '"pairs": a list of 3 distinct objects each with "positive_claim" (TRUE statement citing exact visible '
        'text, number, date, or status) and "negative_claim" (plausible FALSE statement changing the amount, '
        "date, status, or heading)."
    ),
    "count": (
        "Inspect ONLY what is visible in this photo and count the main objects carefully. "
        "Output STRICT JSON only with keys: "
        '"caption" (one concise factual sentence stating objects and their exact counts), '
        '"pairs": a list of 3 distinct objects each with "positive_claim" (TRUE statement with exact count '
        'or visible color/attribute) and "negative_claim" (plausible FALSE statement with count off by 1 '
        "or wrong color/attribute)."
    ),
    "defect": (
        "Inspect ONLY what is visibly shown in this photo (never invent objects or surfaces not shown). "
        "Check closely for visible cracks, scratches, stains, glare damage, or clean intact condition. "
        "Output STRICT JSON only with keys: "
        '"caption" (one concise factual sentence describing the visible scene and surface condition), '
        '"pairs": a list of 3 distinct objects each with "positive_claim" (TRUE statement about visible '
        'damage/intactness, object, or color) and "negative_claim" (direct opposite FALSE statement).'
    ),
    "chart": (
        "Read ONLY what is visible on this chart: axes, legend, categories, labels, and numeric values. "
        "Output STRICT JSON only with keys: "
        '"caption" (one concise factual sentence summarizing the chart and key value/trend), '
        '"pairs": a list of 3 distinct objects each with "positive_claim" (TRUE statement about a specific '
        'value, label, or comparison) and "negative_claim" (plausible FALSE statement reversing the '
        "comparison or altering the value)."
    ),
    "caption_scene": (
        "Examine ONLY what is visible in this photo: objects, colors, counts, text, and actions. "
        "Output STRICT JSON only with keys: "
        '"caption" (one concise, rich factual sentence describing what is visible), '
        '"pairs": a list of 3 distinct objects each with "positive_claim" (specific TRUE visual claim) '
        'and "negative_claim" (plausible FALSE claim changing a visible object, color, count, or action).'
    ),
}

_DOMAIN_TO_BUCKET: dict[str, str] = {
    "ocr_scene": "D_highres_ocr",
    "ocr_doc": "D_highres_ocr",
    "chart": "D_highres_ocr",
    "count": "C_exact_counting",
    "defect": "C_fine_grained_defect",
    "caption_scene": "E_dense_caption",
}


def parse_clairic_multi_pair_output(raw_text: str) -> list[dict[str, str]]:
    """Extract 1-3 validated `(positive_claim, negative_claim, caption)` dicts from Clairic JSON output."""
    if not raw_text or not isinstance(raw_text, str):
        return []
    # Strip thinking tags if Qwen3.5 emits <think>...</think>
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.S | re.I).strip()
    obj = parse_clairic_json_output(cleaned)
    if obj is None:
        # Fallback: extract first outermost {...} block
        m = re.search(r"\{.*\}", cleaned, flags=re.S)
        if m:
            obj = parse_clairic_json_output(m.group(0))
    if not isinstance(obj, Mapping):
        # Recover any complete {"positive_claim": "...", "negative_claim": "..."} pairs if max_new_tokens clipped tail
        cap_m = re.search(r'"caption"\s*:\s*"([^"]{8,280})"', cleaned)
        cap_fb = cap_m.group(1).strip() if cap_m else ""
        rec_out: list[dict[str, str]] = []
        for pm in re.finditer(
            r'"positive_claim"\s*:\s*"([^"]{8,240})"\s*,\s*"negative_claim"\s*:\s*"([^"]{8,240})"',
            cleaned,
        ):
            pos, neg = pm.group(1).strip(), pm.group(2).strip()
            if pos.lower() != neg.lower():
                rec_out.append({"positive_claim": pos, "negative_claim": neg, "caption": cap_fb or pos})
        return rec_out[:3]

    caption = str(obj.get("caption") or "").strip()
    out: list[dict[str, str]] = []

    raw_pairs = obj.get("pairs")
    if isinstance(raw_pairs, Sequence) and not isinstance(raw_pairs, (str, bytes)):
        for p in raw_pairs[:3]:
            if not isinstance(p, Mapping):
                continue
            pos = str(p.get("positive_claim") or "").strip()
            neg = str(p.get("negative_claim") or "").strip()
            cap = str(p.get("caption") or caption or pos).strip()
            if len(pos) >= 8 and len(neg) >= 8 and pos.lower() != neg.lower():
                out.append({"positive_claim": pos, "negative_claim": neg, "caption": cap})
    elif obj.get("positive_claim") and obj.get("negative_claim"):
        pos = str(obj.get("positive_claim") or "").strip()
        neg = str(obj.get("negative_claim") or "").strip()
        cap = str(caption or pos).strip()
        if len(pos) >= 8 and len(neg) >= 8 and pos.lower() != neg.lower():
            out.append({"positive_claim": pos, "negative_claim": neg, "caption": cap})

    return out


def convert_clairic_output_to_wave3_rows(
    *,
    image_id: str,
    domain: str,
    raw_output: str,
    image_bytes: bytes,
    width: int,
    height: int,
    teacher_model: str = "Cloudflare/clairic-flash",
    firewall_index: EvalFirewallIndex | None = None,
) -> list[dict[str, Any]]:
    """Convert raw Clairic JSON output into firewall-verified 1:1 balanced Wave 3 Parquet rows."""
    pairs = parse_clairic_multi_pair_output(raw_output)
    if not pairs:
        return []
    bucket = _DOMAIN_TO_BUCKET.get(domain, "C_fine_grained_defect")
    rows: list[dict[str, Any]] = []
    for p_idx, pair_obj in enumerate(pairs):
        converted = convert_clairic_vision_noul_pair(
            image_id=f"{image_id}_p{p_idx}",
            clairic_output=pair_obj,
            teacher_model=teacher_model,
            bucket=bucket,
        )
        if len(converted) != 2:
            continue
        pair_rows: list[dict[str, Any]] = []
        valid_pair = True
        for rec in converted:
            try:
                w3_row = make_wave3_row(
                    uid=f"w3_{rec['id']}",
                    source="clairic_flash_teacher_w3",
                    benchmark=f"ClairicFlash-{domain}",
                    split="train",
                    question_type="noul",
                    task_name=f"clairic_{domain}_verify",
                    bucket=bucket,
                    license_name=rec["license"],
                    question=rec["question"],
                    options_json=json.dumps(rec["options"], ensure_ascii=False),
                    gold_key=rec["gold_key"],
                    image_bytes=image_bytes,
                    width=width,
                    height=height,
                    infonce_caption=rec["infonce_caption"],
                    teacher_model=teacher_model,
                )
            except ValueError:
                valid_pair = False
                break
            ok_fw, _ = row_passes_firewall(w3_row, firewall_index)
            if not ok_fw:
                valid_pair = False
                break
            pair_rows.append(w3_row)
        if valid_pair and len(pair_rows) == 2:
            rows.extend(pair_rows)
    return rows


def load_teacher_image_pool(
    pool_paths: Sequence[Path],
    *,
    max_images: int,
    defect_fraction: float = 0.20,
    seed: int = 20261203,
) -> list[dict[str, Any]]:
    """Load commercial-clean candidate images and synthesize clean+damaged defect variants."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for pp in pool_paths:
        if not pp.is_file():
            continue
        tbl = pq.read_table(pp)
        cols = set(tbl.schema.names)
        for i in range(tbl.num_rows):
            ib = tbl["image_bytes"][i].as_py()
            if not ib:
                continue
            ib = bytes(ib)
            w = int(tbl["image_width"][i].as_py() or 0) if "image_width" in cols else 0
            h = int(tbl["image_height"][i].as_py() or 0) if "image_height" in cols else 0
            domain = str(tbl["domain"][i].as_py() or "caption_scene") if "domain" in cols else "caption_scene"
            if "image_id" in cols and tbl["image_id"][i].as_py():
                image_id = str(tbl["image_id"][i].as_py())
            elif "uid" in cols and tbl["uid"][i].as_py():
                image_id = str(tbl["uid"][i].as_py())
            else:
                image_id = f"img_{i}"
            items.append(
                {
                    "image_id": image_id,
                    "domain": domain,
                    "image_bytes": ib,
                    "width": w,
                    "height": h,
                }
            )

    rng.shuffle(items)
    selected = items[:max_images]

    # Convert a balanced subset of general scene images into realistic intact vs damaged defect probes
    n_defect = int(len(selected) * defect_fraction)
    defect_types = ("crack", "scratch", "stain", "glare")
    severities = ("minor", "moderate", "severe")
    defect_applied = 0
    for idx, it in enumerate(selected):
        if defect_applied >= n_defect:
            break
        if it["domain"] in ("caption_scene", "ocr_scene"):
            it["domain"] = "defect"
            if defect_applied % 2 == 1:
                try:
                    pil = Image.open(io.BytesIO(it["image_bytes"])).convert("RGB")
                    dt = defect_types[defect_applied % len(defect_types)]
                    sev = severities[(defect_applied // 4) % len(severities)]
                    pil_d = apply_programmatic_defect(pil, dt, sev, rng)
                    enc = encode_image_jpeg(pil_d, max_side_cap=1024)
                    if enc is not None:
                        it["image_bytes"], it["width"], it["height"] = enc
                        it["image_id"] = f"{it['image_id']}_{dt}_{sev}"
                except Exception:
                    pass
            defect_applied += 1
    return selected


def _load_clairic_processor(load_src: str, *, local_files_only: bool = False) -> Any:
    """Load `Cloudflare/clairic-flash` processor cleanly, even when `torchvision` is absent."""
    from transformers import AutoImageProcessor, AutoProcessor, AutoTokenizer

    try:
        proc = AutoProcessor.from_pretrained(
            load_src, trust_remote_code=True, token=False, local_files_only=local_files_only
        )
    except ImportError:
        from transformers import Qwen3VLProcessor

        tok = AutoTokenizer.from_pretrained(load_src, trust_remote_code=True, token=False, local_files_only=local_files_only)
        ip = AutoImageProcessor.from_pretrained(
            load_src, trust_remote_code=True, token=False, local_files_only=local_files_only, backend="pil"
        )
        proc = Qwen3VLProcessor.__new__(Qwen3VLProcessor)
        proc.image_processor = ip
        proc.tokenizer = tok
        proc.video_processor = None
        proc.chat_template = tok.chat_template
        proc.image_token = getattr(tok, "image_token", "<|image_pad|>")
        proc.video_token = getattr(tok, "video_token", "<|video_pad|>")
        proc.image_token_id = tok.convert_tokens_to_ids(proc.image_token)
        proc.video_token_id = tok.convert_tokens_to_ids(proc.video_token)
        proc.vision_start_token = getattr(tok, "vision_start_token", "<|vision_start|>")
        proc.vision_end_token = getattr(tok, "vision_end_token", "<|vision_end|>")
        proc.vision_start_token_id = tok.convert_tokens_to_ids(proc.vision_start_token)
        proc.vision_end_token_id = tok.convert_tokens_to_ids(proc.vision_end_token)
    if hasattr(proc, "tokenizer") and proc.tokenizer is not None:
        proc.tokenizer.padding_side = "left"
        if proc.tokenizer.pad_token_id is None:
            proc.tokenizer.pad_token_id = proc.tokenizer.eos_token_id
    return proc


def run_clairic_teacher_generation(
    *,
    pool_paths: Sequence[Path],
    out_dir: Path,
    firewall_path: Path,
    teacher_model: str = "Cloudflare/clairic-flash",
    teacher_model_path: str | None = None,
    local_files_only: bool = False,
    target_rows: int = 12000,
    batch_size: int = 8,
    max_new_tokens: int = 220,
    max_image_side: int = 672,
    max_shard_mb: int = 140,
    seed: int = 20261203,
    worker_id: int = 0,
    num_workers: int = 1,
    out_prefix: str = "vision_wave3_clairic",
    finalize_pack: bool = True,
) -> dict[str, Any]:
    """Run batched BF16 `Cloudflare/clairic-flash` inference on GB10 GPU and emit Wave 3 shards."""
    import torch
    from transformers import AutoModelForImageTextToText

    try:
        import torch._native.registry as _nr  # type: ignore[attr-defined]

        _nr.deregister_op_overrides(disable_dsl_names=["triton"])
    except Exception:
        pass

    fw_index = EvalFirewallIndex.load(firewall_path) if firewall_path.is_file() else EvalFirewallIndex()
    max_images = max(500, int((target_rows * max(1, num_workers)) // 4) + 800)
    full_pool = load_teacher_image_pool(pool_paths, max_images=max_images, seed=seed)
    pool = [it for idx, it in enumerate(full_pool) if idx % max(1, num_workers) == worker_id]
    if not pool:
        raise RuntimeError(f"Empty teacher image pool from {pool_paths} (worker {worker_id}/{num_workers})")

    load_src = teacher_model_path or teacher_model
    print(f"[clairic] Loading {load_src} (local_files_only={local_files_only}, bf16 SDPA) on CUDA...", flush=True)
    t_load = time.time()
    processor = _load_clairic_processor(load_src, local_files_only=local_files_only)
    model = AutoModelForImageTextToText.from_pretrained(
        load_src,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
        trust_remote_code=True,
        token=False,
        local_files_only=local_files_only,
    ).eval()
    print(
        f"[clairic] Loaded in {time.time()-t_load:.1f}s; worker={worker_id}/{num_workers} "
        f"pool={len(pool)} images, target_rows={target_rows}",
        flush=True,
    )

    writer = ShardedWave3Writer(out_dir, prefix=out_prefix, max_shard_mb=max_shard_mb)
    domain_rows: Counter[str] = Counter()
    samples_preview: list[dict[str, Any]] = []
    images_done = 0
    parse_ok = 0
    parse_fail = 0
    t0 = time.time()

    for start in range(0, len(pool), batch_size):
        if writer.total_rows >= target_rows:
            break
        chunk = pool[start : start + batch_size]
        texts: list[str] = []
        pil_imgs: list[Image.Image] = []
        valid_chunk: list[dict[str, Any]] = []
        for it in chunk:
            try:
                pil = Image.open(io.BytesIO(it["image_bytes"])).convert("RGB")
                if max(pil.size) > max_image_side:
                    scale = max_image_side / float(max(pil.size))
                    pil = pil.resize((max(32, int(pil.width * scale)), max(32, int(pil.height * scale))), Image.Resampling.LANCZOS)
                if it["width"] <= 0 or it["height"] <= 0:
                    orig = Image.open(io.BytesIO(it["image_bytes"]))
                    it["width"], it["height"] = orig.size
                prompt_text = _DOMAIN_PROMPTS.get(it["domain"], _DOMAIN_PROMPTS["caption_scene"])
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ]
                try:
                    chat_str = processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    chat_str = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                texts.append(chat_str)
                pil_imgs.append(pil)
                valid_chunk.append(it)
            except Exception:
                continue

        if not valid_chunk:
            continue

        inputs = processor(text=texts, images=pil_imgs, padding=True, return_tensors="pt").to(model.device)
        in_len = int(inputs["input_ids"].shape[1])
        with torch.inference_mode():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=processor.tokenizer.pad_token_id,
            )
        decoded = processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)

        for it, raw_txt in zip(valid_chunk, decoded):
            images_done += 1
            rows = convert_clairic_output_to_wave3_rows(
                image_id=it["image_id"],
                domain=it["domain"],
                raw_output=raw_txt,
                image_bytes=it["image_bytes"],
                width=int(it["width"]),
                height=int(it["height"]),
                teacher_model=teacher_model,
                firewall_index=fw_index,
            )
            if rows:
                parse_ok += 1
                for r in rows:
                    if writer.total_rows >= target_rows:
                        break
                    writer.add(r)
                    domain_rows[it["domain"]] += 1
                if len(samples_preview) < 12:
                    samples_preview.append(
                        {
                            "image_id": it["image_id"],
                            "domain": it["domain"],
                            "pos_question": rows[0]["question"],
                            "neg_question": rows[1]["question"] if len(rows) > 1 else "",
                            "infonce_caption": rows[0]["infonce_caption"],
                        }
                    )
            else:
                parse_fail += 1

        if images_done % (batch_size * 4) < batch_size or writer.total_rows >= target_rows:
            elapsed = max(1.0, time.time() - t0)
            rate = writer.total_rows / elapsed
            eta_min = max(0.0, (target_rows - writer.total_rows) / max(rate, 1e-6) / 60.0)
            print(
                f"[clairic] imgs={images_done}/{len(pool)} rows={writer.total_rows}/{target_rows} "
                f"ok={parse_ok} fail={parse_fail} rate={rate:.2f} rows/s eta={eta_min:.1f}m",
                flush=True,
            )

    shard_paths = writer.close()
    report = {
        "teacher_model": teacher_model,
        "license": "Apache-2.0",
        "license_tier": "commercial_clean",
        "images_processed": images_done,
        "parse_ok": parse_ok,
        "parse_fail": parse_fail,
        "rows_generated": writer.total_rows,
        "domain_row_counts": dict(domain_rows),
        "elapsed_sec": round(time.time() - t0, 2),
        "shards": [p.name for p in shard_paths],
        "sample_pairs": samples_preview,
    }
    (out_dir / "clairic_teacher_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if finalize_pack:
        fin = finalize_wave3_manifest_and_firewall(out_dir, firewall_path=firewall_path, seed=seed)
        report["final_manifest"] = fin["manifest"]
        report["firewall_verdict"] = fin["firewall_receipt"]["verdict"]
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate Apache-2.0 Cloudflare/clairic-flash Wave 3 teacher pairs.")
    ap.add_argument("--pool", type=Path, action="append", required=True, help="Parquet image pool path(s).")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--firewall", type=Path, default=Path("~/bucket/eval_harness/eval_firewall_v1.json").expanduser())
    ap.add_argument("--teacher-model", type=str, default="Cloudflare/clairic-flash")
    ap.add_argument("--teacher-model-path", type=str, default=None, help="Optional local snapshot dir to avoid HF API calls.")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--target-rows", type=int, default=12000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=220)
    ap.add_argument("--max-image-side", type=int, default=672)
    ap.add_argument("--max-shard-mb", type=int, default=140)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--out-prefix", type=str, default="vision_wave3_clairic")
    ap.add_argument("--no-finalize", action="store_true")
    args = ap.parse_args(argv)

    rep = run_clairic_teacher_generation(
        pool_paths=args.pool,
        out_dir=args.out_dir,
        firewall_path=args.firewall,
        teacher_model=args.teacher_model,
        teacher_model_path=args.teacher_model_path,
        local_files_only=args.local_files_only,
        target_rows=args.target_rows,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        max_image_side=args.max_image_side,
        max_shard_mb=args.max_shard_mb,
        seed=args.seed,
        worker_id=args.worker_id,
        num_workers=args.num_workers,
        out_prefix=args.out_prefix,
        finalize_pack=not args.no_finalize,
    )
    print(json.dumps({k: v for k, v in rep.items() if k != "final_manifest"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
