"""Comprehensive End-of-Arm Evaluator for ``HerbEmbeddingGemma2`` ("True-Unified Omni").

Reuses the repository's existing sealed evaluators across all modalities:
  1. Real-vs-Blank-vs-Swapped Vision (`realworld_demo`, `sanity_noul_32`, and optional OOD MME/MMStar/GQA/ChartQA)
  2. Audio & AV (`audio_decision_sealed_v1`, Real vs Silence + AV Real vs Blank Image)
  3. Multi-Image Cross-Ref Box (`SEALED150` `multi_image_box_sealed_v1` via `score_multi_image_box_predictions`)
  4. Sealed Text Invariance & Counterfactual (`eval_invariance_gate_v1` via `score_invariance_predictions`)
  5. 32K Long-Context Needle (`short_control`, `start`, `middle`, `end` across `choice`/`noul`/`score`)
  6. Latency & Peak VRAM profiling (`256`, `2048`, `8192`, optional `32768`)
"""

from __future__ import annotations

import collections
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from PIL import Image

from testforge.calibration.metrics import evaluate_predictions
from testforge.core.types import KIND_TO_TYPE_ID
from testforge.eval.multi_image_box_bench import score_multi_image_box_predictions
from testforge.eval.vision_ood_gate import (
    VisionOODItem,
    build_vision_sanity_noul_probes,
    evaluate_vision_ood_gates,
    make_blank_control_image,
    score_paired_real_vs_blank,
)
from testforge.modeling.herb_embeddinggemma2 import (
    HerbEmbeddingGemma2,
    apply_eg2_modality_type_calibrator,
    infer_eg2_item_modality,
    move_model_inputs,
    ordered_option_pairs,
    prepare_eg2_box_input,
    prepare_eg2_decision_batch,
)


def _autocast_ctx(device: torch.device):
    return torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=(device.type == "cuda"),
    )


@torch.inference_mode()
def predict_eg2_probs(
    model: HerbEmbeddingGemma2,
    processor: Any,
    items: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    batch_size: int = 8,
    max_seq_len: int | None = None,
    apply_calibration: bool = True,
) -> list[dict[str, float]]:
    """Run batched inference returning `{option_key: probability}` dicts aligned to each item."""
    model.eval()
    results: list[dict[str, float]] = []
    bs = max(1, int(batch_size))

    for start in range(0, len(items), bs):
        chunk = items[start : start + bs]
        batch = prepare_eg2_decision_batch(
            processor,
            chunk,
            max_seq_len=max_seq_len,
        )
        dev_in = move_model_inputs(batch["model_inputs"], device)
        with _autocast_ctx(device):
            out = model(
                mode="decisions",
                model_inputs=dev_in,
                question_spans=batch["question_spans"],
                option_spans=batch["option_spans"],
                q_types=batch["q_types"].to(device=device),
            )
        logits = out["logits"].detach().float().cpu()
        opt_mask = out["opt_mask"].detach().cpu()
        if apply_calibration:
            cfg = getattr(model, "config", None)
            if cfg is not None:
                logits = apply_eg2_modality_type_calibrator(
                    logits,
                    batch["q_types"],
                    opt_mask,
                    cfg,
                    [infer_eg2_item_modality(it) for it in chunk],
                )
        for bi, keys in enumerate(batch["opt_keys"]):
            k = len(keys)
            valid_logits = logits[bi, :k].masked_fill(~opt_mask[bi, :k], -1e4)
            probs = torch.softmax(valid_logits, dim=-1).tolist()
            results.append({str(key): float(p) for key, p in zip(keys, probs)})
    return results


def _score_vision_items(
    model: HerbEmbeddingGemma2,
    processor: Any,
    items: Sequence[VisionOODItem],
    *,
    device: torch.device,
    batch_size: int = 8,
    seed: int = 20261201,
) -> dict[str, Any]:
    if not items:
        return {"n": 0}
    n = len(items)

    def _to_row(it: VisionOODItem, img: Image.Image) -> dict[str, Any]:
        opts = it.options if it.options is not None else {"false": "No / False", "true": "Yes / True"}
        return {
            "state": it.state,
            "question": it.question,
            "options": opts,
            "kind": it.kind,
            "images": [img],
        }

    real_rows = [_to_row(it, it.image) for it in items]
    blank_rows = [_to_row(it, make_blank_control_image(it.image)) for it in items]
    swap_rows = [_to_row(it, items[(i + max(1, n // 3)) % n].image) for i, it in enumerate(items)]

    real_maps = predict_eg2_probs(model, processor, real_rows, device=device, batch_size=batch_size)
    blank_maps = predict_eg2_probs(model, processor, blank_rows, device=device, batch_size=batch_size)
    swap_maps = predict_eg2_probs(model, processor, swap_rows, device=device, batch_size=batch_size)

    def _align(maps: Sequence[Mapping[str, float]]) -> list[list[float]]:
        return [[float(pm.get(k, 0.0)) for k in it.option_keys] for it, pm in zip(items, maps)]

    real_probs = _align(real_maps)
    blank_probs = _align(blank_maps)
    swap_probs = _align(swap_maps)

    res = score_paired_real_vs_blank(
        items,
        real_probs,
        blank_probs,
        n_resamples=200,
        seed=seed,
    )
    # Add Real-vs-Swapped causal sensitivity metrics
    real_hits = [int(it.option_keys[int(np.argmax(rp))] == it.gold_label) for it, rp in zip(items, real_probs)]
    swap_hits = [int(it.option_keys[int(np.argmax(sp))] == it.gold_label) for it, sp in zip(items, swap_probs)]
    swap_flips = [int(int(np.argmax(rp)) != int(np.argmax(sp))) for rp, sp in zip(real_probs, swap_probs)]
    real_acc = sum(real_hits) / n
    swap_acc = sum(swap_hits) / n
    res["swap_acc"] = round(swap_acc, 5)
    res["real_minus_swap_lift_pp"] = round((real_acc - swap_acc) * 100.0, 3)
    res["swap_flip_rate"] = round(sum(swap_flips) / n, 5)
    return res


def eval_eg2_vision_real_blank_swapped(
    model: HerbEmbeddingGemma2,
    processor: Any,
    *,
    device: torch.device,
    batch_size: int = 8,
    include_ood_hf: bool = False,
    ood_max_per_bench: int = 100,
    cracked_screen_image: str | None = None,
) -> dict[str, Any]:
    """Run Real/Blank/Swapped Vision verification across realworld_demo, sanity_noul_32, & optional OOD."""
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[3] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import eval_omni_realworld_demo as demo_mod

    if cracked_screen_image is None:
        # Prevent stale NFS discovery hangs if bucket/eval_harness has no photo
        orig_disc = demo_mod.discover_cracked_screen_image
        demo_mod.discover_cracked_screen_image = lambda explicit_path=None: (None, None)
        try:
            demo_items = demo_mod.build_realworld_demo_probes(cracked_screen_image=None)
        finally:
            demo_mod.discover_cracked_screen_image = orig_disc
    else:
        demo_items = demo_mod.build_realworld_demo_probes(cracked_screen_image=cracked_screen_image)

    sanity_items = build_vision_sanity_noul_probes()
    out: dict[str, Any] = {
        "realworld_demo": _score_vision_items(model, processor, demo_items, device=device, batch_size=batch_size),
        "sanity_noul": _score_vision_items(model, processor, sanity_items, device=device, batch_size=batch_size),
    }

    if include_ood_hf and ood_max_per_bench > 0:
        from testforge.eval.vision_ood_gate import (
            load_chartqa_hard_items,
            load_gqa_verify_items,
            load_mme_items,
            load_mmstar_items,
        )

        loaders = (
            ("mme", lambda n: load_mme_items(n=n)),
            ("mmstar", lambda n: load_mmstar_items(n=n)),
            ("gqa_verify", lambda n: load_gqa_verify_items(n=n)),
            ("chartqa_hard", lambda n: load_chartqa_hard_items(n=n)),
        )
        for bname, fn in loaders:
            try:
                b_items = fn(int(ood_max_per_bench))
                out[bname] = _score_vision_items(model, processor, b_items, device=device, batch_size=batch_size)
            except Exception as exc:
                out[bname] = {"error": f"{type(exc).__name__}: {exc}"}

    gate_in = {k: v for k, v in out.items() if isinstance(v, Mapping) and "real_acc" in v and k != "realworld_demo"}
    out["gates"] = evaluate_vision_ood_gates(gate_in) if gate_in else {"verdict": "SKIPPED", "checks": []}
    return out


def eval_eg2_audio_sealed(
    model: HerbEmbeddingGemma2,
    processor: Any,
    audio_eval_dir: Path,
    *,
    device: torch.device,
    max_rows: int = 240,
) -> dict[str, Any]:
    """Evaluate ``audio_decision_sealed_v1`` (Real vs Silence and AV Blank-Image controls)."""
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[3] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from train_omni_v3_audio_lora import load_audio_decision_rows, normalize_audio_row

    raw = load_audio_decision_rows(Path(audio_eval_dir), split="eval")[: int(max_rows)]
    items = [normalize_audio_row(r, Path(audio_eval_dir)) for r in raw]
    if not items:
        return {"n": 0}

    real_rows: list[dict[str, Any]] = []
    sil_rows: list[dict[str, Any]] = []
    for it in items:
        wav, _sr = sf.read(str(it["audio_path"]), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        sil = np.zeros_like(wav)
        img = Image.open(it["image_path"]).convert("RGB") if it.get("image_path") else None
        base = {
            "state": it["state_str"],
            "question": it["question"],
            "options": it["options"],
            "kind": it["task_type"],
            "images": [img] if img is not None else None,
        }
        r_real = dict(base)
        r_real["audio"] = wav
        r_sil = dict(base)
        r_sil["audio"] = sil
        real_rows.append(r_real)
        sil_rows.append(r_sil)

    # Batch size 1 safely handles mixed audio-only and AV items without nested-image conflicts
    real_maps = predict_eg2_probs(model, processor, real_rows, device=device, batch_size=1)
    sil_maps = predict_eg2_probs(model, processor, sil_rows, device=device, batch_size=1)

    probs_r: list[list[float]] = []
    targets: list[list[float]] = []
    qtypes: list[int] = []
    hits_r = hits_s = flips = 0
    by_family: dict[str, list[int]] = collections.defaultdict(list)
    for it, mr, ms in zip(items, real_maps, sil_maps):
        ks = [k for k, _ in ordered_option_pairs(it["options"], it["task_type"])]
        gk = str(it["gold_key"])
        gidx = ks.index(gk)
        pr = [float(mr.get(k, 0.0)) for k in ks]
        ps = [float(ms.get(k, 0.0)) for k in ks]
        probs_r.append(pr)
        targets.append([1.0 if i == gidx else 0.0 for i in range(len(ks))])
        qtypes.append(KIND_TO_TYPE_ID.get(it["task_type"], 0))
        hr = int(int(np.argmax(pr)) == gidx)
        hs = int(int(np.argmax(ps)) == gidx)
        hits_r += hr
        hits_s += hs
        flips += int(int(np.argmax(pr)) != int(np.argmax(ps)))
        by_family[str(it["family"])].append(hr)

    ev = evaluate_predictions(probs_r, targets, qtypes)
    n = len(items)
    return {
        "n": n,
        "real_acc": round(hits_r / n, 5),
        "silence_acc": round(hits_s / n, 5),
        "real_minus_silence_lift_pp": round((hits_r - hits_s) / n * 100.0, 3),
        "flip_rate": round(flips / n, 5),
        "ece": round(float(ev["ece"]), 5),
        "nll": round(float(ev["soft_nll"]), 5),
        "by_family_acc": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_family.items())},
    }


@torch.inference_mode()
def eval_eg2_box_sealed(
    model: HerbEmbeddingGemma2,
    processor: Any,
    manifest_path: Path,
    *,
    device: torch.device,
    max_cases: int = 150,
) -> dict[str, Any]:
    """Evaluate ``SEALED150`` multi-image cross-reference localization using ``SpatialBoxHeadV3``."""
    mpath = Path(manifest_path)
    cases = [json.loads(ln) for ln in mpath.read_text(encoding="utf-8").splitlines() if ln.strip()][: int(max_cases)]
    if not cases:
        return {"n_present": 0, "n_absent": 0}
    img_dir = mpath.parent / "images"

    def _open_img(raw_p: str) -> Image.Image:
        p = Path(raw_p)
        if not p.is_file():
            p = img_dir / p.name
        return Image.open(p).convert("RGB")

    model.eval()
    preds: dict[str, dict[str, Any]] = {}
    for c in cases:
        sc = _open_img(str(c["scene_path"]))
        ex = _open_img(str(c["exemplar_path"]))
        box_in = prepare_eg2_box_input(
            processor,
            scene_image=sc,
            exemplar_image=ex,
            instructions=str(c.get("instructions", "")),
            state=c.get("state", ""),
        )
        dev_in = move_model_inputs(box_in["model_inputs"], device)
        with _autocast_ctx(device):
            out = model(
                mode="box",
                model_inputs=dev_in,
                scene_image_idx=box_in["scene_image_idx"],
                ref_image_indices=box_in["ref_image_indices"],
                question_span=box_in["question_span"],
            )
        preds[str(c["case_id"])] = {
            "box": [float(v) for v in out["box"].detach().cpu().tolist()],
            "confidence": float(out["confidence"].detach().cpu().item()),
        }
    return score_multi_image_box_predictions(cases, preds)


def eval_eg2_invariance_gate(
    model: HerbEmbeddingGemma2,
    processor: Any,
    manifest_path: Path,
    *,
    device: torch.device,
    batch_size: int = 8,
    max_families: int | None = None,
    max_seq_len: int = 2048,
) -> dict[str, Any]:
    """Evaluate ``eval_invariance_gate_v1`` (sealed_gate.jsonl or calibration_split.jsonl)."""
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[3] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from eval_invariance_stress_v1 import score_invariance_predictions

    rows = [json.loads(ln) for ln in Path(manifest_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if max_families is not None and int(max_families) > 0:
        keep_fids = []
        seen = set()
        for r in rows:
            fid = str(r["family_id"])
            if fid not in seen:
                if len(keep_fids) >= int(max_families):
                    continue
                seen.add(fid)
                keep_fids.append(fid)
        keep_set = set(keep_fids)
        rows = [r for r in rows if str(r["family_id"]) in keep_set]

    items: list[dict[str, Any]] = []
    meta_rows: list[tuple[str, Mapping[str, str], list[str]]] = []
    for r in rows:
        kind = str(r.get("kind", "choice")).strip().lower()
        opts_raw = r.get("options") or ({"false": "false", "true": "true"} if kind == "noul" else {})
        pairs = ordered_option_pairs(opts_raw, kind)
        opt_keys = [k for k, _ in pairs]
        s2c = {str(k): str(v) for k, v in (r.get("slot_to_choice_id") or {k: k for k in opt_keys}).items()}
        items.append(
            {
                "state": r.get("state"),
                "question": str(r.get("question", "")),
                "options": dict(pairs),
                "kind": kind,
            }
        )
        meta_rows.append((str(r["id"]), s2c, opt_keys))

    prob_maps = predict_eg2_probs(
        model,
        processor,
        items,
        device=device,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
    )
    preds_by_id: dict[str, dict[str, float]] = {}
    for (rid, s2c, opt_keys), pm in zip(meta_rows, prob_maps):
        preds_by_id[rid] = {str(s2c.get(k, k)): float(pm.get(k, 0.0)) for k in opt_keys}

    scored = score_invariance_predictions(rows, preds_by_id)
    return {
        "overall": scored["overall"],
        "gates": scored["gates"],
        "by_mode": scored["by_mode"],
        "by_area": scored["by_area"],
    }


def eval_eg2_needle_32k(
    model: HerbEmbeddingGemma2,
    processor: Any,
    *,
    device: torch.device,
    long_tokens: int = 32768,
) -> dict[str, Any]:
    """Evaluate 32K long-context real-evidence needle retrieval (`short`, `start`, `middle`, `end`)."""
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[3] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from bench_diagnostic2_1q_vs_4q_needle import (
        build_four_questions,
        make_filler_tokens,
        make_needle_state,
        top_choice,
        total_variation,
    )

    qs = build_four_questions()
    expected = {
        "q_choice_route": "ach",
        "q_noul_paid": "true",
        "q_score_urgency": "Low routine",
        "q_choice_region": "eu_central",
    }

    def _opts_for(qspec: Mapping[str, Any]) -> dict[str, str]:
        if qspec["type"] == "noul":
            return {"false": "No / False", "true": "Yes / True"}
        crit = qspec["criteria"]
        if isinstance(crit, Mapping):
            return {str(k): str(v) for k, v in crit.items()}
        return {str(v): str(v) for v in crit}

    # Calibrate SentencePiece filler density so long_tokens fits <= max_seq_len without middle truncation
    probe_toks = len(processor(text=[make_filler_tokens(200)], padding=False)["input_ids"][0])
    filler_density = max(0.5, float(probe_toks) / 200.0)
    calibrated_long_req = max(256, int((int(long_tokens) - 180) / filler_density))

    placements = ("short_control", "start", "middle", "end")
    out: dict[str, Any] = {}
    short_probs: dict[str, Mapping[str, float]] = {}

    for pl in placements:
        toks = min(256, calibrated_long_req) if pl == "short_control" else calibrated_long_req
        state = make_needle_state(toks, pl)
        items = [
            {
                "state": state,
                "question": qspec["instructions"],
                "options": _opts_for(qspec),
                "kind": qspec["type"],
            }
            for qspec in qs.values()
        ]
        max_cap = max(512, int(long_tokens))
        actual_toks = int(prepare_eg2_decision_batch(processor, items[:1], max_seq_len=max_cap)["model_inputs"]["input_ids"].shape[1])
        # Run 1 question at a time so 32K peak memory stays minimal
        t0 = time.perf_counter()
        probs_list = predict_eg2_probs(
            model,
            processor,
            items,
            device=device,
            batch_size=1,
            max_seq_len=max_cap,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_q: dict[str, Any] = {}
        hits = 0
        tvs: list[float] = []
        for qid, pm in zip(qs.keys(), probs_list):
            if pl == "short_control":
                short_probs[qid] = pm
            pred = top_choice(pm)
            exp = expected[qid]
            ok = pred == exp
            hits += int(ok)
            tv = total_variation(short_probs[qid], pm) if qid in short_probs else 0.0
            tvs.append(tv)
            per_q[qid] = {
                "expected": exp,
                "predicted": pred,
                "correct": bool(ok),
                "p_gold": round(float(pm.get(exp, 0.0)), 4),
                "tv_vs_short": round(tv, 4),
            }
        out[pl] = {
            "actual_tokens": actual_toks,
            "acc": round(hits / len(qs), 4),
            "mean_tv_vs_short": round(sum(tvs) / max(1, len(tvs)), 4),
            "elapsed_ms_4q": round(elapsed_ms, 2),
            "results": per_q,
        }
    return out


@torch.inference_mode()
def eval_eg2_latency_ms(
    model: HerbEmbeddingGemma2,
    processor: Any,
    *,
    device: torch.device,
    seq_lengths: Sequence[int] = (256, 2048, 8192),
    reps: int = 5,
) -> dict[str, Any]:
    """Measure true decision latency (ms) and peak VRAM across sequence lengths & modalities."""
    model.eval()
    img = Image.new("RGB", (384, 384), (160, 50, 40))
    aud = np.sin(2.0 * math.pi * 440.0 * np.arange(16000 * 2) / 16000.0).astype(np.float32)

    specs: list[tuple[str, int, Any, Any]] = []
    for sl in seq_lengths:
        specs.append((f"text_{sl}", int(sl), None, None))
        if int(sl) >= 512:
            specs.append((f"img1_{sl}", int(sl), img, None))
            specs.append((f"aud1_{sl}", int(sl), None, aud))

    out: dict[str, Any] = {}
    for label, sl, im, au in specs:
        base_item: dict[str, Any] = {
            "state": "Routine audit telemetry " * max(8, sl // 4),
            "question": "Select operational lane.",
            "options": {"a": "Primary", "b": "Secondary", "c": "Hold", "d": "Archive"},
            "kind": "choice",
        }
        if im is not None:
            base_item["images"] = [im]
        if au is not None:
            base_item["audio"] = au
        batch = prepare_eg2_decision_batch(processor, [base_item], max_seq_len=sl)
        dev_in = move_model_inputs(batch["model_inputs"], device)
        qt = batch["q_types"].to(device=device)

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        with _autocast_ctx(device):
            _ = model(
                mode="decisions",
                model_inputs=dev_in,
                question_spans=batch["question_spans"],
                option_spans=batch["option_spans"],
                q_types=qt,
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        times: list[float] = []
        for _ in range(max(1, int(reps))):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ts = time.perf_counter()
            with _autocast_ctx(device):
                _ = model(
                    mode="decisions",
                    model_inputs=dev_in,
                    question_spans=batch["question_spans"],
                    option_spans=batch["option_spans"],
                    q_types=qt,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - ts) * 1000.0)
        peak_mb = (torch.cuda.max_memory_allocated(device) / (1024.0**2)) if device.type == "cuda" else 0.0
        out[label] = {
            "actual_tokens": int(dev_in["input_ids"].shape[1]),
            "median_ms": round(float(statistics.median(times)), 2),
            "min_ms": round(float(min(times)), 2),
            "peak_vram_mb": round(peak_mb, 1),
        }
    return out


__all__ = [
    "eval_eg2_audio_sealed",
    "eval_eg2_box_sealed",
    "eval_eg2_invariance_gate",
    "eval_eg2_latency_ms",
    "eval_eg2_needle_32k",
    "eval_eg2_vision_real_blank_swapped",
    "predict_eg2_probs",
]
