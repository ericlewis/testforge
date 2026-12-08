#!/usr/bin/env python3
"""Cross-runtime Python vs Rust EG2 raw-media preprocessing and logit/box parity verifier.

Compares `HerbEmbeddingGemma2` + `EmbeddingGemma2Processor` (Python) against
`Eg2OmniRuntime` (`deploy/herb_serve_rs/examples/eg2_raw_media_parity.rs`, Rust)
across three raw-media modes from the same pinned bundle & raw files:
  1. `rgb_only`: raw RGB image -> `choice` + `noul` decisions and `box` localization
  2. `pcm_only`: raw 16 kHz mono PCM WAV -> `choice` + `noul` decisions
  3. `rgb_and_pcm`: joint raw RGB image + 16 kHz mono PCM WAV -> `choice` + `noul` decisions

Verification is two-stage:
  - Stage A (Pre-forward): model-facing preprocessed pixel patches, positions, decoded PCM,
    mel spectrograms, valid frames, rendered `token_ids`, media content spans, and Q/O spans.
  - Stage B (Inference outputs): uncalibrated `raw_logits`, modality-calibrated `cal_logits`,
    probabilities, `noul` `p_true`, argmax key, plus `box_tlbr`, `conf_logit`, and `confidence`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from testforge.core.types import KIND_TO_TYPE_ID  # noqa: E402
from testforge.eval.di_herb_eg2_engine import resolve_eg2_processor  # noqa: E402
from testforge.modeling.herb_embeddinggemma2 import (  # noqa: E402
    DEFAULT_EG2_MODEL_ID,
    HerbEmbeddingGemma2,
    HerbEmbeddingGemma2Config,
    apply_eg2_modality_type_calibrator,
    extract_image_grid_shapes,
    find_image_content_spans,
    infer_eg2_item_modality,
    move_model_inputs,
    ordered_option_pairs,
    prepare_eg2_box_input,
    prepare_eg2_decision_batch,
    resolve_eg2_modality_calibrator,
)


DEFAULT_OPTIONS = {
    "A": "0.81",
    "B": "1.11",
    "C": "0.91",
    "D": "1.51",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_audio_f32_16k(path: Path) -> tuple[np.ndarray, int]:
    try:
        import soundfile as sf  # type: ignore

        wav, sr = sf.read(str(path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        return np.asarray(wav, dtype=np.float32), int(sr)
    except ImportError:
        with wave.open(str(path), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width {sw} in {path}")
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch).mean(axis=1)
        return np.asarray(arr, dtype=np.float32), int(sr)


def array_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    a_f = np.asarray(a, dtype=np.float64)
    b_f = np.asarray(b, dtype=np.float64)
    shape_match = tuple(a_f.shape) == tuple(b_f.shape)
    if not shape_match:
        return {
            "shape_a": list(a_f.shape),
            "shape_b": list(b_f.shape),
            "shape_match": False,
            "max_abs_diff": float("inf"),
            "mean_abs_diff": float("inf"),
            "rmse": float("inf"),
            "cosine_sim": 0.0,
        }
    diff = np.abs(a_f - b_f)
    flat_a = a_f.reshape(-1)
    flat_b = b_f.reshape(-1)
    norm_a = float(np.linalg.norm(flat_a))
    norm_b = float(np.linalg.norm(flat_b))
    cos = float(np.dot(flat_a, flat_b) / (norm_a * norm_b)) if norm_a > 0.0 and norm_b > 0.0 else (1.0 if norm_a == 0.0 and norm_b == 0.0 else 0.0)
    return {
        "shape_a": list(a_f.shape),
        "shape_b": list(b_f.shape),
        "shape_match": True,
        "max_abs_diff": float(diff.max()) if diff.size else 0.0,
        "mean_abs_diff": float(diff.mean()) if diff.size else 0.0,
        "rmse": float(np.sqrt(np.mean((a_f - b_f) ** 2))) if diff.size else 0.0,
        "cosine_sim": cos,
    }


def load_python_bundle(
    model_dir: Path,
    *,
    config_override: Path | None,
    processor_path: str | None,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[HerbEmbeddingGemma2, Any, HerbEmbeddingGemma2Config, dict[str, str]]:
    from transformers import AutoModel

    cfg_path = config_override if config_override is not None else (model_dir / "herb_eg2_config.json")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config JSON: {cfg_path}")
    cfg = HerbEmbeddingGemma2Config.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))

    bb_dir = model_dir / "backbone"
    bb_src = str(bb_dir) if (bb_dir / "config.json").is_file() else cfg.backbone_name_or_path
    proc = resolve_eg2_processor(
        str(model_dir),
        processor_path=processor_path,
        backbone_model_id=cfg.backbone_name_or_path or DEFAULT_EG2_MODEL_ID,
    )
    backbone = AutoModel.from_pretrained(bb_src, dtype=dtype, local_files_only=Path(bb_src).is_dir()).to(device)
    model = HerbEmbeddingGemma2(backbone, cfg).to(device)
    model.head.float()
    if model.box_head is not None:
        model.box_head.float()
    if model.span_head is not None:
        model.span_head.float()

    heads_path = model_dir / "herb_eg2_heads.safetensors"
    if not heads_path.is_file():
        raise FileNotFoundError(f"Missing heads weights: {heads_path}")
    sd = load_file(str(heads_path), device="cpu")
    head_sd = {k[len("head.") :]: v for k, v in sd.items() if k.startswith("head.")}
    if head_sd:
        model.head.load_state_dict(head_sd, strict=True)
    box_sd = {k[len("box_head.") :]: v for k, v in sd.items() if k.startswith("box_head.")}
    if box_sd and model.box_head is not None:
        model.box_head.load_state_dict(box_sd, strict=True)
    span_sd = {k[len("span_head.") :]: v for k, v in sd.items() if k.startswith("span_head.")}
    if span_sd and model.span_head is not None:
        model.span_head.load_state_dict(span_sd, strict=True)
    if "logit_scale" in sd:
        with torch.no_grad():
            model.logit_scale.copy_(sd["logit_scale"].to(device=model.logit_scale.device, dtype=model.logit_scale.dtype))

    model.eval()

    checksums = {
        "herb_eg2_config_sha256": sha256_file(cfg_path),
        "herb_eg2_heads_sha256": sha256_file(heads_path),
        "backbone_config_sha256": sha256_file(bb_dir / "config.json"),
    }
    bb_st = bb_dir / "model.safetensors"
    if bb_st.is_file():
        checksums["backbone_model_sha256"] = sha256_file(bb_st)
    return model, proc, cfg, checksums


def find_spans_1d(ids: Sequence[int], start_id: int, end_id: int) -> list[list[int]]:
    spans: list[list[int]] = []
    i = 0
    while i < len(ids):
        if ids[i] == start_id:
            s = i + 1
            e = s
            while e < len(ids) and ids[e] != end_id:
                e += 1
            if e < len(ids):
                spans.append([s, e])
                i = e + 1
                continue
        i += 1
    return spans


def extract_python_decision(
    model: HerbEmbeddingGemma2,
    processor: Any,
    cfg: HerbEmbeddingGemma2Config,
    *,
    item: dict[str, Any],
    device: torch.device,
    run_forward: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, np.ndarray]]:
    batch = prepare_eg2_decision_batch(processor, [item], max_seq_len=32768)
    mi = batch["model_inputs"]
    ids_list = [int(x) for x in mi["input_ids"][0].tolist()]

    boi_id = int(getattr(model.backbone.config, "boi_token_id", 255999))
    eoi_id = int(getattr(model.backbone.config, "eoi_token_id", 258882))
    boa_id = int(getattr(model.backbone.config, "boa_token_id", 256000))
    eoa_id = int(getattr(model.backbone.config, "eoa_token_id", 258883))

    arrays: dict[str, np.ndarray] = {}
    if "pixel_values" in mi and "image_position_ids" in mi:
        pv = mi["pixel_values"][0].detach().cpu().numpy().astype(np.float32)
        pos = mi["image_position_ids"][0].detach().cpu().numpy().astype(np.int64)
        valid_mask = (pos[:, 0] >= 0) & (pos[:, 1] >= 0)
        arrays["image_patches"] = pv[valid_mask]
        arrays["image_position_ids"] = pos[valid_mask]
    if "input_features" in mi:
        feat = mi["input_features"][0].detach().cpu().numpy().astype(np.float32)
        arrays["audio_mel_features"] = feat
        mask = mi.get("input_features_mask")
        valid_frames = int(mask[0].sum().item()) if mask is not None else int(feat.shape[0])
        arrays["audio_valid_frames"] = np.array([valid_frames], dtype=np.int64)

    prompt_info = {
        "kind": str(item["kind"]),
        "opt_keys": list(batch["opt_keys"][0]),
        "input_ids": ids_list,
        "q_span": list(batch["question_spans"][0]),
        "o_spans": [list(s) for s in batch["option_spans"][0]],
        "image_content_spans": find_spans_1d(ids_list, boi_id, eoi_id),
        "audio_content_spans": find_spans_1d(ids_list, boa_id, eoa_id),
    }

    if not run_forward:
        return prompt_info, None, arrays

    dev_in = move_model_inputs(mi, device)
    q_types = batch["q_types"].to(device=device)
    with torch.no_grad():
        out = model(
            mode="decisions",
            model_inputs=dev_in,
            question_spans=batch["question_spans"],
            option_spans=batch["option_spans"],
            q_types=q_types,
        )
    raw_logits_t = out["logits"].detach().float().cpu()
    opt_mask = out["opt_mask"].detach().cpu()
    modality = infer_eg2_item_modality(item)
    cal_logits_t = apply_eg2_modality_type_calibrator(
        raw_logits_t.clone(),
        batch["q_types"],
        opt_mask,
        cfg,
        [modality],
    )
    keys = list(batch["opt_keys"][0])
    k_cnt = len(keys)
    raw_logits = raw_logits_t[0, :k_cnt].tolist()
    cal_logits = cal_logits_t[0, :k_cnt].tolist()
    raw_probs = torch.softmax(raw_logits_t[0, :k_cnt], dim=-1).tolist()
    cal_probs = torch.softmax(cal_logits_t[0, :k_cnt], dim=-1).tolist()
    best_idx = int(np.argmax(cal_probs))
    pred_key = str(keys[best_idx])

    p_true_raw = None
    p_true_cal = None
    if str(item["kind"]).lower() == "noul":
        for idx, k in enumerate(keys):
            if str(k).lower() == "true":
                p_true_raw = float(raw_probs[idx])
                p_true_cal = float(cal_probs[idx])
                break

    eff_a, eff_b = resolve_eg2_modality_calibrator(cfg, modality)
    dec_info = {
        "kind": str(item["kind"]),
        "modality": modality,
        "effective_cal_a": eff_a,
        "effective_cal_b": eff_b,
        "opt_keys": keys,
        "raw_logits": raw_logits,
        "cal_logits": cal_logits,
        "raw_probs": raw_probs,
        "cal_probs": cal_probs,
        "predicted_key": pred_key,
        "p_true_raw": p_true_raw,
        "p_true_cal": p_true_cal,
    }
    return prompt_info, dec_info, arrays


def extract_python_box(
    model: HerbEmbeddingGemma2,
    processor: Any,
    *,
    pil_image: Image.Image,
    state: Any,
    box_question: str,
    device: torch.device,
    run_forward: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    box_in = prepare_eg2_box_input(
        processor,
        scene_image=pil_image,
        instructions=box_question,
        state=state,
    )
    mi = box_in["model_inputs"]
    ids_list = [int(x) for x in mi["input_ids"][0].tolist()]
    boi_id = int(getattr(model.backbone.config, "boi_token_id", 255999))
    eoi_id = int(getattr(model.backbone.config, "eoi_token_id", 258882))
    prompt_info = {
        "kind": "box",
        "opt_keys": [],
        "input_ids": ids_list,
        "q_span": list(box_in["question_span"]),
        "o_spans": [],
        "image_content_spans": find_spans_1d(ids_list, boi_id, eoi_id),
        "audio_content_spans": [],
    }
    if not run_forward:
        return prompt_info, None

    dev_in = move_model_inputs(mi, device)
    with torch.no_grad():
        pred = model(
            mode="box",
            model_inputs=dev_in,
            scene_image_idx=box_in["scene_image_idx"],
            ref_image_indices=box_in["ref_image_indices"],
            question_span=box_in["question_span"],
        )
    box_tlbr = [float(x) for x in pred["box"].detach().cpu().tolist()]
    conf_logit = float(pred["conf_logit"].detach().cpu().item())
    confidence = float(pred["confidence"].detach().cpu().item())
    return prompt_info, {
        "box_tlbr": box_tlbr,
        "conf_logit": conf_logit,
        "confidence": confidence,
        "input_tokens": len(ids_list),
    }


def compare_prompt(py_p: dict[str, Any], rs_p: dict[str, Any]) -> dict[str, Any]:
    py_ids = py_p["input_ids"]
    rs_ids = rs_p["input_ids"]
    first_mismatch = None
    for idx, (a, b) in enumerate(zip(py_ids, rs_ids)):
        if a != b:
            first_mismatch = {"index": idx, "py_id": a, "rs_id": b}
            break
    if first_mismatch is None and len(py_ids) != len(rs_ids):
        first_mismatch = {"index": min(len(py_ids), len(rs_ids)), "py_len": len(py_ids), "rs_len": len(rs_ids)}
    return {
        "input_ids_exact": py_ids == rs_ids,
        "py_len": len(py_ids),
        "rs_len": len(rs_ids),
        "first_id_mismatch": first_mismatch,
        "q_span_exact": list(py_p["q_span"]) == list(rs_p["q_span"]),
        "py_q_span": py_p["q_span"],
        "rs_q_span": rs_p["q_span"],
        "o_spans_exact": [list(x) for x in py_p["o_spans"]] == [list(x) for x in rs_p["o_spans"]],
        "py_o_spans": py_p["o_spans"],
        "rs_o_spans": rs_p["o_spans"],
        "opt_keys_exact": list(py_p["opt_keys"]) == list(rs_p["opt_keys"]),
        "image_spans_exact": py_p["image_content_spans"] == rs_p["image_content_spans"],
        "audio_spans_exact": py_p["audio_content_spans"] == rs_p["audio_content_spans"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--config-override", type=Path, default=None)
    ap.add_argument("--processor-path", type=str, default=None)
    ap.add_argument("--tokenizer-path", type=Path, default=None)
    ap.add_argument("--rust-bin", type=Path, default=None)
    ap.add_argument("--cargo-manifest", type=Path, default=REPO_ROOT / "deploy/herb_serve_rs/Cargo.toml")
    ap.add_argument("--build-rust", action="store_true")
    ap.add_argument("--image-path", type=Path, required=True)
    ap.add_argument("--audio-path", type=Path, required=True)
    ap.add_argument("--state", type=str, default="Analyze the chart in the image.")
    ap.add_argument("--question", type=str, default="What is the sum of the least and highest value in the graph?")
    ap.add_argument("--options-json", type=str, default=json.dumps(DEFAULT_OPTIONS))
    ap.add_argument("--noul-question", type=str, default="Is the highest value shown in the chart above 1.0?")
    ap.add_argument("--noul-true", type=str, default="Yes, the statement is true.")
    ap.add_argument("--noul-false", type=str, default="No, the statement is false.")
    ap.add_argument("--box-question", type=str, default="Locate the main plotted chart bars.")
    ap.add_argument("--dtype", choices=("f32", "bf16"), default="f32")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--stage-a-only", action="store_true")
    ap.add_argument("--artifacts-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    args = ap.parse_args()

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)

    tok_path = args.tokenizer_path
    if tok_path is None:
        if args.processor_path and (Path(args.processor_path) / "tokenizer.json").is_file():
            tok_path = Path(args.processor_path) / "tokenizer.json"
        elif (args.model_dir / "tokenizer.json").is_file():
            tok_path = args.model_dir / "tokenizer.json"
        else:
            tok_path = args.model_dir / "backbone" / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"Missing tokenizer.json at {tok_path}")

    rust_bin = args.rust_bin
    if rust_bin is None or args.build_rust:
        cmd = [
            "cargo",
            "build",
            "--manifest-path",
            str(args.cargo_manifest),
            "--example",
            "eg2_raw_media_parity",
        ]
        subprocess.run(cmd, check=True)
        if rust_bin is None:
            rust_bin = args.cargo_manifest.parent / "target" / "debug" / "examples" / "eg2_raw_media_parity"
    if not rust_bin.is_file():
        raise FileNotFoundError(f"Missing Rust binary at {rust_bin}")

    torch_dtype = torch.float32 if args.dtype == "f32" else torch.bfloat16
    device = torch.device(args.device)
    tf32_disabled = False
    if args.dtype == "f32" and device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        tf32_disabled = True

    model, processor, cfg, checksums = load_python_bundle(
        args.model_dir,
        config_override=args.config_override,
        processor_path=args.processor_path,
        dtype=torch_dtype,
        device=device,
    )

    pil_img = Image.open(args.image_path).convert("RGB")
    wav_16k, wav_sr = load_audio_f32_16k(args.audio_path)
    if wav_sr != 16000:
        raise ValueError(f"Expected 16 kHz fixture audio, got {wav_sr} Hz from {args.audio_path}")

    options_dict = json.loads(args.options_json)
    modes_spec = [
        {
            "name": "rgb_only",
            "rust_mode": "image_only",
            "task": "both",
            "use_img": True,
            "use_aud": False,
        },
        {
            "name": "pcm_only",
            "rust_mode": "audio_only",
            "task": "decisions",
            "use_img": False,
            "use_aud": True,
        },
        {
            "name": "rgb_and_pcm",
            "rust_mode": "image_and_audio",
            "task": "decisions",
            "use_img": True,
            "use_aud": True,
        },
    ]

    # Thresholds
    tol_patch_max = 1e-4
    tol_mel_max = 1e-4
    tol_audio_max = 1e-5
    tol_logit = 1e-3 if args.dtype == "f32" else 2.5e-2
    tol_prob = 1e-4 if args.dtype == "f32" else 1e-2
    tol_box = 1e-4 if args.dtype == "f32" else 5e-3
    tol_conf_logit = 1e-3 if args.dtype == "f32" else 2.5e-2
    tol_conf = 1e-4 if args.dtype == "f32" else 5e-3

    mode_results: dict[str, Any] = {}
    all_stage_a_pass = True
    all_stage_b_pass = True

    for spec in modes_spec:
        mname = spec["name"]
        rs_json = args.artifacts_dir / f"rust_{mname}.json"
        rs_st = args.artifacts_dir / f"rust_{mname}.safetensors"

        cmd = [
            str(rust_bin),
            "--model-dir",
            str(args.model_dir),
            "--tokenizer-path",
            str(tok_path),
            "--mode",
            spec["rust_mode"],
            "--task",
            spec["task"],
            "--kind",
            "both",
            "--orders",
            "1",
            "--state",
            args.state,
            "--question",
            args.question,
            "--options-json",
            args.options_json,
            "--noul-question",
            args.noul_question,
            "--noul-true",
            args.noul_true,
            "--noul-false",
            args.noul_false,
            "--box-question",
            args.box_question,
            "--dtype",
            args.dtype,
            "--device",
            args.device,
            "--out-json",
            str(rs_json),
            "--out-safetensors",
            str(rs_st),
        ]
        if args.config_override is not None:
            cmd.extend(["--config-override", str(args.config_override)])
        if spec["use_img"]:
            cmd.extend(["--image-path", str(args.image_path)])
        if spec["use_aud"]:
            cmd.extend(["--audio-path", str(args.audio_path)])
        if args.stage_a_only:
            cmd.append("--skip-forward")

        subprocess.run(cmd, check=True)
        rs_rep = json.loads(rs_json.read_text(encoding="utf-8"))
        rs_tensors = {k: v.detach().cpu().numpy() for k, v in load_file(str(rs_st)).items()}

        run_fwd = not args.stage_a_only

        # Python choice item
        choice_item: dict[str, Any] = {
            "state": args.state,
            "question": args.question,
            "options": options_dict,
            "kind": "choice",
            "images": [pil_img] if spec["use_img"] else None,
            "audio": wav_16k if spec["use_aud"] else None,
        }
        py_choice_p, py_choice_b, py_arrays = extract_python_decision(
            model, processor, cfg, item=choice_item, device=device, run_forward=run_fwd
        )

        # Python noul item
        noul_item: dict[str, Any] = {
            "state": args.state,
            "question": args.noul_question,
            "options": {"false": args.noul_false, "true": args.noul_true},
            "kind": "noul",
            "images": [pil_img] if spec["use_img"] else None,
            "audio": wav_16k if spec["use_aud"] else None,
        }
        py_noul_p, py_noul_b, _ = extract_python_decision(
            model, processor, cfg, item=noul_item, device=device, run_forward=run_fwd
        )

        # Stage A comparisons
        stage_a_cmp: dict[str, Any] = {"prompts": {}}
        mode_stage_a_ok = True

        if spec["use_img"]:
            patch_cmp = array_metrics(py_arrays["image_patches"], rs_tensors["image_patches"])
            pos_cmp = array_metrics(py_arrays["image_position_ids"], rs_tensors["image_position_ids"])
            pos_exact = bool(pos_cmp["shape_match"] and pos_cmp["max_abs_diff"] == 0.0)
            rs_meta = rs_rep["stage_a"]["image"]
            grid_match = (
                int(py_arrays["image_patches"].shape[0]) == int(rs_meta["num_patches"])
                and int(pil_img.width) == int(rs_meta["orig_w"])
                and int(pil_img.height) == int(rs_meta["orig_h"])
            )
            img_ok = bool(patch_cmp["shape_match"] and patch_cmp["max_abs_diff"] <= tol_patch_max and pos_exact and grid_match)
            stage_a_cmp["image"] = {
                "patches": patch_cmp,
                "position_ids_exact": pos_exact,
                "rust_meta": rs_meta,
                "grid_match": grid_match,
                "pass": img_ok,
            }
            mode_stage_a_ok = mode_stage_a_ok and img_ok

        if spec["use_aud"]:
            wav_cmp = array_metrics(wav_16k, rs_tensors["audio_samples_16k"])
            mel_cmp = array_metrics(py_arrays["audio_mel_features"], rs_tensors["audio_mel_features"])
            py_vf = int(py_arrays["audio_valid_frames"][0])
            rs_vf = int(rs_tensors["audio_valid_frames"][0])
            aud_ok = bool(
                wav_cmp["shape_match"]
                and wav_cmp["max_abs_diff"] <= tol_audio_max
                and mel_cmp["shape_match"]
                and mel_cmp["max_abs_diff"] <= tol_mel_max
                and py_vf == rs_vf
            )
            stage_a_cmp["audio"] = {
                "samples_16k": wav_cmp,
                "mel_features": mel_cmp,
                "py_valid_frames": py_vf,
                "rs_valid_frames": rs_vf,
                "valid_frames_exact": py_vf == rs_vf,
                "pass": aud_ok,
            }
            mode_stage_a_ok = mode_stage_a_ok and aud_ok

        rs_prompts = rs_rep["stage_a"]["prompts"]
        for pkey, py_p in (("choice", py_choice_p), ("noul", py_noul_p)):
            pcmp = compare_prompt(py_p, rs_prompts[pkey])
            pok = bool(
                pcmp["input_ids_exact"]
                and pcmp["q_span_exact"]
                and pcmp["o_spans_exact"]
                and pcmp["opt_keys_exact"]
                and pcmp["image_spans_exact"]
                and pcmp["audio_spans_exact"]
            )
            pcmp["pass"] = pok
            stage_a_cmp["prompts"][pkey] = pcmp
            mode_stage_a_ok = mode_stage_a_ok and pok

        if spec["task"] in ("box", "both"):
            py_box_p, py_box_b = extract_python_box(
                model,
                processor,
                pil_image=pil_img,
                state=args.state,
                box_question=args.box_question,
                device=device,
                run_forward=run_fwd,
            )
            bcmp = compare_prompt(py_box_p, rs_prompts["box"])
            bok = bool(
                bcmp["input_ids_exact"]
                and bcmp["q_span_exact"]
                and bcmp["image_spans_exact"]
            )
            bcmp["pass"] = bok
            stage_a_cmp["prompts"]["box"] = bcmp
            mode_stage_a_ok = mode_stage_a_ok and bok
        else:
            py_box_b = None

        all_stage_a_pass = all_stage_a_pass and mode_stage_a_ok

        # Stage B comparisons
        stage_b_cmp: dict[str, Any] | None = None
        mode_stage_b_ok = True
        if run_fwd:
            rs_b = rs_rep["stage_b"]
            dec_cmp: dict[str, Any] = {}
            for dkey, py_d in (("choice", py_choice_b), ("noul", py_noul_b)):
                assert py_d is not None
                rs_d = rs_b["decisions"][dkey]
                raw_l_cmp = array_metrics(np.array(py_d["raw_logits"]), np.array(rs_d["raw_logits"]))
                cal_l_cmp = array_metrics(np.array(py_d["cal_logits"]), np.array(rs_d["cal_logits"]))
                raw_p_cmp = array_metrics(np.array(py_d["raw_probs"]), np.array(rs_d["raw_probs"]))
                cal_p_cmp = array_metrics(np.array(py_d["cal_probs"]), np.array(rs_d["cal_probs"]))
                pred_match = py_d["predicted_key"] == rs_d["predicted_key"]
                dok = bool(
                    raw_l_cmp["max_abs_diff"] <= tol_logit
                    and cal_l_cmp["max_abs_diff"] <= tol_logit
                    and cal_p_cmp["max_abs_diff"] <= tol_prob
                    and pred_match
                )
                entry = {
                    "py_raw_logits": py_d["raw_logits"],
                    "rs_raw_logits": rs_d["raw_logits"],
                    "raw_logits": raw_l_cmp,
                    "py_cal_logits": py_d["cal_logits"],
                    "rs_cal_logits": rs_d["cal_logits"],
                    "cal_logits": cal_l_cmp,
                    "py_cal_probs": py_d["cal_probs"],
                    "rs_cal_probs": rs_d["cal_probs"],
                    "raw_probs": raw_p_cmp,
                    "cal_probs": cal_p_cmp,
                    "py_predicted_key": py_d["predicted_key"],
                    "rs_predicted_key": rs_d["predicted_key"],
                    "predicted_key_match": pred_match,
                    "pass": dok,
                }
                if dkey == "noul":
                    pt_raw_diff = abs(float(py_d["p_true_raw"]) - float(rs_d["p_true_raw"]))
                    pt_cal_diff = abs(float(py_d["p_true_cal"]) - float(rs_d["p_true_cal"]))
                    entry["py_p_true_cal"] = py_d["p_true_cal"]
                    entry["rs_p_true_cal"] = rs_d["p_true_cal"]
                    entry["p_true_raw_abs_diff"] = pt_raw_diff
                    entry["p_true_cal_abs_diff"] = pt_cal_diff
                    dok = dok and (pt_cal_diff <= tol_prob)
                    entry["pass"] = dok
                dec_cmp[dkey] = entry
                mode_stage_b_ok = mode_stage_b_ok and dok

            box_cmp: dict[str, Any] | None = None
            if py_box_b is not None and rs_b.get("box_pred") is not None:
                rs_box = rs_b["box_pred"]
                tlbr_cmp = array_metrics(np.array(py_box_b["box_tlbr"]), np.array(rs_box["box_tlbr"]))
                cl_diff = abs(float(py_box_b["conf_logit"]) - float(rs_box["conf_logit"]))
                cf_diff = abs(float(py_box_b["confidence"]) - float(rs_box["confidence"]))
                tok_match = int(py_box_b["input_tokens"]) == int(rs_box["input_tokens"])
                bok = bool(
                    tlbr_cmp["max_abs_diff"] <= tol_box
                    and cl_diff <= tol_conf_logit
                    and cf_diff <= tol_conf
                    and tok_match
                )
                box_cmp = {
                    "py_box_tlbr": py_box_b["box_tlbr"],
                    "rs_box_tlbr": rs_box["box_tlbr"],
                    "box_tlbr": tlbr_cmp,
                    "py_conf_logit": py_box_b["conf_logit"],
                    "rs_conf_logit": rs_box["conf_logit"],
                    "conf_logit_abs_diff": cl_diff,
                    "py_confidence": py_box_b["confidence"],
                    "rs_confidence": rs_box["confidence"],
                    "confidence_abs_diff": cf_diff,
                    "input_tokens_exact": tok_match,
                    "pass": bok,
                }
                mode_stage_b_ok = mode_stage_b_ok and bok

            all_stage_b_pass = all_stage_b_pass and mode_stage_b_ok
            stage_b_cmp = {
                "decisions": dec_cmp,
                "box": box_cmp,
                "effective_calibrator": {
                    "py": [py_choice_b["effective_cal_a"], py_choice_b["effective_cal_b"]],
                    "rs": [rs_rep["config_summary"]["effective_cal_a"], rs_rep["config_summary"]["effective_cal_b"]],
                },
                "pass": mode_stage_b_ok,
            }

        mode_results[mname] = {
            "stage_a": {**stage_a_cmp, "pass": mode_stage_a_ok},
            "stage_b": stage_b_cmp,
            "status": "VERIFIED" if (mode_stage_a_ok and (not run_fwd or mode_stage_b_ok)) else "UNVERIFIED",
        }

    import PIL  # noqa: WPS433
    import safetensors  # noqa: WPS433
    import transformers  # noqa: WPS433

    def _json_safe(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return {"ndarray_shape": list(obj.shape), "dtype": str(obj.dtype)} if obj.size > 32 else obj.tolist()
        if isinstance(obj, Mapping):
            return {str(k): _json_safe(v) for k, v in obj.items() if str(k) != "mel_filters"}
        if isinstance(obj, (list, tuple)):
            return [_json_safe(x) for x in obj]
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        if isinstance(obj, Path):
            return str(obj)
        return obj

    proc_meta: dict[str, Any] = {}
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "to_dict"):
        proc_meta["image_processor"] = _json_safe(processor.image_processor.to_dict())
    if hasattr(processor, "feature_extractor") and hasattr(processor.feature_extractor, "to_dict"):
        proc_meta["feature_extractor"] = _json_safe(processor.feature_extractor.to_dict())

    overall_ok = all_stage_a_pass and (args.stage_a_only or all_stage_b_pass)
    report = {
        "status": "VERIFIED" if overall_ok else "UNVERIFIED",
        "dtype": args.dtype,
        "device": args.device,
        "stage_a_only": bool(args.stage_a_only),
        "torch_tf32_disabled": tf32_disabled,
        "fixtures": {
            "image_path": str(args.image_path),
            "image_sha256": sha256_file(args.image_path),
            "image_size": [pil_img.width, pil_img.height],
            "audio_path": str(args.audio_path),
            "audio_sha256": sha256_file(args.audio_path),
            "audio_sample_rate": wav_sr,
            "audio_num_samples": int(wav_16k.shape[0]),
        },
        "bundle": {
            "model_dir": str(args.model_dir),
            "config_override": str(args.config_override) if args.config_override else None,
            "processor_path": args.processor_path,
            "tokenizer_path": str(tok_path),
            "tokenizer_sha256": sha256_file(tok_path),
            **checksums,
        },
        "processor_config": proc_meta,
        "tolerances": {
            "image_patches_max_abs": tol_patch_max,
            "audio_samples_max_abs": tol_audio_max,
            "audio_mel_max_abs": tol_mel_max,
            "logits_max_abs": tol_logit,
            "probs_max_abs": tol_prob,
            "box_tlbr_max_abs": tol_box,
            "conf_logit_abs": tol_conf_logit,
            "confidence_abs": tol_conf,
        },
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "safetensors": safetensors.__version__,
            "pillow": PIL.__version__,
            "numpy": np.__version__,
        },
        "modes": mode_results,
    }

    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Write Markdown summary
    lines = [
        f"# EG2 Cross-Runtime Raw-Media Parity Report (`{report['status']}`)",
        "",
        f"- **DType / Device:** `{args.dtype}` / `{args.device}`",
        f"- **Bundle:** `{args.model_dir}` (config override: `{args.config_override}`)",
        f"- **RGB Fixture:** `{args.image_path}` (`{pil_img.width}x{pil_img.height}`, sha256 `{report['fixtures']['image_sha256'][:16]}...`)",
        f"- **PCM Fixture:** `{args.audio_path}` (`{wav_sr} Hz`, `{int(wav_16k.shape[0])}` samples, sha256 `{report['fixtures']['audio_sha256'][:16]}...`)",
        "",
        "| Mode | Status | Stage A Image max_abs | Stage A Mel max_abs | Prompts exact | Stage B Choice cal_prob max_abs | Stage B Noul p_true diff | Stage B Box tlbr max_abs |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for mname, mres in mode_results.items():
        sa = mres["stage_a"]
        sb = mres["stage_b"] or {}
        img_d = f"{sa['image']['patches']['max_abs_diff']:.3e}" if "image" in sa else "n/a"
        mel_d = f"{sa['audio']['mel_features']['max_abs_diff']:.3e}" if "audio" in sa else "n/a"
        p_ok = all(v["pass"] for v in sa["prompts"].values()) if sa["prompts"] else sa["pass"]
        decs = sb.get("decisions", {})
        ch_d = f"{decs['choice']['cal_probs']['max_abs_diff']:.3e}" if "choice" in decs else "n/a"
        no_d = f"{decs['noul']['p_true_cal_abs_diff']:.3e}" if "noul" in decs else "n/a"
        bx_d = f"{sb['box']['box_tlbr']['max_abs_diff']:.3e}" if sb.get("box") else "n/a"
        lines.append(f"| `{mname}` | `{mres['status']}` | {img_d} | {mel_d} | `{p_ok}` | {ch_d} | {no_d} | {bx_d} |")

    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "modes": {k: v["status"] for k, v in mode_results.items()}}, indent=2))
    return 0 if overall_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
