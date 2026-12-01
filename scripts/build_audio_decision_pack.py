#!/usr/bin/env python3
"""Build strictly disjoint `audio_decision_v1` (train) & `audio_decision_sealed_v1` (eval) packs.

Generates commercial-clean 16kHz mono PCM WAV + optional AV PNG scenes across 4
procedural/DSP families (`acoustic_signal`, `prosody_intent`, `temporal_order`,
`av_congruence`):
  - `choice`, `50/50` paired `noul`, and `score` (`1..5`) tasks
  - Positive `infonce_caption` strings for Stage-0.5 Audio-Text InfoNCE
  - Strict train/eval disjointness (`audio_sha256` overlap == 0)
  - Fail-closed `eval_firewall_v1.json` audit (`verdict == "GO"`, `total_violations == 0`)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import sys
import wave
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from testforge.eval.eval_firewall import (  # noqa: E402
    EvalFirewallIndex,
    audit_training_rows,
)

SAMPLE_RATE = 16000
DEFAULT_FIREWALL_PATH = Path("~/bucket/eval_harness/eval_firewall_v1.json").expanduser()
DEFAULT_TRAIN_OUT = Path("~/bucket/data_packs/audio_decision_v1").expanduser()
DEFAULT_EVAL_OUT = Path("~/bucket/eval_harness/audio_decision_sealed_v1").expanduser()


def _wav_bytes_from_float(samples: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _synth_waveform(
    kind: str,
    freq_hz: float,
    duration_s: float = 1.0,
    amp: float = 0.45,
    rng: random.Random | None = None,
    noise_std: float = 0.0,
) -> np.ndarray:
    t = np.linspace(0.0, duration_s, int(SAMPLE_RATE * duration_s), endpoint=False, dtype=np.float32)
    if kind == "silence":
        sig = np.zeros_like(t)
    elif kind == "sine":
        sig = amp * np.sin(2.0 * np.pi * freq_hz * t)
    elif kind == "square":
        sig = amp * np.sign(np.sin(2.0 * np.pi * freq_hz * t))
    elif kind == "harmonic":
        sig = amp * (0.6 * np.sin(2.0 * np.pi * freq_hz * t) + 0.3 * np.sin(2.0 * np.pi * 2.0 * freq_hz * t) + 0.1 * np.sin(2.0 * np.pi * 3.0 * freq_hz * t))
    elif kind == "rising":
        f_end = freq_hz * 1.9
        phase = 2.0 * np.pi * (freq_hz * t + 0.5 * (f_end - freq_hz) * (t ** 2) / max(1e-3, duration_s))
        sig = amp * np.sin(phase)
    elif kind == "falling":
        f_end = freq_hz * 0.52
        phase = 2.0 * np.pi * (freq_hz * t + 0.5 * (f_end - freq_hz) * (t ** 2) / max(1e-3, duration_s))
        sig = amp * np.sin(phase)
    elif kind == "alarm":
        mod = np.where((np.floor(t * 6.0) % 2) == 0, freq_hz, freq_hz * 1.45)
        phase = 2.0 * np.pi * np.cumsum(mod) / float(SAMPLE_RATE)
        sig = amp * np.sin(phase)
    else:
        sig = amp * np.sin(2.0 * np.pi * freq_hz * t)

    if noise_std > 0.0:
        seed = rng.randint(0, 2**31 - 1) if rng is not None else 0
        np_rng = np.random.default_rng(seed)
        sig = sig + np_rng.normal(0.0, noise_std, size=sig.shape).astype(np.float32)
    return sig.astype(np.float32)


def _synth_bursts(n_bursts: int, freq_hz: float, duration_s: float = 1.2) -> np.ndarray:
    n_tot = int(SAMPLE_RATE * duration_s)
    sig = np.zeros(n_tot, dtype=np.float32)
    slot = n_tot // max(1, n_bursts)
    burst_len = max(160, int(0.45 * slot))
    t = np.linspace(0.0, burst_len / float(SAMPLE_RATE), burst_len, endpoint=False, dtype=np.float32)
    tone = 0.5 * np.sin(2.0 * np.pi * freq_hz * t) * np.hanning(burst_len).astype(np.float32)
    for i in range(n_bursts):
        start = i * slot + max(0, (slot - burst_len) // 2)
        end = min(n_tot, start + burst_len)
        sig[start:end] += tone[: end - start]
    return sig


def _synth_two_event(first_freq: float, second_freq: float, duration_s: float = 1.0) -> np.ndarray:
    n_tot = int(SAMPLE_RATE * duration_s)
    sig = np.zeros(n_tot, dtype=np.float32)
    seg = int(0.32 * SAMPLE_RATE)
    t = np.linspace(0.0, seg / float(SAMPLE_RATE), seg, endpoint=False, dtype=np.float32)
    win = np.hanning(seg).astype(np.float32)
    s1 = int(0.10 * SAMPLE_RATE)
    s2 = int(0.55 * SAMPLE_RATE)
    sig[s1 : s1 + seg] = 0.5 * np.sin(2.0 * np.pi * first_freq * t) * win
    sig[s2 : s2 + seg] = 0.5 * np.sin(2.0 * np.pi * second_freq * t) * win
    return sig


def _render_marker_image(n_markers: int, color_rgb: tuple[int, int, int], bg_rgb: tuple[int, int, int]) -> bytes:
    im = Image.new("RGB", (96, 96), bg_rgb)
    dr = ImageDraw.Draw(im)
    cols = min(4, max(1, n_markers))
    for i in range(n_markers):
        row = i // cols
        col = i % cols
        cx = 16 + col * 20
        cy = 24 + row * 26
        dr.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=color_rgb)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _make_row(
    *,
    row_id: str,
    split: str,
    source: str,
    family: str,
    task_type: str,
    question: str,
    options: Mapping[str, str],
    gold_key: str,
    wav_bytes: bytes,
    img_bytes: bytes | None,
    infonce_caption: str,
    out_dir: Path,
) -> dict[str, Any]:
    wav_rel = f"wavs/{row_id}.wav"
    wav_path = out_dir / wav_rel
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    wav_path.write_bytes(wav_bytes)

    img_rel: str | None = None
    if img_bytes is not None:
        img_rel = f"images/{row_id}.png"
        img_path = out_dir / img_rel
        img_path.parent.mkdir(parents=True, exist_ok=True)
        img_path.write_bytes(img_bytes)

    keys = list(options.keys())
    gold_idx = keys.index(gold_key)
    return {
        "id": row_id,
        "split": split,
        "source": source,
        "family": family,
        "task_type": task_type,
        "question": question,
        "options_json": json.dumps(dict(options), ensure_ascii=False),
        "gold_key": gold_key,
        "gold_idx": int(gold_idx),
        "audio_path": wav_rel,
        "image_path": img_rel,
        "infonce_caption": infonce_caption,
        "license": "synthetic-internal",
        "license_tier": "commercial_clean",
        "audio_sha256": _sha256_bytes(wav_bytes),
    }


def _generate_split_rows(
    *,
    split: str,
    n_per_family: int,
    seed: int,
    out_dir: Path,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    is_eval = split == "sealed_eval"
    freq_offset = 37.0 if is_eval else 0.0
    bg_rgb = (242, 240, 234) if is_eval else (228, 234, 240)

    band_opts = {
        "silence": "Silent or dead microphone with no signal",
        "low_tone": "Low-frequency bass tone below 400 Hz",
        "mid_tone": "Mid-frequency tone between 500 Hz and 1100 Hz",
        "high_tone": "High-frequency treble tone above 1600 Hz",
    }
    band_modes = ["silence", "low_tone", "mid_tone", "high_tone"]
    non_high_modes = ["silence", "low_tone", "mid_tone"]

    def _band_audio(mode: str) -> tuple[bytes, str]:
        if mode == "silence":
            return (
                _wav_bytes_from_float(_synth_waveform("silence", 0.0, noise_std=1e-4 if is_eval else 2e-4, rng=rng)),
                "A silent dead-microphone audio clip with no tonal signal.",
            )
        if mode == "low_tone":
            f = rng.uniform(140.0, 320.0) + freq_offset
            return (
                _wav_bytes_from_float(_synth_waveform("sine", f, rng=rng)),
                f"A low-frequency bass sine tone around {int(f)} Hz.",
            )
        if mode == "mid_tone":
            f = rng.uniform(550.0, 950.0) + freq_offset
            return (
                _wav_bytes_from_float(_synth_waveform("harmonic", f, rng=rng)),
                f"A mid-frequency harmonic tone around {int(f)} Hz.",
            )
        f = rng.uniform(1750.0, 2600.0) + freq_offset
        return (
            _wav_bytes_from_float(_synth_waveform("square", f, rng=rng)),
            f"A high-frequency treble tone around {int(f)} Hz.",
        )

    ac_choice_idx = 0
    ac_noul_idx = 0
    ac_score_idx = 0
    for i in range(n_per_family):
        tt = ["choice", "noul", "noul", "score"][i % 4]
        if tt == "choice":
            mode = band_modes[ac_choice_idx % len(band_modes)]
            ac_choice_idx += 1
            wav, cap = _band_audio(mode)
            rows.append(_make_row(
                row_id=f"{split}_ac_{i:05d}",
                split=split,
                source="audio_acoustic_signal",
                family="acoustic_signal",
                task_type="choice",
                question="Which acoustic frequency band or signal state best describes the audio clip?",
                options=band_opts,
                gold_key=mode,
                wav_bytes=wav,
                img_bytes=None,
                infonce_caption=cap,
                out_dir=out_dir,
            ))
        elif tt == "noul":
            is_high = (ac_noul_idx % 2 == 0)
            mode = "high_tone" if is_high else non_high_modes[(ac_noul_idx // 2) % len(non_high_modes)]
            ac_noul_idx += 1
            wav, cap = _band_audio(mode)
            rows.append(_make_row(
                row_id=f"{split}_ac_{i:05d}",
                split=split,
                source="audio_acoustic_signal",
                family="acoustic_signal",
                task_type="noul",
                question="Does the audio clip contain a high-frequency tone above 1600 Hz?",
                options={"false": "No / False", "true": "Yes / True"},
                gold_key="true" if is_high else "false",
                wav_bytes=wav,
                img_bytes=None,
                infonce_caption=cap,
                out_dir=out_dir,
            ))
        else:
            snr_noise = [0.40, 0.22, 0.08, 0.02, 0.0][ac_score_idx % 5]
            f_s = 660.0 + freq_offset + (ac_score_idx % 7) * 25.0
            wav_s = _wav_bytes_from_float(_synth_waveform("sine", f_s, noise_std=snr_noise, rng=rng))
            gold_s = str((ac_score_idx % 5) + 1)
            ac_score_idx += 1
            rows.append(_make_row(
                row_id=f"{split}_ac_{i:05d}",
                split=split,
                source="audio_acoustic_signal",
                family="acoustic_signal",
                task_type="score",
                question="Rate the signal clarity (1 = heavy static, 5 = crystal-clear tone).",
                options={"1": "1", "2": "2", "3": "3", "4": "4", "5": "5"},
                gold_key=gold_s,
                wav_bytes=wav_s,
                img_bytes=None,
                infonce_caption=f"An audio tone with clarity level {gold_s} out of 5.",
                out_dir=out_dir,
            ))

    pros_opts = {
        "rising_question": "Rising pitch contour typical of a question",
        "falling_statement": "Falling pitch contour typical of a declarative statement",
        "monotone": "Flat monotone steady-pitch cadence",
        "urgent_alarm": "Alternating urgent dual-tone alarm cadence",
    }
    pros_modes = ["rising_question", "falling_statement", "monotone", "urgent_alarm"]
    pros_wtypes = {"rising_question": "rising", "falling_statement": "falling", "monotone": "sine", "urgent_alarm": "alarm"}
    pr_choice_idx = 0
    pr_noul_q0_idx = 0
    pr_noul_q1_idx = 0
    for i in range(n_per_family):
        if i % 2 == 0:
            pmode = pros_modes[pr_choice_idx % len(pros_modes)]
            pr_choice_idx += 1
            base_f = rng.uniform(160.0, 240.0) + freq_offset
            wav = _wav_bytes_from_float(_synth_waveform(pros_wtypes[pmode], base_f, rng=rng))
            cap = f"Audio clip with {pros_opts[pmode].lower()}."
            rows.append(_make_row(
                row_id=f"{split}_pr_{i:05d}",
                split=split,
                source="audio_prosody_intent",
                family="prosody_intent",
                task_type="choice",
                question="Which prosodic contour or intent pattern is heard in the audio?",
                options=pros_opts,
                gold_key=pmode,
                wav_bytes=wav,
                img_bytes=None,
                infonce_caption=cap,
                out_dir=out_dir,
            ))
        else:
            ask_rising = ((i // 2) % 2 == 0)
            if ask_rising:
                q_txt = "Does the pitch contour rise toward the end like a question?"
                g_bool = (pr_noul_q0_idx % 2 == 0)
                neg_modes = ["falling_statement", "monotone", "urgent_alarm"]
                pmode = "rising_question" if g_bool else neg_modes[(pr_noul_q0_idx // 2) % len(neg_modes)]
                pr_noul_q0_idx += 1
            else:
                q_txt = "Does the audio exhibit an urgent alternating alarm cadence?"
                g_bool = (pr_noul_q1_idx % 2 == 1)
                neg_modes = ["rising_question", "falling_statement", "monotone"]
                pmode = "urgent_alarm" if g_bool else neg_modes[(pr_noul_q1_idx // 2) % len(neg_modes)]
                pr_noul_q1_idx += 1
            base_f = rng.uniform(160.0, 240.0) + freq_offset
            wav = _wav_bytes_from_float(_synth_waveform(pros_wtypes[pmode], base_f, rng=rng))
            cap = f"Audio clip with {pros_opts[pmode].lower()}."
            rows.append(_make_row(
                row_id=f"{split}_pr_{i:05d}",
                split=split,
                source="audio_prosody_intent",
                family="prosody_intent",
                task_type="noul",
                question=q_txt,
                options={"false": "No / False", "true": "Yes / True"},
                gold_key="true" if g_bool else "false",
                wav_bytes=wav,
                img_bytes=None,
                infonce_caption=cap,
                out_dir=out_dir,
            ))

    for i in range(n_per_family):
        if i % 2 == 0:
            low_first = (i % 4 == 0)
            f_lo = 260.0 + freq_offset + (i % 5) * 15.0
            f_hi = 1150.0 + freq_offset + (i % 5) * 30.0
            wav = _wav_bytes_from_float(_synth_two_event(f_lo if low_first else f_hi, f_hi if low_first else f_lo))
            cap = "Two sequential tones where the low tone precedes the high tone." if low_first else "Two sequential tones where the high tone precedes the low tone."
            rows.append(_make_row(
                row_id=f"{split}_tm_{i:05d}",
                split=split,
                source="audio_temporal_order",
                family="temporal_order",
                task_type="noul",
                question="Did the low-pitched tone occur before the high-pitched tone?",
                options={"false": "No / False", "true": "Yes / True"},
                gold_key="true" if low_first else "false",
                wav_bytes=wav,
                img_bytes=None,
                infonce_caption=cap,
                out_dir=out_dir,
            ))
        else:
            n_b = [2, 3, 4, 5][(i // 2) % 4]
            f_b = 520.0 + freq_offset + (i % 6) * 20.0
            wav = _wav_bytes_from_float(_synth_bursts(n_b, f_b))
            rows.append(_make_row(
                row_id=f"{split}_tm_{i:05d}",
                split=split,
                source="audio_temporal_order",
                family="temporal_order",
                task_type="choice",
                question="How many distinct tone bursts occur in the audio clip?",
                options={"2": "2 bursts", "3": "3 bursts", "4": "4 bursts", "5": "5 bursts"},
                gold_key=str(n_b),
                wav_bytes=wav,
                img_bytes=None,
                infonce_caption=f"An audio clip containing {n_b} distinct tone bursts.",
                out_dir=out_dir,
            ))

    av_palette = [(35, 110, 210), (45, 150, 90), (200, 60, 50), (210, 140, 35)]
    av_combos = [(nv, m) for nv in (2, 3, 4, 5) for m in (True, False)]
    for i in range(n_per_family):
        n_vis, match = av_combos[i % len(av_combos)]
        n_aud = n_vis if match else ([c for c in (2, 3, 4, 5) if c != n_vis][(i // len(av_combos)) % 3])
        f_av = 480.0 + freq_offset + (i % 8) * 35.0
        wav = _wav_bytes_from_float(_synth_bursts(n_aud, f_av))
        col = av_palette[rng.randrange(len(av_palette))]
        img = _render_marker_image(n_vis, col, bg_rgb)
        rows.append(_make_row(
            row_id=f"{split}_av_{i:05d}",
            split=split,
            source="audio_av_congruence",
            family="av_congruence",
            task_type="noul",
            question="Does the number of audio tone bursts match the number of visual markers in the image?",
            options={"false": "No / False", "true": "Yes / True"},
            gold_key="true" if match else "false",
            wav_bytes=wav,
            img_bytes=img,
            infonce_caption=f"Image with {n_vis} visual markers paired with {n_aud} audio tone bursts.",
            out_dir=out_dir,
        ))

    rng.shuffle(rows)
    return rows


def _audit_and_write_pack(
    rows: list[dict[str, Any]],
    *,
    out_dir: Path,
    firewall_path: Path,
    pack_name: str,
    parquet_name: str,
) -> dict[str, Any]:
    if not firewall_path.is_file():
        raise FileNotFoundError(f"Fail-closed: missing eval firewall file {firewall_path}")
    fw_idx = EvalFirewallIndex.load(firewall_path)
    if not fw_idx.text_hashes or not fw_idx.case_ids:
        raise ValueError(f"Fail-closed: empty eval firewall index {firewall_path}")

    audit_rows = [
        {
            "id": r["id"],
            "source": r["source"],
            "license": r["license"],
            "question": r["question"],
            "state": {"audio": r["audio_path"], **({"image": r["image_path"]} if r["image_path"] else {})},
            "options": json.loads(r["options_json"]),
        }
        for r in rows
    ]
    report = audit_training_rows(audit_rows, fw_idx)
    total_v = int(report.get("total_violations", 1))
    if str(report.get("verdict")) != "GO" or total_v != 0:
        raise RuntimeError(f"Firewall audit failed for {pack_name}: {report}")

    table = pa.Table.from_pylist(rows)
    pq_path = out_dir / parquet_name
    pq.write_table(table, str(pq_path), compression="zstd")

    receipt = {
        "pack_name": pack_name,
        "verdict": "GO",
        "total_violations": total_v,
        "rows": len(rows),
        "firewall_path": str(firewall_path),
        "firewall_text_hash_count": len(fw_idx.text_hashes),
        "firewall_case_id_count": len(fw_idx.case_ids),
        "audit": report,
    }
    (out_dir / "eval_firewall_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": "audio_decision_pack_v1",
        "pack_name": pack_name,
        "parquet": parquet_name,
        "rows": len(rows),
        "families": sorted({r["family"] for r in rows}),
        "task_types": {tt: sum(1 for r in rows if r["task_type"] == tt) for tt in sorted({r["task_type"] for r in rows})},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return receipt


def build_audio_decision_packs(
    *,
    train_out: Path,
    eval_out: Path,
    firewall_path: Path,
    n_train_per_family: int = 300,
    n_eval_per_family: int = 60,
    seed: int = 20261201,
) -> dict[str, Any]:
    train_out.mkdir(parents=True, exist_ok=True)
    eval_out.mkdir(parents=True, exist_ok=True)

    train_rows = _generate_split_rows(split="train", n_per_family=n_train_per_family, seed=seed, out_dir=train_out)
    eval_rows = _generate_split_rows(split="sealed_eval", n_per_family=n_eval_per_family, seed=seed + 99991, out_dir=eval_out)

    train_hashes = {r["audio_sha256"] for r in train_rows}
    eval_hashes = {r["audio_sha256"] for r in eval_rows}
    audio_overlap = len(train_hashes & eval_hashes)
    if audio_overlap != 0:
        raise RuntimeError(f"Train/eval audio_sha256 overlap detected: {audio_overlap}")

    train_receipt = _audit_and_write_pack(
        train_rows,
        out_dir=train_out,
        firewall_path=firewall_path,
        pack_name="audio_decision_v1",
        parquet_name="train.parquet",
    )
    eval_receipt = _audit_and_write_pack(
        eval_rows,
        out_dir=eval_out,
        firewall_path=firewall_path,
        pack_name="audio_decision_sealed_v1",
        parquet_name="eval_sealed.parquet",
    )
    return {
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "audio_sha256_train_eval_overlap": audio_overlap,
        "train_receipt": train_receipt,
        "eval_receipt": eval_receipt,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build disjoint audio_decision_v1 and audio_decision_sealed_v1 packs")
    ap.add_argument("--train-out", type=Path, default=DEFAULT_TRAIN_OUT)
    ap.add_argument("--eval-out", type=Path, default=DEFAULT_EVAL_OUT)
    ap.add_argument("--firewall", type=Path, default=DEFAULT_FIREWALL_PATH)
    ap.add_argument("--n-train-per-family", type=int, default=300)
    ap.add_argument("--n-eval-per-family", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args(argv)

    summary = build_audio_decision_packs(
        train_out=args.train_out.expanduser(),
        eval_out=args.eval_out.expanduser(),
        firewall_path=args.firewall.expanduser(),
        n_train_per_family=args.n_train_per_family,
        n_eval_per_family=args.n_eval_per_family,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
