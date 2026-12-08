from __future__ import annotations

import math
import struct
import sys
import wave
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from verify_eg2_cross_runtime_media_parity import (  # noqa: E402
    array_metrics,
    compare_prompt,
    find_spans_1d,
    load_audio_f32_16k,
    sha256_file,
)


def test_array_metrics_exact_and_shape_mismatch() -> None:
    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    b = np.array([[1.0, 2.0], [3.0, 4.5]], dtype=np.float32)
    m = array_metrics(a, b)
    assert m["shape_match"] is True
    assert abs(m["max_abs_diff"] - 0.5) < 1e-6
    assert m["cosine_sim"] > 0.99

    mismatch = array_metrics(a, np.zeros((1, 4), dtype=np.float32))
    assert mismatch["shape_match"] is False
    assert math.isinf(mismatch["max_abs_diff"])


def test_compare_prompt_and_find_spans() -> None:
    ids = [2, 255999, 258880, 258880, 258882, 10, 256000, 258881, 258883, 20, 30, 1]
    assert find_spans_1d(ids, 255999, 258882) == [[2, 4]]
    assert find_spans_1d(ids, 256000, 258883) == [[7, 8]]

    base = {
        "input_ids": ids,
        "q_span": [9, 10],
        "o_spans": [[10, 11]],
        "opt_keys": ["A"],
        "image_content_spans": [[2, 4]],
        "audio_content_spans": [[7, 8]],
    }
    exact = compare_prompt(base, dict(base))
    assert exact["input_ids_exact"] is True
    assert exact["q_span_exact"] is True
    assert exact["o_spans_exact"] is True
    assert exact["opt_keys_exact"] is True
    assert exact["image_spans_exact"] is True
    assert exact["audio_spans_exact"] is True
    assert exact["first_id_mismatch"] is None

    altered = dict(base, input_ids=ids[:-1] + [99])
    diff = compare_prompt(base, altered)
    assert diff["input_ids_exact"] is False
    assert diff["first_id_mismatch"] == {"index": 11, "py_id": 1, "rs_id": 99}


def test_load_audio_f32_16k_and_sha256(tmp_path: Path) -> None:
    wav_path = tmp_path / "tone.wav"
    sr = 16000
    samples = [int(16000 * math.sin(2.0 * math.pi * 440.0 * i / sr)) for i in range(1600)]
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack("<" + "h" * len(samples), *samples))

    arr, got_sr = load_audio_f32_16k(wav_path)
    assert got_sr == 16000
    assert arr.dtype == np.float32
    assert arr.shape == (1600,)
    assert abs(float(arr[10]) - samples[10] / 32768.0) < 1e-6
    assert len(sha256_file(wav_path)) == 64
