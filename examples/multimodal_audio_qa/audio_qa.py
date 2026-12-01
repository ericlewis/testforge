#!/usr/bin/env python3
"""Zero-dependency Audio QA & Multipart Upload using Herb /v1/systemone (herb-omni)."""

from __future__ import annotations

import io
import json
import math
import os
import struct
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any


def make_sample_wav_bytes(duration_s: float = 0.1, freq_hz: float = 440.0, sample_rate: int = 16000) -> bytes:
    """Generate a tiny 16-bit mono PCM WAV in memory using only the Python stdlib."""
    buf = io.BytesIO()
    n_samples = int(duration_s * sample_rate)
    samples = [int(0.2 * 32767 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate)) for i in range(n_samples)]
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * n_samples, *samples))
    return buf.getvalue()


def build_audio_payload(
    *,
    model: str = "herb-omni",
    part_name: str = "clip_part",
    sampling_rate: int = 16000,
) -> dict[str, Any]:
    return {
        "model": model,
        "state": {
            "channel": "inbound_support_voicemail",
            "clip": "<support_clip>",
        },
        "assets": {
            "support_clip": {
                "type": "audio",
                "format": "wav",
                "sampling_rate": sampling_rate,
                "part": part_name,
            }
        },
        "questions": {
            "speech_present": {
                "type": "noul",
                "instructions": "Does `clip` contain human speech?",
            },
            "audio_triage": {
                "type": "choice",
                "instructions": "Classify the primary acoustic event in `clip`.",
                "criteria": {
                    "speech": "Spoken voice or voicemail message",
                    "tone_or_hold": "Dial tone, hold music, or beep",
                    "silence_or_noise": "Background noise or silence",
                },
            },
        },
    }


def evaluate_audio_multipart(
    audio_path: str | Path | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> tuple[dict[str, Any], str]:
    wav_bytes = Path(audio_path).read_bytes() if audio_path is not None else make_sample_wav_bytes()
    filename = Path(audio_path).name if audio_path is not None else "sample.wav"
    payload = build_audio_payload()

    boundary = f"----herb-audio-{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="request"; filename="request.json"\r\n'
        "Content-Type: application/json; charset=utf-8\r\n\r\n"
    ).encode("utf-8") + json.dumps(payload).encode("utf-8") + (
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="clip_part"; filename="{filename}"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode("utf-8") + wav_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    url = (base_url or os.environ.get("HERB_BASE_URL", "https://herb.ericlewis.ai")).rstrip("/")
    key = api_key if api_key is not None else os.environ.get("HERB_API_KEY", "")
    headers = {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "TypeSafe-Danger-Zone-Audio": "true",
    }
    if key:
        headers["Authorization"] = f"Bearer {key}"

    req = urllib.request.Request(f"{url}/v1/systemone", data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        server_timing = resp.headers.get("Server-Timing", "")
        return json.loads(resp.read().decode("utf-8")), server_timing


if __name__ == "__main__":
    result, timing = evaluate_audio_multipart()
    print("Server-Timing:", timing)
    print("Usage:", result["usage"])
    print("Answers:", json.dumps(result["answers"], indent=2))
