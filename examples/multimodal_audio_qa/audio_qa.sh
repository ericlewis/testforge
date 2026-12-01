#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${HERB_BASE_URL:-https://herb.ericlewis.ai}"
AUTH_HEADER=()
if [[ -n "${HERB_API_KEY:-}" ]]; then
  AUTH_HEADER=(-H "Authorization: Bearer ${HERB_API_KEY}")
fi

TMP_WAV=""
AUDIO_FILE="${1:-}"
if [[ -z "${AUDIO_FILE}" ]]; then
  TMP_WAV="$(mktemp /tmp/herb_sample_XXXXXX.wav)"
  trap 'rm -f "${TMP_WAV}"' EXIT
  python3 - "${TMP_WAV}" <<'PY'
import math, struct, sys, wave
with wave.open(sys.argv[1], "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(16000)
    frames = [int(0.2 * 32767 * math.sin(2 * math.pi * 440.0 * i / 16000)) for i in range(1600)]
    wf.writeframes(struct.pack("<" + "h" * len(frames), *frames))
PY
  AUDIO_FILE="${TMP_WAV}"
fi

REQUEST_JSON='{
  "model": "herb-omni",
  "state": {
    "channel": "inbound_support_voicemail",
    "clip": "<support_clip>"
  },
  "assets": {
    "support_clip": {
      "type": "audio",
      "format": "wav",
      "sampling_rate": 16000,
      "part": "clip_part"
    }
  },
  "questions": {
    "speech_present": {
      "type": "noul",
      "instructions": "Does `clip` contain human speech?"
    },
    "audio_triage": {
      "type": "choice",
      "instructions": "Classify the primary acoustic event in `clip`.",
      "criteria": {
        "speech": "Spoken voice or voicemail message",
        "tone_or_hold": "Dial tone, hold music, or beep",
        "silence_or_noise": "Background noise or silence"
      }
    }
  }
}'

curl -sS -i "${BASE_URL}/v1/systemone" \
  -H "TypeSafe-Danger-Zone-Audio: true" \
  "${AUTH_HEADER[@]}" \
  -F "request=${REQUEST_JSON};type=application/json" \
  -F "clip_part=@${AUDIO_FILE};type=audio/wav"
