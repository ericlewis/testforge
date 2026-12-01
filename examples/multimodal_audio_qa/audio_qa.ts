// Zero-dependency Audio QA & Multipart Upload using Herb /v1/systemone (herb-omni).

export interface AudioQaResponse {
  model: string;
  answers: Record<string, Record<string, unknown>>;
  usage: { input_tokens: number };
}

export function makeSampleWavBytes(
  durationSec = 0.1,
  freqHz = 440,
  sampleRate = 16000
): Uint8Array {
  const numSamples = Math.floor(durationSec * sampleRate);
  const dataSize = numSamples * 2;
  const buf = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buf);

  const writeAscii = (offset: number, text: string) => {
    for (let i = 0; i < text.length; i += 1) {
      view.setUint8(offset + i, text.charCodeAt(i));
    }
  };

  writeAscii(0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  view.setUint32(16, 16, true); // PCM
  view.setUint16(20, 1, true); // Linear PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(36, "data");
  view.setUint32(40, dataSize, true);

  for (let i = 0; i < numSamples; i += 1) {
    const s = Math.round(0.2 * 32767 * Math.sin((2 * Math.PI * freqHz * i) / sampleRate));
    view.setInt16(44 + i * 2, s, true);
  }
  return new Uint8Array(buf);
}

export function buildAudioPayload(model = "herb-omni", partName = "clip_part", samplingRate = 16000) {
  return {
    model,
    state: {
      channel: "inbound_support_voicemail",
      clip: "<support_clip>",
    },
    assets: {
      support_clip: {
        type: "audio",
        format: "wav",
        sampling_rate: samplingRate,
        part: partName,
      },
    },
    questions: {
      speech_present: {
        type: "noul",
        instructions: "Does `clip` contain human speech?",
      },
      audio_triage: {
        type: "choice",
        instructions: "Classify the primary acoustic event in `clip`.",
        criteria: {
          speech: "Spoken voice or voicemail message",
          tone_or_hold: "Dial tone, hold music, or beep",
          silence_or_noise: "Background noise or silence",
        },
      },
    },
  };
}

export async function evaluateAudioMultipart(
  wavBytes: Uint8Array = makeSampleWavBytes(),
  baseUrl = process.env.HERB_BASE_URL ?? "https://herb.ericlewis.ai",
  apiKey = process.env.HERB_API_KEY ?? ""
): Promise<{ data: AudioQaResponse; serverTiming: string }> {
  const form = new FormData();
  form.append(
    "request",
    new Blob([JSON.stringify(buildAudioPayload())], { type: "application/json" }),
    "request.json"
  );
  form.append("clip_part", new Blob([wavBytes], { type: "audio/wav" }), "sample.wav");

  const headers: Record<string, string> = {
    "TypeSafe-Danger-Zone-Audio": "true",
  };
  if (apiKey) headers["Authorization"] = `Bearer ${apiKey}`;

  const res = await fetch(`${baseUrl.replace(/\/$/, "")}/v1/systemone`, {
    method: "POST",
    headers,
    body: form,
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  }
  const serverTiming = res.headers.get("server-timing") ?? "";
  const data = (await res.json()) as AudioQaResponse;
  return { data, serverTiming };
}

if (typeof process !== "undefined" && process.argv[1]?.endsWith("audio_qa.ts")) {
  evaluateAudioMultipart()
    .then(({ data, serverTiming }) => {
      console.log("Server-Timing:", serverTiming);
      console.log("Usage:", data.usage);
      console.log("Answers:", JSON.stringify(data.answers, null, 2));
    })
    .catch((err) => {
      console.error(err);
      process.exit(1);
    });
}
