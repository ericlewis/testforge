// Zero-dependency Multimodal Image QA & Bounding Box using Herb /v1/systemone (herb-omni-fp8).

export interface BoxCoordinates {
  top: number;
  bottom: number;
  left: number;
  right: number;
}

export interface MultimodalResponse {
  model: string;
  answers: Record<string, Record<string, unknown>>;
  usage: { input_tokens: number };
}

const SAMPLE_PNG_B64 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";

export function buildMultimodalPayload(
  imageBase64 = SAMPLE_PNG_B64,
  format: "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" = "png",
  model = "herb-omni"
) {
  return {
    model,
    state: {
      photo: "<scene>",
    },
    assets: {
      scene: {
        type: "image",
        format,
        data_base64: imageBase64,
      },
    },
    questions: {
      screen_damaged: {
        type: "noul",
        instructions: "Does the device in `photo` show visible screen damage?",
      },
      triage_action: {
        type: "choice",
        instructions: "Select the recommended warranty action for `photo`.",
        criteria: {
          approve_repair: "Visible physical damage requiring repair",
          request_photo: "Image is unclear or obstructed",
          no_defect: "No visible defect",
        },
      },
      damage_box: {
        type: "box",
        instructions: "Locate the damaged area in `photo`.",
      },
    },
  };
}

export async function evaluateImage(
  imageBase64 = SAMPLE_PNG_B64,
  format: "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" = "png",
  baseUrl = process.env.HERB_BASE_URL ?? "https://herb.ericlewis.ai",
  apiKey = process.env.HERB_API_KEY ?? ""
): Promise<{ data: MultimodalResponse; serverTiming: string }> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    "TypeSafe-Danger-Zone-Images": "true",
  };
  if (apiKey) headers["Authorization"] = `Bearer ${apiKey}`;

  const res = await fetch(`${baseUrl.replace(/\/$/, "")}/v1/systemone`, {
    method: "POST",
    headers,
    body: JSON.stringify(buildMultimodalPayload(imageBase64, format)),
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  }
  const serverTiming = res.headers.get("server-timing") ?? "";
  const data = (await res.json()) as MultimodalResponse;
  return { data, serverTiming };
}

if (typeof process !== "undefined" && process.argv[1]?.endsWith("multimodal_box.ts")) {
  evaluateImage()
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
