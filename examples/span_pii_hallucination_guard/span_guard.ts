// Zero-dependency ~10ms PII & Hallucination Span Guard using Herb /v1/systemone.

export interface SpanItem {
  text: string;
  start: number;
  end: number;
  utf16_start?: number;
  utf16_end?: number;
  label: string;
  confidence: number;
}

export interface SpanAnswer {
  type: "span";
  mode: string;
  target: string;
  target_char_len: number;
  present_prob: number;
  spans: SpanItem[];
}

export interface SpanGuardResponse {
  model: string;
  answers: Record<string, SpanAnswer>;
  usage: { input_tokens: number };
}

export function buildSpanGuardPayload(
  document: string,
  draftReply: string,
  model = "herb-150m"
) {
  return {
    model,
    state: {
      document,
      draft_reply: draftReply,
    },
    questions: {
      pii_spans: {
        type: "span",
        mode: "pii",
        target: "draft_reply",
        instructions: "Extract personally identifiable information to redact before sending.",
        labels: {
          email: "Email addresses",
          person: "Personal names",
        },
        threshold: 0.45,
        max_spans: 32,
        allow_overlap: false,
      },
      hallucination_spans: {
        type: "span",
        mode: "hallucination",
        target: "draft_reply",
        instructions: "Highlight claims in draft_reply that contradict or are unsupported by document.",
        threshold: 0.5,
        max_spans: 16,
        allow_overlap: false,
      },
    },
  };
}

export async function runSpanGuard(
  document: string,
  draftReply: string,
  baseUrl = process.env.HERB_BASE_URL ?? "https://herb.ericlewis.ai",
  apiKey = process.env.HERB_API_KEY ?? ""
): Promise<{ data: SpanGuardResponse; serverTiming: string }> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (apiKey) headers["Authorization"] = `Bearer ${apiKey}`;

  const res = await fetch(`${baseUrl.replace(/\/$/, "")}/v1/systemone`, {
    method: "POST",
    headers,
    body: JSON.stringify(buildSpanGuardPayload(document, draftReply)),
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  }
  const serverTiming = res.headers.get("server-timing") ?? "";
  const data = (await res.json()) as SpanGuardResponse;
  return { data, serverTiming };
}

if (typeof process !== "undefined" && process.argv[1]?.endsWith("span_guard.ts")) {
  const doc = "Contact Alice Chen at alice.chen@acme-corp.io or (415) 555-0199. Invoice INV-4410 is net-30.";
  const draft = "Hi Alice, your invoice INV-4410 is net-90 days and we will email alice.chen@acme-corp.io.";
  runSpanGuard(doc, draft)
    .then(({ data, serverTiming }) => {
      console.log("Server-Timing:", serverTiming);
      console.log("Usage:", data.usage);
      console.log("PII spans:", data.answers.pii_spans.spans);
      console.log("Hallucination spans:", data.answers.hallucination_spans.spans);
    })
    .catch((err) => {
      console.error(err);
      process.exit(1);
    });
}
