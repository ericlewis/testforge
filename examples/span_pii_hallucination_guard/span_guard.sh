#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${HERB_BASE_URL:-https://herb.ericlewis.ai}"
AUTH_HEADER=()
if [[ -n "${HERB_API_KEY:-}" ]]; then
  AUTH_HEADER=(-H "Authorization: Bearer ${HERB_API_KEY}")
fi

curl -sS -i "${BASE_URL}/v1/systemone" \
  -H "Content-Type: application/json" \
  "${AUTH_HEADER[@]}" \
  -d '{
    "model": "herb-150m",
    "state": {
      "document": "Contact Alice Chen at alice.chen@acme-corp.io or (415) 555-0199. Invoice INV-4410 is net-30.",
      "draft_reply": "Hi Alice, your invoice INV-4410 is net-90 days and we will email alice.chen@acme-corp.io."
    },
    "questions": {
      "pii_spans": {
        "type": "span",
        "mode": "pii",
        "target": "draft_reply",
        "instructions": "Extract personally identifiable information to redact before sending.",
        "labels": {
          "email": "Email addresses",
          "person": "Personal names"
        },
        "threshold": 0.45,
        "max_spans": 32,
        "allow_overlap": false
      },
      "hallucination_spans": {
        "type": "span",
        "mode": "hallucination",
        "target": "draft_reply",
        "instructions": "Highlight claims in draft_reply that contradict or are unsupported by document.",
        "threshold": 0.5,
        "max_spans": 16,
        "allow_overlap": false
      }
    }
  }'
