#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${HERB_BASE_URL:-https://herb.ericlewis.ai}"
AUTH_HEADER=()
if [[ -n "${HERB_API_KEY:-}" ]]; then
  AUTH_HEADER=(-H "Authorization: Bearer ${HERB_API_KEY}")
fi

# 1x1 PNG placeholder; replace with $(base64 -w0 path/to/photo.png)
SAMPLE_PNG_B64="iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="

curl -sS -i "${BASE_URL}/v1/systemone" \
  -H "Content-Type: application/json" \
  -H "TypeSafe-Danger-Zone-Images: true" \
  "${AUTH_HEADER[@]}" \
  -d "{
    \"model\": \"herb-omni\",
    \"state\": {
      \"photo\": \"<scene>\"
    },
    \"assets\": {
      \"scene\": {
        \"type\": \"image\",
        \"format\": \"png\",
        \"data_base64\": \"${SAMPLE_PNG_B64}\"
      }
    },
    \"questions\": {
      \"screen_damaged\": {
        \"type\": \"noul\",
        \"instructions\": \"Does the device in \`photo\` show visible screen damage?\"
      },
      \"triage_action\": {
        \"type\": \"choice\",
        \"instructions\": \"Select the recommended warranty action for \`photo\`.\",
        \"criteria\": {
          \"approve_repair\": \"Visible physical damage requiring repair\",
          \"request_photo\": \"Image is unclear or obstructed\",
          \"no_defect\": \"No visible defect\"
        }
      },
      \"damage_box\": {
        \"type\": \"box\",
        \"instructions\": \"Locate the damaged area in \`photo\`.\"
      }
    }
  }"
