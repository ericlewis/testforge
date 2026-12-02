#!/usr/bin/env bash
# TestForge Ops Mission Control & Hive Status SSE launcher / systemd + Tailscale controller.
#
# Security invariants:
# - Sources HIVE_STATUS_TOKEN exclusively from ~/.config/testforge/secrets.env (chmod 600).
# - NEVER prints, echoes, or logs HIVE_STATUS_TOKEN (or any secret) to stdout, stderr, or unit files.
# - Defaults to loopback bind (127.0.0.1:8787) for TLS-terminated Tailscale Serve (`tailscale serve`),
#   or optional Tailscale interface bind (`--tailscale-bind`, 100.70.127.107:8787).
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${OPS_DASHBOARD_REPO_DIR:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"
UNIT_TEMPLATE="${REPO_DIR}/deploy/systemd/testforge-ops-dashboard.service"
UNIT_NAME="testforge-ops-dashboard.service"
USER_UNIT_DIR="${OPS_DASHBOARD_UNIT_DIR:-${XDG_CONFIG_HOME:-${HOME}/.config}/systemd/user}"
SECRETS_ENV="${OPS_DASHBOARD_SECRETS_ENV:-${HOME}/.config/testforge/secrets.env}"
PYTHON_BIN="${OPS_DASHBOARD_PYTHON:-}"
BIND_HOST="${OPS_DASHBOARD_HOST:-127.0.0.1}"
TAILSCALE_IP="${OPS_DASHBOARD_TAILSCALE_IP:-100.70.127.107}"
BIND_PORT="${OPS_DASHBOARD_PORT:-8787}"
TAILSCALE_HTTPS_PORT="${OPS_DASHBOARD_TAILSCALE_HTTPS_PORT:-8787}"
POLL_INTERVAL="${OPS_DASHBOARD_POLL_INTERVAL:-5.0}"
HEARTBEAT_INTERVAL="${OPS_DASHBOARD_HEARTBEAT_INTERVAL:-15.0}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: scripts/ops_dashboard_ctl.sh [options] <command>

Commands:
  ensure-token     Ensure HIVE_STATUS_TOKEN exists in ~/.config/testforge/secrets.env (chmod 600, never printed)
  render-unit      Print the rendered systemd user unit to stdout (no secrets embedded)
  install-unit     Install systemd user unit to ~/.config/systemd/user/ and reload daemon
  start            Ensure token, install unit if missing, enable & start systemd user service
  stop             Stop systemd user service
  restart          Restart systemd user service
  status           Show systemd status and probe unauthenticated GET /health
  logs             Show recent journalctl logs for the user service
  tailscale-serve  Publish http://127.0.0.1:<port> over private Tailscale HTTPS (`tailscale serve`)
  tailscale-off    Remove the Tailscale Serve HTTPS route for <port>
  cf-access-plan   Print optional future Cloudflare Tunnel + Cloudflare Access (ops.typesafe.ai) runbook

Options:
  --host <ip>             Bind host (default: 127.0.0.1)
  --tailscale-bind        Bind directly to Tailscale hub IP (100.70.127.107) instead of 127.0.0.1
  --port <port>           Listen port (default: 8787)
  --secrets-env <path>    Secrets env file (default: ~/.config/testforge/secrets.env)
  --unit-dir <path>       Systemd user unit dir (default: ~/.config/systemd/user)
  --repo-dir <path>       TestForge repo root (default: auto-detected)
  --python <path>         Python executable (default: <repo>/.venv/bin/python or python3)
  --dry-run               Print planned actions without modifying files or services
  -h, --help              Show this help
EOF
}

resolve_python() {
  if [[ -n "${PYTHON_BIN}" ]]; then
    printf '%s\n' "${PYTHON_BIN}"
    return
  fi
  if [[ -x "${REPO_DIR}/.venv/bin/python" ]]; then
    printf '%s\n' "${REPO_DIR}/.venv/bin/python"
  else
    command -v python3
  fi
}

render_unit() {
  local py
  py="$(resolve_python)"
  if [[ ! -f "${UNIT_TEMPLATE}" ]]; then
    echo "ERROR: unit template not found: ${UNIT_TEMPLATE}" >&2
    exit 1
  fi
  sed \
    -e "s|__REPO_DIR__|${REPO_DIR}|g" \
    -e "s|__SECRETS_ENV__|${SECRETS_ENV}|g" \
    -e "s|__PYTHON_BIN__|${py}|g" \
    -e "s|__BIND_HOST__|${BIND_HOST}|g" \
    -e "s|__BIND_PORT__|${BIND_PORT}|g" \
    -e "s|__POLL_INTERVAL__|${POLL_INTERVAL}|g" \
    -e "s|__HEARTBEAT_INTERVAL__|${HEARTBEAT_INTERVAL}|g" \
    "${UNIT_TEMPLATE}"
}

ensure_token() {
  local dir py
  dir="$(dirname -- "${SECRETS_ENV}")"
  py="$(resolve_python)"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] Would ensure HIVE_STATUS_TOKEN exists in ${SECRETS_ENV} (mode 600; token never printed)"
    return 0
  fi
  mkdir -p "${dir}"
  chmod 700 "${dir}"
  if [[ ! -f "${SECRETS_ENV}" ]]; then
    umask 077
    : > "${SECRETS_ENV}"
  fi
  chmod 600 "${SECRETS_ENV}"
  if grep -qE '^HIVE_STATUS_TOKEN=.+' "${SECRETS_ENV}"; then
    echo "HIVE_STATUS_TOKEN already configured in ${SECRETS_ENV} (mode 600; value not printed)."
    return 0
  fi
  umask 077
  "${py}" - "${SECRETS_ENV}" <<'PY'
import os, secrets, sys
path = sys.argv[1]
token = secrets.token_urlsafe(32)
with open(path, "a", encoding="utf-8") as f:
    if os.path.getsize(path) > 0:
        f.write("\n")
    f.write(f"HIVE_STATUS_TOKEN={token}\n")
os.chmod(path, 0o600)
PY
  echo "Generated new HIVE_STATUS_TOKEN in ${SECRETS_ENV} (mode 600; value not printed)."
}

install_unit() {
  local dest="${USER_UNIT_DIR}/${UNIT_NAME}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] Would write ${dest} and run: systemctl --user daemon-reload"
    render_unit
    return 0
  fi
  mkdir -p "${USER_UNIT_DIR}"
  render_unit > "${dest}"
  chmod 600 "${dest}"
  systemctl --user daemon-reload
  echo "Installed ${dest} (bind=${BIND_HOST}:${BIND_PORT})."
}

cmd_start() {
  ensure_token
  install_unit
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] Would run: systemctl --user enable --now ${UNIT_NAME}"
    return 0
  fi
  systemctl --user enable --now "${UNIT_NAME}"
  echo "Started ${UNIT_NAME} on http://${BIND_HOST}:${BIND_PORT}"
}

cmd_stop() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] Would run: systemctl --user stop ${UNIT_NAME}"
    return 0
  fi
  systemctl --user stop "${UNIT_NAME}"
}

cmd_restart() {
  ensure_token
  install_unit
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] Would run: systemctl --user restart ${UNIT_NAME}"
    return 0
  fi
  systemctl --user restart "${UNIT_NAME}"
}

cmd_status() {
  systemctl --user --no-pager status "${UNIT_NAME}" || true
  echo "--- /health probe (http://${BIND_HOST}:${BIND_PORT}/health) ---"
  curl -fsS --max-time 3 "http://${BIND_HOST}:${BIND_PORT}/health" || echo "UNREACHABLE"
  echo
}

cmd_logs() {
  journalctl --user -u "${UNIT_NAME}" -n 50 --no-pager
}

cmd_tailscale_serve() {
  local target="http://127.0.0.1:${BIND_PORT}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] Would run: tailscale serve --bg --https=${TAILSCALE_HTTPS_PORT} ${target}"
    return 0
  fi
  if ! command -v tailscale >/dev/null 2>&1; then
    echo "ERROR: tailscale CLI not found in PATH." >&2
    exit 1
  fi
  tailscale serve --bg --https="${TAILSCALE_HTTPS_PORT}" "${target}"
  echo "Tailscale Serve active: https://testforge-hub.<tailnet>.ts.net:${TAILSCALE_HTTPS_PORT} -> ${target}"
  tailscale serve status || true
}

cmd_tailscale_off() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[dry-run] Would run: tailscale serve --https=${TAILSCALE_HTTPS_PORT} off"
    return 0
  fi
  tailscale serve --https="${TAILSCALE_HTTPS_PORT}" off
}

cmd_cf_access_plan() {
  cat <<EOF
Optional Future Cloudflare Access Path (ops.typesafe.ai)
========================================================
1. Origin stays loopback-only on testforge-hub:
     127.0.0.1:${BIND_PORT} (managed by ${UNIT_NAME}, never bound to 0.0.0.0)
2. Outbound-only Cloudflare Tunnel (cloudflared on testforge-hub):
     - Create named tunnel:   cloudflared tunnel create testforge-ops
     - Route DNS CNAME:       cloudflared tunnel route dns testforge-ops ops.typesafe.ai
     - Ingress rule:          hostname: ops.typesafe.ai -> http://127.0.0.1:${BIND_PORT}
                              (keep proxy buffering disabled / HTTP2 streaming enabled for SSE /v1/hive/stream)
3. Cloudflare Zero Trust Access Policy on ops.typesafe.ai:
     - Application type: Self-hosted (ops.typesafe.ai)
     - Policy: Allow only Founder / approved TestForge emails (OTP or Google Workspace IdP)
     - Session duration: 24h; Service Token optional for headless iOS/Shortcuts clients
4. Defense-in-Depth:
     - Keep HIVE_STATUS_TOKEN Bearer auth enabled on /v1/hive/status and /v1/hive/stream
       even behind Cloudflare Access (zero-trust double gate).
     - Unauthenticated GET / and GET /ops serve only static shell HTML with CSP default-src 'self'.
EOF
}

CMD=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      BIND_HOST="$2"; shift 2 ;;
    --tailscale-bind)
      BIND_HOST="${TAILSCALE_IP}"; shift ;;
    --port)
      BIND_PORT="$2"; TAILSCALE_HTTPS_PORT="$2"; shift 2 ;;
    --secrets-env)
      SECRETS_ENV="$2"; shift 2 ;;
    --unit-dir)
      USER_UNIT_DIR="$2"; shift 2 ;;
    --repo-dir)
      REPO_DIR="$2"; UNIT_TEMPLATE="${REPO_DIR}/deploy/systemd/testforge-ops-dashboard.service"; shift 2 ;;
    --python)
      PYTHON_BIN="$2"; shift 2 ;;
    --dry-run)
      DRY_RUN=1; shift ;;
    -h|--help)
      usage; exit 0 ;;
    ensure-token|render-unit|install-unit|start|stop|restart|status|logs|tailscale-serve|tailscale-off|cf-access-plan)
      CMD="$1"; shift ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2 ;;
  esac
done

if [[ -z "${CMD}" ]]; then
  usage >&2
  exit 2
fi

case "${CMD}" in
  ensure-token)    ensure_token ;;
  render-unit)     render_unit ;;
  install-unit)    install_unit ;;
  start)           cmd_start ;;
  stop)            cmd_stop ;;
  restart)         cmd_restart ;;
  status)          cmd_status ;;
  logs)            cmd_logs ;;
  tailscale-serve) cmd_tailscale_serve ;;
  tailscale-off)   cmd_tailscale_off ;;
  cf-access-plan)  cmd_cf_access_plan ;;
esac
