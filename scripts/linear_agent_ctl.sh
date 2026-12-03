#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SECRETS_ENV="${TESTFORGE_SECRETS_ENV:-${HOME}/.config/testforge/secrets.env}"
if [[ -n "${TESTFORGE_PYTHON_BIN:-}" ]]; then
  PYTHON_BIN="${TESTFORGE_PYTHON_BIN}"
elif [[ -x "${REPO_DIR}/.venv/bin/python" ]]; then
  PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
else
  PYTHON_BIN="$(command -v python3)"
fi
UNIT_NAME="testforge-linear-agent.service"
TEMPLATE_PATH="${REPO_DIR}/deploy/systemd/${UNIT_NAME}"
SYSTEMD_USER_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/systemd/user"
UNIT_DEST="${SYSTEMD_USER_DIR}/${UNIT_NAME}"

upsert_secret_if_empty() {
  local key="$1"
  local rc=0
  "${PYTHON_BIN}" - "${SECRETS_ENV}" "${key}" <<'PY' || rc=$?
import os, secrets, sys
from pathlib import Path

path = Path(sys.argv[1])
key = sys.argv[2]
lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
for line in lines:
    if line.startswith(f"{key}=") and line.split("=", 1)[1].strip():
        print(f"{key} already present in {path}.")
        sys.exit(0)

val = secrets.token_hex(32)
out = []
replaced = False
for line in lines:
    if line.startswith(f"{key}="):
        if not replaced:
            out.append(f"{key}={val}")
            replaced = True
    else:
        out.append(line)
if not replaced:
    out.append(f"{key}={val}")
tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
try:
    os.write(fd, ("\n".join(out) + "\n").encode("utf-8"))
finally:
    os.close(fd)
os.chmod(tmp, 0o600)
os.replace(tmp, path)
os.chmod(path, 0o600)
print(f"Generated {key} in {path} (chmod 600, redacted).")
PY
  return "${rc}"
}

ensure_secrets() {
  mkdir -p "$(dirname "${SECRETS_ENV}")"
  chmod 700 "$(dirname "${SECRETS_ENV}")"
  touch "${SECRETS_ENV}"
  chmod 600 "${SECRETS_ENV}"

  upsert_secret_if_empty "HUB_BRIDGE_TOKEN"
  upsert_secret_if_empty "APPROVAL_SIGNING_SECRET"

  chmod 600 "${SECRETS_ENV}"
}

render_unit() {
  sed \
    -e "s|__REPO_DIR__|${REPO_DIR}|g" \
    -e "s|__SECRETS_ENV__|${SECRETS_ENV}|g" \
    -e "s|__PYTHON_BIN__|${PYTHON_BIN}|g" \
    "${TEMPLATE_PATH}"
}

install_unit() {
  ensure_secrets
  mkdir -p "${SYSTEMD_USER_DIR}"
  render_unit > "${UNIT_DEST}"
  chmod 600 "${UNIT_DEST}"
  systemctl --user daemon-reload
  systemctl --user enable "${UNIT_NAME}" >/dev/null
  echo "Installed & enabled ${UNIT_DEST}"
}

cmd="${1:-status}"
case "${cmd}" in
  ensure-secrets)
    ensure_secrets
    ;;
  render-unit)
    render_unit
    ;;
  install-unit)
    install_unit
    ;;
  start)
    install_unit
    systemctl --user restart "${UNIT_NAME}"
    systemctl --user status "${UNIT_NAME}" --no-pager
    ;;
  stop)
    systemctl --user stop "${UNIT_NAME}" || true
    ;;
  restart)
    systemctl --user restart "${UNIT_NAME}"
    systemctl --user status "${UNIT_NAME}" --no-pager
    ;;
  status)
    systemctl --user status "${UNIT_NAME}" --no-pager || true
    ;;
  logs)
    journalctl --user -u "${UNIT_NAME}" -n "${2:-100}" --no-pager
    ;;
  *)
    echo "Usage: $0 {ensure-secrets|render-unit|install-unit|start|stop|restart|status|logs}" >&2
    exit 2
    ;;
esac
