#!/usr/bin/env bash
set -euo pipefail

SOURCE_REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNNER_DIR="${TESTFORGE_RUNNER_DIR:-${HOME}/linear-agent-runner-immutable}"
WORKSPACE_REPO_DIR="${TESTFORGE_AGENT_REPO_DIR:-${HOME}/linear-agent-workspaces/repo}"
SECRETS_ENV="${TESTFORGE_SECRETS_ENV:-${HOME}/.config/testforge/secrets.env}"
if [[ -n "${TESTFORGE_PYTHON_BIN:-}" ]]; then
  PYTHON_BIN="${TESTFORGE_PYTHON_BIN}"
elif [[ -x "${SOURCE_REPO_DIR}/.venv/bin/python" ]]; then
  PYTHON_BIN="${SOURCE_REPO_DIR}/.venv/bin/python"
else
  PYTHON_BIN="$(command -v python3)"
fi
UNIT_NAME="testforge-linear-agent.service"
TEMPLATE_PATH="${SOURCE_REPO_DIR}/deploy/systemd/${UNIT_NAME}"
SYSTEMD_USER_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/systemd/user"
UNIT_DEST="${SYSTEMD_USER_DIR}/${UNIT_NAME}"

validate_disjoint_paths() {
  "${PYTHON_BIN}" - "${RUNNER_DIR}" "${WORKSPACE_REPO_DIR}" <<'PY'
import sys
from pathlib import Path
r = Path(sys.argv[1]).expanduser().resolve()
w = Path(sys.argv[2]).expanduser().resolve()
if r == w or r in w.parents or w in r.parents:
    raise SystemExit(
        f"ERROR: TESTFORGE_RUNNER_DIR ({r}) and TESTFORGE_AGENT_REPO_DIR ({w}) must be strictly disjoint."
    )
PY
}

sync_immutable_runner() {
  validate_disjoint_paths
  local staging="${RUNNER_DIR}.staging.$$"
  rm -rf "${staging}"
  mkdir -p "${staging}"
  cp -a "${SOURCE_REPO_DIR}/src" "${staging}/src"
  cp -a "${SOURCE_REPO_DIR}/scripts" "${staging}/scripts"
  cp -a "${SOURCE_REPO_DIR}/deploy" "${staging}/deploy"
  cp -a "${SOURCE_REPO_DIR}/pyproject.toml" "${staging}/pyproject.toml"
  chmod -R a-w "${staging}"
  if [[ -d "${RUNNER_DIR}" ]]; then
    chmod -R u+w "${RUNNER_DIR}" || true
    rm -rf "${RUNNER_DIR}"
  fi
  mv "${staging}" "${RUNNER_DIR}"
  echo "Synced immutable read-only runner checkout at ${RUNNER_DIR}"
}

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
  validate_disjoint_paths
  sed \
    -e "s|__RUNNER_DIR__|${RUNNER_DIR}|g" \
    -e "s|__WORKSPACE_REPO_DIR__|${WORKSPACE_REPO_DIR}|g" \
    -e "s|__SECRETS_ENV__|${SECRETS_ENV}|g" \
    -e "s|__PYTHON_BIN__|${PYTHON_BIN}|g" \
    "${TEMPLATE_PATH}"
}

install_unit() {
  validate_disjoint_paths
  if [[ "${TESTFORGE_SKIP_IMMUTABLE_SYNC:-0}" != "1" ]]; then
    sync_immutable_runner
  fi
  mkdir -p "${WORKSPACE_REPO_DIR}"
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
  sync-immutable-runner)
    sync_immutable_runner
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
    echo "Usage: $0 {ensure-secrets|sync-immutable-runner|render-unit|install-unit|start|stop|restart|status|logs}" >&2
    exit 2
    ;;
esac
