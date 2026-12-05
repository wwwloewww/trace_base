#!/usr/bin/env bash
# Run from the official platform runtime; do not activate any other project env.
set -euo pipefail
dependency_extras=(--extra benchmark --extra training)
case "${1:-}" in
  '') ;;
  --training-only) dependency_extras=(--extra training) ;;
  *) echo 'Expected no argument or --training-only' >&2; exit 1 ;;
esac
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$project_root"
uv_binary="${TRACE_UV_BIN:-uv}"
platform_python="${TRACE_PLATFORM_PYTHON:-python3}"
uv_version="$("$uv_binary" --version)"
# Official uv binaries append a parenthesized build hash/date/target. Compare
# the version while accepting that suffix; the downloaded wheel is SHA-pinned.
if [[ "$uv_version" != 'uv 0.13.7' && "$uv_version" != 'uv 0.13.7 ('*')' ]]; then
  echo 'Provide the reviewed uv 0.13.7 executable through TRACE_UV_BIN.' >&2
  exit 1
fi
printf 'Verified tool version: %s\n' "$uv_version"
if [[ -L .venv ]]; then
  echo 'Project .venv must not link to an external environment.' >&2
  exit 1
fi
mkdir -p work/platform
# Capture the platform interpreter before touching project dependencies.
"$platform_python" scripts/runtime_identity.py > work/platform/system-before.json
unset VIRTUAL_ENV PYTHONPATH PYTHONHOME
export UV_PROJECT_ENVIRONMENT="$project_root/.venv"
# uv's Git subprocesses inherit this per-process transport setting. Avoid
# intermittent HTTP/2 fetch failures without changing the pinned source or TLS.
git_transport_index="${GIT_CONFIG_COUNT:-0}"
export "GIT_CONFIG_KEY_${git_transport_index}=http.version"
export "GIT_CONFIG_VALUE_${git_transport_index}=HTTP/1.1"
export GIT_CONFIG_COUNT="$((git_transport_index + 1))"
# Reuse uv's verified download cache after transient Git/network failures.
# Keep the lock and interpreter fixed; never turn failed setup into success.
for setup_attempt in 1 2 3; do
  if "$uv_binary" sync --frozen --python 3.12.16 "${dependency_extras[@]}"; then
    break
  else
    setup_status=$?
  fi
  if [[ "$setup_attempt" -eq 3 ]]; then
    exit "$setup_status"
  fi
  echo "Dependency setup failed; retrying fixed inputs (attempt $((setup_attempt + 1))/3)." >&2
  sleep "$((setup_attempt * 5))"
done
"$platform_python" scripts/runtime_identity.py > work/platform/system-after.json
"$project_root/.venv/bin/python" - <<'PY'
import json
from pathlib import Path
import sys
root = Path.cwd()
if Path(sys.prefix).resolve() != (root / '.venv').resolve() or sys.prefix == sys.base_prefix:
    raise SystemExit('not running in the independent project environment')
cfg = (root / '.venv/pyvenv.cfg').read_text().lower()
if 'include-system-site-packages = false' not in cfg:
    raise SystemExit('system site-package inheritance is forbidden')
if sys.version_info[:3] != (3, 12, 16):
    raise SystemExit('project interpreter differs from pinned preparation version')
before = json.loads((root / 'work/platform/system-before.json').read_text())
after = json.loads((root / 'work/platform/system-after.json').read_text())
if before != after:
    raise SystemExit('platform runtime identity changed; do not launch a worker')
PY
"$project_root/.venv/bin/python" scripts/runtime_identity.py > work/platform/project-runtime.json
echo 'Project environment prepared; CUDA capacity and platform job checks remain required.'
