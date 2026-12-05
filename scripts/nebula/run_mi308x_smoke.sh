#!/usr/bin/env bash
set -euo pipefail
: "${TRACE_MODEL_DIR:?Set mounted Qwen3-8B directory}"
: "${TRACE_OUTPUT_DIR:?Set a new persistent smoke output directory}"
: "${BAILIAN_BASE_URL:?Set the project Bailian compatible endpoint}"
TRACE_REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${TRACE_REPO_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Intentionally no uv sync / pip install / CUDA extension build.
python "${TRACE_REPO_DIR}/scripts/nebula/mi308x_smoke.py" \
  --repo-dir "$TRACE_REPO_DIR" --model-dir "$TRACE_MODEL_DIR" \
  --output-dir "$TRACE_OUTPUT_DIR" --api-base-url "$BAILIAN_BASE_URL"
