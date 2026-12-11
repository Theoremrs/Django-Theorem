#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
stage=${1:-}
output=${2:-}
case "$stage" in prepare|r01|r02|both) ;; *) echo "Usage: $0 {prepare|r01|r02|both} NEW_OUTPUT_DIR" >&2; exit 2;; esac
: "${HF_HOME:?set HF_HOME to the operator-owned model cache}"
: "${output:?supply a fresh artifact path}"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
if [[ "$stage" == prepare ]]; then
  exec timeout --kill-after=10s 900s python -m apps.harness_generations.research.huginn_pilot prepare --output "$output"
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec timeout --kill-after=10s 900s python -m apps.harness_generations.research.huginn_pilot "$stage" --output "$output"
