#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-/models/gemma-4-26B-A4B-it-SOMPOA-heresy}"
GSQ="$ROOT/vendor/GSQ"
export GSQ_RUNTIME="${GSQ_RUNTIME:-/models/gemma4-gsq-rco}"\nexport HF_HOME="${HF_HOME:-/daten/huggingface}"\nexport HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"\nexport TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/hub}"
mkdir -p "$GSQ_RUNTIME"

python "$ROOT/integration/preflight.py" --model "$MODEL" --mode gsq

if [[ ! -f "$GSQ/src/models/gemma4_a4b.py" ]]; then
  echo "Missing GSQ adapter. Run: bash bootstrap.sh" >&2
  exit 2
fi

cd "$GSQ"
ARGS=(--config "$ROOT/configs/gemma4_26b_a4b.yaml")
if [[ -n "${GSQ_MAX_LAYERS:-}" ]]; then
  ARGS+=(--max-layers "$GSQ_MAX_LAYERS")
fi
exec python main.py "${ARGS[@]}"
