#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
gsq_rco_log_stage "${BASH_SOURCE[0]}"
MODEL="${MODEL:-/models/gemma-4-26B-A4B-it-SOMPOA-heresy}"
RCO_SAVE_ROOT="${RCO_SAVE_DIR:-/server/models/gemma4-gsq-rco/rco}"
LAYER_DIR="$RCO_SAVE_ROOT/$(basename "$MODEL")/4bit"
OUTPUT_DIR="${RCO_SEARCH_DIR:-/server/models/gemma4-gsq-rco/rco-search}"
OFFLOAD_DIR="${RCO_SEARCH_OFFLOAD_DIR:-/daten/gemma4-gsq-rco/rco-search-offload}"
export HF_HOME="${HF_HOME:-/daten/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/hub}"
mkdir -p "$OUTPUT_DIR" "$OFFLOAD_DIR"

python "$ROOT/integration/preflight.py" --model "$MODEL" --mode rco

if [[ ! -f "$ROOT/vendor/RCO/rco_search_quant.py" || ! -f "$ROOT/vendor/RCO/src/quant/quantizer.py" ]]; then
  echo "Missing upstream RCO checkout. Run: bash bootstrap.sh" >&2
  exit 2
fi

# Keep the vendored Gemma 4 adapter synchronized with this repository.
python "$ROOT/integration/install_rco.py" \
  --rco "$ROOT/vendor/RCO" \
  --adapter "$ROOT/integration/rco_gemma4.py"

exec python "$ROOT/integration/run_rco.py" --rco-root "$ROOT/vendor/RCO" search \
  --model "$MODEL" \
  --layer-dir "$LAYER_DIR" \
  --bitwidths 3,4,5,8 \
  --target-avg-bits "${RCO_TARGET_AVG_BITS:-4.5}" \
  --objective kl \
  --n-steps "${RCO_SEARCH_STEPS:-100}" \
  --calibration-data c4 \
  --calibration-samples "${RCO_SEARCH_SAMPLES:-64}" \
  --calibration-seq-length "${RCO_SEQUENCE_LENGTH:-512}" \
  --batch-size 1 \
  --moe-per-expert \
  --device-map balanced \
  --cpu-deltas \
  --offload-folder "$OFFLOAD_DIR" \
  --weightstore-cache lazy \
  --save-json
