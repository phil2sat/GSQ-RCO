#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-/models/gemma-4-26B-A4B-it-SOMPOA-heresy}"
LAYER_DIR="${RCO_SAVE_DIR:-$ROOT/runtime/rco}"
OUTPUT_DIR="${RCO_SEARCH_DIR:-$ROOT/runtime/rco-search}"
mkdir -p "$OUTPUT_DIR"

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
  --offload-folder "$OUTPUT_DIR/offload" \
  --weightstore-cache lazy \
  --save-json
