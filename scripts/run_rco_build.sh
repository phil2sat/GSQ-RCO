#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
gsq_rco_log_stage "${BASH_SOURCE[0]}"
MODEL="${MODEL:-/models/gemma-4-26B-A4B-it-SOMPOA-heresy}"
MODEL_NAME="${MODEL_NAME:-$(basename "$MODEL")}"
MODEL_FOR_BUILD="${RCO_INPUT_MODEL:-$MODEL}"
RCO_SAVE_ROOT="${RCO_SAVE_DIR:-/server/models/gemma4-gsq-rco/rco}"
CALIBRATION_BITWIDTH="${RCO_CALIBRATION_BITWIDTH:-4}"
DATA_DIR="$RCO_SAVE_ROOT/$MODEL_NAME/${CALIBRATION_BITWIDTH}bit"
OUTPUT_DIR="${RCO_BUILD_DIR:-/server/models/gemma4-gsq-rco/rco-hf}"
SEARCH_JSON="${RCO_ASSIGNMENT_JSON:-}"

if [[ -z "$SEARCH_JSON" ]]; then
  mapfile -t RESULTS < <(
    find "$DATA_DIR" -maxdepth 1 -type f -name 'projected_gumbel_*.json' -printf '%T@ %p\n' 2>/dev/null \
      | sort -nr | awk 'NR == 1 { $1=""; sub(/^ /, ""); print }'
  )
  if [[ "${#RESULTS[@]}" -eq 0 ]]; then
    echo "No RCO search JSON found in $DATA_DIR. Run scripts/run_rco_search.sh first." >&2
    exit 2
  fi
  SEARCH_JSON="${RESULTS[0]}"
fi

if [[ ! -f "$SEARCH_JSON" ]]; then
  echo "RCO assignment not found: $SEARCH_JSON" >&2
  exit 2
fi
if [[ ! -f "$ROOT/vendor/RCO/run_build_checkpoint.py" ]]; then
  echo "Missing upstream RCO checkout. Run ./bootstrap.sh first." >&2
  exit 2
fi

python "$ROOT/integration/preflight.py" --model "$MODEL_FOR_BUILD" --mode rco

if [[ "${FORCE:-0}" == "1" ]]; then
  rm -rf "$OUTPUT_DIR"
elif [[ -d "$OUTPUT_DIR" ]] && find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
  echo "Build output already exists: $OUTPUT_DIR" >&2
  echo "Set FORCE=1 to replace it." >&2
  exit 2
fi

mkdir -p "$OUTPUT_DIR"
echo "Model: $MODEL"
echo "RCO assignment: $SEARCH_JSON"
echo "Output HF checkpoint: $OUTPUT_DIR"

exec python "$ROOT/vendor/RCO/run_build_checkpoint.py" quant \
  --model "$MODEL_FOR_BUILD" \
  --config "$SEARCH_JSON" \
  --layer-dir "$DATA_DIR" \
  --output "$OUTPUT_DIR" \
  --format fake-quant \
  --group-size "${RCO_GROUP_SIZE:-64}" \
  --symmetric \
  --no-quant-config
