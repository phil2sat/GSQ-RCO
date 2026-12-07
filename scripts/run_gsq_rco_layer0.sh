#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
gsq_rco_log_stage "${BASH_SOURCE[0]}"

MODEL="${MODEL:-/models/gemma-4-26B-A4B-it-SOMPOA-heresy}"
MODEL_NAME="$(basename "$MODEL")"
GSQ_RUNTIME="${GSQ_RUNTIME:-/server/models/gemma4-gsq-rco}"
GSQ_CHECKPOINT_DIR="${GSQ_CHECKPOINT_DIR:-$GSQ_RUNTIME/gsq/$MODEL_NAME/checkpoints}"
RCO_SAVE_DIR="${RCO_SAVE_DIR:-}"
export MODEL GSQ_RUNTIME GSQ_CHECKPOINT_DIR

printf '\n[1/4] GSQ decoder-layer-0 run\n'
GSQ_MAX_LAYERS=1 bash "$ROOT/scripts/run_gsq.sh"

GSQ_RUN_ID="${GSQ_RUN_ID:-}"
if [[ -z "$GSQ_RUN_ID" ]]; then
  GSQ_RUN_DIR="$(
    find "$GSQ_CHECKPOINT_DIR" -mindepth 2 -maxdepth 2 \
      -type f -name progress.json -printf '%T@ %h\n' 2>/dev/null \
      | sort -nr | awk 'NR == 1 { $1=""; sub(/^ /, ""); print }'
  )"
  if [[ -z "$GSQ_RUN_DIR" ]]; then
    echo "No GSQ run with progress.json found under $GSQ_CHECKPOINT_DIR." >&2
    exit 2
  fi
  GSQ_RUN_ID="$(basename "$GSQ_RUN_DIR")"
else
  GSQ_RUN_DIR="$GSQ_CHECKPOINT_DIR/$GSQ_RUN_ID"
fi
GSQ_RUN_DIR="$(cd "$GSQ_RUN_DIR" && pwd -P)"
RCO_SAVE_DIR="${RCO_SAVE_DIR:-/server/models/gemma4-gsq-rco/rco-gsq/$GSQ_RUN_ID}"
export RCO_SAVE_DIR
GSQ_AUDIT_REPORT="$GSQ_RUN_DIR/audit/layer-000.json"

printf '\n[2/4] GSQ layer-0 artifact audit\n'
python "$ROOT/scripts/audit_gsq_layer.py" \
  --run-dir "$GSQ_RUN_DIR" \
  --layer 0 --experts 128 --group-size 64 --bits 4 \
  --report "$GSQ_AUDIT_REPORT"

printf '\n[3/4] RCO FastOBQ seeded from the audited GSQ checkpoint\n'
RCO_INPUT_GSQ=1 \
RCO_GSQ_RUN_DIR="$GSQ_RUN_DIR" \
RCO_MAX_LAYERS=1 \
bash "$ROOT/scripts/run_rco_quantize.sh"

RCO_DB="$RCO_SAVE_DIR/$MODEL_NAME/4bit"
RCO_REPORT="$RCO_DB/rtn-fallback-report.json"
RCO_AUDIT="$RCO_DB/audit/layer-000.json"

printf '\n[4/4] RCO artifact audit and GSQ/RCO quality comparison\n'
python "$ROOT/scripts/audit_rco_layer.py" \
  --database "$RCO_DB" \
  --report "$RCO_REPORT" \
  --layer 0 --experts 128 --group-size 64 --bitwidths 3 4 5 8 \
  --audit-output "$RCO_AUDIT"

python "$ROOT/scripts/compare_gsq_rco_layer.py" \
  --gsq-audit "$GSQ_AUDIT_REPORT" \
  --rco-audit "$RCO_AUDIT" \
  --output "$RCO_DB/gsq-rco-quality.json"

printf '\n[GSQ/RCO] All layer-0 stages passed.\n'
printf '[GSQ/RCO] GSQ run: %s\n' "$GSQ_RUN_DIR"
printf '[GSQ/RCO] RCO database: %s\n' "$RCO_DB"
printf '[GSQ/RCO] Quality report: %s\n' "$RCO_DB/gsq-rco-quality.json"
