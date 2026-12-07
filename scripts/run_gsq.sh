#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
gsq_rco_log_stage "${BASH_SOURCE[0]}"

MODEL="${MODEL:-/models/gemma-4-26B-A4B-it-SOMPOA-heresy}"
MODEL_NAME="$(basename "$MODEL")"

# Normalize and validate the model, Gumbel-logit, and router-cache precision.
GSQ_DTYPE="${GSQ_DTYPE:-fp32}"
GSQ_DTYPE="$(printf '%s' "$GSQ_DTYPE" | tr '[:upper:]' '[:lower:]')"
case "$GSQ_DTYPE" in
  fp32|float32) GSQ_DTYPE="fp32" ;;
  bf16|bfloat16) GSQ_DTYPE="bf16" ;;
  fp16|float16) GSQ_DTYPE="fp16" ;;
  *)
    echo "GSQ_DTYPE must be one of fp32, bf16, or fp16; got: $GSQ_DTYPE" >&2
    exit 2
    ;;
esac
export GSQ_DTYPE
GSQ="$ROOT/vendor/GSQ"

# Keep GSQ checkpoints beside the RCO databases on the same storage root.
export GSQ_RUNTIME="${GSQ_RUNTIME:-/server/models/gemma4-gsq-rco}"
export GSQ_MODEL_NAME="$MODEL"
export GSQ_CHECKPOINT_DIR="${GSQ_CHECKPOINT_DIR:-$GSQ_RUNTIME/gsq/$MODEL_NAME/checkpoints}"
export GSQ_LOG_DIR="${GSQ_LOG_DIR:-$GSQ_RUNTIME/gsq/$MODEL_NAME/logs}"
export GSQ_ACT_CACHE_DIR="${GSQ_ACT_CACHE_DIR:-/models/gemma4-gsq-rco/gsq/$MODEL_NAME/activation_cache}"
export HF_HOME="${HF_HOME:-/models/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/hub}"

GSQ_RESUME="${GSQ_RESUME:-0}"
GSQ_AUDIT="${GSQ_AUDIT:-0}"
GSQ_RCO="${GSQ_RCO:-0}"

for setting in GSQ_RESUME GSQ_AUDIT GSQ_RCO; do
  value="${!setting}"
  if [[ "$value" != "0" && "$value" != "1" ]]; then
    echo "$setting must be 0 or 1, got: $value" >&2
    exit 2
  fi
done

if [[ -n "${GSQ_RUN_ID:-}" && "$GSQ_RESUME" != "1" ]]; then
  echo "GSQ_RUN_ID requires GSQ_RESUME=1." >&2
  exit 2
fi

# GSQ_RCO is the single-command GSQ -> audit -> RCO -> audit -> comparison mode.
if [[ "$GSQ_RCO" == "1" ]]; then
  GSQ_AUDIT=1
  GSQ_AUDIT_LAYER="${GSQ_AUDIT_LAYER:-0}"
  GSQ_MAX_LAYERS="${GSQ_MAX_LAYERS:-1}"
  GSQ_EXPERTS="${GSQ_EXPERTS:-128}"
  GSQ_GROUP_SIZE="${GSQ_GROUP_SIZE:-64}"
  GSQ_BITS="${GSQ_BITS:-4}"
  RCO_MAX_LAYERS="${RCO_MAX_LAYERS:-1}"
  if [[ "$GSQ_EXPERTS" != "128" || "$GSQ_GROUP_SIZE" != "64" || "$GSQ_BITS" != "4" ]]; then
    echo "GSQ_RCO=1 currently requires GSQ_EXPERTS=128, GSQ_GROUP_SIZE=64 and GSQ_BITS=4." >&2
    exit 2
  fi
  if [[ "$GSQ_AUDIT_LAYER" != "0" || "$GSQ_MAX_LAYERS" != "1" ]]; then
    echo "GSQ_RCO=1 is currently defined for decoder layer 0: GSQ_AUDIT_LAYER=0 and GSQ_MAX_LAYERS=1 are required." >&2
    exit 2
  fi
  if [[ "$RCO_MAX_LAYERS" != "1" ]]; then
    echo "GSQ_RCO=1 requires RCO_MAX_LAYERS=1." >&2
    exit 2
  fi
  export GSQ_MAX_LAYERS RCO_MAX_LAYERS
fi
export GSQ_RESUME GSQ_AUDIT GSQ_RCO

mkdir -p "$GSQ_CHECKPOINT_DIR" "$GSQ_LOG_DIR" "$GSQ_ACT_CACHE_DIR"

PREFLIGHT_MODE="gsq"
if [[ "$GSQ_RCO" == "1" ]]; then
  PREFLIGHT_MODE="all"
fi
python "$ROOT/integration/preflight.py" --model "$MODEL" --mode "$PREFLIGHT_MODE"

if [[ ! -f "$GSQ/src/models/gemma4.py" || ! -f "$GSQ/main.py" ]]; then
  echo "Missing GSQ checkout. Run: bash bootstrap.sh" >&2
  exit 2
fi

# Apply the Gemma 4 adapter and live progress patches on every run.
python "$ROOT/integration/install_gsq.py" \
  --gsq "$GSQ" \
  --adapter "$ROOT/integration/gsq_gemma4_a4b.py"

CONFIG="${GSQ_CONFIG:-$ROOT/configs/gemma4_26b_a4b.yaml}"
if [[ "$CONFIG" != /* ]]; then
  CONFIG="$ROOT/$CONFIG"
fi
if [[ ! -f "$CONFIG" ]]; then
  echo "GSQ config not found: $CONFIG" >&2
  exit 2
fi

ARGS=(--config "$CONFIG")
if [[ -n "${GSQ_MAX_LAYERS:-}" ]]; then
  if [[ ! "$GSQ_MAX_LAYERS" =~ ^[1-9][0-9]*$ ]]; then
    echo "GSQ_MAX_LAYERS must be a positive integer, got: $GSQ_MAX_LAYERS" >&2
    exit 2
  fi
  ARGS+=(--max-layers "$GSQ_MAX_LAYERS")
fi

if [[ "$GSQ_RESUME" == "1" ]]; then
  if [[ -n "${GSQ_RUN_ID:-}" ]]; then
    ARGS+=(--resume "$GSQ_RUN_ID")
  else
    ARGS+=(--resume)
  fi
fi

printf '[GSQ] model=%s\n' "$MODEL"
printf '[GSQ] dtype=%s\n' "$GSQ_DTYPE"
printf '[GSQ] checkpoint_dir=%s\n' "$GSQ_CHECKPOINT_DIR"
printf '[GSQ] max_layers=%s resume=%s audit=%s rco=%s\n' "${GSQ_MAX_LAYERS:-all}" "$GSQ_RESUME" "$GSQ_AUDIT" "$GSQ_RCO"

cd "$GSQ"
python main.py "${ARGS[@]}"
cd "$ROOT"

if [[ "$GSQ_AUDIT" != "1" && "$GSQ_RCO" != "1" ]]; then
  echo "[GSQ] Training completed."
  exit 0
fi

if [[ "$GSQ_RESUME" == "1" && -n "${GSQ_RUN_ID:-}" ]]; then
  GSQ_RUN_DIR="$GSQ_CHECKPOINT_DIR/$GSQ_RUN_ID"
else
  GSQ_RUN_DIR="$(
    find "$GSQ_CHECKPOINT_DIR" -mindepth 2 -maxdepth 2 \
      -type f -name progress.json -printf '%T@ %h\n' 2>/dev/null \
      | sort -nr | awk 'NR == 1 { $1=""; sub(/^ /, ""); print }'
  )"
fi
if [[ -z "$GSQ_RUN_DIR" || ! -f "$GSQ_RUN_DIR/progress.json" ]]; then
  echo "Could not resolve the completed GSQ run under $GSQ_CHECKPOINT_DIR." >&2
  exit 2
fi
GSQ_RUN_DIR="$(cd "$GSQ_RUN_DIR" && pwd -P)"
GSQ_RUN_ID="$(basename "$GSQ_RUN_DIR")"
printf '[GSQ] completed_run_id=%s\n' "$GSQ_RUN_ID"

GSQ_AUDIT_LAYER="${GSQ_AUDIT_LAYER:-0}"
GSQ_EXPERTS="${GSQ_EXPERTS:-128}"
GSQ_GROUP_SIZE="${GSQ_GROUP_SIZE:-64}"
GSQ_BITS="${GSQ_BITS:-4}"
if [[ ! "$GSQ_AUDIT_LAYER" =~ ^(0|[1-9][0-9]*)$ || ! "$GSQ_EXPERTS" =~ ^[1-9][0-9]*$ || ! "$GSQ_GROUP_SIZE" =~ ^[1-9][0-9]*$ || ! "$GSQ_BITS" =~ ^[1-9][0-9]*$ ]]; then
  echo "GSQ_AUDIT_LAYER, GSQ_EXPERTS, GSQ_GROUP_SIZE and GSQ_BITS must be valid positive integers (layer may be zero)." >&2
  exit 2
fi
if [[ -n "${GSQ_MAX_LAYERS:-}" ]] && (( GSQ_AUDIT_LAYER >= GSQ_MAX_LAYERS )); then
  echo "GSQ_AUDIT_LAYER=$GSQ_AUDIT_LAYER is outside GSQ_MAX_LAYERS=$GSQ_MAX_LAYERS." >&2
  exit 2
fi

if [[ "$GSQ_AUDIT" == "1" || "$GSQ_RCO" == "1" ]]; then
  GSQ_AUDIT_REPORT="${GSQ_AUDIT_REPORT:-$GSQ_RUN_DIR/audit/layer-$(printf '%03d' "$GSQ_AUDIT_LAYER").json}"
  echo "[GSQ] Auditing decoder layer $GSQ_AUDIT_LAYER"
  python "$ROOT/scripts/audit_gsq_layer.py" \
    --run-dir "$GSQ_RUN_DIR" \
    --layer "$GSQ_AUDIT_LAYER" \
    --experts "$GSQ_EXPERTS" \
    --group-size "$GSQ_GROUP_SIZE" \
    --bits "$GSQ_BITS" \
    --report "$GSQ_AUDIT_REPORT"
fi

if [[ "$GSQ_RCO" == "1" ]]; then
  RCO_SAVE_DIR="${RCO_SAVE_DIR:-/server/models/gemma4-gsq-rco/rco-gsq/$GSQ_RUN_ID}"
  export RCO_SAVE_DIR
  echo "[GSQ -> RCO] Starting RCO FastOBQ from GSQ run $GSQ_RUN_ID"
  RCO_INPUT_GSQ=1 \
  RCO_GSQ_RUN_DIR="$GSQ_RUN_DIR" \
  RCO_GSQ_AUDIT_REPORT="$GSQ_AUDIT_REPORT" \
  RCO_MAX_LAYERS=1 \
  bash "$ROOT/scripts/run_rco_quantize.sh"

  RCO_DB="$RCO_SAVE_DIR/$MODEL_NAME/4bit"
  RCO_REPORT="$RCO_DB/rtn-fallback-report.json"
  RCO_AUDIT="$RCO_DB/audit/layer-000.json"

  echo "[RCO] Auditing decoder layer 0"
  python "$ROOT/scripts/audit_rco_layer.py" \
    --database "$RCO_DB" \
    --report "$RCO_REPORT" \
    --layer 0 --experts 128 --group-size 64 --bitwidths 3 4 5 8 \
    --audit-output "$RCO_AUDIT"

  echo "[GSQ/RCO] Comparing layer-0 quality"
  python "$ROOT/scripts/compare_gsq_rco_layer.py" \
    --gsq-audit "$GSQ_AUDIT_REPORT" \
    --rco-audit "$RCO_AUDIT" \
    --output "$RCO_DB/gsq-rco-quality.json"

  printf '\n[GSQ/RCO] Completed successfully.\n'
  printf '[GSQ/RCO] GSQ run: %s\n' "$GSQ_RUN_DIR"
  printf '[GSQ/RCO] RCO database: %s\n' "$RCO_DB"
  printf '[GSQ/RCO] Quality report: %s\n' "$RCO_DB/gsq-rco-quality.json"
fi
