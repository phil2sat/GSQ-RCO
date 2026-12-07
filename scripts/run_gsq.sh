#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
gsq_rco_log_stage "${BASH_SOURCE[0]}"

MODEL="${MODEL:-/models/gemma-4-26B-A4B-it-SOMPOA-heresy}"
MODEL_NAME="$(basename "$MODEL")"
GSQ="$ROOT/vendor/GSQ"

# Keep GSQ checkpoints beside the RCO databases on the same storage root.
export GSQ_RUNTIME="${GSQ_RUNTIME:-/server/models/gemma4-gsq-rco}"
export GSQ_MODEL_NAME="$MODEL"
export GSQ_CHECKPOINT_DIR="${GSQ_CHECKPOINT_DIR:-$GSQ_RUNTIME/gsq/$MODEL_NAME/checkpoints}"
export GSQ_LOG_DIR="${GSQ_LOG_DIR:-$GSQ_RUNTIME/gsq/$MODEL_NAME/logs}"
export GSQ_ACT_CACHE_DIR="${GSQ_ACT_CACHE_DIR:-/daten/gemma4-gsq-rco/gsq/$MODEL_NAME/activation_cache}"
export HF_HOME="${HF_HOME:-/daten/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/hub}"

GSQ_RESUME="${GSQ_RESUME:-0}"
if [[ "$GSQ_RESUME" != "0" && "$GSQ_RESUME" != "1" ]]; then
  echo "GSQ_RESUME must be 0 or 1, got: $GSQ_RESUME" >&2
  exit 2
fi
if [[ -n "${GSQ_RUN_ID:-}" && "$GSQ_RESUME" != "1" ]]; then
  echo "GSQ_RUN_ID requires GSQ_RESUME=1." >&2
  exit 2
fi

mkdir -p "$GSQ_CHECKPOINT_DIR" "$GSQ_LOG_DIR" "$GSQ_ACT_CACHE_DIR"

python "$ROOT/integration/preflight.py" --model "$MODEL" --mode gsq

if [[ ! -f "$GSQ/src/models/gemma4_a4b.py" || ! -f "$GSQ/main.py" ]]; then
  echo "Missing GSQ checkout or Gemma 4 adapter. Run: bash bootstrap.sh" >&2
  exit 2
fi

CONFIG="${GSQ_CONFIG:-$ROOT/configs/gemma4_26b_a4b.yaml}"
if [[ "$CONFIG" != /* ]]; then
  CONFIG="$ROOT/$CONFIG"
fi
if [[ ! -f "$CONFIG" ]]; then
  echo "GSQ config not found: $CONFIG" >&2
  exit 2
fi

cd "$GSQ"
ARGS=(--config "$CONFIG")

if [[ -n "${GSQ_MAX_LAYERS:-}" ]]; then
  if [[ ! "$GSQ_MAX_LAYERS" =~ ^[0-9]+$ ]] || (( GSQ_MAX_LAYERS < 1 )); then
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
printf '[GSQ] checkpoint_dir=%s\n' "$GSQ_CHECKPOINT_DIR"
printf '[GSQ] max_layers=%s resume=%s run_id=%s\n' "${GSQ_MAX_LAYERS:-all}" "$GSQ_RESUME" "${GSQ_RUN_ID:-latest}"
exec python main.py "${ARGS[@]}"
