#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
gsq_rco_log_stage "${BASH_SOURCE[0]}"

MODEL="${MODEL:-/models/gemma-4-26B-A4B-it-SOMPOA-heresy}"
MODEL_NAME="${MODEL_NAME:-$(basename "$MODEL")}"

GSQ_DTYPE="${GSQ_DTYPE:-fp32}"
GSQ_DTYPE="$(printf '%s' "$GSQ_DTYPE" | tr '[:upper:]' '[:lower:]')"
case "$GSQ_DTYPE" in
  fp32|float32) GSQ_DTYPE=fp32 ;;
  bf16|bfloat16) GSQ_DTYPE=bf16 ;;
  fp16|float16)
    echo "FP16 is disabled for this GSQ/RCO pipeline; use bf16 or fp32." >&2
    exit 2
    ;;
  *)
    echo "GSQ_DTYPE must be one of fp32 or bf16; got: $GSQ_DTYPE" >&2
    exit 2
    ;;
esac
export GSQ_DTYPE

export GSQ_RCO_ROOT="${GSQ_RCO_ROOT:-$ROOT}"
export RCO_ROOT="${RCO_ROOT:-$ROOT/vendor/RCO}"
export RCO_INLINE_GSQ="${RCO_INLINE_GSQ:-0}"
if [[ "$RCO_INLINE_GSQ" != "0" && "$RCO_INLINE_GSQ" != "1" ]]; then
  echo "RCO_INLINE_GSQ must be 0 or 1." >&2
  exit 2
fi

export GSQ_RUNTIME="${GSQ_RUNTIME:-/server/models/gemma4-gsq-rco}"
export GSQ_MODEL_NAME="$MODEL"
export GSQ_CHECKPOINT_DIR="${GSQ_CHECKPOINT_DIR:-$GSQ_RUNTIME/gsq/$MODEL_NAME/checkpoints}"
export GSQ_LOG_DIR="${GSQ_LOG_DIR:-$GSQ_RUNTIME/gsq/$MODEL_NAME/logs}"
export GSQ_ACT_CACHE_DIR="${GSQ_ACT_CACHE_DIR:-/models/gemma4-gsq-rco/gsq/$MODEL_NAME/activation_cache}"

GSQ_RESUME="${GSQ_RESUME:-0}"
if [[ "$GSQ_RESUME" != "0" && "$GSQ_RESUME" != "1" ]]; then
  echo "GSQ_RESUME must be 0 or 1, got: $GSQ_RESUME" >&2
  exit 2
fi
if [[ -n "${GSQ_RUN_ID:-}" && "$GSQ_RESUME" != "1" && -s "$GSQ_CHECKPOINT_DIR/$GSQ_RUN_ID/progress.json" ]]; then
  echo "GSQ_RUN_ID already exists; use GSQ_RESUME=1 or choose a new run ID." >&2
  exit 2
fi
export GSQ_RESUME

mkdir -p "$GSQ_CHECKPOINT_DIR" "$GSQ_LOG_DIR" "$GSQ_ACT_CACHE_DIR"
python "$ROOT/integration/preflight.py" --model "$MODEL" --mode gsq

GSQ="$ROOT/vendor/GSQ"
if [[ ! -f "$GSQ/src/models/gemma4.py" || ! -f "$GSQ/main.py" || ! -f "$GSQ/save_model.py" ]]; then
  echo "Missing or incomplete GSQ checkout. Run: bash bootstrap.sh" >&2
  exit 2
fi

if [[ "$RCO_INLINE_GSQ" == "1" ]]; then
  if [[ ! -f "$RCO_ROOT/run_quantize.py" || ! -f "$RCO_ROOT/src/quant/quantizer.py" ]]; then
    echo "Missing or incomplete RCO checkout: $RCO_ROOT. Run: bash bootstrap.sh" >&2
    exit 2
  fi
  python "$ROOT/integration/install_rco.py" \
    --rco "$RCO_ROOT" \
    --adapter "$ROOT/integration/rco_gemma4.py"
fi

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

CONFIG_SOURCE="$CONFIG"
CONFIG="$TMPDIR/gsq-config-$BASHPID.yaml"
python - "$CONFIG_SOURCE" "$CONFIG" "$MODEL" \
  "$GSQ_CHECKPOINT_DIR" "$GSQ_LOG_DIR" "$GSQ_ACT_CACHE_DIR" "$GSQ_DTYPE" <<'PY'
import sys
from pathlib import Path
import yaml

source, target, model, checkpoints, logs, activation_cache, dtype = sys.argv[1:]
config = yaml.safe_load(Path(source).read_text(encoding="utf-8"))
config["model"]["name"] = model
config["model"]["dtype"] = {"bf16": "bfloat16", "fp32": "float32"}[dtype]
config["training"]["checkpoint_dir"] = checkpoints
config["training"]["log_dir"] = logs
config["training"]["act_cache_dir"] = activation_cache
Path(target).write_text(
    yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
    encoding="utf-8",
)
PY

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
printf '[GSQ] dtype=%s (torch dtype=%s)\n' "$GSQ_DTYPE" "$([[ "$GSQ_DTYPE" == "bf16" ]] && echo bfloat16 || echo float32)"
printf '[GSQ] checkpoint_dir=%s\n' "$GSQ_CHECKPOINT_DIR"
printf '[GSQ] max_layers=%s resume=%s run_id=%s\n' "${GSQ_MAX_LAYERS:-all}" "$GSQ_RESUME" "${GSQ_RUN_ID:-auto}"
printf '[GSQ] inline_rco=%s rco_root=%s\n' "$RCO_INLINE_GSQ" "$RCO_ROOT"

cd "$GSQ"
python main.py "${ARGS[@]}"
printf '\n[GSQ] Quantization and configured layer hooks completed.\n'
