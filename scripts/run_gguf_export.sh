#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
gsq_rco_log_stage "${BASH_SOURCE[0]}"
MODEL="${MODEL:-/models/gemma-4-26B-A4B-it-SOMPOA-heresy}"
MODEL_DIR="${GGUF_MODEL_DIR:-${RCO_BUILD_DIR:-/server/models/gemma4-gsq-rco/rco-hf}}"
OUTPUT_DIR="${GGUF_OUTPUT_DIR:-/server/models/gemma4-gsq-rco/gguf-work}"
LLAMA_CPP_ROOT="${LLAMA_CPP_ROOT:-/models/llama.cpp}"
TENSOR_TYPES="${GGUF_TENSOR_TYPE_FILE:-$ROOT/configs/gemma4_26b_a4b.tensor-types.example}"
SEQUENCE_LENGTH="${RCO_SEQUENCE_LENGTH:-512}"
IMATRIX_TOKENS="${IMATRIX_TOKENS:-32768}"
TARGET_SIZE="${GGUF_TARGET_SIZE:-13750MiB}"

if [[ -z "$LLAMA_CPP_ROOT" ]]; then
  echo "llama.cpp checkout not found. Expected /models/llama.cpp or set LLAMA_CPP_ROOT." >&2
  exit 2
fi
LLAMA_CPP_ROOT="$(cd "$LLAMA_CPP_ROOT" && pwd)"

CONVERTER="${LLAMA_CPP_CONVERTER:-$LLAMA_CPP_ROOT/convert_hf_to_gguf.py}"
IMATRIX_BIN="${LLAMA_IMATRIX_BIN:-$LLAMA_CPP_ROOT/build/bin/llama-imatrix}"
QUANTIZE_BIN="${LLAMA_QUANTIZE_BIN:-$LLAMA_CPP_ROOT/build/bin/llama-quantize}"
DEFAULT_IMATRIX_FILE="/models/gemma-4-26B-A4B-it-SOMPOA-heresy/gemma-4-26B-A4B-it-SOMPOA-heresy.imatrix.gguf"
if [[ -z "${IMATRIX_FILE:-}" && -f "$DEFAULT_IMATRIX_FILE" ]]; then
  IMATRIX_FILE="$DEFAULT_IMATRIX_FILE"
fi

REQUIRED_PATHS=("$MODEL_DIR/config.json" "$MODEL_DIR/model.safetensors.index.json" "$TENSOR_TYPES" "$CONVERTER" "$QUANTIZE_BIN")
if [[ -z "${IMATRIX_FILE:-}" ]]; then
  REQUIRED_PATHS+=("$IMATRIX_BIN")
fi
for path in "${REQUIRED_PATHS[@]}"; do
  if [[ ! -e "$path" ]]; then
    echo "Required file not found: $path" >&2
    exit 2
  fi
done

mkdir -p "$OUTPUT_DIR"
BF16_GGUF="$OUTPUT_DIR/gemma4-a4b-rco-bf16.gguf"
PROMPTS="$OUTPUT_DIR/rco-c4-imatrix.txt"
if [[ -n "${IMATRIX_FILE:-}" ]]; then
  IMATRIX="$IMATRIX_FILE"
else
  IMATRIX="$OUTPUT_DIR/rco-c4.imatrix"
fi
FINAL_GGUF="${GGUF_OUTPUT:-/server/models/gemma4-gsq-rco/gemma4-a4b-${TARGET_SIZE}.gguf}"
mkdir -p "$(dirname "$FINAL_GGUF")"

if [[ "${FORCE:-0}" == "1" ]]; then
  rm -f "$BF16_GGUF" "$FINAL_GGUF"
  if [[ -z "${IMATRIX_FILE:-}" ]]; then
    rm -f "$PROMPTS" "$IMATRIX"
  fi
elif [[ -s "$FINAL_GGUF" ]]; then
  if python - "$FINAL_GGUF" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
with path.open("rb") as stream:
    valid = stream.read(4) == b"GGUF"
raise SystemExit(0 if valid and path.stat().st_size > 1024 * 1024 else 1)
PY
  then
    echo "Reusing completed GGUF output: $FINAL_GGUF"
    du -h "$FINAL_GGUF"
    exit 0
  fi
  echo "Removing an incomplete or invalid GGUF output: $FINAL_GGUF" >&2
  rm -f "$FINAL_GGUF"
fi

if [[ -n "${IMATRIX_FILE:-}" && ! -f "$IMATRIX_FILE" ]]; then
  echo "Supplied importance matrix not found: $IMATRIX_FILE" >&2
  echo "Set IMATRIX_FILE to another existing matrix or remove the default file to generate one from C4." >&2
  exit 2
fi

if [[ -s "$BF16_GGUF" ]]; then
  echo "[1/4] Reusing BF16 GGUF conversion intermediate: $BF16_GGUF"
else
  echo "[1/4] Convert the RCO fake-quant BF16 checkpoint to GGUF."
  python "$CONVERTER" "$MODEL_DIR" --outfile "$BF16_GGUF" --outtype bf16
fi

if [[ -n "${IMATRIX_FILE:-}" ]]; then
  echo "[2/4] Reuse supplied model-matched importance matrix: $IMATRIX"
  echo "[3/4] Skip C4 prompt export and llama-imatrix generation."
else
  if [[ -s "$IMATRIX" ]]; then
    echo "[2/4] Reusing C4 importance matrix: $IMATRIX"
  else
    if [[ ! -s "$PROMPTS" ]]; then
      echo "[2/4] Export prompts using the official RCO C4 loader."
      python "$ROOT/integration/export_rco_calibration.py" \
        --rco-root "$ROOT/vendor/RCO" \
        --model "$MODEL" \
        --dataset c4 \
        --tokens "$IMATRIX_TOKENS" \
        --sequence-length "$SEQUENCE_LENGTH" \
        --output "$PROMPTS"
    else
      echo "[2/4] Reusing exported C4 prompts: $PROMPTS"
    fi
    echo "[3/4] Build llama.cpp importance matrix."
    "$IMATRIX_BIN" -m "$BF16_GGUF" -f "$PROMPTS" -o "$IMATRIX" -c "$SEQUENCE_LENGTH"
  fi
fi

echo "[4/4] Quantize to the requested GGUF file-size budget."
"$QUANTIZE_BIN" \
  --imatrix "$IMATRIX" \
  --tensor-type-file "$TENSOR_TYPES" \
  --target-size "$TARGET_SIZE" \
  "$BF16_GGUF" "$FINAL_GGUF"

if [[ ! -s "$FINAL_GGUF" ]]; then
  echo "GGUF quantizer exited without producing a non-empty output: $FINAL_GGUF" >&2
  exit 1
fi
echo "GGUF output: $FINAL_GGUF"
du -h "$FINAL_GGUF"

if [[ "${CLEAN_INTERMEDIATES:-1}" == "1" ]]; then
  echo "Removing the large BF16 GGUF conversion intermediate."
  rm -f "$BF16_GGUF"
fi
