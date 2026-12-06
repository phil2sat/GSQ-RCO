#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
MODEL="${MODEL:-/models/gemma-4-26B-A4B-it-SOMPOA-heresy}"
MODEL_DIR="${RCO_BUILD_DIR:-/daten/gemma4-gsq-rco/rco-hf}"
OUTPUT_DIR="${GGUF_OUTPUT_DIR:-/daten/gemma4-gsq-rco/gguf-work}"
LLAMA_CPP_ROOT="${LLAMA_CPP_ROOT:-/models/llama.cpp}"
TENSOR_TYPES="${GGUF_TENSOR_TYPE_FILE:-$ROOT/configs/gemma4_26b_a4b.tensor-types.example}"
SEQUENCE_LENGTH="${RCO_SEQUENCE_LENGTH:-512}"
IMATRIX_TOKENS="${IMATRIX_TOKENS:-32768}"
TARGET_SIZE="${GGUF_TARGET_SIZE:-13750MiB}"
export HF_HOME="${HF_HOME:-/daten/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/hub}"

if [[ -z "$LLAMA_CPP_ROOT" ]]; then
  echo "llama.cpp checkout not found. Expected /models/llama.cpp or set LLAMA_CPP_ROOT." >&2
  exit 2
fi
LLAMA_CPP_ROOT="$(cd "$LLAMA_CPP_ROOT" && pwd)"

CONVERTER="${LLAMA_CPP_CONVERTER:-$LLAMA_CPP_ROOT/convert_hf_to_gguf.py}"
IMATRIX_BIN="${LLAMA_IMATRIX_BIN:-$LLAMA_CPP_ROOT/build/bin/llama-imatrix}"
QUANTIZE_BIN="${LLAMA_QUANTIZE_BIN:-$LLAMA_CPP_ROOT/build/bin/llama-quantize}"

for path in "$MODEL_DIR/config.json" "$MODEL_DIR/model.safetensors.index.json" "$TENSOR_TYPES" "$CONVERTER" "$IMATRIX_BIN" "$QUANTIZE_BIN"; do
  if [[ ! -e "$path" ]]; then
    echo "Required file not found: $path" >&2
    exit 2
  fi
done

mkdir -p "$OUTPUT_DIR"
BF16_GGUF="$OUTPUT_DIR/gemma4-a4b-rco-bf16.gguf"
PROMPTS="$OUTPUT_DIR/rco-c4-imatrix.txt"
IMATRIX="${IMATRIX_FILE:-$OUTPUT_DIR/rco-c4.imatrix}"
FINAL_GGUF="${GGUF_OUTPUT:-/server/models/gemma4-gsq-rco/gemma4-a4b-${TARGET_SIZE}.gguf}"
mkdir -p "$(dirname "$FINAL_GGUF")"

if [[ "${FORCE:-0}" != "1" ]]; then
  for path in "$BF16_GGUF" "$PROMPTS" "$FINAL_GGUF"; do
    if [[ -e "$path" ]]; then
      echo "Output already exists: $path" >&2
      echo "Set FORCE=1 to replace generated files." >&2
      exit 2
    fi
  done
  if [[ -z "${IMATRIX_FILE:-}" && -e "$IMATRIX" ]]; then
    echo "Output already exists: $IMATRIX" >&2
    echo "Set FORCE=1 to replace generated files." >&2
    exit 2
  fi
fi

if [[ -n "${IMATRIX_FILE:-}" && ! -f "$IMATRIX_FILE" ]]; then
  echo "Supplied importance matrix not found: $IMATRIX_FILE" >&2
  exit 2
fi

if [[ "${FORCE:-0}" == "1" ]]; then
  rm -f "$BF16_GGUF" "$PROMPTS" "$FINAL_GGUF"
  if [[ -z "${IMATRIX_FILE:-}" ]]; then
    rm -f "$IMATRIX"
  fi
fi

echo "[1/4] Convert the RCO fake-quant BF16 checkpoint to GGUF."
python "$CONVERTER" "$MODEL_DIR" --outfile "$BF16_GGUF" --outtype bf16

echo "[2/4] Export prompts using the official RCO C4 loader."
python "$ROOT/integration/export_rco_calibration.py" \
  --rco-root "$ROOT/vendor/RCO" \
  --model "$MODEL" \
  --dataset c4 \
  --tokens "$IMATRIX_TOKENS" \
  --sequence-length "$SEQUENCE_LENGTH" \
  --output "$PROMPTS"

if [[ -z "${IMATRIX_FILE:-}" ]]; then
  echo "[3/4] Build llama.cpp importance matrix."
  "$IMATRIX_BIN" -m "$BF16_GGUF" -f "$PROMPTS" -o "$IMATRIX" -c "$SEQUENCE_LENGTH"
else
  echo "[3/4] Use supplied importance matrix: $IMATRIX"
fi

echo "[4/4] Quantize to the requested GGUF file-size budget."
"$QUANTIZE_BIN" \
  --imatrix "$IMATRIX" \
  --tensor-type-file "$TENSOR_TYPES" \
  --target-size "$TARGET_SIZE" \
  "$BF16_GGUF" "$FINAL_GGUF"

echo "GGUF output: $FINAL_GGUF"
du -h "$FINAL_GGUF"

if [[ "${CLEAN_INTERMEDIATES:-1}" == "1" ]]; then
  echo "Removing the large BF16 GGUF conversion intermediate."
  rm -f "$BF16_GGUF"
fi
