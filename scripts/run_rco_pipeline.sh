#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"

export MODEL="${MODEL:-/models/gemma-4-26B-A4B-it-SOMPOA-heresy}"
export RCO_SAVE_DIR="${RCO_SAVE_DIR:-/models/gemma4-gsq-rco/rco}"
export RCO_SEARCH_DIR="${RCO_SEARCH_DIR:-/models/gemma4-gsq-rco/rco-search}"
export RCO_BUILD_DIR="${RCO_BUILD_DIR:-/daten/gemma4-gsq-rco/rco-hf}"
export HF_HOME="${HF_HOME:-/daten/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/hub}"
export GGUF_OUTPUT_DIR="${GGUF_OUTPUT_DIR:-/daten/gemma4-gsq-rco/gguf-work}"

echo "[1/4] Official RCO FastOBQ quantization"
bash "$ROOT/scripts/run_rco_quantize.sh"

echo "[2/4] Official RCO bitwidth search"
bash "$ROOT/scripts/run_rco_search.sh"

echo "[3/4] Materialize the RCO-selected HF checkpoint"
bash "$ROOT/scripts/run_rco_build.sh"

echo "[4/4] Convert to GGUF with importance-matrix guided target sizing"
bash "$ROOT/scripts/run_gguf_export.sh"

printf '\nRCO pipeline completed. Final GGUF: %s\n' "${GGUF_OUTPUT:-/models/gemma4-gsq-rco/gemma4-a4b-${GGUF_TARGET_SIZE:-13750MiB}.gguf}"
