#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
gsq_rco_log_stage "${BASH_SOURCE[0]}"

bash "$ROOT/scripts/preflight.sh"

echo "[1/2] Run upstream GSQ with the Gemma 4 A4B adapter"
bash "$ROOT/scripts/run_gsq.sh"

echo "[2/2] Run upstream RCO and build the size-targeted GGUF"
bash "$ROOT/scripts/run_rco_pipeline.sh"
