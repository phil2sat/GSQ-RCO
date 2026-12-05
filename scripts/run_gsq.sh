#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GSQ="$ROOT/vendor/GSQ"
export GSQ_RUNTIME="${GSQ_RUNTIME:-/models/gemma4-gsq-rco}"
mkdir -p "$GSQ_RUNTIME"

if [[ ! -f "$GSQ/src/models/gemma4_a4b.py" ]]; then
  echo "Missing GSQ adapter. Run ./bootstrap.sh first." >&2
  exit 2
fi

cd "$GSQ"
ARGS=(--config "$ROOT/configs/gemma4_26b_a4b.yaml")
if [[ -n "${GSQ_MAX_LAYERS:-}" ]]; then
  ARGS+=(--max-layers "$GSQ_MAX_LAYERS")
fi
exec python main.py "${ARGS[@]}"
