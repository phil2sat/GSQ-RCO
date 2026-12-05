#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python "$ROOT/integration/preflight.py" \
  --model "${MODEL:-/models/gemma-4-26B-A4B-it-SOMPOA-heresy}" \
  --mode "${MODE:-all}"
