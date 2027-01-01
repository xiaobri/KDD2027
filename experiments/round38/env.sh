#!/usr/bin/env bash
set -euo pipefail
export WORK38="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$WORK38/../round21/env.sh"
export PYTHONPATH="$WORK38/src:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
export NUMEXPR_NUM_THREADS=1
cd "$WORK38"
