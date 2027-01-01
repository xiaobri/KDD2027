#!/usr/bin/env bash
set -euo pipefail
export WORK39="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$WORK39/../round38/env.sh"
export PYTHONPATH="$WORK39/src:$PYTHONPATH"
cd "$WORK39"
