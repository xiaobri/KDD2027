#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$PYTHON" src/test39.py
