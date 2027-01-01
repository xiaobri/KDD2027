#!/usr/bin/env bash
set -euo pipefail
export R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO="${REPO:-$(cd "$R/../../code" && pwd)}"
export LP_ROOT="${LP_ROOT:-$R/../../data}"
export PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$R/src:$REPO:$LP_ROOT/vendor/TGB:$LP_ROOT/vendor/TGB-Seq:$LP_ROOT/.deps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=passive OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
cd "$R"
