#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p final
for stage in stats diag recovery plot report; do
    "${PYTHON:-python3}" -u "src/${stage}39.py"
done
"${PDF_PYTHON:-/usr/bin/python3}" src/pdf39.py
