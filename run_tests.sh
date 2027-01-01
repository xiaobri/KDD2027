#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export PYTHON="${PYTHON:-python3}"
bash code/build.sh
for build in experiments/round38/{build,build_null}.sh experiments/round39/{build,build_swap,build_seen,build_reduce}.sh; do
    bash "$build"
done
bash experiments/round39/run_tests.sh
