#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
if [[ -n "$(find out -name result.json -print -quit 2>/dev/null || true)" ]];then
    echo 'This directory contains results. Use make_report.sh or copy the sources and prior/ to an empty run directory.'
    exit 2
fi
mkdir -p logs final out
sha256sum --check --quiet DESIGN.sha256 SOLVER.sha256 EXTRA_FIXED.sha256 LIFT.sha256
bash build.sh
bash build_null.sh
bash run_tests.sh 2>&1 | tee logs/test.log
for mode in profile cal refit rank;do bash launch.sh "$mode";done
bash aggregate.sh
bash extra.sh morefit
bash extra.sh more
bash extend.sh
bash third.sh lift
bash third.sh liftrank
bash liftagg.sh
"$PYTHON" -u src/rescue38.py > logs/rescue.log
"$PYTHON" -u src/recheck38.py > logs/recheck.log
bash make_report.sh
