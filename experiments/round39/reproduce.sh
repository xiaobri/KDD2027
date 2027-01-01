#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
if [[ -d out ]] && [[ -n "$(find out -mindepth 1 -print -quit)" ]]; then
    printf '%s\n' 'Existing run detected. Use bash make_report.sh or copy the source and prior tables to a fresh directory.' >&2
    exit 1
fi
mkdir -p logs out final
for build in build build_swap build_seen build_reduce; do
    bash "$build.sh"
done
bash run_tests.sh 2>&1 | tee logs/tests.log
for stage in env model hold; do
    bash launch.sh "$stage"
done
bash secondary.sh swap
bash primary.sh rank
bash primary.sh tight
bash launch.sh dup
bash launch.sh seen
bash cert.sh
bash noself.sh
for stage in reduce gate add; do
    "$PYTHON" -u "src/${stage}39.py" 2>&1 | tee "logs/${stage}_final.log"
done
"$PYTHON" -u src/recheck39.py UCI LastFM review Wikipedia GoogleLocal Reddit Flights Flickr YouTube Yelp flight WikiLink Taobao coin 2>&1 | tee logs/recheck.log
bash make_report.sh
