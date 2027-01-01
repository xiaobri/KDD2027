#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
pids=()
for assignment in '27 Wikipedia UCI Reddit YouTube flight GoogleLocal' '28 LastFM Flights WikiLink Taobao' '29 Flickr review Yelp coin';do
 (
  set -- $assignment
  c=$1;shift
  for g in "$@";do
    while [[ ! -s "out/$g/lift.json" ]];do sleep 6;done
    taskset -c "$c" "$PYTHON" -u src/liftagg38.py "$g" >>"logs/liftagg_$c.log" 2>&1
  done
 ) &
 pids+=("$!")
done
rc=0
for pid in "${pids[@]}";do wait "$pid"||rc=1;done
exit "$rc"
