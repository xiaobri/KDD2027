#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
pids=()
for assignment in '20 Wikipedia UCI Reddit YouTube flight GoogleLocal' '21 LastFM Flights WikiLink Taobao' '22 Flickr review Yelp coin';do
 (
  set -- $assignment
  c=$1;shift
  for g in "$@";do
    while [[ ! -s "out/$g/result.json" ]];do sleep 6;done
    taskset -c "$c" "$PYTHON" -u src/reduce38.py "$g" >>"logs/aggregate_$c.log" 2>&1
  done
 ) &
 pids+=("$!")
done
rc=0
for pid in "${pids[@]}";do wait "$pid"||rc=1;done
exit "$rc"
