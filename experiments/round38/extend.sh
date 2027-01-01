#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
pids=()
for assignment in '24 Wikipedia UCI Reddit YouTube flight GoogleLocal' '25 LastFM Flights WikiLink Taobao' '26 Flickr review Yelp coin';do
 (
  set -- $assignment
  c=$1;shift
  for g in "$@";do
    while [[ ! -s "out/$g/extra.json" ]];do sleep 6;done
    taskset -c "$c" "$PYTHON" -u src/extend38.py "$g" >>"logs/extend_$c.log" 2>&1
  done
 ) &
 pids+=("$!")
done
rc=0
for pid in "${pids[@]}";do wait "$pid"||rc=1;done
exit "$rc"
