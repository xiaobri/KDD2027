#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
mode=$1
pids=()
for group in '0 36-55 UCI flight GoogleLocal Reddit Wikipedia' '2 72-91 LastFM WikiLink Taobao Flights' '6 124-143 review coin Flickr YouTube Yelp'; do
 (
  set -- $group
  dev=$1;cpus=$2;shift 2
  export CUDA_VISIBLE_DEVICES="$dev"
  taskset -c "$cpus" "$PYTHON" -u "src/${mode}39.py" "$@" >> "logs/${mode}_$dev.log" 2>&1
 ) &
 pids+=("$!")
done
rc=0
for pid in "${pids[@]}";do wait "$pid"||rc=1;done
exit "$rc"
