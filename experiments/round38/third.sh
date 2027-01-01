#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
mode=$1
pids=()
for group in '0 56-71 Wikipedia UCI Reddit YouTube flight GoogleLocal' '2 92-107 LastFM Flights WikiLink Taobao' '6 136-151 Flickr review Yelp coin'; do
 (
  set -- $group
  dev=$1;cpus=$2;shift 2
  export CUDA_VISIBLE_DEVICES="$dev"
  taskset -c "$cpus" "$PYTHON" -u "src/${mode}38.py" "$@" >> "logs/${mode}_$dev.log" 2>&1
 ) &
 pids+=("$!")
done
rc=0
for pid in "${pids[@]}";do wait "$pid"||rc=1;done
exit "$rc"
