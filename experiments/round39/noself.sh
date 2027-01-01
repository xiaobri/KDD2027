#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
taskset -c 25-30 "$PYTHON" -u src/noself39.py UCI LastFM review Wikipedia GoogleLocal Reddit Flights Flickr YouTube Yelp flight WikiLink Taobao coin >logs/noself.log 2>&1
