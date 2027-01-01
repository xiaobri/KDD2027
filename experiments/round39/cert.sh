#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
g++ -O3 -std=c++17 -Wall -Wextra -fPIC -shared src/cert39.cpp -o src/libcert39.so
taskset -c 25-30 "$PYTHON" -u src/cert39.py UCI LastFM review Wikipedia GoogleLocal Reddit Flights Flickr YouTube Yelp flight WikiLink Taobao coin >logs/cert.log 2>&1
