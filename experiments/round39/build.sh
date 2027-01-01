#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -O3 -std=c++17 -shared -fPIC -Wall -Wextra src/sampling39.cpp -o src/libsample39.so
