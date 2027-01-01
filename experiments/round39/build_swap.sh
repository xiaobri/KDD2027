#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -O3 -std=c++17 -fopenmp -shared -fPIC -Wall -Wextra src/swap39.cpp -o src/libswap39.so
