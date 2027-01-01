#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -fopenmp -Wall -Wextra -fPIC -shared src/null38.cpp -o src/libnull38.so
