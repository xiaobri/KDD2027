#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -fopenmp -Wall -Wextra -fPIC -shared src/prefix38.cpp -o src/libprefix38.so
g++ -std=c++17 -O3 -fopenmp -Wall -Wextra -fPIC -shared src/witness38.cpp -o src/libwitness38.so
