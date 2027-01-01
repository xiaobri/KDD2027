#!/usr/bin/env bash
# Rebuild the Round 21 test in a fresh directory using the existing Round 16–18 data.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO="${REPO:-$(cd "$HERE/../../code" && pwd)}"
R="$(mktemp -d "$HERE/replay.XXXXXXXX")"
export R
printf 'New output directory %s\n' "$R"
mkdir -p "$R/src" "$R/logs"
cp "$HERE"/src/*.{py,cu,cpp} "$R/src/"
cp "$HERE/env.sh" "$R/"
source "$R/env.sh"
NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
g++ -O3 -std=c++17 -ffp-contract=off -march=native -fopenmp -shared -fPIC -Wall -I "$REPO" src/joint.cpp -o src/joint.so
NVCC_FLAGS=(-std=c++17 -O3 -arch=sm_86 --fmad=false -Xcompiler=-fPIC -I "$REPO" -shared)
"$NVCC" "${NVCC_FLAGS[@]}" -DLONG_WALK src/walk.cu -o src/long.so
"$NVCC" "${NVCC_FLAGS[@]}" src/walk.cu -o src/medium.so
export CUDA_VISIBLE_DEVICES=""
"$PYTHON" src/check.py 2>&1 | tee logs/tests_final.log
run_graphs_on_device() {
    local device="$1"
    shift
    CUDA_VISIBLE_DEVICES="$device" "$PYTHON" -u src/prepare.py "$@" --threads 12 >"logs/prep_$device.log" 2>&1 || return 1
    CUDA_VISIBLE_DEVICES="$device" "$PYTHON" -u src/run.py "$@" >"logs/final_$device.log" 2>&1
}
run_graphs_on_device 0 Yelp WikiLink Flickr GoogleLocal Wikipedia UCI >logs/worker_0.log 2>&1 & p0=$!
run_graphs_on_device 2 coin YouTube LastFM >logs/worker_2.log 2>&1 & p2=$!
run_graphs_on_device 6 review flight Taobao Flights Reddit >logs/worker_6.log 2>&1 & p6=$!
status=0
for worker in "$p0" "$p2" "$p6"; do wait "$worker" || status=1; done
if ((status)); then printf 'See logs in %s\n' "$R" >&2; exit 1; fi
for name in summary audit diagnose cpu_check figure; do
    "$PYTHON" -u "src/$name.py" 2>&1 | tee "logs/$name.log"
done
