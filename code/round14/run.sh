#!/usr/bin/env bash
# One graph per GPU. Each graph includes all five seeds.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${LP_ROOT:?Set LP_ROOT to the data root}"
PYTHON="${PYTHON:-python3}"
read -r -a DEVICES <<< "${GPUS:-0}"
if ((${#DEVICES[@]} == 0)); then exit 2; fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
FLAGS=()
if [[ ${FUSED:-0} == 1 ]]; then FLAGS+=(--fused); fi
GRAPHS=("$@")
if [[ $# == 0 ]]; then GRAPHS=(WikiLink Taobao flight coin Yelp review Flickr YouTube GoogleLocal); fi
SEEDS=(0 1 2 3 4)
PIDS=()
for ((d=0; d<${#DEVICES[@]} && d<${#GRAPHS[@]}; d++)); do
    (
        export CUDA_VISIBLE_DEVICES="${DEVICES[d]}"
        for ((j=d; j<${#GRAPHS[@]}; j+=${#DEVICES[@]})); do
            g=${GRAPHS[j]}
            "$PYTHON" -m round14.count "$g"
            "$PYTHON" -m round14.evaluate "$g" "${SEEDS[@]}" --smoke "${FLAGS[@]}"
            "$PYTHON" -m round14.evaluate "$g" "${SEEDS[@]}" "${FLAGS[@]}"
            "$PYTHON" -m round14.projected "$g" "${SEEDS[@]}" --smoke
            "$PYTHON" -m round14.projected "$g" "${SEEDS[@]}"
            "$PYTHON" -m round14.report "$g"
            "$PYTHON" -m round14.choices "$g"
        done
    ) &
    PIDS+=("$!")
done
FAILED=0
for pid in "${PIDS[@]}"; do wait "$pid" || FAILED=1; done
if ((FAILED)); then exit 1; fi
if [[ $# == 0 ]]; then "$PYTHON" -m round14.report --export; fi
