#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${LP_ROOT:?Set LP_ROOT to the existing external experiment directory}"
PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$LP_ROOT/vendor/TGB:$LP_ROOT/vendor/TGB-Seq${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=passive
OUT="$LP_ROOT/runs/round18"
mkdir -p "$OUT/logs"
read -r -a CARDS <<< "${GPUS:-0}"
FIT_JOBS=("flight UCI LastFM" "coin Wikipedia Reddit" "WikiLink Flights" "Taobao review" "YouTube" "Flickr" "GoogleLocal" "Yelp")
STAGE="${1:-all}"

wait_jobs() {
    local job failed=0
    for job in "$@"; do
        wait "$job" || failed=1
    done
    return "$failed"
}

if [[ "$STAGE" == fit || "$STAGE" == all ]]; then
    pids=()
    for i in "${!CARDS[@]}"; do
        (
            export CUDA_VISIBLE_DEVICES="${CARDS[i]}"
            for ((j=i; j<${#FIT_JOBS[@]}; j+=${#CARDS[@]})); do
                read -r -a names <<< "${FIT_JOBS[j]}"
                "$PYTHON" -u -m round18.fit "${names[@]}"
            done
        ) > "$OUT/logs/fit_$i.log" 2>&1 &
        pids+=("$!")
    done
    wait_jobs "${pids[@]}"
    "$PYTHON" -u -m round18.fit --export
fi

if [[ "$STAGE" == rank || "$STAGE" == all ]]; then
    pids=()
    RANK_JOBS=("Flickr GoogleLocal Reddit" "review LastFM" "Yelp" "YouTube Flights Wikipedia UCI" "flight" "coin" "WikiLink" "Taobao")
    for i in "${!CARDS[@]}"; do
        (
            export CUDA_VISIBLE_DEVICES="${CARDS[i]}"
            for ((j=i; j<${#RANK_JOBS[@]}; j+=${#CARDS[@]})); do
                read -r -a names <<< "${RANK_JOBS[j]}"
                "$PYTHON" -u -m round18.rank "${names[@]}" --batch "${BATCH:-8192}"
            done
        ) > "$OUT/logs/rank_$i.log" 2>&1 &
        pids+=("$!")
    done
    wait_jobs "${pids[@]}"
    "$PYTHON" -u -m round18.rank --export
fi

if [[ "$STAGE" == report || "$STAGE" == all ]]; then
    "$PYTHON" -u -m round18.report --export
    "$PYTHON" -u -m round18.sensitivity
    "$PYTHON" -u -m round18.audit
fi
if [[ "$STAGE" == figures ]]; then
    "${PLOT_PYTHON:-python3}" -m round18.figures
fi
if [[ "$STAGE" == package ]]; then
    "$PYTHON" -u -m round18.audit --package
fi
case "$STAGE" in
    fit|rank|report|figures|package|all) ;;
    *) printf 'Usage: %s [fit|rank|report|figures|package|all]\n' "$0" >&2; exit 2 ;;
esac
