#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${LP_ROOT:?Set LP_ROOT to the experiment data directory}"
export PYTHONPATH="$LP_ROOT/vendor/TGB:$LP_ROOT/vendor/TGB-Seq:$LP_ROOT/.deps${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1
export PATH="/usr/local/cuda/bin:$PATH"
PYTHON="${PYTHON:-python3}"
PLOT_PYTHON="${PLOT_PYTHON:-/usr/bin/python3}"
OUT="$LP_ROOT/runs/round20"
mkdir -p "$OUT/logs"
GRAPHS=(UCI Wikipedia Reddit Flights LastFM review flight WikiLink coin GoogleLocal Yelp Taobao Flickr YouTube)
STAGE="${1:-all}"
case "$STAGE" in
    prepare|sweep|report|finish|export|watch|status|all) ;;
    *) printf 'Usage: %s [prepare|sweep|report|export|finish|watch|status|all]\n' "$0" >&2; exit 2 ;;
esac
if [[ "$STAGE" == prepare || "$STAGE" == all ]]; then
    ./round19/run.sh sources
    "$PYTHON" -u -m round20.prepare "${GRAPHS[@]}"
    "$PYTHON" -u -m round20.validation "${GRAPHS[@]}"
    "$PYTHON" -u -m round20.val_tgb review coin flight
fi
if [[ "$STAGE" == sweep || "$STAGE" == all ]]; then
    "$PYTHON" -u -m round20.sweep
fi
if [[ "$STAGE" == status ]]; then
    "$PYTHON" -u -m round20.status
    cat "$OUT/PROGRESS.md"
fi
if [[ "$STAGE" == watch ]]; then
    "$PYTHON" -u -m round20.status --watch
fi
if [[ "$STAGE" == report || "$STAGE" == finish || "$STAGE" == all ]]; then
    "$PYTHON" -u -m round20.audit
    "$PYTHON" -u -m round20.report
    "$PYTHON" -u -m round20.replay
    if [[ ! -s "$OUT/review.csv" ]]; then
        CUDA_VISIBLE_DEVICES="${GPU:-0}" "$PYTHON" -u -m round20.review
    fi
fi
if [[ "$STAGE" == export || "$STAGE" == finish || "$STAGE" == all ]]; then
    "$PLOT_PYTHON" -m round20.figures
    "$PYTHON" -m round20.document
    "$PLOT_PYTHON" -m round20.render
    "$PYTHON" -m round20.package
fi
