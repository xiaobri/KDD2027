#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${LP_ROOT:?Set LP_ROOT to the existing external experiment directory}"
export PYTHONPATH="$LP_ROOT/vendor/TGB:$LP_ROOT/vendor/TGB-Seq:$LP_ROOT/.deps${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1
PYTHON="${PYTHON:-python3}"
PLOT_PYTHON="${PLOT_PYTHON:-python3}"
OUT="$LP_ROOT/runs/round19"
mkdir -p "$OUT/logs" "$OUT/sources"

checkout_source() {
    local repository="$1" revision="$2" folder="$OUT/sources/${1##*/}"
    if [[ ! -d "$folder" ]]; then
        git clone "https://github.com/$repository.git" "$folder"
        git -C "$folder" checkout --detach "$revision"
    fi
    [[ "$(git -C "$folder" rev-parse HEAD)" == "$revision" ]] || {
        printf 'Unexpected source revision in %s\n' "$folder" >&2
        return 1
    }
}

stage="${1:-all}"
case "$stage" in
    sources|prepare|sweep|report|figures|diagnostic|package|all) ;;
    *) printf 'Usage: %s [sources|prepare|sweep|report|figures|diagnostic|package|all]\n' "$0" >&2; exit 2 ;;
esac
if [[ "$stage" == sources || "$stage" == all ]]; then
    checkout_source luyi256/CRAFT 81590a78dddf1f0f589bc710fec2effd83f6cd5a
    checkout_source yule-BUAA/DyGLib 3aacc36b94b8d2d8293d70a74fdf6d39089b4163
fi
if [[ "$stage" == prepare || "$stage" == all ]]; then
    "$PYTHON" -u -m round19.prepare UCI Wikipedia Reddit LastFM Flights GoogleLocal Yelp \
        Taobao Flickr YouTube WikiLink review coin flight
fi
if [[ "$stage" == sweep || "$stage" == all ]]; then
    "$PYTHON" -u -m round19.sweep
fi
if [[ "$stage" == report || "$stage" == all ]]; then
    "$PYTHON" -u -m round19.report --export
    "$PYTHON" -u -m round19.audit
    "$PYTHON" -u -m round19.exposure
fi
if [[ "$stage" == figures || "$stage" == all ]]; then
    "$PLOT_PYTHON" -m round19.figures
fi
if [[ "$stage" == diagnostic ]]; then
    "$PYTHON" -u -m round19.fresh prepare
    for seed in 0 1 2 3 4; do
        CUDA_VISIBLE_DEVICES="${GPU:-0}" "$PYTHON" -u -m round19.fresh run --seed "$seed"
    done
    "$PYTHON" -u -m round19.fresh export
fi
if [[ "$stage" == package ]]; then
    "$PYTHON" -m round19.package
fi
