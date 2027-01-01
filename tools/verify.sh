#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
PYTHON="${PYTHON:-python3}"
PACK="$(realpath "${1:?Provide the path to round39-results.zip}")"
TMP="$(mktemp -d)"
trap 'rm -rf -- "$TMP"' EXIT
unzip -q "$PACK" -d "$TMP"
BASE="$TMP/round39-results"
(cd "$BASE" && sha256sum -c --quiet SHA256SUMS)
mkdir -p "$TMP/again"/{src,final}
cp -r "$BASE"/{out,prior} "$TMP/again/"
cp experiments/round39/src/{stats,diag,recovery}39.py "$TMP/again/src/"
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for step in stats diag recovery;do
    "$PYTHON" "$TMP/again/src/${step}39.py"
done
for f in "$BASE"/final/*.csv;do
    cmp "$f" "$TMP/again/final/$(basename "$f")"
done
"$PYTHON" "$ROOT/tools/tables.py" "$BASE" --dest "$TMP/tables"
"$PYTHON" "$ROOT/tools/check_claims.py" "$BASE"
diff -ru paper/tables "$TMP/tables"
echo 'CSV recomputation and paper table checks passed.'
