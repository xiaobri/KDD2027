#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p _build
latexmk -pdf -interaction=nonstopmode -file-line-error -halt-on-error -outdir=_build main.tex
if grep -Eq 'Overfull|Float too large|undefined references|undefined citations|Missing character:|multiply defined' _build/main.log;then
    grep -aEn 'Overfull|Float too large|undefined references|undefined citations|Missing character:|multiply defined' _build/main.log
    exit 1
fi
cp _build/main.pdf main.pdf
