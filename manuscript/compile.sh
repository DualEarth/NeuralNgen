#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
typeset_pass() {
    pdflatex -file-line-error -interaction=nonstopmode -halt-on-error -output-directory=build main.tex >build/pass.log || {
        tail -n 25 build/pass.log
        return 1
    }
}
typeset_pass
bibtex build/main >build/bibtex.log
typeset_pass
typeset_pass
if grep -Eq 'undefined references|undefined citations|Overfull|Rerun to get cross-references right' build/main.log; then
    grep -E 'undefined references|undefined citations|Overfull|Rerun to get cross-references right' build/main.log
    exit 1
fi
cp build/main.pdf main.pdf
