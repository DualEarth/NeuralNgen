#!/usr/bin/env bash
# Run from any directory. The main manuscript remains the default.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1798416000}"
report_dir=../development_logs_and_review

typeset_pass() {
    local root=$1
    pdflatex -file-line-error -interaction=nonstopmode -halt-on-error \
        -output-directory=build "$root.tex" >"build/$root-pass.log" || {
        tail -n 25 "build/$root-pass.log"
        return 1
    }
}

build_paper() {
    local root=$1 destination="$1.pdf"
    if [[ $root == owp_report && -f $report_dir/verification/regional_report/render.py ]]; then
        "${REPORT_PYTHON:-/usr/bin/python3}" "$report_dir/verification/regional_report/render.py" \
            >build/appendix-pages.log
        destination="$report_dir/regional_training_report.pdf"
    fi
    typeset_pass "$root"
    bibtex "build/$root" >"build/$root-bibtex.log" || {
        cat "build/$root-bibtex.log"
        return 1
    }
    typeset_pass "$root"
    typeset_pass "$root"
    if grep -E 'Overfull|undefined|Rerun to get|multiply defined|Warning--|has been referenced but does not exist' \
        "build/$root.log" "build/$root-bibtex.log"; then
        return 1
    fi
    cp "build/$root.pdf" "$destination"
    printf 'Built %s\n' "$destination"
}

case "${1:-main}" in
    all)
        build_paper main
        build_paper technical_note
        build_paper owp_report
        ;;
    main|technical_note|owp_report) build_paper "${1:-main}" ;;
    *) printf '%s\n' 'Usage: bash compile.sh [main|technical_note|owp_report|all]' >&2; exit 2 ;;
esac
