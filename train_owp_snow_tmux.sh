#!/usr/bin/env bash
# Start or resume the 41-gauge OWP experiment in a detached session.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

session=owp_snow_v9
run=runs/owp_snow_distributed_v9
manifest=/data/ngen/owp_snow/manifest.json
python_bin="${NEURALNGEN_PYTHON:-$HOME/miniconda3/envs/neuralhydrology/bin/python}"

[[ -x "$python_bin" ]] || { echo "Missing Python executable $python_bin" >&2; exit 1; }
[[ -r "$manifest" ]] || { echo "Missing manifest $manifest" >&2; exit 1; }
if [[ -e "$run/holdout" ]]; then
    echo "Holdout results already exist in $run/holdout" >&2
    exit 1
fi
mkdir -p runs

tmux new-session -d -s "$session" -c "$PWD" bash -c '
    set -euo pipefail
    export PYTHONPATH="$PWD/src"
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    {
        date -Is
        "$1" -u scripts/train_owp_snow.py "$2" "$3"
    } 2>&1 | tee -a "$3.log"
' bash "$python_bin" "$manifest" "$run"

echo "Attach with tmux attach -t $session"
echo "Follow the log with tail -F $PWD/$run.log"
