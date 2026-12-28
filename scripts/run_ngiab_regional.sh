#!/usr/bin/env bash
# Run inside tmux. A repeat launch resumes or verifies the completed results.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python_bin="$HOME/miniconda3/envs/neuralhydrology/bin/python"
run=runs/ngiab_regional_v1
mkdir -p runs
exec 9>"$run.launch.lock"
flock -n 9 || { echo "NGIAB regional workflow already running." >&2; exit 1; }
if [[ $# -eq 1 && $1 == --prepare ]]; then
    run="$run.prepare"
elif [[ $# -ne 0 ]]; then
    echo "Usage: bash scripts/run_ngiab_regional.sh [--prepare]" >&2
    exit 2
fi
exec > >(tee -a "$run.log") 2>&1
trap 'rc=$?; echo "$rc" > "$run.status"; echo "Workflow exit code $rc at $(date -Is)"' EXIT
echo running > "$run.status"
echo "Starting NGIAB regional workflow at $(date -Is)"
if [[ ! -e "$run/holdout" ]]; then
    "$python_bin" -c 'import netCDF4, torch; from cuda import bindings; print("GPU", torch.cuda.get_device_name(0))'
fi
"$python_bin" -u scripts/train_ngiab_regional.py "$@"
