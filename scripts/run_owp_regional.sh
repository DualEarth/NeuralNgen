#!/usr/bin/env bash
# Launch or resume the fixed regional fit, then score the frozen spatial holdout once.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python_bin="$HOME/miniconda3/envs/neuralhydrology/bin/python"
full=runs/owp_snow_distributed_v11
mkdir -p runs
exec 9>runs/owp_regional_v11.lock
flock -n 9 || { echo "The v11 workflow is already running." >&2; exit 1; }
exec > >(tee -a "$full.log") 2>&1
trap 'rc=$?; echo "$rc" > "$full.status"; echo "Workflow exit code $rc at $(date -Is)"' EXIT
echo running > "$full.status"
echo "Starting regional workflow at $(date -Is)"
if [[ ! -e "$full/holdout" ]]; then
    "$python_bin" -c 'import netCDF4, torch; from cuda import bindings; print("GPU", torch.cuda.get_device_name(0))'
fi
"$python_bin" -u scripts/train_owp_snow.py --regional
