#!/usr/bin/env bash
# Run the development pilot first, then a fresh 41-gauge fit and spatial scoring.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python_bin="$HOME/miniconda3/envs/neuralhydrology/bin/python"
pilot=runs/owp_snow_pilot_v10
full=runs/owp_snow_distributed_v10
mkdir -p runs
exec 9>runs/owp_response_v10.lock
flock -n 9 || { echo "The response workflow is already running." >&2; exit 1; }
exec > >(tee -a "$full.log") 2>&1
trap 'rc=$?; echo "$rc" > "$full.status"; echo "Workflow exit code $rc at $(date -Is)"' EXIT
echo running > "$full.status"
echo "Starting OWP response workflow at $(date -Is)"
"$python_bin" -c 'import scipy.optimize, torch; print("GPU", torch.cuda.get_device_name(0))'
if [[ ! -f "$pilot/development_probes/protocol.json" ]]; then
    "$python_bin" -u scripts/verify_owp_snow_pilot.py --response "$pilot"
else
    echo "Pilot already complete in $pilot"
fi
if [[ ! -f "$full/holdout/provenance.json" ]]; then
    echo "Starting 41-gauge training and frozen spatial evaluation at $(date -Is)"
    "$python_bin" -u scripts/train_owp_snow.py --response
else
    echo "Full training and scoring already complete in $full"
fi
