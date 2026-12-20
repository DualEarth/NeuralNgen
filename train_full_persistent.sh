#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin="${NEURALNGEN_PYTHON:-$HOME/miniconda3/envs/neuralhydrology/bin/python}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$python_bin" -u -m neuralngen.training.train \
    --config configs/config_hourly_full_persistent.yml "$@"
