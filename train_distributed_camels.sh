#!/usr/bin/env bash
# Two independent networks with shared OWP weights and basin-mean AORC.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin="${NEURALNGEN_PYTHON:-$HOME/miniconda3/envs/neuralhydrology/bin/python}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$python_bin" -u -m neuralngen.distributed train \
    configs/distributed_camels/11284400.json \
    configs/distributed_camels/14139800.json \
    runs/distributed_camels --device cuda "$@"
