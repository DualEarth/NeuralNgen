#!/usr/bin/env bash
# Run from NeuralNgen. The scratch checkout must match the local NextGen revision.
set -euo pipefail
base=$PWD/runs/regional_v11
src=$base/.troute
test "$(git -C "$src" rev-parse HEAD)" = 6f8033b713f5c8ce4a59ef20b93851500a79c12c
kernel=$src/src/fortran_routing/mc_pylink_v00/MC_singleSeg_singleTS
driver=$PWD/development_logs_and_review/verification/regional_transfer/transfer.f90
mkdir -p "$base/transfer"
cd "$base/transfer"
gfortran -O2 -finit-real=zero -fPIC -shared -fcheck=bounds "$kernel/varPrecision.f90" \
  "$kernel/MCsingleSegStime_f2py_NOLOOP.f90" "$kernel/pyMCsingleSegStime_NoLoop.f90" \
  "$driver" -o network_init.so
sha256sum "$kernel/varPrecision.f90" "$kernel/MCsingleSegStime_f2py_NOLOOP.f90" "$driver"
