# The reviewed regional code loads the original pass 14 weights

28 December 2026, Central time. The experiment is `runs/ngiab_regional_v1`. The review used the completed fit and frozen scores. All 60 source watersheds passed the revised input checks. The selected weights, scalers and reported scores remain unchanged.

## The checksums identify the reviewed files

Run these commands from the repository root in the NeuralNgen environment.

```sh
review=development_logs_and_review/verification/lockdown
python -B "$review/check_snapshot.py" --require-model
```

The [checker](check_snapshot.py) reads files locally and runs on CPU. It verifies each checksum list against its stored digest before checking the SHA-256 of each listed file. It loads the selected export, checks the recorded selection against the fit signature and compares a digest of the loaded weights and scaler tensors with the handoff record. Pass 14 was the third evaluation, hence `epoch-003`.

| Record | Contents |
|---|---|
| [sources.sha256](sources.sha256) | 42 package files, 16 workflow files, 28 tests and fixtures, five audit scripts, the station registry and package metadata |
| [export.sha256](export.sha256) | Original `config.yml`, `model_epoch003.pt` and `train_data/train_data_scaler.yml` relative to `epoch-003/` |
| Local selection records | `best.json`, `handoff.json` and `epoch-003/selection.json` identify the selected pass and fit |
| [integration.log.txt](integration.log.txt) | Exact copy of the completed test log |

The recorded tensor digest is `7990756585dfff530f5cbf0e441a5d5b0b4d5f3f202df774b2a86e770b32714f`. The original file hashes also capture the configuration's absolute `run_dir`. The [handoff check](../ngiab_handoff/README.md) tests a relocated three-file copy with a new `run_dir`.

An archive with the same relative paths and bytes works without Git metadata. Omit `--require-model` to check a source archive with Python's standard library when the run directory is absent. The script explicitly reports the skipped model check. A partial run fails. For a source check alone, run `sha256sum --check "$review/sources.sha256"`. Keep the archived lists with the reviewed source. Compare discrepancies against that copy before creating a new snapshot.

## Launch checks enforce the collection rules

[The regional loader](../../../scripts/ngiab_cases.py) now checks the UTC record boundaries, USGS discharge parameter `00060`, units `m^3/s` and the hour-start weather marker. Each of the fitting and validation periods must contain at least 80% finite hourly observations and two distinct finite flows. Missing values retain their original timestamps and masks. The [regression tests](../../../tests/test_train_ngiab_regional.py) reject nine malformed cases. Two controls change only test-period flow coverage or variation and still pass.

The source loader accepted 2,888 divides with 2,024,253 valid fitting and 508,698 valid validation gauge hours. The role and topology check covered all 80 watersheds. Scaling, gradient updates and selection used only the 60 sources. The frozen scoring workflow applies the same input checks to the 20 reserve records after selection. We preserved the training equations, state handling, router and checkpoint ranking.

## The recorded fit and test suite passed verification

The completed-run check reproduced the effective source signatures, checkpoint choice and holdout summary. The [score audit](../ngiab_result/README.md) details the 179 inputs and 22 outputs checked. The 20 withheld gauges had median hourly NSE 0.604820 and median absolute volume bias 17.015875% from October 2023 through May 2024. Twelve met both thresholds.

| Check | Outcome |
|---|---|
| Four focused test modules covering launch, scoring, fitting and the archive | 43 passed |
| Full suite with GPU, native NextGen, NGIAB modules and OWP BMI | 633 passed in 214.66 s, 14 PyTorch deprecation warnings |
| Ruff 0.17.8 lint and format on `src tests analysis scripts` | 120 files passed |
| Bash syntax with `bash -n` | Six launchers passed |
| Wheel installation outside the source tree | All 45 Python and CUDA files matched the source |
| Snapshot verification | 93 source files, three export files and the tensor digest matched |

We built `neuralngen-0.1.0-py3-none-any.whl` in a temporary copy with `python -m pip wheel --no-index --no-deps --no-build-isolation --no-cache-dir .`. An isolated interpreter imported the installed distributed trainer and CUDA loader and found the packaged `_routing.cu` resource. In-memory failure checks rejected truncated lists, a changed registry, changed weights and a different expected model digest.

The run recorded seed 101, GPU device `cuda:0` for training and routing, IEEE cuDNN recurrent precision, PyTorch 2.11.0+cu128, NumPy 2.2.5 and pandas 2.3.3. Both Python environments used Python 3.10.20 and pytest 9.0.2. The snapshot check used an environment with netCDF4 1.7.2, ruamel.yaml 0.18.16 and cuda-bindings 12.9.4.

The full test command used the following local host paths. Substitute equivalent paths for a different installation.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HOST_TMP=/tmp/neuralngen-host-paWJFjUE
export NGEN_EXE="$HOST_TMP/run-nextgen" NGEN_PYTHONHOME="$HOME/miniconda3"
export NGEN_SAMPLE="$HOME/ngen/data/gauge_01073000" OWP_LSTM_ROOT="$HOME/lstm_owp"
export UDUNITS2_XML_PATH="$HOST_TMP/units/usr/share/xml/udunits/udunits2.xml"
export PYTHONPATH="$PWD/src:/tmp/coastal-bmi-CKYUv4Qq:$HOME/NGIAB_data_preprocess/modules"
runs/carmel/prep-env/bin/python -B -m pytest -q -rs -p no:cacheprovider --tb=short --durations=6
```

## Limitations define the scope of the snapshot

The checksums represent the review date. They cover listed files only. They establish consistency with this archive given a trusted copy of the checker. They cannot establish the exact source tree at the historical launch or guarantee identical retraining across drivers and libraries. Raw inputs, external repositories and run artifacts remain separate. The test warnings concern deprecated `torch.jit.script_method` calls.

Eight months of withheld discharge constrain conclusions about flood peaks and longer records. Outlet agreement alone cannot identify runoff error at each divide. The [terrain audit](../ngiab_terrain/README.md) describes extrapolation beyond the source range. The [interface tests](../ngiab_handoff/README.md) assess local runoff transfer. OWP channel routing requires a separate comparison.
