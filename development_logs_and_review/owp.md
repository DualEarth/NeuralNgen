# OWP catchment LSTM and checkpoint verification

20 December 2026, 19:56–20:03 UTC. The reference implementation was the user's local NOAA-OWP LSTM checkout at revision `9d21f2c2a5c93dae8a33796ed9bf63b790762e3c`. NeuralNgen started from `bc78ac8ce4cc7ab86c808fe01ee311b2d694f738`. Work here adds `src/neuralngen/distributed/owp.py` and `tests/test_distributed_owp.py`. The upstream checkout and all original training weights were left intact.

## What the distributed model can learn

The reference network was trained on **area-normalized observed streamflow at basin outlets**. That target includes catchment response and travel through the channel system. Distributed routing requires **incremental lateral contributions** from the land attached to each simulated reach. The imported weights check deployment compatibility. The training command initializes fresh parameters with a fixed seed. They give no assurance that their local outputs are the true lateral contributions. Applying travel time again can delay peaks twice. Compare routed and unrouted hydrographs against held-out gauges and inspect timing, bias and volumes before operational use.

For a one-hour step, let the network produce depth d in mm over the incremental divide area A in km². Its local volume is 1000 d A m³. Supply a mean lateral flux of d A / 3.6 m³/s to the channel. For example, 1 mm over 3.6 km² adds 3600 m³ during an hour. Never multiply local depth by an upstream cumulative area. Upstream flow enters through channel connectivity. Cumulative gauge area is appropriate only for conversions of total outlet observations. Compare gauge observations against the combined routed flow, and define explicitly whether the gauge refers to a reach outlet or a nexus containing several outlets.

Use the signed linear output for loss terms that penalize unphysical negative predictions. The deployment and routing paths always apply a nonnegativity clamp **after** inverse scaling. A loss computed only through the clamp has zero derivative for negative raw values. An independently conservative router still cannot enforce a land-surface water balance in this empirical network.

## Source review and engineering decisions

| Reference in the OWP checkout | Finding and decision |
|---|---|
| `lstm/nextgen_cuda_lstm.py` | One time-major PyTorch LSTM and one linear head. Its one-site, one-hour inference path runs with float32 weights. NeuralNgen uses its existing batch-first NgenLSTM with the same parameter shapes for all sites. |
| `lstm/bmi_lstm.py` lines 73–110, 142–198, 220–282 | The BMI advertises eight atmospheric fields. The trained checkpoint selects two of those fields and exactly two static inputs. The configured order defines columns. Load the named scalar values independently of YAML key order. Reject a swapped column order, a different target, a nonlinear output or incompatible weights. |
| `lstm/bmi_lstm.py` lines 286–364 and 388–478 | Each member starts with zero hidden and cell states. Normalize before LSTM evaluation. Convert the standardized linear output to physical depth before clipping. The timestep is fixed at 3600 seconds. Upstream averages outputs over ensemble members. This implementation trains and exports one model at a time. |
| `lstm/base.py`, `lstm/model_state.py`, `lstm/bmi_lstm.py` lines 479–626 | The reference BMI exposes scalar arrays, in-place updates and pointer access. Recurrent state lives on each ensemble member. The shared PyTorch network therefore accepts and returns explicit per-site state. Never store site-specific hidden tensors on a shared model instance. |
| `trained_neuralhydrology_models/*/config.yml` and `train_data/train_data_scaler.yml` | The checked-in AORC run lists 515 basins, 126 hidden units, forget bias 3, training head dropout 0.4 and one output. It used 999 input hours and supervised the last output. These sampling choices do not constrain inference. NeuralNgen trains on sequences with explicit state and applies dropout only in training. |
| `tests/test_model_state.py` and `tests/integration_test.py` | The upstream tests cover container behavior and the first 24 outputs for a single sample. The new parity test also compares final hidden and cell tensors and exercises the exported artifact through the unmodified upstream BMI. |
| `lstm/run_*.py`, `tests/run_lstm_bmi_AORC.py`, `doc/How_to_Run_LSTM_in_NextGen.txt` and `ngen_files/data/lstm/` | Older examples reference configuration names, APIs or model directories absent from this checkout. The executable BMI and actual packaged checkpoint determined the implementation. The sample realization uses volumetric flow as main output. Inspect the host's own conversion from depth to flow before reusing that setting. |

### Fixed feature contract

| Input or output | Units | OWP binding |
|---|---|---|
| APCP_surface | mm per hour | atmosphere_water__liquid_equivalent_precipitation_rate |
| TMP_2maboveground | K | land_surface_air__temperature |
| elev_mean | m | basin__mean_of_elevation |
| slope_mean | m/km | basin__mean_of_slope |
| QObs(mm/h) | mm per hour | Trained area-normalized discharge target |
| land_surface_water__runoff_depth | m | Nonnegative depth accumulated over the hour |
| land_surface_water__runoff_volume_flux | m³/s | Mean local flow over the hour |

HydroSHEDS and OWP sources need to yield comparable area-averaged terrain properties for the same local polygon. Hillslope in m/km and channel bed slope in m/m have distinct roles. Document each product's units and aggregation method before training. An elevation or slope unit error survives a shape check. The upstream crosswalk can represent six additional meteorological forcings, but using them would require additional input weights, matching scaler statistics, BMI wiring and a newly trained model. No extra runtime choices were added.

### Bundle format and state ownership

The [three-hour review](distributed_review.md) extended import to both alternate hourly target spellings the reference reader supports, `QObs(mm/hr)` and `qobs_mm_per_hour`. The exporter always uses `QObs(mm/h)`. Daily targets remain incompatible. New selected models store a separate `selection.json` alongside the OWP files. Its digest links the metadata to the named parameter and scaler values. Keep this file together with the bundle when relocating it. A standalone OWP model may have no selection history. In that case, establish its training period independently before measuring test performance.

`OWPLSTM.from_owp(path)` takes the **training config** adjacent to the model file. It reads `model_epochNNN.pt` using the config's epoch number, and `train_data/train_data_scaler.yml`. It resolves both relative to that config, so a moved folder can be read independently of the training workstation. The loader uses YAML safe mode, PyTorch CPU weights-only loading, six expected parameter names and explicit shape and finiteness checks. The reference weights are float32. Scalers are retained as double-precision registered buffers, with normalized values cast at the LSTM boundary. Inference loading preserves CPU random state and calls `eval()`. Call `train()` before fitting.

The network accepts raw forcings [site, hour, 2], static attributes [site, 2] and an optional pair of states [1, site, hidden]. Its return values are local depth [site, hour] and the updated state pair. Keep the same site order or permute the state pair with the rows. For each scored split, rebuild both states from prior forcing under the selected weights. The standard workflow rejects forcing gaps. The caller chooses where to detach for truncated backpropagation. The class holds no mutable per-site recurrent state.

`model.export_owp(run_dir, epoch=9)` publishes a three-file **inference** bundle. It maps the linear head to the exact NeuralHydrology names `head.net.0.weight` and `head.net.0.bias`. The remaining four LSTM parameter names carry over unchanged. It writes files to a staging directory before renaming, refuses an existing nonempty destination and returns the training-config path. Supply that path as `train_cfg_file` in a catchment initialization file. The original OWP component resolves `run_dir` against the process working directory. Export uses the absolute destination. When moving the bundle for use in that original component, regenerate it at the destination or update `run_dir` to match. The export contains no optimizer, records of station splits or routing state. Keep a training checkpoint separately.

## Verification record

The CPU checks used the local neuralhydrology Python environment and one OpenMP thread. No GPU training or external dataset download was needed. For optional direct parity, make bmipy, PyYAML and h5py importable and set OWP_LSTM_ROOT to a trusted clone. The optional test imports the clone's Python code. The standard tests use synthetic inputs and do not read another repository.

```bash
# From NeuralNgen, with the appropriate Python environment activated
OWP_LSTM_ROOT="$HOME/lstm_owp" OMP_NUM_THREADS=1 \
  python -B -m pytest -q -W error -p no:cacheprovider tests/test_distributed_owp.py

# Upstream checks from the original checkout with its netCDF4 dependency
cd "$HOME/lstm_owp"
OMP_NUM_THREADS=1 python -B -m pytest -q -p no:cacheprovider tests/test_model_state.py tests/integration_test.py
```

1. The upstream checkout passed all 7 selected tests. PyTorch read 66,655 parameters from epoch 9. The input weight shape was [504, 4], recurrent weights [504, 126], two biases of length 504, head [1, 126] and scalar bias.
2. All 14 NeuralNgen OWP cases passed with the optional external test enabled and warnings treated as errors. They included a hand-calculated one-unit network, two-site permutation and chunk equivalence, backward flow through state carry, negative-output gradients, relocated bundles, bad scalers, bad shapes, incompatible metadata, nonfinite weights and failed export protection. Ruff formatting and lint checks passed.
3. A single 24-hour forward call reproduced the unmodified one-hour-at-a-time BMI for the original weights. Maximum absolute depth difference was 3.44 × 10⁻⁹ mm/h or less. Final hidden and cell tensors agreed exactly on this CPU. Re-export as epoch 11 also passed the same upstream run, including depth and volumetric flux checks.
4. The upstream example uses the forcing index for gauge 02064000 while the YAML contains basin ID 12010000. Its NLDAS sample temperature ranges from −27.69 to 38.43 across the file, consistent with °C. The BMI declares kelvin and the AORC training scaler centers temperature at 284.62 K. The parity check deliberately repeats the published sample values. Separately adding 273.15 to that sample's temperatures in **both** implementations gave maximum absolute depth difference below 6.76 × 10⁻⁹ mm/h and exact final states. Neither test measures forecast skill.
5. The local netCDF4 binary emitted a NumPy ABI warning on strict import. The NetCDF sample uses HDF5 storage. The optional parity test reads its raw sample arrays using h5py, avoiding that ABI combination. No warning was suppressed. The production model has no h5py, netCDF4 or sibling-repository dependency.

These checks establish software and units compatibility for one hourly architecture. Assess routing identifiability, field quality, generalization and the effect of changing terrain datasets with held-out observations before using the model for forecasts.
