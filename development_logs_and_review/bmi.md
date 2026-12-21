# Catchment BMI deployment and native checkpoint verification

20 December 2026, UTC. This record covers `src/neuralngen/distributed/bmi.py`, `src/neuralngen/distributed/_bmi_state.py` and `tests/test_distributed_bmi.py`. [Distributed journal](distributed.md) records engine build details and [OWP model notes](owp.md) cover the weights, scalers and training implications. All work here used CPU inference, isolated temporary files and the local source revisions recorded below. No changes were made to the reference projects, real fabric, downloaded data or training runs.

## 19:56–20:00 · Trace the integration boundary

| Local revision | Source reviewed | Consequence for this implementation |
| --- | --- | --- |
| `lstm_owp` at `9d21f2c` | `lstm/bmi_lstm.py` including the variable mappings, ensemble member scaling, model update, clipping, units, array accessors and grid. Also `tests/integration_test.py` and `bmi_config_files/02064000_nh_NLDAS_hourly.yml` | One catchment per BMI instance. Two dynamic features and two static attributes feed the hourly model. Expose runoff depth and mean volumetric rate. Use the same scalar grid and one-element arrays. |
| `ngen` at `8ccd19b` | `src/bmi/Bmi_Py_Adapter.cpp`, `include/bmi/Bmi_Py_Adapter.hpp` and `src/realizations/catchment/Bmi_Module_Formulation.cpp` | Python class must have a no-argument constructor. Model initialization reads one filename. The adapter marshals values according to reported type, item size and byte count. Persistent NumPy buffers are necessary because the host can retain pointers. |
| Same `ngen` | `src/core/catchment/HY_CatchmentArea.cpp` and `include/simulation_time/Simulation_Time.hpp` | NextGen obtains a depth, multiplies by local area and divides by elapsed seconds. Its output count includes both endpoint timestamps. |
| Same `ngen` | `include/forcing/AorcForcing.hpp` and `include/forcing/CsvPerFeatureForcingProvider.hpp` | The default unit for a bare APCP_surface field is kg/m². Explicit CSV units override this metadata. The provider's record_duration needs at least two records. |
| `NGIAB_data_preprocess` at `684e173` | `modules/data_processing/forcings.py`, `modules/data_processing/create_realization.py` and `tests/golden/realization/lstm-py.json` | Preprocessing emits NetCDF with hourly APCP_surface and precip_rate in mm/s. Its Python LSTM uses runoff depth as the main result. A standalone hourly BMI can use a single bmi_python formulation. |

### Values exchanged with NextGen

| Direction | BMI name | Units | Source or interpretation |
| --- | --- | --- | --- |
| In | `atmosphere_water__liquid_equivalent_precipitation_rate` | mm h-1 | APCP_surface for one hour |
| In | `land_surface_air__temperature` | K | TMP_2maboveground. This is kelvin, equivalent to the reference BMI's degK spelling. |
| Out | `land_surface_water__runoff_depth` | m | **Main output.** Local hourly depth in mm divided by 1,000 |
| Out | `land_surface_water__runoff_volume_flux` | m3 s-1 | Diagnostic. Local mm/h multiplied by incremental area in km² and divided by 3.6 |

The basin area in each JSON must agree with the fabric area used by NextGen. A cumulative upstream area would count the same water at multiple reaches. Feeding the diagnostic volume flux into a depth-based formulation would apply another unit conversion. The generated realization selects depth explicitly. The channel solver receives lateral contributions in a separate step. NextGen nexus output alone represents the local contributions the engine gathered at the nexus. It does not establish channel travel times.

## 20:00–20:03 · Implement one common inference path

`CatchmentBMI` derives from `bmipy.Bmi`. The controller chooses the corresponding exported OWP bundle once and validates the physical inputs at the boundary. The trained network runs in evaluation mode with gradient recording disabled. Static features are elevation in metres and slope in metres per kilometre, in that order. Elevation may be negative. Area must be positive and slope nonnegative. Set both dynamic values before the first update. NaNs signal unset forcing. The model rejects nonfinite values, negative precipitation and nonpositive kelvin temperatures. It cannot infer a unit from a plausible positive number.

All four physical variables are one-element float64 arrays on scalar grid 0. Rank, size and node count are 1, as in the local OWP implementation. A scalar has no mesh or map coordinates. Geometry queries raise NotImplementedError. Indexed access accepts the sole index [0]. The caller can write to an input array directly or use set_value. A copied value is independent of subsequent updates. A pointer remains valid until finalize or reinitialization.

The trainable `OWPLSTM` type is shared with the trainer. A weak cache keyed by resolved model config path shares frozen inference parameters among divides in a process. Treat a deployed bundle as immutable for that process. Each instance owns its inputs, outputs, static vector, hidden state, cell state, elapsed time and optional snapshot. Releasing the last instance permits cached weights to be collected. This design reduces duplication within a Python interpreter. It still performs a scalar CPU model call per divide per hour. Large-domain efficiency must be benchmarked separately.

Each update advances 3,600 seconds. `update_until` accepts a whole-hour target at or after the current time and holds the current forcing constant across those steps. For varying weather use one update per hour. The generated `hours` field bounds each run. A hand-built config without it uses the reference model's effectively open end time. The JSON field `train_cfg_file` is a single path to an OWP model config. Relative paths are resolved from the JSON parent. This adapter supports the selected hourly OWP architecture and one weight bundle. The upstream implementation also has configurations outside this scope.

### Export and run

A fresh realization can be generated from the same case manifest and exported deployment config used for inference. Use a Python-enabled NextGen executable with its embedded interpreter able to import NeuralNgen, PyTorch, pandas and bmipy. Set NGEN_EXE to the executable. Supply actual GeoJSON files whose IDs and local areas coincide with the case.

```bash
python -m neuralngen.distributed realization case.json model/config.yml deployment
"$NGEN_EXE" catchment.geojson all nexus.geojson all deployment/realization.json
```

The equivalent Python call uses `write_realization(directory, model_config, domain.records(), domain.times, domain.forcing.numpy())`. Site order must match forcing row order. Forcing shape is [divide, hour, 2]. A timezone-aware index is converted to UTC. A naive index is interpreted as UTC. Each timestamp labels the beginning of the simulated hour. Four rows labelled 21:00, 22:00, 23:00, 00:00 require start_time 21:00 and end_time 00:00, with the calendar date advanced once. The model clock advances by four hours.

The exporter validates the grid, values, catchment identifiers, attributes and model bundle. It writes one BMI JSON and one forcing CSV per divide, a realization JSON and an empty outputs directory. It accepts unrelated input files in the deployment root. Existing realization.json or nonempty bmi, forcing or outputs directories are refused to protect experiments. For a fresh directory all files are prepared together and the directory is renamed when complete. In an existing project directory, the exporter publishes the realization manifest last. If publishing into an existing directory fails partway through, check for leftover folders before retrying. The CLI also writes feature selectors. A new test, prediction or routed output directory appears only after all its files are ready, including channel.bin for routing. The generated paths are absolute, so regenerate the realization after moving its directory or model. The regex anchors on the complete divide ID, keeping cat-1 separate from cat-10. No hydrofabric geometry is generated.

## 20:03–20:06 · Native serialization and independent continuity check

Reviewed `ngen/doc/BMI_SERIALIZATION_PROTOCOL.md` v0.2, `ngen/doc/NGEN_SERIALIZATION.md`, the Python adapter's typed calls and the restore path in Bmi_Module_Formulation.cpp. The engine probes exact reserved names with get_var_units. It forwards the actions to the Python object and recalculates the forcing offset after a successful restore. Reserved variables stay out of the public input/output lists.

| Reserved BMI name | NumPy type | Units | Purpose |
| --- | --- | --- | --- |
| `ngen::serialization_create` | int32 | ngen::trigger | Freeze a snapshot of the current state |
| `ngen::serialization_size` | int64 | bytes | Report the captured length or prepare for exactly that length |
| `ngen::serialization_state` | uint8 | ngen::opaque | Copy the state bytes or apply a complete snapshot |
| `ngen::serialization_free` | int32 | ngen::trigger | Release the buffer, preserving the live model |

The original private NGL1 record uses little-endian data. The calendar-aware NGL2 record introduced in the [three-hour review](distributed_review.md) keeps the same length and also binds the next UTC hour to the identity digest. Generated configurations include `start_time` and `model_sha256`. Use the generated per-catchment configurations with the matching realization. The 76-byte header includes version, identity digest, elapsed seconds, current inputs and both outputs. It precedes the float32 hidden and cell vectors and a 32-byte checksum. A model with 126 cells needs 1,116 bytes per divide, plus the framework's own record metadata. The identity binds model parameters, all scalers, basin identifier, incremental area, elevation and slope. Relocation does not change identity. The buffer is allocated only when requested and has a model-derived length. A malformed size cannot dictate an arbitrary allocation. Validation precedes mutation of the running model. Checksums detect accidental damage, without providing authentication.

NextGen owns the archive and the selection of records. For a final-step checkpoint add the following top-level entry to the first realization.

```json
{"serialization": {"path": "/absolute/path/warm.ckpt", "save": {"frequency": -1, "fatal": true}}}
```

Use a second realization covering the next contiguous forcing window. Its first timestamp is one hour after the first run's last timestamp. Select the saved state using the top-level entry below.

```json
{"serialization": {"path": "/absolute/path/warm.ckpt", "restore": {"step": "latest", "fatal": true}}}
```

The BMI exposes the restored elapsed clock and extends its end by the second realization's duration. The engine re-anchors this clock to the new forcing start. NGL2 rejects a gap or an overlap between the captured next UTC hour and the new configuration's starting hour. Older NGL1 archives work only with calendar-free configurations. They have a relative clock and cannot check calendar continuity. Neither format identifies the forcing file contents. A caller must pair the archive with the correct next forcing window. This is a catchment restart. Channel water storage, discharge, optimizer and training progress require their own state.

The native regression invokes three separate C++ processes. The first runs all four hours on a synthetic catchment. The second saves after two hours. The third restores and simulates the next two hours. Concatenated timestamp, depth and volume flux columns matched the continuous run exactly, including the leap-day midnight crossing. The test also verifies a nonempty archive and checks the engine log for unit conversion failures. This exercises real host dispatch and restore ordering.

## 20:06–20:12 · Adversarial checks, corrections and evidence

* A direct read-only comparison with `lstm_owp/lstm/bmi_lstm.py` used its published hourly configuration, the bundled OWP epoch and sample series for gauge 02064000. The maximum absolute differences over the first 24 raw hourly inputs were 3.44 × 10⁻¹² m and 3.39 × 10⁻⁷ m³/s. Initial depth was 0.00022876200079917909 m here and 0.0002287620009155944 m upstream.
* The filename and forcing ID 02064000 differ from the YAML's basin ID 12010000. The sample temperature range over the first 1,008 hours was −10.73 to 20.62, with missing unit metadata and an AORC training mean of 284.62 K. For a separate sensitivity check, adding 273.15 to the temperatures in both programs yielded differences below 6.99 × 10⁻¹² m and 7.34 × 10⁻⁷ m³/s over 1,008 updates. That conversion was an explicit experiment. The code makes no automatic assumption about input units. Neither comparison establishes hydrological skill.
* Four-hour native tests used the OWP bundle with local area 20 km², elevation 300 m and slope 30 m/km. Explicit CSV headers APCP_surface[mm h-1] and APCP_surface[mm h^-1] agreed exactly. Replacing those values with the equivalent precip_rate divided by 3,600 and updating variables_names_map produced the same native outputs for both a bare precip_rate column and precip_rate[mm s^-1]. A bare APCP_surface caused a unit-conversion warning and the provider fell back to the numeric value. Generated CSV headers always carry units. NGIAB preprocessing writes NetCDF. The NeuralNgen loader reads those data before CSV export. The native build used here did not include NetCDF support.
* A valid pandas index with second precision failed an equality test against nanosecond-resolution date_range on pandas 2.3.3. Checking hour alignment and adjacent differences fixed that false rejection. Added a timezone conversion case, masked values, strings, booleans, stale experiment files and invalid deployment bundles.
* Changing the interpreter's default PyTorch dtype to float64 reproduced a mixed float32/float64 failure after restart. The adapter now constructs on CPU and pins only the recurrent network to float32. Scaler buffers retain double precision. A test changes the caller's default and verifies exact continuation and preservation of that default.
* Added checks for relative model paths from a different working directory, invalid duration and path fields, pre-update snapshot and restore, clock bounds, stable array pointers, reinitialization, independently ordered divides, checksum failure, wrong model and wrong catchment. Corruption tests confirm failure leaves the live model unchanged.

### Reproduction and measured results

The environments below used bmipy 2.0.1 and one CPU thread. Python 3.10.20 had PyTorch 2.11.0+cu128, NumPy 2.2.5 and pandas 2.3.3. The C++ host embedded Python 3.13.12 with PyTorch 2.11.0, NumPy 2.4.4 and pandas 3.0.2. The local build enabled Python and UDUNITS. Native SQLite, NetCDF, routing, MPI and OpenMP were disabled. No GPU training was run.

```bash
# From NeuralNgen with the corresponding test dependencies available
OMP_NUM_THREADS=1 python -B -m pytest -q -W error -p no:cacheprovider tests/test_distributed_bmi.py
ruff check src/neuralngen/distributed/bmi.py src/neuralngen/distributed/_bmi_state.py tests/test_distributed_bmi.py
```

Python 3.10 passed all 14 local tests with the native executable test skipped when NGEN_EXE was unset. Ruff checks passed. The following command uses the disposable development environment. These paths document the workstation run only.

```bash
export PYTHONPATH="$HOME/NeuralNgen/src:/tmp/neuralngen-interop/lib:/tmp/neuralngen-interop/pytest"
export PATH="$HOME/miniconda3/bin:$PATH"
export PYTHONHOME="$HOME/miniconda3"
export NGEN_EXE=/tmp/neuralngen-interop/build/ngen
export UDUNITS2_XML_PATH=/tmp/neuralngen-interop/units/usr/share/xml/udunits/udunits2.xml
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m pytest -q -W error -p no:cacheprovider tests/test_distributed_bmi.py tests/test_native_ngen.py
```

The 16 checks passed, including the split restart and the separate three-divide, 48-hour native confluence check. The latter compares catchment values with direct batched inference and verifies the two upstream lateral contributions at the confluence. Future field work still needs authenticated model and data provenance, consistent local areas and slope units, realistic channel geometry, a complete spin-up and observed-flow validation. No whole-CONUS throughput or routed restart claim follows from these small fixtures.

## 20:22–20:30 · Stream native output and restart the channel model

The first phase above tested the catchment archive. This phase adds a **separate external channel checkpoint**. `src/neuralngen/distributed/deployment.py` now reads completed catchment CSVs in bounded time blocks. The flow solver is the same SaintVenant class used in training. The full-window functions `load_bmi_runoff(domain, outputs)` and `route_native(domain, outputs)` remain available. The latter always starts with dry channels. Neither function needs a fresh neural model evaluation.

### Running split jobs

Run each NextGen window with the matching catchment checkpoint settings described above. Then replay each completed directory in chronological order. The second case manifest must cover the next UTC hour through the end of the second native window.

```bash
python -m neuralngen.distributed route first.json first/outputs routed-first
python -m neuralngen.distributed route second.json second/outputs routed-second \
    --resume routed-first/channel.bin
```

The command writes a complete `predictions.csv` and a final `channel.bin` per successful run. Keep predictions and restart files together. The channel restart carries the wet depth in every cell and the signed velocity at its downstream face. Reusing just the final outlet hydrograph loses the internal storage and momentum. Restoring only the native catchment archive would likewise cold-start the channels. The native LSTM checkpoint and channel checkpoint must describe the **same completed interval**.

A Python application can commit smaller output batches or resume after an interruption in a single native job. The default chunk length is 168 hours. A shorter final block is valid. The function accepts a different positive integer length for a memory-constrained driver. The caller supplies `domain` from the case, `native_outputs` and a fresh `Path` directory called `destination`.

```python
import pandas as pd

from neuralngen.distributed.deployment import replay_native

destination.mkdir(parents=True, exist_ok=False)
for block in replay_native(domain, native_outputs):
    stamp = block.times[-1].strftime("%Y%m%dT%HZ")
    rows = block.result.discharge.numpy().T
    frame = pd.DataFrame(rows, index=block.times, columns=domain.network.reach_ids)
    frame.to_csv(destination / f"{stamp}.csv", index_label="utc", mode="x")
    block.save(destination / f"{stamp}.bin")
```

To continue from a saved block, pass `resume=path_to_checkpoint` to replay_native. There are two explicitly validated continuations.

* **Same native job.** Provide the original complete window. Its ordered effective runoff up to the checkpoint is re-read and verified, then routing resumes at the first uncommitted hour. Chunk length can change. A checkpoint at the very end of this exact window is rejected as already complete.
* **Next native job.** Provide the new complete window starting at the checkpoint's next UTC hour. Native Time Step numbering must begin at 0 again. The previous run's files are unnecessary. An overlap, a skipped hour or reusing a different window with the old start is rejected.

Each block exposes UTC-naive interval starts in `times`, the original local depths in `local_mm_h` and the channel solution in `result`. Its `discharge` has shape [reach, hour] in m³/s. The residual is the hourly network water balance error in m³. The driver keeps a private copy of the live channel vectors, and a block owns an immutable snapshot. Editing tensors obtained from an earlier block cannot change the live simulation or the saved snapshot.

### Validation, storage and resource limits

1. Only per-divide files are consumed. Each file must supply unique header names including Time Step, Time, runoff depth and runoff volume flux. The parser checks row widths, step order, UTC timestamps, nonnegative finite numeric values and absence of extra rows. The projected local flux from depth and local area must match the recorded flow within 10⁻⁶ relative or 10⁻¹⁰ m³/s absolute tolerance. Timezone-aware labels are normalized to UTC. A repeated local wall-clock hour during the fall transition is unambiguous with UTC offsets.
2. The reader retains one seek position per divide. It opens one CSV at a time and checks file identity, size and modification time before and after reads. Duplicate aliases of the same file are refused. Keep the entire native directory immutable during replay. Validation progresses with the iterator, so later malformed rows can still fail after earlier blocks succeed. Consume the entire iterator before treating a job as complete.
3. Extra working storage scales with reach count times block hours plus channel cells. Input CSVs are traversed once in a fresh run. Same-window restart also reads the completed prefix, without repeating the hydraulic solve. This avoids opening one file per reach simultaneously. The caller must release earlier blocks to retain the memory bound. The route command uses load_routing_domain to read the topology and one reference clock. It does not load the full forcing matrix or static attributes. Native CSVs must still pass time checks for every site. Direct training and prediction materialize forcing tensors. The explicit full-window functions still materialize their complete outputs.
4. The current NCR4 format includes compound dimensions in the identity check and stores a 92-byte fixed-width header, two little-endian float64 vectors and a 32-byte SHA-256 checksum. A checkpoint uses 124 + 16 × cell count bytes. The expected length comes from the solver. A length mismatch, corrupted checksum, incompatible format, nonfinite state, negative depth or negative terminal velocity aborts restoration. Signed velocities on interior faces remain legal. No executable object is deserialized. Publication uses a hard link to a fully written temporary file on the same filesystem. The parent directory must exist and support hard links. Existing checkpoints cannot be overwritten.
5. The header includes the original UTC window, next hour, a digest of the effective mm/h prefix in time-major order and the model-grid identity. Keep ordered divide, reach and nexus IDs, downstream indices, local areas, reach lengths, widths, slopes, Manning coefficients, cell spacing, physical constants and solver version fixed. Keep the same solver code across a restart. Algorithm changes outside the format and recorded fields are not automatically detected. Explicitly bump the record version for an incompatible solver change.

Raw NextGen CSVs carry no independent channel geometry or weight digest. The first replay must use the correct fabric and model provenance. At zero runoff the depth/flow pair cannot independently prove area. A fresh independent job can only be checked against the channel clock, network identity and its own local records. The prior forcing history, untouched future rows and corresponding neural snapshot remain the operator's responsibility. The checksum detects damage and the prefix check detects changed historical inputs. Neither authenticates an external source.

### Executed checks

```bash
OMP_NUM_THREADS=1 python -B -m pytest -q -W error -p no:cacheprovider \
    tests/test_channel_replay.py \
    tests/test_distributed_training.py::test_bmi_area_and_date_mismatches_are_fatal
ruff check src/neuralngen/distributed/deployment.py tests/test_channel_replay.py
ruff format --check src/neuralngen/distributed/deployment.py tests/test_channel_replay.py
```

* Python 3.10 and Python 3.13 each passed 21 checks, comprising 20 new replay cases and the earlier native area/time test. A synthetic three-reach network with six cells and nine hours crossed the November daylight-saving transition. Uninterrupted routing, changed block lengths, a restart after five hours and two independently numbered jobs all gave identical per-hour local depths, routed flows, residuals, total substep counts and final states. The restarted and continuous jobs with the same original window produced byte-identical final checkpoints.
* Tests damaged the payload, changed both local data columns consistently in the historical prefix, altered every network field separately and supplied deliberately nonphysical vectors with valid checksums. Additional cases cover unsafe names, hard-linked aliases, duplicate headers, bad steps, off-hour or duplicated timestamps, NaN, infinity, incorrect areas, extra or missing rows, changes during iteration, mutable result tensors and attempted checkpoint replacement.
* A disposable one-thread subprocess lowered its own open-file limit to 32 and read 128 synthetic catchments over 173 hours. With eight-hour blocks it produced 22 blocks. Four descriptors or fewer were open at block boundaries. The largest hourly absolute mass residual was 8.004 × 10⁻¹¹ m³. The command's 168-hour block implementation emitted 22,144 prediction rows and the same 2,172-byte final checkpoint. This is a fixture-scale resource check.
* Three fresh C++ NextGen processes ran one synthetic 12 km² catchment on an eight-hour leap-day sequence. The two split jobs exchanged a native LSTM archive after four hours. External channel replay used two cells over a 1,250 m reach and its separate channel restart at the split. Concatenated routed prediction files agreed exactly with the eight-hour continuous simulation. The largest hourly water balance error was below 1.83 × 10⁻¹¹ m³. These checks demonstrate restart continuity across both models. They do not independently validate channel physics against field observations.
