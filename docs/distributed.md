# Train and deploy the hourly distributed OWP LSTM

A single LSTM predicts incremental runoff in each divide. A differentiable channel network routes that runoff downstream. Observations supervise the **routed discharge** at identified reach ends or nexuses. The same exported LSTM can run separately inside each NextGen catchment using the Basic Model Interface (BMI). The channel model runs once over the whole contributing network.

Start with one verified upstream basin. You can fit a regional model by listing additional disjoint basins in the same command. The shared LSTM and its channel solver can train on one CUDA GPU or the CPU. The workflow excludes reservoirs and a simultaneous national simulation. For real weather and observations see [CAMELS training](#train-with-the-camels-basin-weather).

## Run the self-contained example

From the NeuralNgen root, in an environment with PyTorch installed, run the following commands. The example creates its own inputs and refuses to overwrite an existing directory.

```sh
python -m pip install -e '.[distributed]'
python -m neuralngen.distributed example demo
python -m neuralngen.distributed train demo/case.json demo/run
MODEL=$(python -c 'import json; print("demo/run/" + json.load(open("demo/run/best.json"))["config"])')
python -m neuralngen.distributed test demo/case.json "$MODEL" demo/test
python -m neuralngen.distributed predict demo/case.json "$MODEL" demo/direct
```

The tiny example uses moving storms, an invented rainfall reservoir and three reaches. Four days of spin-up precede four weeks of training and two separate one-week holdouts. The geometry is schematic. The run exercises optimization and deployment with only 36 updates. Expect poor scores with so few updates. For a longer recovery experiment see [Verification](#verification).

Check `demo/run/study.json` for the network, gauge faces, contributing areas, clock, residual scales, training signature and software versions. Training prints an epoch start and one JSON summary per completed epoch. Redirected logs report training windows and validation groups at the first boundary after five minutes since the last report.

| File | Interpretation |
| --- | --- |
| `history.csv` | One row per epoch. Track `mean_loss` within one optimizer stage. Compare `frozen_train_loss` and `validation_loss` at the same weights with dropout off and the same gauge denominators. The online trace can use a different scale. `training_seconds` and `validation_seconds` separate fitting and replay cost. |
| `fitting_history.csv` | Gauge scores over fitting dates using the weights at the end of the epoch. The trainer collects these predictions while it initializes validation, reusing the same channel solves. |
| `validation_history.csv` | Gauge scores on later dates. Look for individual water volume errors even when the median signed bias is near zero. |
| `epoch-NNN/` | Every completed epoch retains OWP weights, scalers, configuration and a checksummed selection record. Each new validation minimum also retains hourly predictions, gauge metrics and divide totals. |
| `best.json` | Path to the earliest epoch with minimum validation loss. The regional verification scripts check it against the recorded losses and saved weights. |

`passed_gauges` counts gauges satisfying both hourly NSE ≥ 0.5 and absolute volume bias ≤ 25% over the same interval. The `frozen_train_` prefix denotes the fitting dates. `frozen_train_zero_divide_pct` counts zero-runoff divide-hours as a percentage of all fitting divide-hours. `frozen_train_zero_network_pct` counts network-hours with all divides at zero. Both include dry weather and hours with missing discharge.

Use `--epochs 1` for a short plumbing test. To continue an interrupted run, repeat the train command with `--resume`. The epoch count is the total target. The trainer recovers the last committed epoch from `latest.pt` and repeats any unfinished pass. Keep one writer per directory. Use the same software, CPU settings, training data, network and split boundaries for reproducibility. Keep the selected epoch directory intact. On resume the trainer can rebuild missing validation tables from the checkpoint. Switching numerical backends can change the final digits of these results. Changing test values does not change the fit signature. Recipe 9 records a separate optimizer signature. Older OWP bundles remain readable and their original case signatures can still be verified. Start a new directory when switching recipes. To resume a version 8 optimizer, use the matching version 8 code.

The local `selection.json` carries the first permissible test hour. The CLI and Python evaluation of a locally loaded model reject a test period overlapping this model's fitting or selection dates. Newly selected bundles include a checksum over selection metadata, model parameters and scalers to help detect accidental file swaps. Earlier exports may lack that checksum. Check that cutoff independently for third-party bundles and keep the metadata with local ones. Training never uses a test score to select weights. Run `test` after selecting the model. The metrics include per-location valid hour counts, NSE, RMSE, volume bias in percent, peak bias and peak lag. A positive bias means overprediction. Volume bias uses net observed flow and is undefined for a nonpositive net total or one indistinguishable from zero at floating-point precision. Lag is positive for a late peak and is omitted for incomplete or tied records. Missing or constant observations have undefined NSE. The median includes only defined scores.

## Workstation data directory

Use `/data/ngen` for NextGen datasets on the GB10. Give each watershed its own directory. Store additional study periods separately to preserve the inputs to completed experiments. Keep model outputs, logs and Python environments in the project under `runs/`.

| Path | Contents |
|---|---|
| `/data/ngen/hydrofabric/conus_nextgen.gpkg` | National v2.2 GeoPackage used by NeuralNgen |
| `/data/ngen/hydrofabric/4/` | VPU Parquet files |
| `/data/ngen/carmel/inputs/case.json` | Training case with relative references to the subset, forcing and observations |
| `/data/ngen/carmel/` | USGS observations, raw USGS and AORC caches, earlier trial and storm replay inputs |
| `/data/ngen/arroyo_seco/inputs/case.json` | Arroyo Seco near Pasadena, USGS 11098000 |
| `/data/ngen/coastal/<gauge>/inputs/case.json` | Additional California watersheds with a shared weather cache in `coastal/aorc/` |
| `/data/ngen/owp_snow/<gauge>/case.json` | CAMELS benchmark with local network and terrain files and references to external weather and discharge |
| `/data/ngen/regional/<gauge>/inputs/case.json` | Original 60 training and 20 reserve watersheds |
| `/data/ngen/regional_additional/<gauge>/inputs/case.json` | 30 additional CAMELS watersheds with spatially varying hourly AORC |
| `/data/ngen/ngiab/hydrofabric/` | Standalone NGIAB download and graph cache |

The local NGIAB preprocessor reads `/data/ngen` from `~/.ngiab/preprocessor` for named subsets. Its cache at `~/.ngiab/hydrofabric` links to the separate NGIAB cache above. The cached v2.2 GeoPackage initially links to the national file. NGIAB can replace its own link during a download. Check the selected version before comparing results. The Carmel preparation script reads the national file directly. Old paths under `runs/carmel` and `/data/hydrofabric` remain available through links. The shared CAMELS and HydroSHEDS source collections stay at their existing paths.

### Allocated storage on the GB10

The [directory inventory](../development_logs_and_review/verification/ngiab_additional/storage.csv) records allocated bytes on 2026-12-29 at 05:55 UTC. Both regional columns contribute to the NextGen total. The two regional collections share 13.84 GiB of AORC files through hard links. The inventory counts those files once under `regional/`.

| File group | All of `/data/ngen` (GiB) | `regional/` (GiB) | `regional_additional/` (GiB) |
|---|---:|---:|---:|
| Hydrofabric, subsets, terrain and network files | 4.7902 | 0.0349 | 0.0224 |
| Shared and individual NOAA AORC caches | 57.6767 | 35.9422 | 17.6915 |
| Weather series for each divide, including original and aligned files | 5.4117 | 2.8376 | 2.2747 |
| USGS downloads, hourly observations and metadata | 1.2763 | 0.7327 | 0.2940 |
| Case definitions, summaries and remaining directory blocks | 0.0023 | 0.0010 | 0.0005 |
| **Total** | **69.16** | **39.55** | **20.28** |

The volume hosting `/data` and the home directory had 311.87 GiB available at the snapshot. The [earlier inventory](../development_logs_and_review/verification/ngiab_regional/storage.csv) and [station breakdown](../development_logs_and_review/verification/ngiab_regional/regional_storage.csv) describe the original regional collection.

| Other location | Allocated GiB | Scope |
|---|---:|---|
| `/data/CAMELS_US/hourly` | 89.78 | Shared weather and gauge archive for the CAMELS experiments |
| `/data/CAMELS_US/15min` | 30.34 | Preliminary coverage screening |
| `/data/CAMELS_US` | 122.47 | Parent of both rows above, including attributes and basin lists |
| `/data/hydrosheds` | 273.93 | Separate source archive. This collection uses v2.2 hydrofabric terrain |
| `~/NeuralNgen/runs` | 13.64 | Model outputs, logs, scratch data and preparation environments |

The two default inventory roots, `/data/ngen` and `/data/CAMELS_US/hourly`, total **158.94 GiB**. Counting the complete CAMELS tree once instead gives **191.63 GiB**. Adding HydroSHEDS brings the three data trees to **465.56 GiB**. Training outputs are separate from these figures.

The [inventory script](../scripts/ngen_inventory.py) sums allocated 512-byte blocks, including directories. It counts hard links once, skips symbolic link targets and reports GiB as bytes divided by 2³⁰. A dot denotes root-level files and directory blocks. Totals include cached data and staging directories. A case count includes published case files only. One case can contain several gauges. For an exact comparison with `du`, measure between writes.

```sh
python scripts/ngen_inventory.py
python scripts/ngen_inventory.py --csv
python scripts/ngen_inventory.py --csv /data/ngen/regional
du -s -B1 /data/ngen /data/CAMELS_US/hourly
df -h /data
```

### Each NGIAB case represents one upstream network

The [station registry](../configs/ngiab_regional/stations.csv) fixes the outlet and role of each of the original 80 regional watersheds. Read the eight-digit USGS identifiers as text. The [selection ledger](../development_logs_and_review/verification/ngiab_regional/selection.md) accounts for all 507 candidates, including sites screened out before retrieval. The reserve gauges stay separate from fitting, scaling, checkpoint selection and method development. The [collection audit](../development_logs_and_review/verification/ngiab_regional/README.md) reports discharge coverage by period and includes commands to reproduce the weather and streamflow checks.

| Under `/data/ngen/regional/` | Contents |
|---|---|
| `aorc/<year>.zarr/` | Shared NOAA AORC v1.1 chunks for the needed tiles, variables and hours |
| `<gauge>/raw_usgs/*.json.gz` | Compressed USGS continuous discharge responses |
| `<gauge>/observations.json` | Query URLs, response checksums, series identifier, counts, gaps and CSV checksum |
| `<gauge>/observations.csv` | Hourly observations at the registered outlet in m³/s, with blanks for incomplete hours |
| `<gauge>/inputs/<gauge>.gpkg` | NGIAB subset of the national v2.2 fabric, including divide terrain, reach mapping and gauge crosswalk |
| `<gauge>/inputs/aorc_hour_ending.nc` | Original precipitation and temperature averages by divide, including the final accumulation endpoint |
| `<gauge>/inputs/forcings.nc` | Aligned precipitation and temperature used by NeuralNgen |
| `<gauge>/inputs/case.json` | Published case with relative paths, terrain transforms, outlet and calendar |
| `inventory.csv` | Verified divide counts, areas, terminal faces, crosswalk distances and discharge coverage |
| `manifest.json` | USGS ID to case path, grouped under `train` and `reserve` after the entire registry passes verification |

The regional cases follow the Carmel and Arroyo Seco workflow. The [preparation adapter](../scripts/prepare_carmel.py) uses the local NGIAB data preprocessor at revision `684e173` for GeoPackage subsetting, fractional grid cell coverage and weather aggregation. Each divide has its own hourly precipitation, air temperature, mean elevation and mean slope. The same raw weather tile can serve several divides or watersheds.

For the interval beginning at UTC hour *t*, precipitation is the accumulation ending at *t* + 1 hour and temperature is the value at *t*. The [discharge adapter](../scripts/carmel_observations.py) averages the four quarter-hour readings at minutes 00, 15, 30 and 45 from USGS parameter 00060, statistic 00011. It accepts approved, unqualified, finite, nonnegative readings and converts ft³/s to m³/s. Missing samples leave an empty hour. All 50,400 weather hours remain in the case.

| UTC partition | Start inclusive | End exclusive | Hours |
|---|---|---|---:|
| State initialization | 2018-09-01 | 2018-10-01 | 720 |
| Fitting dates | 2018-10-01 | 2022-10-01 | 35,064 |
| Validation dates | 2022-10-01 | 2023-10-01 | 8,760 |
| Test dates | 2023-10-01 | 2024-06-01 | 5,856 |

A station's role applies to every date in its record. The fitting, validation and test partitions each require at least 80% usable gauge hours and variation in discharge. Verification compares every aligned weather value with the original divide series. It checks the gauge crosswalk, upstream closure, polygon areas, outlet, station location and the production data reader. Mapped drainage area must agree with USGS within 5%. A shared divide, reach or nexus with an existing case blocks publication of the regional manifest. The same check applies between new networks, together with a polygon overlap check.

The [v11 benchmark](../development_logs_and_review/verification/regional_v11_result/README.md) uses a different calendar and CAMELS basin-average weather. Its existing `/data/ngen/owp_snow/manifest.json` retains its original assignments. Keep the two collections separate when comparing training results.

### Collection can resume from the local cache

Run from the NeuralNgen root on the GB10. The existing preparation environment includes the geospatial dependencies. Use one writer per collection. The optional `weather` task can prepare the NOAA inputs first during a USGS cooldown.

```sh
export PYTHONPATH="$PWD/src:$HOME/NGIAB_data_preprocess/modules"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PREP=runs/carmel/prep-env/bin/python
"$PREP" scripts/prepare_regional_ngiab.py all
```

The [collector](../scripts/prepare_regional_ngiab.py) reuses the raw cache and skips published cases. Temporary weather under `<gauge>/.pending/` stays outside the published inventory. After HTTP 429, all workers honor the USGS retry interval and then space requests at least 25 seconds apart. Use a single registered gauge ID in place of `all` to complete one missing case. A complete run checks the collection before publishing the manifest. To repeat those checks offline and refresh the inventory, run the following command in the same shell.

```sh
"$PREP" scripts/prepare_regional_ngiab.py verify
```

### The 30 additional CAMELS watersheds have a separate registry

The [additional registry](../configs/ngiab_additional/stations.csv) covers 3,345 divides in 17 states. It uses the same weather variables, terrain fields, UTC periods and discharge checks. All 30 cases appear under `unassigned` in `/data/ngen/regional_additional/manifest.json`. The expanded run assigns all 30 to training in its own split. The original launcher continues to use the 60 training and 20 reserve watersheds.

Five gauges use [explicit spatial mappings](../configs/ngiab_additional/spatial.csv). At each junction the selected upstream reach matches the CAMELS OWP drainage area and contains the station point in its terminal divide. The [collection report](../development_logs_and_review/verification/ngiab_additional/README.md) explains the checks and links the station tables. The same preparation environment supports an offline verification.

```sh
"$PREP" scripts/prepare_additional_ngiab.py verify
"$PREP" development_logs_and_review/verification/ngiab_additional/audit.py
```

## Train the 90 NGIAB watersheds

The [expanded split](../configs/ngiab_regional_v2/split.json) preserves the 60 original training IDs in order and appends all 30 gauges from the additional collection. The same 20 reserve IDs stay in their original order. The [launcher](../scripts/train_ngiab_expanded.py) checks the two registries and manifests, then creates `runs/ngiab_regional_v2.inputs/` with a combined station list, a manifest and links to the data under `/data/ngen`. The regional reader verifies network disjointness across all 110 watersheds before loading source time series.

| Group | Watersheds | Contributing catchments |
|---|---:|---:|
| Original training group | 60 | 2,888 |
| Additional training group | 30 | 3,345 |
| **Training total** | **90** | **6,233** |
| Spatial reserve | 20 | 951 |

Start a detached session on the GB10 from any active Python environment.

```sh
cd ~/NeuralNgen
tmux new-session -d -s ngiab-v2 -c "$PWD" 'bash scripts/run_ngiab_expanded.sh'
tail -F runs/ngiab_regional_v2.log
```

The run initializes a fresh model and estimates its scalers from the expanded training set. The [regional training procedure](#train-the-60-ngiab-watersheds) uses 14 chronological passes with persistent LSTM state and routed residual loss. Each pass contains 209 windows. Validation on the 90 source gauges after passes 7, 10 and 14 determines the export for frozen scoring on the 20 reserve gauges. These gauges were also evaluated in the original experiment.

The launcher uses CUDA for training and routing. To prepare only the channel responses, run `bash scripts/run_ngiab_expanded.sh --prepare` before fitting. This command writes `runs/ngiab_regional_v2.prepare.log` and `.prepare.status`. The training command reuses the saved responses and computes any that remain. A message reporting zero passes after preparation means that fitting starts at pass 1.

Ctrl+C closes the log viewer. Check `cat runs/ngiab_regional_v2.status` for `running` or the exit code. After an interruption, repeat the launch command once the session ends. Keep `runs/ngiab_regional_v2.inputs/` and `runs/ngiab_regional_v2.split.json` beside `runs/ngiab_regional_v2/`. The run directory contains `passes.csv` after the first completed pass, `best.json` after model selection and `holdout/summary.csv` after scoring.

## Train the 60 NGIAB watersheds

The [completed experiment](../development_logs_and_review/verification/ngiab_result/README.md) selected the third export at pass 14. The [repository review](../development_logs_and_review/regional_release_review.md) records the 93-file snapshot and verification commands. Regional scripts use Python 3.10 or newer. The reviewed environment used Python 3.10.20.

On the GB10 the [launcher](../scripts/run_ngiab_regional.sh) uses `~/miniconda3/envs/neuralhydrology/bin/python` and CUDA. It reads `/data/ngen/regional/manifest.json` and writes to `runs/ngiab_regional_v1/`. Start a detached session from any active Python environment.

```sh
cd ~/NeuralNgen
tmux new-session -d -s ngiab-v1 -c "$PWD" 'bash scripts/run_ngiab_regional.sh'
tail -F runs/ngiab_regional_v1.log
```

Ctrl+C closes the log viewer. The detached session survives logout. Use `cat runs/ngiab_regional_v1.status` to check for `running` or an exit code. After an interruption, repeat the launch command once the previous session has ended. The workflow resumes at the last complete channel calibration or training pass. Keep `runs/ngiab_regional_v1.split.json` with the run. If results already exist, the launcher checks the inputs and output files and prints the saved summary.

The [training script](../scripts/train_ngiab_regional.py) applies the [v11 procedure](#each-pass-preserves-the-full-weather-history) to a fresh model with 60 source networks and 2,888 divides. Each divide has its own precipitation, air temperature, elevation and slope. The [registry](../configs/ngiab_regional/stations.csv) maps USGS identifiers to the `wb-` or `nex-` outlets used in the training diagnostics. The launcher checks the station order, split and network identifiers before loading source time series.

1. The GPU estimates separate hydraulic travel responses at three runoff rates for each network. The launcher reuses completed responses in `latest.pt`. A message reporting zero completed passes after preparation means that fitting begins at pass 1.
2. Each of 14 chronological passes starts in September 2018 with 720 hours of state initialization. All 2,888 hidden and cell states advance continuously through the fitting dates from October 2018 through September 2022. Each pass has 209 updates with 167 or 168 target hours and 336 hours of preceding context. Missing labels mask the residual while weather continues to update state. The loss uses normalized routed gauge residuals only.
3. Frozen nonlinear routing after passes 7, 10 and 14 scores the 60 source gauges in water year 2023. Selection first maximizes the count with hourly NSE at least 0.50 and absolute volume bias at most 25%. Higher median NSE and then lower median absolute bias break ties. `best.json` identifies the selected export. `handoff.json` lists the model, scaler and configuration.
4. The selected export runs once on the 20 spatial reserves, covering 951 divides. In `holdout/summary.csv` all rows withhold space. The `test` row also withholds time from October 2023 through May 2024. The [output guide](#the-output-records-each-decision) describes the diagnostic files shared with the CAMELS workflow.

For a new installation, the normal launch handles hydraulic preparation automatically. To precompute only the training responses before the first fit, use `bash scripts/run_ngiab_regional.sh --prepare`. That command writes a separate `.prepare.log` and `.prepare.status`.

### The OWP BMI advances a single divide

The [OWP report](../development_logs_and_review/regional_training_report.pdf) gives the host variable map in Section 4. The [transfer checks](../development_logs_and_review/verification/ngiab_handoff/README.md) compare the selected export with NOAA-OWP LSTM and the Python-enabled NextGen executable. The tested flow of data is as follows.

1. The NGIAB preprocessor supplies the network, terrain and area-weighted weather. NeuralNgen aligns each precipitation accumulation ending at the next hour with temperature at the start of this hour. The case reader checks the UTC hour-start marker, parameter 00060, discharge units and observation period. Fitting and validation each require at least 80% coverage and two distinct finite values.
2. Copy `config.yml`, `model_epoch003.pt` and `train_data/train_data_scaler.yml` from `runs/ngiab_regional_v1/epoch-003/`. Keep the original run intact. Set `run_dir` in the copy to the directory visible inside the receiving host. Replace the NGIAB default ensemble in each divide YAML with a one-element `train_cfg_file` list pointing to that copy. Supply local `area_sqkm`, `elev_mean` in meters and `slope_mean` in m/km.
3. NextGen loads `lstm.bmi_lstm.bmi_LSTM` through `bmi_python`. The official BMI advertises eight weather fields. The selected LSTM reads precipitation and temperature plus the two terrain values. The NeuralNgen `CatchmentBMI` advertises two weather fields. Each divide retains a separate hidden and cell state across hourly calls.
4. Use `land_surface_water__runoff_depth` in meters for the NextGen main output. Multiplying by local area in square meters and dividing by 3,600 seconds gives the same lateral flow as the BMI flux in m³/s. Supply the contribution once to the receiving router.

The numerical comparison covered 336 hours with the official OWP model on 2,888 divides and native NextGen using hourly CSV on 15 divides. The receiving installation still needs a check of the NGIAB image, NetCDF clock, routed hydrographs and coupled restart. The [reviewed model digest](../development_logs_and_review/verification/lockdown/README.md) identifies the original weights and scaler.

## Train with the CAMELS basin weather

From the repository root, on the GB10 workstation, launch the two-basin run with

```sh
./train_distributed_camels.sh
```

The script calls the distributed trainer with the [California case](../configs/distributed_camels/11284400.json), [Oregon case](../configs/distributed_camels/14139800.json) and `--device cuda`. It writes to `runs/distributed_camels`. The default interpreter is `$HOME/miniconda3/envs/neuralhydrology/bin/python`. Set `NEURALNGEN_PYTHON` if needed. The generic CLI defaults to CPU. A CUDA request fails if CUDA is unavailable. With `--device cuda`, the LSTM trains on the GPU. Look for `routing on cuda:0` at startup to confirm that the GPU is also integrating the channel equations and propagating their gradients. See [GPU requirements](#gpu-requirements).

Add `--resume` to continue from the last complete epoch on the original device. For a prepared short run, see the [CAMELS pilot record](../development_logs_and_review/camels_hourly.md). The longer case has 314 sequential training windows per epoch. Even one full epoch is substantial.

| USGS station | Outlet in this fabric | Divides | Catchment area, km² | Elevation range, m | Mean surface grade range, m/km |
|---|---|---:|---:|---:|---:|
| 11284400 · Big Creek near Groveland, CA | nex-3314041 | 7 | 41.6403 | 897.7–1008.0 | 91.4–145.4 |
| 14139800 · South Fork Bull Run River, OR | nex-2987637 | 6 | 40.7691 | 505.6–924.6 | 92.4–199.6 |

The cases warm up over September 1999, train from October 1999 through September 2005, validate from October 2005 through September 2007 and reserve October 2007 through September 2011 for testing. This skips a missing three-day temperature interval in Oregon in October 1998. The lumped 495-site run starts earlier. To compare skill, match the stations, dates, warm-up and observation masks first.

The `camels_hourly` entry replaces both `forcings` and `observations`. It reads the data directory, forcing product and feature contract from the referenced [lumped YAML](../configs/config_hourly_full_persistent.yml). Relative YAML paths are resolved from the case directory and relative data directories from the YAML directory. The JSON controls the dates, outlet and terrain mapping. Training uses the distributed recipe. Use an eight-digit gauge string with leading zeros retained. The window includes `start` and excludes `stop`.

Each basin uses its own hourly precipitation and temperature. Every upstream divide in the same case sees that pair, at the exact CSV label used by the lumped trainer. No time shift, copying onto disk, interpolation or zero filling is applied by training. The source labels alone cannot establish the original rainfall accumulation convention. For parity this path leaves them unchanged. All divides keep individual terrain, area, hidden state, cell state and channel storage. Any local runoff differences under identical weather come from the static inputs and the resulting state evolution. This setup cannot represent differences in storm timing within the basin.

The v2.2 hydrofabric provides both predictors directly. See [all 13 rows](../development_logs_and_review/verification/camels_terrain.csv). The model reads the source GeoPackage each time, so the CSV is an audit record. The present conversions follow the local NGIAB producer. They require no additional HydroSHEDS rasters. Once official static attributes arrive, point `attributes` at the verified provider table and update the mapping for its units.

Gauge observations come from the [hourly USGS CAMELS product](https://neuralhydrology.github.io/post/datasets/camels-us-hourly-nldas-and-streamflow/). The reader masks missing and negative values as in the lumped reader. It recovers measured m³/s from `QObs(mm/h)` using the third-line area in m² of that station's daily NLDAS forcing header divided by 3,600,000. This conversion was checked against local instantaneous USGS flow measurements. Each simulated local depth uses its own incremental polygon area. The single hourly target for each basin is compared with the sum of all incoming discharges at its chosen outlet. The case's gauge association and any available matching `camels_owp.txt` area are checked before training.

To score the two longer cases after fitting, use the selected model from `best.json`.

```sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PY="${NEURALNGEN_PYTHON:-$HOME/miniconda3/envs/neuralhydrology/bin/python}"
MODEL=$("$PY" -c 'import json; print("runs/distributed_camels/" + json.load(open("runs/distributed_camels/best.json"))["config"])')
for station in 11284400 14139800; do
  "$PY" -m neuralngen.distributed test "configs/distributed_camels/$station.json" "$MODEL" "runs/distributed_camels/test-$station"
done
```

To replace basin weather with spatially varying meteorology later, replace `camels_hourly` with the per-divide `forcings` and gauge `observations` files described below. Keep the same sites and scoring periods for a controlled comparison.

## Launch the persistent OWP regional run (v11)

Use the GB10 with the prepared station cases in `/data/ngen/owp_snow/manifest.json`, the CAMELS hourly AORC and NLDAS archives, and the neuralhydrology environment with PyTorch, CUDA bindings and netCDF4. The [v11 launcher](../scripts/run_owp_regional.sh) runs a single regional fit and then evaluates the selected checkpoint on the original 26 spatial holdouts. The [CAMELS appendix](../development_logs_and_review/regional_training_report.md) describes the checks on source data.

```sh
cd ~/NeuralNgen
tmux new-session -d -s owp-v11 -c "$PWD" 'bash scripts/run_owp_regional.sh'
tail -F runs/owp_snow_distributed_v11.log
```

The session survives logout. Ctrl+C stops the log viewer. Read `runs/owp_snow_distributed_v11.status` for `running` or the exit code. A zero exit indicates that training and scoring completed or previously saved results passed verification. Check skill in the score tables.

### Each pass preserves the full weather history

The 41 disjoint source networks have 2,348 divides. Each one receives its basin's hourly precipitation (mm/h) and temperature (K) and its own elevation (m) and slope (m/km). Source initialization begins October 1, 2000 UTC. Fitting spans October 2001 through September 2011. Gaps in the added AORC history use the corresponding station, variable and UTC hour from NLDAS. The replacement ledger is in the source metadata. The affected discharge labels are masked.

Training carries each divide's hidden and cell states forward through all weather, including hours without labels. Each of 14 passes resets at the archive start. Each optimization step covers the next 167 or 168 target hours at all 41 gauges, with 336 preceding hours included in backpropagation. The retained state advances one stride. This overlap allows earlier runoff to influence current observations without advancing the history twice.

Before fitting, the GPU estimates a separate travel response for each divide at three background runoff rates using the channel equations. Every update compares routed estimates to observations in depth units. The loss is the gauge mean of squared hourly residuals normalized by each station's fitting standard deviation plus 0.05 mm/h. Gauge counts use valid fitting hours only. Frozen evaluations at passes 7, 10 and 14 run the complete nonlinear channel from the archive start, with adaptive internal steps of at most two minutes. WY2012 selects by the number of gauges with hourly NSE at least 0.50 and absolute volume bias at most 25%, then by higher median NSE, then by lower median absolute bias. Exact ties retain the earlier pass.

### The output records each decision

Inspect these files in `runs/owp_snow_distributed_v11/`.

| File | Interpretation |
| --- | --- |
| `travel_response.csv` | Coverage and timing diagnostics for each calibrated hydraulic response. |
| `passes.csv`, `training_signal-*.csv` | Optimizer counts, clipping and divide access to supervision during each chronological pass. |
| `history.csv`, `fitting_history.csv`, `validation_history.csv` | Three frozen evaluations and individual source scores. Evaluation numbers 1, 2 and 3 correspond to passes 7, 10 and 14. |
| `best.json`, `handoff.json` | Selection, exact local model files, transforms, feature units and model digest. |
| `transfer_check.csv` | Two synthetic 336-hour checks for the receiving OWP implementation. Each row gives weather, terrain, expected local depth and lateral discharge. |
| `source_audit.csv`, `review_divides.csv` | Source area summaries and local runoff requiring review, including persistent dry-weather flow and sparse responses. |
| `holdout/summary.csv`, `holdout/metrics.csv`, `holdout/provenance.json` | Frozen results, station diagnostics and scoring fingerprints. Every row withholds space. The test row also withholds WY2013. |

In both per-gauge histories, `direct_nse`, `direct_volume_bias_pct` and `direct_rmse_m3s` compare the sum of upstream lateral inflows to the measured discharge. The unprefixed scores include channel transport. The direct and routed `correlation_lag_h` columns maximize correlation across integer offsets from −24 to +24 hours using the same observed hours for every offset. Positive lag means a late prediction. A blank means insufficient common samples or no variation. Check for a near-zero direct lag followed by a substantial positive routed lag. A consistent pattern can indicate travel in the learned response. The timing scores are diagnostic. The joint selection rule uses the routed observations and forecasts on their original clocks.

If a process exits early, run the same tmux command once the old session has ended. Keep the run, the adjacent `.split.json` and the original files in place. Completed hydraulic response estimates and optimizer passes resume from `latest.pt`. An interrupted frozen evaluation repeats with its saved parameters. A completed run verifies the input inventory and the stored results before printing the summary. A mismatch stops the workflow.

Before delivery, examine the flagged divides and test the selected OWP bundle with the receiving router. Use the local depth in mm/h before channel travel. Preserve the scaler and configuration accompanying the weights, including the absolute `run_dir` expected by the OWP reader. Keep a separate pair of recurrent states per divide. The channel projection stays in the training system.

### The OWP handoff includes a numerical check

Copy the three inference files listed in `handoff.json` to a new directory, retaining the `train_data/` subdirectory. In the **copy** set `run_dir` in `config.yml` to the absolute path of the receiving directory. The upstream BMI resolves the weight and scaler files from that path. Preserve the training run in place for subsequent verification.

Use `transfer_check.csv` independently of the channel. For each site initialize both states to zero once, supply the listed elevation, slope and area, then step hourly in increasing `hour` order. `APCP_surface` is in mm/h and `TMP_2maboveground` is in K. A storm spans hours 162 through 173. Do not reset at the weekly boundary. Compare the BMI runoff depth in metres multiplied by 1,000 to `local_runoff_mm_h`, and compare the volume flux in m³/s to `lateral_m3_s`. The two histories are synthetic. Matching them establishes numerical compatibility for these inputs. The [transfer test](../development_logs_and_review/verification/regional_trials/transfer_bmi.py) exercises an independent copy at a new path.

## Repeat the historical OWP pilot (v9)

The [pilot](../scripts/verify_owp_snow_pilot.py) trains on eight of the historical OWP fitting gauges only. Each training epoch spans 52 weeks with a 31-day initialization. The next 26 weeks at these stations determine the selected weights. Four other stations from the original source pool supply a spatial check on the same 26 weeks and a second check over the subsequent 26 weeks. Recurrent states and channel storage carry across the boundary. Their terrain, weather, observations and statistics are excluded from optimization and epoch selection. This is a development comparison. The 26 original spatial holdouts remain available for a separate assessment.

On the GB10, use the existing `/data/ngen/owp_snow/manifest.json` and an unused directory. The experiment uses nine inexpensive initialization passes and three routed epochs. The initial checkpoint contains the initialized weights and an empty routed optimizer. An interruption during initialization repeats the nine passes. Later restarts resume at the last committed routed epoch. An interrupted comparison repeats the short seeded lumped fit. Completed probe results are protected against overwriting.

```sh
PYTHONPATH=src python -u scripts/verify_owp_snow_pilot.py runs/owp_snow_pilot
```

The pilot calls `train(..., pretrain=True)`. It first learns a signed depth at each divide using only the fitting period. For each gauge, the predicted depth equals the sum of these local depths multiplied by their fractions of upstream area. A divide above two nested gauges contributes to each with its own area fraction. The squared residual uses the pooled standard deviation of valid fitting depths. This first stage omits channel storage and travel time. Its linear output keeps a gradient even when an initial value is negative. The loss history for these passes is in `fit/study.json` under `initialization_history`.

Routed optimization starts with a fresh Adam optimizer and one tenth of the standard learning rate. Every channel receives nonnegative local runoff. Both optimization stages use squared errors divided by the variance of pooled fitting depths. The routed residual is calculated at the gauge using its full contributing area. Every validation and frozen fitting score uses the gauge-specific denominator described below. Choose the earliest minimum of routed validation loss. The conventional training command starts immediately with routed updates. Initialize only on a new fit, without a transfer parent or a scheduled scale transition.

The [lumped control](../scripts/owp_pilot_control.py) uses one area-weighted elevation and slope per watershed and estimates weather and terrain moments at basin resolution. It fits the same 126-unit OWP network for nine signed passes, dividing residuals by each station's fitting deviation plus 0.1 mm/h. It clips predictions to zero for validation and deployment. Both fits select their earliest minimum validation loss before evaluating the four other watersheds. Only the short pilot runs the lumped control.

Read `fit/history.csv` and `fit/best.json` first. The `development_probes` directory contains these outputs.

| File | Contents |
| --- | --- |
| `comparison.csv` | Both models, with two rows per gauge and model. The first interval (`space`) covers December 31, 2009 through June 30, 2010 inclusive. The second (`space_time`) covers July 1 through December 29, 2010. |
| `metrics.csv` and station CSVs | Distributed scores and hourly series, including missing observations. |
| `lumped/` | The same scores and series for the control, its validation history and the selected state dictionary with fitted transforms. |
| `protocol.json` | Source IDs, selected epochs, dates, model digests, probe signatures through the first interval and checksums for the complete paired series. |

The [development record](../development_logs_and_review/distributed_iteration.md) gives the comparison design.

The separate 41-gauge launcher `scripts/train_owp_snow.py` defaults to `runs/owp_snow_distributed_v9`. It uses the same initialization and retains the 30 routed epochs specified by the original plan. The 41-gauge version 9 run stopped after six epochs. Its [training diagnostics](../development_logs_and_review/fit_diagnostics.md) cover the fitting interval. The full launcher writes an adjacent `.split.json` file containing the ordered station lists. Keep it with the run when moving a training directory. A changed list stops the launcher before continuation or scoring. The full launcher evaluates the original spatial holdout after fitting using the recorded hydraulic backend.

## Repeat the historical regional response fit (v10)

On the GB10 workstation the following command runs the eight-source pilot and its four development probes. A successful process exit starts a fresh fit on the 41 original training gauges and scores the frozen model on the 26 spatial holdouts. The workflow checks for completion of the pilot, without imposing a skill threshold.

```sh
tmux new-session -d -s owp_v10 -c "$HOME/NeuralNgen" 'bash scripts/run_owp_response.sh'
tail -F "$HOME/NeuralNgen/runs/owp_snow_distributed_v10.log"
```

The [launcher](../scripts/run_owp_response.sh) uses the neuralhydrology environment and SciPy. Both fits use 144 signed runoff passes and 18 passes with fixed travel times. Full hydraulic evaluations 1, 2 and 3 correspond to passes 72, 144 and 162. The second evaluation supplies timing kernels using only simulated flows in the fitting period. A gauge with no simulated runoff uses zero delay and is flagged in `travel_time.csv`. The earliest minimum validation loss selects the exported model. The pilot lumped control uses the same pass counts. The historical 30-epoch schedule remains available through the original launcher without `--response`.

Use `runs/owp_snow_pilot_v10/fit` and `runs/owp_snow_distributed_v10` for the two distributed fits. Each contains `passes.csv` for optimizer progress, `history.csv` for the hydraulic evaluations and `best.json` for the selected model. Rerunning the same command after an interruption resumes the last committed pass and repeats any incomplete hydraulic evaluation. The adjacent `.status` file records the workflow exit code. A completed pilot is skipped on restart.

## Measure the training response at twelve gauges

The [runoff fitting study](../development_logs_and_review/fit_dynamics.md) checks a single set of OWP weights on 276 divides in eleven networks. It uses the prepared OWP snow training manifest, the two California NGIAB cases and three additional coastal training cases under `/data/ngen`. Run from the repository root with a new output path. The analysis dependencies include SciPy. Both the LSTM and channel solver require CUDA for this benchmark.

```sh
PYTHONPATH=src python -u scripts/verify_training_response.py runs/response_101
```

The default seed is 101. For the other two repetitions, supply `--seed 902` or `--seed 2026` and a new directory. The two training intervals start on October 1 in 2009 and 2018. Matching by month, day and hour keeps each network's own clock. Each weekly update includes every divide and all available gauge observations. The first stage makes 144 passes. It replays weather chronologically to recover a state for the start of every week, then fits weekly residuals in random order. A fresh state cache is built each pass.

A full Saint-Venant simulation gives a pair of simulated time series at each gauge, the upstream area mean and the routed depth. A nonnegative 48-hour filter fitted to those pairs approximates travel time during 18 refinement passes. Each update recomputes the previous week, clips local runoff at zero, accounts for travel time and scores only the current week. The final evaluation runs the full solver again.

Read `summary.json` and `refined/scores.csv` first. Each row reports one gauge with a finite-hour count, hourly NSE and signed volume bias. A pass requires NSE ≥ 0.5 and absolute volume bias ≤ 25% at that gauge. `runoff/` holds the first replay. Both stage directories contain a model state dictionary and one hourly archive per panel with ordered identifiers, UTC timestamps, observed depth (`y`), local divide depth (`local`), upstream mean (`a`) and routed depth (`q`) in mm/h. `inputs.json` records the sample identity. The two optimization histories and `travel_time.csv` record the steps and filter coefficients. The `*_divides.csv` files show total precipitation, local runoff, runoff ratio and fraction of dry hours per divide. The `direct_*` columns in the score tables measure area-weighted local depth before transport.

This experiment measures how well the model fits its training periods. The regional launcher, model selection and spatial evaluation remain separate. The benchmark writes all files under its new output directory.

## Train Carmel and Arroyo Seco together

Use [these two California watersheds](../development_logs_and_review/carmel_arroyo_seco.md) to fit one fresh OWP LSTM with spatially varying hourly AORC precipitation and temperature. The two Carmel gauges and the Arroyo Seco gauge near Pasadena each contribute one third of the normalized residual objective. The channels and recurrent states remain separate. The cases share dates, a training recipe and one set of model weights.

Both cases are already prepared on the workstation. To prepare Pasadena on a new installation, first set up the [Carmel preparation environment](../development_logs_and_review/carmel.md#rebuild-from-the-project-root), then run the following command once. Supply a new directory as the last argument for a separate copy.

```sh
PYTHONPATH="$PWD/src:$HOME/NGIAB_data_preprocess/modules" \
    runs/carmel/prep-env/bin/python scripts/prepare_arroyo_seco.py
```

From the repository root with the neuralhydrology environment active, use a fresh output directory for a repeat. Keep the same input order for a restart. The two test calls use one selected configuration.

```sh
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CARMEL=/data/ngen/carmel/inputs/case.json
ARROYO=/data/ngen/arroyo_seco/inputs/case.json
RUN=runs/carmel_arroyo_seco_repeat
python -u -m neuralngen.distributed train "$CARMEL" "$ARROYO" "$RUN" --device cuda --epochs 9
MODEL=$(python -c 'import json, pathlib, sys; p = pathlib.Path(sys.argv[1]); print(p / json.loads((p / "best.json").read_text())["config"])' "$RUN")
python -u -m neuralngen.distributed test "$CARMEL" "$MODEL" "$RUN/test-carmel" --device cuda
python -u -m neuralngen.distributed test "$ARROYO" "$MODEL" "$RUN/test-arroyo_seco" --device cuda
```

## Fine-tune on one watershed with nested gauges

Use one connected study with observations at both locations. The [Carmel River pilot](../development_logs_and_review/carmel.md) prepares spatially varying hourly AORC weather for 75 divides with NGIAB and combines two USGS gauges. Its prepared case is `/data/ngen/carmel/inputs/case.json`. To repeat the pilot in a fresh output directory, start from the NeuralNgen root.

```sh
CASE=/data/ngen/carmel/inputs/case.json
PARENT=runs/overnight_water_years/regional13/epoch-009/config.yml
RUN=runs/carmel/repeat
python -m neuralngen.distributed train "$CASE" "$RUN" --device cuda --fine-tune "$PARENT" --epochs 3
MODEL=$(python -c 'import json, pathlib, sys; p = pathlib.Path(sys.argv[1]); print(p / json.loads((p / "best.json").read_text())["config"])' "$RUN")
python -m neuralngen.distributed test "$CASE" "$PARENT" "$RUN/test-parent" --device cuda
python -m neuralngen.distributed test "$CASE" "$MODEL" "$RUN/test-selected" --device cuda
```

`--fine-tune` accepts one case and a selected NeuralNgen OWP bundle. Keep the parent configuration, model, scaler and `selection.json` together. The trainer checks the selection checksum and requires validation to start at or after the parent's recorded cutoff. It resets the optimizer and states, preserves the original input and output transforms, and trains all weights with one tenth of the normal learning rates. Gauge loss scales use only the new training observations. Supply the same parent when using `--resume`.

Epoch 0 scores the original model on the new validation dates before any update. It wins ties and remains selected if no epoch improves the mean normalized validation error. Its bundle keeps the original positive OWP epoch. Read `best.json` for the local epoch and config. Each fine-tuning export records the source digest and local `fine_tune_epoch`. The `test` command uses CPU routing by default. `test --device cuda` checks and accelerates the channel solver while keeping the deployment LSTM on CPU, as in GPU training validation.

## Prepare a real basin

Supply one JSON case file. Paths are absolute or relative to its directory. The following example uses a local national fabric, a verified junction identifier and placeholders for your other files and dates.

```json
{
  "fabric": "/data/ngen/hydrofabric/conus_nextgen.gpkg",
  "outlet": "nex-18825",
  "attributes": "static.csv",
  "forcings": "forcing.nc",
  "observations": "observations.csv",
  "train_start": "2001-01-01 00:00:00",
  "validation_start": "2011-01-01 00:00:00",
  "test_start": "2014-01-01 00:00:00"
}
```

Times are **UTC hour starts**. In case files and CSVs, use an ISO calendar date such as 2001-01-01 and a time such as 00:00:00. A date alone means midnight. Unzoned strings mean UTC. An explicit Z or numeric UTC offset is allowed if the instant falls exactly on a UTC hour. Numeric epoch counts, clock-only values and repeated required CSV columns are rejected. Include continuous forcing before training for spin-up. Each interval includes its named start and ends immediately before the next start. Test runs through the last forcing interval. The first scored hour must follow spin-up. Each split must be nonempty. For `predict` and `realization` omit the observations and split fields if desired.

### Fit a shared model to separate basins

Pass disjoint cases together to the same training command. Put the run directory last. Keep the case order fixed on resume.

```sh
python -m neuralngen.distributed train basin_a/case.json basin_b/case.json regional
MODEL=$(python -c 'import json; print("regional/" + json.load(open("regional/best.json"))["config"])')
python -m neuralngen.distributed test basin_a/case.json "$MODEL" basin_a/test
python -m neuralngen.distributed test basin_b/case.json "$MODEL" basin_b/test
```

All cases must have the same UTC warm-up, train, validation and test start hours. They may have different test lengths. Use one verified fabric vintage. The loader rejects shared divide, reach, nexus or gauge IDs. Put nested gauges and tributaries sharing a junction in one connected case, with all observations in its CSV.

Each basin carries separate recurrent and channel states. One shared parameter set learns from all basins. The trainer pools the input statistics across training divide-hours, static statistics across divides and target statistics across available gauge-hours. It accumulates gradients across basins, giving each gauge equal weight over the full training record. It clips and updates once per common window. A basin with no observations in a window still advances its states. Select the epoch with the lowest `validation_loss`. This is the mean of per-gauge `normalized_mse` values on available validation hours, using the frozen training scales. `loss_gauges` counts gauges with validation residuals and `scored_gauges` counts those with a defined NSE. A gauge with constant validation flow contributes its residual even though NSE is undefined. A gauge with no validation observations is omitted. At least one gauge needs variable validation observations to report NSE. The median NSE describes the selected weights and can hide a large error at a single gauge. `study.json` records each basin in command order, along with its signature, gauge support and channel mesh. Every basin's forcing must currently fit in memory.

The [historical coastal study](../development_logs_and_review/coastal.md) used a two-stage residual scale from the third round onward. Reproduce its original gauge denominator with revision `0e85421`. In current runs the transition uses the new gauge offset before the switch and for validation throughout. The driver passes `--pooled-depth-after 22` to the regional trainer. Epochs 1 through 22 use per-gauge scales. Beginning at epoch 23, the optimizer divides depth errors by one standard deviation pooled over valid training depths. In discharge units this denominator is the pooled depth deviation multiplied by the upstream area in km² and divided by 3.6. Counts and masks stay fixed. The validation scale stays gauge-specific, so every candidate checkpoint is compared on the same objective. Repeat the same argument on resume. The training fingerprint includes the transition, `study.json` records both scales and `history.csv` records the active training scale. The standard training command retains the same per-gauge scales for all epochs. The OWP pilot and snow launcher use the pooled optimizer scale throughout their routed stages.

For a spatial holdout, omit that basin from fitting and selection. Evaluate the selected bundle separately on the held-out basin after the test cutoff. Keep its case, reporting intervals and forcing history comparable. Report spatial transfer separately from temporal holdout skill on the fitted basins.

### Inspect local runoff

`validation_divides.csv` beside the selected model and `divides.csv` in the test directory give precipitation, modeled local runoff in mm and m³, and the runoff-to-precipitation ratio. Each row covers the complete split even when a gauge has gaps. The ratio is undefined at zero precipitation. Treat these numbers as diagnostics. Snowmelt and stored water can legitimately make runoff exceed precipitation during short periods. Inspect persistent discrepancies against independent information before trusting individual branches.

Check `first_downstream_gauge` in the divide tables. Divides sharing that ID first contribute to the same recorded flow. A branch gauge precedes a gauge for its combined nexus. An empty entry indicates no gauge downstream of that divide in this case. The column refers to the gauge list supplied for evaluation, which may differ from fitting. See `first_downstream_gauges` in `study.json`, ordered by network divide ID, for the fitting case. These groups describe connectivity. Timing, storage, parameter sharing and upstream influence via backwater also affect what can be learned.

A high gauge NSE can hide compensating runoff errors upstream. To test transfer, keep a separate case with the same model inputs and split boundaries, but list an unseen location's observations in the held-out period. Run `test` with the original selected model. Evaluation can use a gauge with test-only observations. Never use its test score to choose a training recipe.

### Select the correct water and observation locations

- `outlet` is an exact flowpath ID or nexus ID. A reach cut includes its own divide and all upstream tributaries. A nexus cut includes **all** incoming reaches and their tributaries. Omit the field only for a pre-extracted single-outlet fabric.
- `observations.csv` has `time,location_id,discharge_m3s`. Enter an exact reach ID for the signed flow at that reach's end. Enter a nexus ID for the sum of all incoming reach discharges before any receiving reach runoff is added. For terminal nexus observations select that nexus explicitly as the case outlet. Do not supply a USGS code as a location ID. Verify the gauge crosswalk, water year, reporting interval and contributing area independently.
- At `nex-18825` in the inspected CONUS vintage, three branches contribute about 3.85, 4.76 and 45.06 km². A gauge at the junction represents 53.67 km². Using the last branch's discharge would omit the other two. A gauge farther upstream on that branch would need its own reach ID.
- Supply **hourly mean** observations in m³/s. The default `discharge_m3s` column requires nonnegative values. For a quality-controlled product with verified internal flow reversals, name its flow column `signed_discharge_m3s` instead. Supply exactly one of these columns. Downstream flow is positive. A reverse observation at a terminal face requires extending the domain downstream. The current free outfall cannot accept inflow.
- Use blanks or omit rows for missing hours. Remove quality flags and negative missing-value codes before import. Each training gauge needs at least two distinct valid values. Only observations are masked. No interpolation or target feedback occurs.
- The network requires positive lengths, widths and roughness, no bifurcations, no lakes or transfers, one local divide per reach and positive terminal bed slopes. Check area warnings against the source polygons and the gauge footprint. In the [national area audit](../development_logs_and_review/fabric.md#local-area-conflicts-in-the-national-fabric), some flowpath areas differed substantially from the incremental polygon areas. The model retains the divide area and reports conflicts over one part per million. Keep the same hydrofabric version across all files. The same ID may refer to different polygons across versions.

Check the **original** area used for any depth-normalized gauge products before converting to m³/s. Using modeled areas for this conversion can hide a crosswalk error. Retain station identifiers with leading zeros and keep the original quality flags and time convention in a separate source record. Apply UTC offsets only to genuinely local timestamps. Check intervals across daylight saving transitions.

### Forcing

For CSV use `time,divide_id,APCP_surface,TMP_2maboveground` with one row per selected divide and hour. Precipitation is the depth over that hour in mm. Temperature must be in kelvin. Missing values, duplicate rows and gaps are invalid. Unitless CSV cannot reliably distinguish Celsius from kelvin.

For NGIAB NetCDF use `ids`, `Time`, `TMP_2maboveground` and `APCP_surface`, or `precip_rate` in mm/s if the accumulated hourly precipitation is absent. Check metadata and time alignment. A NetCDF file may contain extra divides. The loader selects IDs in graph order. Use explicit calendar years and Gregorian time units in seconds, hours or nanoseconds. For legacy NetCDF files the reader interprets two-digit slash dates in epoch_start using NextGen’s year convention. For example, 01/01/70 refers to 1970. Training keeps the selected weather in memory as float64, about 16 bytes per divide-hour before indexing, activations and gradients.

#### Verify accumulation times before training

[NOAA's AORC v1.1 methods, page 10](https://www.weather.gov/media/owp/operations/aorc_v1_1_methods.pdf#page=10) describe precipitation accumulated over the preceding hour and instantaneous temperature. For a **verified hour-ending** source, an interval starting at t needs the APCP labelled t+1 and the temperature labelled t. Include one extra final source hour. If your preprocessing retained these raw labels, prepare an aligned file once.

```python
from neuralngen.distributed.fabric import load_network
from neuralngen.distributed.forcings import align_aorc

net = load_network("/data/ngen/hydrofabric/conus_nextgen.gpkg", outlet="nex-18825")
align_aorc("raw_aorc.nc", net.divide_ids, "forcing.nc")
```

This helper requires the hourly APCP field. It retains complete intervals and stamps its output to prevent accidental repeat conversions. Only the unused first rainfall and final temperature may be missing. All retained values and the complete clock must be valid. Training reads the labels supplied. It cannot infer endpoint conventions in arbitrary weather or gauge files. Check NGIAB interpolation logs for filled gaps and information crossing split dates.

### Swap HydroSHEDS and OWP static attributes

Both sources must produce these columns per **local divide**.

| Column | Meaning |
|---|---|
| `divide_id` | Exact ID from the selected fabric |
| `elev_mean` | Mean elevation in metres |
| `slope_mean` | Mean local surface grade in metres per kilometre |

Use a CSV or a GeoPackage with a `divide-attributes` table. If `attributes` is absent, the source is the fabric. For other field names provide a `mapping` in the case file. For example, if an incoming table has elevation in metres and grade in m/m, use this object.

```json
{
  "elev_mean": "elevation_m",
  "slope_mean": {"column": "gradient", "factor": 1000}
}
```

These example column names carry no claim about the forthcoming official OWP schema. The Python constant `NGIAB_V22` reproduces the particular transforms in the local NGIAB preprocessing code. Verify the actual provider and units before using it. Never use the hydraulic bed slope `So` as a terrain predictor without a validated transformation.

For rasters, install `python -m pip install -e '.[terrain]'`. Use a terrain elevation product and a corresponding local surface slope product that cover the polygons. HydroSHEDS **ACA is accumulated drainage area** and supplies neither predictor. The [North American BAS file](../development_logs_and_review/fabric.md#hydrosheds-bas-inspection) contains sub-basin boundaries, two IDs, upstream area and upstream cell count. It lacks terrain predictors and NextGen IDs. Do not substitute accumulated area for incremental divide area. The following example assumes verified metres and slope angles in degrees.

```python
from neuralngen.distributed.fabric import load_network
from neuralngen.distributed.terrain import terrain_attributes

fabric = "/data/ngen/hydrofabric/conus_nextgen.gpkg"
network = load_network(fabric, outlet="nex-18825")
table = terrain_attributes(
    fabric, network.divide_ids, "elevation.tif", "slope.tif",
    elevation_unit="m", slope_unit="degrees",
)
table.to_csv("static.csv", mode="x")
```

The helper applies band scale and offset, converts individual pixel angles to grade, intersects cells with actual divide polygons and weights by covered area. It rejects missing spatial support. Document source version, CRS, vertical datum, units and the exact fabric vintage with the CSV. A CSV alone cannot establish that its polygons match. Refit and validate after changing attribute products. For locally selected bundles, `selection.json` records each terrain variable’s minimum and maximum during training. The test, predict and realization commands report how many divides are outside each range and give an example. Values are preserved. A value inside the range can still be wrong, particularly if the units or source polygons differ. Check raster band units and metadata tags against the declared conversion. Conflicting units stop the import.

## GPU requirements

Use an environment with CUDA-enabled PyTorch, NVIDIA's CUDA Python bindings, NVRTC and the CUDA headers for cooperative groups and CCCL. The local GB10 setup has PyTorch 2.11.0+cu128, CUDA bindings 12.9.4 and NVRTC 12.8. Install the optional Python bindings alongside the distributed dependencies with `python -m pip install -e '.[distributed,cuda]'`. Set `CUDA_HOME` if the toolkit headers are outside the active environment and standard installation paths.

The trainer compiles the packaged CUDA source once per device in the process. Each network must pass a short hydraulic comparison against PyTorch, including a gradient with respect to local lateral inflow. A failed preflight warns and keeps channel routing on CPU for that run. Errors during an actual solve stop training. The run records both `device` and `routing_device` in `study.json`. Resume requires the original training device and hydraulic backend. Keep the selected model files on CPU for portable NextGen deployment.

A CUDA training window advances independent drainage graphs on separate streams. Each retains its own geometry, adaptive time steps, simulation state and gauge targets. Grouping limits concurrent activation and channel memory. Basins are never spatially split across an internal confluence. The solver saves hourly states and reconstructs one hour at a time in reverse. It supports first-order parameter gradients. The independent water-balance audit uses the host geometry. Validation uses the CPU deployment LSTM with the verified channel backend. Standalone test and BMI replay use CPU inference.

Check throughput with the measured epoch seconds, number of updates and network size. GPU activity alone cannot distinguish useful work on a large drainage system from a few cells advancing many sequential hydraulic steps. The [overnight engineering record](../development_logs_and_review/overnight.md) describes matched timing and numerical comparisons.

## Standard training recipe

When routing on CPU with two weeks of training data or more, the trainer tries PyTorch compilation for the repeated hydraulic step. The startup check compares both the forward result and its derivatives with ordinary PyTorch. An unavailable compiler or failed check keeps ordinary execution. The first epoch may have additional preparation cost. See `compiled_cpu_step` in `study.json` and the per-epoch `compiled` column. These fields refer only to CPU compilation. No local C++ build is required to run the example.

The trainer initializes a fresh OWP-compatible model with a fixed seed. Imported checkpoints are available for inference and interoperability tests. The shared single-layer network uses precipitation, temperature, elevation and terrain slope in that order. Training fits input and target moments only on the training period. A constant predictor gets unit scale and a zero LSTM input column to avoid a random response when transferring to new divides. Observed flow converts to depth with each gauge's entire upstream area. For routing, local predicted depth in mm per hour times **incremental** area in km² divided by 3.6 gives lateral flow in m³/s.

- Run the contributing divides of each basin together in graph order. Reset LSTM and channel states at the beginning of each epoch. Spin up from historical forcing, then carry both states chronologically. Truncate gradients at balanced windows of at most 168 hours. The final hour of each window is followed directly by the first of the next.
- Fit 126 hidden units with forget bias 3, head dropout 0.1, seed 101, gradient norm clipping at 1 and Adam. The nine-epoch learning rates are 0.001 for epochs 1–2, 0.0008 for 3–4 and 0.0005 thereafter.
- Minimize squared routed-flow errors normalized by each gauge's full training deviation in discharge units plus a fixed 0.1 mm/h converted to the local gauge's units. For a gauge with upstream area A in km² and population standard deviation σ of valid fitting depths in mm/h, the denominator in m³/s is `(σ + 0.1) × A / 3.6`. The offset limits the weight assigned to very dry gauges. A change in another basin's observed variance leaves this denominator unchanged. Divide by each gauge's valid training count and average over gauges. The standard optimizer uses this normalized routed discharge residual alone. The OWP head clips negative predictions to zero before routing. Check `zero_gradient_updates` for updates with vanishing gradients. Inspect `zero_runoff_basin_windows` for observed basin windows with no local runoff and `zero_runoff_validation_divides` for entire divides that stay dry through validation. These counts can also reflect genuinely dry conditions. A completely unobserved window advances state without an optimizer step.
- Rebuild spin-up and simulation states with fixed weights and dropout off for validation and test. The initial state comes from forcing history only. Use independent spatial holdouts in future studies before claiming ungauged-basin skill.
- The local model does not enforce a catchment water budget. The channel solver checks a separate conservation ledger. A small numerical residual cannot establish that land runoff or channel geometry is realistic.

## NextGen BMI and routing

`realization` writes one BMI configuration per divide, explicitly labelled hourly weather files, the native realization and exact comma-separated feature selectors. Keep the generated directory, bundle and absolute paths intact. The upstream OWP reader uses the absolute `run_dir` in its configuration. NeuralNgen can load a relocated complete bundle from the location of `config.yml`.

Use a NextGen build with embedded Python and UDUNITS. For a GeoPackage also enable SQLite. The embedded interpreter must be able to import NeuralNgen, PyTorch and bmipy. Set `NGEN_EXE` to the absolute path to your compiled `ngen`. With the previous demo and `MODEL` variable, run the following commands.

```sh
python -m neuralngen.distributed realization demo/case.json "$MODEL" demo/native
(
  cd demo/native
  "$NGEN_EXE" ../divides.geojson "$(cat divides.txt)" ../nexus.geojson "$(cat nexuses.txt)" realization.json
)
python -m neuralngen.distributed route demo/case.json demo/native/outputs demo/routed
```

For a real basin use its GeoPackage in both feature positions. Keep the generated selectors, especially when using the national file. The demo's `fabric.gpkg` is only a relational training fixture. Use its two GeoJSON files for the native example.

```sh
FABRIC=/data/ngen/hydrofabric/conus_nextgen.gpkg
cd path/to/your/realization
"$NGEN_EXE" "$FABRIC" "$(cat divides.txt)" "$FABRIC" "$(cat nexuses.txt)" realization.json
```

The BMI exposes local hourly runoff depth in metres as its main output. NextGen applies its own area and time conversion. The auxiliary local discharge is in m³/s. `route` reads the **catchment** CSVs, checks the time and area conversions, and applies the same hydraulic model used during training. Do not feed native nexus sums or pre-routed flows back into this router. Keep other routing disabled in this workflow.

The replay command needs the same hydrofabric and reference forcing clock. It reads native outputs one block at a time without loading the weather matrix or static predictor table.

Both `predict` and `route` write `predictions.csv` for individual divides and reaches plus `outlet.csv` with total lateral inflow, exported discharge and the hourly balance residual. Direct `predict` starts dry and covers the entire forcing file. To reproduce a later period include enough prior weather to warm up the model. For native continuation, restore **both** the NextGen BMI checkpoint and the prior channel state. Each generated BMI configuration records its UTC start and the expected model digest. The next forcing window must begin exactly one hour after the prior final label. Preserve the original weather inputs and use calendar-aware configurations for both runs. Use `route NEW_CASE NEW_NATIVE_OUTPUTS NEW_DIRECTORY --resume PREVIOUS_DIRECTORY/channel.bin` for contiguous native runs. Read the [BMI restart guide](../development_logs_and_review/bmi.md) for the host protocol, Python replay API and tested limits.

## Physics and scope

The differentiable staggered finite-volume solver integrates the one-dimensional Saint-Venant equations with lateral inflow, signed internal flow, water-surface gradients, advective momentum transport and semi-implicit Manning friction. The grid uses equal cells within each reach, at most 500 m long. The solver limits within-reach area reconstruction at extrema and uses donor values at junctions. It uses double precision, a 0.4 Courant bound checked at both ends of each step and a 120 s maximum substep. At strong confluences it further limits the step using the ratio of total incoming section width to the receiving bed width. The backward pass reconstructs each hour and holds adaptive time steps fixed. The volume residual is the change in channel storage plus outlet volume minus total lateral input. Every routing call also checks each reach separately, subtracting signed inflow from upstream channels. This catches offsetting errors on different tributaries during warm-up, fitting and replay. Keep channel geometry in float64.

Where bankfull depth `Y` and complete width and roughness fields exist, the router uses a trapezoidal main channel and symmetric overbanks. With no depth information it uses a rectangular approximation. A junction shares water level through the first receiving cell. Terminal faces independently continue their bed slopes. A warning flags outlets with bed drops below floating-point resolution at a depth of one metre. Verify the slope and downstream boundary before using such a site. Extend the domain downstream of a study gauge if backwater matters. The model omits tide, dynamic tailwater, reservoir operations, detailed junction angles, levees and lateral floodplain travel. Field calibration and comparison with observed hydrographs are outstanding.

## Reproduce the native test environment

The checked out NextGen revision (`8ccd19b`) requests Python 3.12 or newer for C++ embedding. Use matching interpreter, development headers and NumPy. Install NeuralNgen with its verification dependencies using `python -m pip install -e '.[test,terrain]'` in that interpreter. The tested embedded interpreter was 3.13.12. A separate Python 3.10.20 environment trained the model. I built in a disposable copy with both `extern/pybind11` and `extern/bmi-cxx` populated at the commits pinned by NextGen. The build used GCC 13.3, Boost 1.86, SQLite 3.51.1 and UDUNITS 2.

For a populated source tree, set `NGEN_SRC` to its absolute path. With CMake able to locate Boost, SQLite and UDUNITS, these are the relevant build settings.

```sh
cmake -S "$NGEN_SRC" -B build-ngen \
  -DCMAKE_BUILD_TYPE=Release \
  -DNGEN_WITH_PYTHON=ON -DNGEN_WITH_UDUNITS=ON -DNGEN_WITH_SQLITE=ON \
  -DNGEN_WITH_TESTS=OFF -DNGEN_WITH_ROUTING=OFF \
  -DNGEN_WITH_EXTERN_SLOTH=OFF -DNGEN_WITH_BMI_C=OFF \
  -DPython_EXECUTABLE="$(command -v python)" \
  -DPython_ROOT_DIR="$(python -c 'import sys; print(sys.prefix)')"
cmake --build build-ngen --target ngen -j 3
export NGEN_EXE="$PWD/build-ngen/ngen"
export NGEN_SAMPLE="$NGEN_SRC/data/gauge_01073000"
export OWP_LSTM_ROOT="$HOME/lstm_owp"
python -m pytest -q -W error
```

For nonstandard installation prefixes the development build also supplied `BOOST_ROOT`, `UDUNITS2_INCLUDE_DIR`, `UDUNITS2_LIBRARY`, `SQLite3_INCLUDE_DIR` and `SQLite3_LIBRARY` to CMake. At runtime `UDUNITS2_XML_PATH` pointed at the matching `udunits2.xml`. Check that both interpreters can import the package if the tests and host use separate Python environments. No checked-out NextGen source changes were required. The BMI and OWP integration tests require the files in the referenced checkouts.

## Verification

To check that optimization learns the hidden local signal, run `scripts/verify_distributed_learning.py` with a new output directory. Two synthetic networks have known runoff driven by storms, temperature and terrain. Training sees only routed gauge measurements. The script replays the selected export on CPU and scores later dates in both fitted networks and a third unseen network. Review `summary.csv` alongside the individual values in `gauges.csv` and `divides.csv`. Both verification scripts default to CPU. The gradient script requires a successful CUDA preflight when CUDA is explicitly requested.

```sh
python -m pip install -e '.[test,terrain]'
python -m pytest -q
python scripts/verify_channel_grid.py grid-check
python scripts/benchmark_distributed.py recovery --days 365 --fabric /data/ngen/hydrofabric/conus_nextgen.gpkg --outlet nex-18825
python scripts/verify_channel_gradients.py /data/ngen/hydrofabric/conus_nextgen.gpkg nex-18825 gradients.json
python scripts/verify_channel_gradients.py /data/ngen/hydrofabric/conus_nextgen.gpkg nex-3314041 gpu-gradients.json --device cuda
python scripts/verify_distributed_learning.py runs/learning_check --device cuda
```

Set `OWP_LSTM_ROOT` to the cloned OWP repository for comparison with its published example. Set `NGEN_EXE` and `NGEN_SAMPLE` to a compatible native binary and `ngen/data/gauge_01073000` for native tests. Those integrations skip when their external inputs are absent. The benchmark generates synthetic runoff and uses a 125 m reference grid. It evaluates the selected model on its synthetic test period automatically. Compare the routed gauge scores in `test_metrics.csv` with the withheld synthetic divide scores in `local_skill.csv`. The benchmark also writes `reference_runoff.csv`. This reroutes the known synthetic lateral inputs on the training grid to isolate the effect of the coarser hydraulics and count missed flow reversals. Treat these runs as numerical experiments. See the [results and experiment guide](../development_logs_and_review/verification/README.md) for the regional comparison. See the [development journal](../development_logs_and_review/distributed.md) for exact source revisions and experiments. The [three-hour review](../development_logs_and_review/distributed_review.md) documents the follow-up corrections, regression checks and remaining limitations.
