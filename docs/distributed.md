# Train and deploy the hourly distributed OWP LSTM

A single LSTM predicts incremental runoff in each divide. A differentiable channel network routes that runoff downstream. Observations supervise the **routed discharge** at identified reach ends or nexuses. The same exported LSTM can run separately inside each NextGen catchment using the Basic Model Interface (BMI). The channel model runs once over the whole contributing network.

Start with one verified upstream basin. You can fit a regional model by listing additional disjoint basins in the same command. This research workflow runs on CPU. It does not perform multi-GPU training, reservoir operations or a simultaneous national simulation.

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

Check `demo/run/study.json` for network geometry, gauge faces, areas, dates, training signature and software versions. Monitor `history.csv` for objective, gradient clipping, validation median NSE, update count and maximum hourly volume residual. `best.json` points to the best **validation** epoch. Each improvement gets a deployable directory containing `config.yml`, weights, the OWP scaler layout and validation CSVs.

Use `--epochs 1` for a short plumbing test. To continue an interrupted run, repeat the train command with `--resume`. The epoch count is the total target. The trainer recovers the last committed epoch from `latest.pt` and repeats any unfinished pass. Keep one writer per directory. Use the same software, CPU settings, training data, network and split boundaries for reproducibility. Keep the selected epoch directory intact. On resume the trainer can rebuild missing validation tables from the checkpoint. Switching numerical backends can change the final digits of these results. Changing test values does not change the fit signature.

The local `selection.json` carries the first permissible test hour. The CLI and Python evaluation of a locally loaded model reject a test period overlapping this model's fitting or selection dates. Newly selected bundles include a checksum over selection metadata, model parameters and scalers to help detect accidental file swaps. Earlier exports may lack that checksum. Check that cutoff independently for third-party bundles and keep the metadata with local ones. Training never uses a test score to select weights. Run `test` after selecting the model. The metrics include per-location valid hour counts, NSE, RMSE, volume bias in percent, peak bias and peak lag. A positive bias means overprediction. Volume bias uses net observed flow and is undefined for a nonpositive net total or one indistinguishable from zero at floating-point precision. Lag is positive for a late peak and is omitted for incomplete or tied records. Missing or constant observations have undefined NSE. The median includes only defined scores.

## Prepare a real basin

Supply one JSON case file. Paths are absolute or relative to its directory. The following example uses a local national fabric, a verified junction identifier and placeholders for your other files and dates.

```json
{
  "fabric": "/data/hydrofabric/conus_nextgen.gpkg",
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

Each basin carries separate recurrent and channel states. One shared parameter set learns from all basins. The trainer pools the input statistics across training divide-hours, static statistics across divides and target statistics across available gauge-hours. It accumulates gradients across basins, giving each gauge equal weight over the full training record. It clips and updates once per common window. A basin with no observations in a window still advances its states. Model selection uses the median across all defined validation gauge NSEs. `study.json` records each basin in command order, along with its signature, gauge support and channel mesh. Every basin's forcing must currently fit in memory.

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

net = load_network("/data/hydrofabric/conus_nextgen.gpkg", outlet="nex-18825")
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

fabric = "/data/hydrofabric/conus_nextgen.gpkg"
network = load_network(fabric, outlet="nex-18825")
table = terrain_attributes(
    fabric, network.divide_ids, "elevation.tif", "slope.tif",
    elevation_unit="m", slope_unit="degrees",
)
table.to_csv("static.csv", mode="x")
```

The helper applies band scale and offset, converts individual pixel angles to grade, intersects cells with actual divide polygons and weights by covered area. It rejects missing spatial support. Document source version, CRS, vertical datum, units and the exact fabric vintage with the CSV. A CSV alone cannot establish that its polygons match. Refit and validate after changing attribute products. For locally selected bundles, `selection.json` records each terrain variable’s minimum and maximum during training. The test, predict and realization commands report how many divides are outside each range and give an example. Values are preserved. A value inside the range can still be wrong, particularly if the units or source polygons differ. Check raster band units and metadata tags against the declared conversion. Conflicting units stop the import.

## Standard training recipe

For two weeks of training data or more, the trainer tries PyTorch CPU compilation for the repeated hydraulic step. The startup check compares both the forward result and its derivatives with ordinary PyTorch. An unavailable compiler or failed check keeps ordinary execution. The first epoch may have additional preparation cost. See `compiled_cpu_step` in `study.json` and the per-epoch `compiled` column. No local C++ build is required to run the example.

The trainer initializes a fresh OWP-compatible model with a fixed seed. Imported checkpoints are available for inference and interoperability tests. The shared single-layer network uses precipitation, temperature, elevation and terrain slope in that order. Training fits input and target moments only on the training period. A constant predictor gets unit scale and a zero LSTM input column to avoid a random response when transferring to new divides. Observed flow converts to depth with each gauge's entire upstream area. For routing, local predicted depth in mm per hour times **incremental** area in km² divided by 3.6 gives lateral flow in m³/s.

- Run the contributing divides of each basin together in graph order. Reset LSTM and channel states at the beginning of each epoch. Spin up from historical forcing, then carry both states chronologically. Truncate gradients at balanced windows of at most 168 hours. The final hour of each window is followed directly by the first of the next.
- Fit 126 hidden units with forget bias 3, head dropout 0.4, seed 101, gradient norm clipping at 1 and Adam. The nine-epoch learning rates are 0.001 for epochs 1–2, 0.0008 for 3–4 and 0.0005 thereafter.
- Minimize squared routed-flow errors normalized by each gauge's full training deviation plus 0.1 times the pooled depth deviation converted to the local gauge's units. Divide by each gauge's valid training count and average over gauges. Penalize negative raw depth before the nonnegative deployment clamp. A completely unobserved window advances state without an optimizer step.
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
FABRIC=/data/hydrofabric/conus_nextgen.gpkg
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

```sh
python -m pip install -e '.[test,terrain]'
python -m pytest -q
python scripts/verify_channel_grid.py grid-check
python scripts/benchmark_distributed.py recovery --days 365 --fabric /data/hydrofabric/conus_nextgen.gpkg --outlet nex-18825
python scripts/verify_channel_gradients.py /data/hydrofabric/conus_nextgen.gpkg nex-18825 gradients.json
```

Set `OWP_LSTM_ROOT` to the cloned OWP repository for comparison with its published example. Set `NGEN_EXE` and `NGEN_SAMPLE` to a compatible native binary and `ngen/data/gauge_01073000` for native tests. Those integrations skip when their external inputs are absent. The benchmark generates synthetic runoff and uses a 125 m reference grid. It evaluates the selected model on its synthetic test period automatically. Compare the routed gauge scores in `test_metrics.csv` with the withheld synthetic divide scores in `local_skill.csv`. The benchmark also writes `reference_runoff.csv`. This reroutes the known synthetic lateral inputs on the training grid to isolate the effect of the coarser hydraulics and count missed flow reversals. Treat these runs as numerical experiments. See the [results and experiment guide](../development_logs_and_review/verification/README.md) for the regional comparison. See the [development journal](../development_logs_and_review/distributed.md) for exact source revisions and experiments. The [three-hour review](../development_logs_and_review/distributed_review.md) documents the follow-up corrections, regression checks and remaining limitations.
