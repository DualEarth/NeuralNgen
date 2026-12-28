# All 80 regional watersheds passed input verification

27 December 2026, Central time

The [station registry](../../../configs/ngiab_regional/stations.csv) spans 24 states and 14 two-digit hydrologic regions. The verified inputs are in `/data/ngen/regional/` on the GB10. The local `manifest.json` maps each eight-digit USGS identifier to its case. This collection prepared data only. The [v11 results](../regional_v11_result/README.md) describe a separate experiment using earlier records and basin-average weather.

## Discharge coverage exceeds the 80% minimum in each period

The last three columns give the **lowest coverage at any gauge** in the indicated group for the corresponding dates. The count of complete hours includes September 2018 for state initialization. Each gauge has 50,400 UTC hours through the end of May 2024. The 20 reserve watersheds remain outside scaling, fitting, model selection and method development for all dates.

| Assignment | Watersheds | Divides | Complete gauge hours | Fitting dates | Validation dates | Test dates |
|---|---:|---:|---:|---:|---:|---:|
| Training | 60 | 2,888 | 2,916,446 | 84.617% | 83.139% | 87.346% |
| Reserve | 20 | 951 | 975,233 | 87.702% | 88.208% | 90.352% |
| All | 80 | 3,839 | 3,891,679 | 84.617% | 83.139% | 87.346% |

The [discharge audit](discharge_check.csv) verified the checksums of 512 USGS responses and independently reconstructed the hourly averages and missing observations. Of 4,032,000 station hours, 3,891,679 (96.52%) had four approved quarter-hour readings with finite, nonnegative discharge and no qualifier. The other 140,321 remain missing. The two calculations agreed on every missing value. Their maximum absolute difference was 2.27e-13 m³/s.

The archive included 747,799 samples between quarter-hour marks across 35 gauges. These readings stayed outside the averages. At Little Bighorn River (06289000) the timestamp parser encountered a mixture of whole and fractional seconds. Reading both formats retained 48,903 complete hours and excluded 5 readings off the grid. The collector also honors USGS retry intervals across its download workers.

## Weather varies among catchments in every watershed

The [Carmel preparation procedure](../../../scripts/prepare_carmel.py) used NGIAB data preprocessor revision `684e173`, the national v2.2 hydrofabric and NOAA AORC v1.1. Each divide has local precipitation and air temperature, mean elevation and slope. The verifier compared all 193,485,600 divide hours with the original divide series for both fields. At hour *t* it used precipitation ending at *t* + 1 hour and temperature at *t*.

The [weather table](weather.csv) counts the hours when the range across divides exceeded zero. Even the smallest such counts were 4,048 hours for precipitation and 50,385 for temperature. This check detects uniform copies of basin weather. Meteorological accuracy requires separate observations.

## The registered outlets match the production reader

The [case inventory](inventory.csv) records geometry, drainage area, outlet distances and observation coverage. Of the 80 gauges, 53 receive flow from one terminal reach and 27 from multiple reaches. The largest absolute difference between mapped and USGS drainage area was 4.6770%. All station points fell within their mapped watersheds. Local divide and reach areas agreed within the relative tolerance of one part per million.

The [selection record](selection.md) traces the original 507 stations and three training replacements. Two candidates shared polygon area with other networks. Mad River had a flat outlet. Salmon River qualified after a single extension of the initial size limit to 258 divides. The replacement checks retained all 20 reserve assignments. For Redwood Creek the geometry reader verified that two points of interest described the same junction. The source layers retain both records.

## The collection can be checked offline

Follow the [data guide](../../../docs/distributed.md#collection-can-resume-from-the-local-cache) to collect missing cases. The verification command below uses local inputs and regenerates the manifest and inventory. The remaining commands compare the archived results with fresh calculations from the same release. Run them from the NeuralNgen root on the GB10.

```sh
set -o pipefail
export PYTHONPATH="$PWD/src:$HOME/NGIAB_data_preprocess/modules"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PREP=runs/carmel/prep-env/bin/python
D=development_logs_and_review/verification/ngiab_regional
"$PREP" scripts/prepare_regional_ngiab.py verify
cmp /data/ngen/regional/inventory.csv "$D/inventory.csv"
"$PREP" "$D/audit_weather.py" | cmp - "$D/weather.csv"
python "$D/audit_discharge.py" | cmp - "$D/discharge_check.csv"
```

The [directory totals](storage.csv) and [station totals](regional_storage.csv) include the shared NOAA cache and retained staging files. Recalculate current usage with `python scripts/ngen_inventory.py`. The [test run](tests.log.txt) passed 618 tests with 14 PyTorch deprecation warnings.

## The GPU loaded all 60 training networks before optimization

On 27 December 2026 the [NGIAB launcher](../../../docs/distributed.md#train-the-60-ngiab-watersheds) prepared the v11 response schedule under `runs/ngiab_regional_v1/`. A second invocation through detached tmux reopened the same checkpoint with zero passes and zero frozen evaluations. All 20 reserves remained outside the numerical tests.

- The [hydraulic response table](travel_response.csv) records three reference rates for each of 60 source networks. All 180 solves met the existing equilibrium and sensitivity checks. The median preparation time per network was 11.55 seconds. North River at Palmyra (05501000) took 211.8 seconds. Its reach `wb-1084326` is 32.7 m long. The hydraulic solver preserves the mapped reach and uses adaptive internal steps.
- The [GPU test](gpu_preflight.log.txt) used 2,888 independent weather histories. Each of the 209 windows contained observations at 52 to 60 gauges. Each gauge contributed to 184 to 209 windows. With fixed weights and dropout disabled, the first two windows matched a continuous replay exactly after the same travel projection.
- Backpropagation through the same two windows with training dropout produced finite gradients. Across both windows, 2,739 divides received a detectable gradient at positive runoff. This count covers two windows at initialization. Full-pass coverage appears in `training_signal-*.csv` during fitting. PyTorch peak allocation was 33.30 GiB in the check.
- A 24-hour frozen nonlinear routing check covered all 60 training networks in groups of 48 and 12. The largest absolute hourly volume residual was below 7 × 10⁻⁹ m³. The optimizer took zero steps and the checkpoint digest remained unchanged.
- The [integration test run](launcher_tests.log.txt) passed 622 tests with 14 PyTorch deprecation warnings. The [synthetic launcher tests](../../../tests/test_train_ngiab_regional.py) exercised preparation with reserve data absent, fitting, frozen scoring, restart verification, and rejection of changed inputs or uniform copies of basin weather.
