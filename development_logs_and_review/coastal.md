# Coastal California distributed training

## The study closed after three spatial tests

We completed three 30-epoch GB10 fits. Each held-out river missed both the hourly NSE and absolute volume bias criteria. The model underestimated runoff in all three transfers.

| Training networks | Held-out river or creek | Selected epoch | Valid hours | Hourly NSE | Volume bias |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2 | [Lopez Creek](verification/coastal/round01/metrics.csv) | 27 | 46,159 | 0.281 | −38.38% |
| 12 | [Salsipuedes Creek](verification/coastal/round02/metrics.csv) | 27 | 48,432 | 0.158 | −59.49% |
| 13 | [Big Sur River](verification/coastal/round03/metrics.csv) | 29 | 48,575 | 0.212 | −80.88% |

We closed the queue on December 22, 2026. The [active plan](../configs/coastal/plan.json) ends at Big Sur. The original decision files preserve the candidate lists in effect at scoring. Two supplemental stations were prepared and remained unused. The interrupted fourth fit had added Big Sur, which had already been evaluated. Its first epoch checkpoint is retained for provenance in `runs/coast_30_round_04/latest.pt`. This fit produced no transfer result. An exploratory readout replay on the third fit's source basins was also stopped. Its proposed gain was never applied to any study checkpoint or holdout. Exit statuses in the queue and replay logs reflect intentional interruption.

## The record separates numerical tests from basin transfer

This study uses GB10 GPU training for a shared OWP LSTM and differentiable channel routing. The [methodology paper](../manuscript/main.pdf) reports numerical and implementation checks. The present record documents basin selection, model selection and outcomes for spatial transfer. The regional experiments have an adaptive stopping rule. Their scores should be read in order, including unsuccessful attempts.

## A fixed decision rule controls expansion

The original three controls in the [ordered plan](../configs/coastal/plan.json) were saved before any target basin was scored. Two supplemental controls were appended after the first transfer and before the second. Each saved decision retains the rule loaded for that run. The primary record runs from 1 October 2018 through 31 May 2024 UTC after a 720-hour weather-only spin-up. Each target is excluded from all parameter updates, normalization, optimizer tuning and checkpoint selection for its own test. The scoring script matches the location to USGS metadata and verifies network disjointness. We score every valid hour in the record after spin-up. The last 5,856 hours also hold out the calendar period.

An attempt passes when **hourly NSE is at least 0.5 and absolute volume bias is at most 25%** on the full record. NSE is one minus the sum of squared errors divided by the sum of squared departures of discharge from its observed mean. Volume bias is 100 times the sum of predicted minus observed flow divided by the sum of observed flow. Negative bias denotes missing volume. Each calculation pairs observations and predictions at the same valid hours. The two criteria were chosen before evaluation. They are engineering targets for this series.

| Round | Training set | Reserved network | USGS |
| --- | --- | --- | --- |
| 1 | Carmel River and Arroyo Seco near Pasadena | Lopez Creek near Arroyo Grande | 11141280 |
| 2 | Both original networks, Lopez Creek and nine additional coastal networks | Salsipuedes Creek near Lompoc | 11132500 |
| 3 | The 12 preceding training networks plus Salsipuedes Creek | Big Sur River near Big Sur | 11143000 |

The nine additional gauges are Sespe Creek near Wheeler Springs (11111500), Matilija Creek (11114495), Atascadero Creek near Goleta (11120000), Alamo Pintado Creek (11128250), Nacimiento River (11148900), San Lorenzo Creek below Bitterwater Creek (11151300), Arroyo Seco near Soledad (11152000), Corralitos Creek (11159200) and San Lorenzo River at Big Trees (11160500). Arroyo Seco near Soledad and Arroyo Seco near Pasadena are separate networks.

A failed basin becomes eligible for training and validation in the next round with the original calendar split. Its test observations remain excluded from that fit. The decision to expand the region uses its previous spatial score, which includes those dates. The procedure therefore does not provide an independent estimate of average coastal performance. A separate, untouched group of sites would be required for that claim.

## Hourly records determine eligibility

The weather is the NOAA [AORC v1.1 archive](https://registry.opendata.aws/noaa-nws-aorc/). The [NGIAB data preprocessor](https://github.com/CIROH-UA/NGIAB_data_preprocess/tree/684e173) supplies the v2.2 hydrofabric subsetting and fractional-cell weighting operations. Each divide receives its own precipitation and temperature. The cache stores only needed Zarr objects. New cases share `/data/ngen/coastal/aorc`. Files for a station are under `/data/ngen/coastal/<USGS ID>`. The original cases remain at `/data/ngen/carmel` and `/data/ngen/arroyo_seco`.

Each [USGS continuous discharge record](https://api.waterdata.usgs.gov/ogcapi/v1/collections/continuous) uses parameter 00060, statistic 00011, and four approved nonnegative readings without qualifiers, at minutes 00, 15, 30 and 45. Missing readings mask the hour. For gauges switching to five-minute reporting, the adapter handles truncated annual requests by retrying with four-month blocks. It retains the same four timestamps per hour. Each station folder includes raw responses, digests, query dates and record counts.

We screened the [19 candidates](../configs/coastal/stations.csv) for mapped drainage area within 5% of the agency value, valid hourly coverage of at least 80% and variable flow in each partition. Twelve candidates passed. The [station coordinates](../configs/coastal/coordinates.csv) include their source URLs. The [geometry report](verification/coastal/geometry.csv) gives the crosswalk, coverage, both distance measures, overlap checks, area differences and affected flowpaths.

| Excluded station | Training coverage | Validation coverage | Test coverage | Reason |
| --- | ---: | ---: | ---: | --- |
| Santa Cruz Creek 11124500 | 91.03% | 60.82% | 87.57% | Validation gap |
| Zaca Creek 11129800 | 99.30% | 56.74% | 99.11% | Validation gap |
| San Antonio Creek 11136100 | 86.34% | 49.97% | 67.79% | Validation and test gaps |
| Huasna River 11137900 | 97.22% | 76.35% | 98.63% | Validation gap |
| Tres Pinos Creek 11157500 | 92.82% | 85.72% | 64.48% | Test gap |
| Arroyo Seco near Greenfield 11151870 | | | | Incomplete response for the requested calendar |
| Aptos Creek 11159690 | | | | Incomplete response for the requested calendar |

All 346 additional divides had valid polygons. None of the 12 networks shared identifiers or polygon area with another member of the pool. Two adjacent reaches in San Lorenzo Creek have conflicting flowpath and divide areas. The differences for `wb-3320014` and `wb-3320003` are opposite in sign and each is 2.37870 km² in magnitude. Independent projected polygon areas confirm the divide values used to convert runoff depth to discharge. This case emits an expected area warning.

## The trainer preserves the original control

The source revision at the start of the experiment was `13df8a9fa5541ae7fed1dcb2253f7d51f1dd2b66`. Round 1 extends the epoch 9 checkpoint from `runs/carmel_arroyo_seco` to 30 epochs under `runs/coast_30_pair`. Only `latest.pt` and `study.json` were copied into the new run. The trainer restored Adam, the original dropout sequence, training history and model selection, then rebuilt the missing derived export. No training or normalization statistics from any new station enter round 1. Later rounds each initialize a new network from seed 101, refit normalization on the training period only and use 30 epochs. The rate schedule is 0.001 for epochs 1 and 2, 0.0008 for 3 and 4, and 0.0005 thereafter. The selected epoch minimizes the mean normalized validation error across the fitting gauges and may be earlier than epoch 30.

The original fit uses the original cuDNN arithmetic with TF32 allowed. New GPU fits request IEEE single precision for recurrent products. The policy is saved in the study and checkpoint and scoped to the training pass. Prior checkpoints retain their original caller settings on resumption. The [end-to-end gradient study](../manuscript/data/training_gradient.csv) compared both modes on an identical export and replicated each mode with the production precision context. Across the two wettest training windows and four step sizes per window, the median recurrent directional discrepancy was 2.047% with TF32 allowed and 0.01074% with full single precision. The largest full-precision discrepancy, 2.402%, occurred at the largest step size in the Arroyo Seco window. This test motivates the arithmetic setting. It does not establish better streamflow predictions.

## Reproduction uses the stored basin order

Run the commands from the project root. The preparation commands require the geospatial environment used for the original Carmel case. They write only fresh case directories. The workstation has all 12 direct cases and two supplemental cases.

```sh
export PYTHONPATH="$PWD/src:$HOME/NGIAB_data_preprocess/modules"
PREP=runs/carmel/prep-env/bin/python
for gauge in 11111500 11114495 11120000 11128250 11132500 11141280 11143000 11148900 11151300 11152000 11159200 11160500
do
    "$PREP" scripts/prepare_coastal.py "$gauge" || break
done
"$PREP" scripts/check_coastal_geometry.py
```

For the GPU driver, activate the PyTorch environment with the distributed and CUDA dependencies. See the [GPU requirements](../docs/distributed.md#gpu-requirements). A new output root produces fresh fits. Reusing a root resumes its existing checkpoints and verifies saved decisions. The original control was started from its saved epoch 9 state as described above.

```sh
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u scripts/train_coastal.py --runs runs/coastal_repeat
```

Each run contains `study.json`, `history.csv`, `validation_history.csv`, `latest.pt` and `best.json`. The selected directory includes OWP weights, scaling constants, configuration and validation predictions. Keep the directory together. Each transfer directory has time-aligned `predictions.csv`, four rows of `metrics.csv` and `provenance.json` with the frozen model identity and input and output hashes. The source calendar labels in the transfer table indicate which timestamps correspond to the training, validation and later periods of the source basins. All three periods are spatially held out. The run-level `decision.json` preserves the original rule and result.

The driver stops with status 0 after passing both criteria. Status 3 indicates the planned reserves have been evaluated and none passed. A training error, invalid coverage or data mismatch stops the sequence for inspection. Additional station identifiers may be appended to the holdout list, preserving the preceding order. The driver uses a Linux file lock to prevent concurrent writers.

## Verification before scoring the first reserve

On December 21, 2026 the complete working-tree suite passed 415 tests with CUDA, the OWP implementation, NGIAB, terrain support, bmipy and a Python-enabled NextGen executable. The run used one CPU thread for each numerical library, Python 3.10.20, PyTorch 2.11.0+cu128 on the GB10, and Python 3.13.12 embedded in NextGen. Ruff 0.17.8 passed the lint and format checks. The two older analysis scripts were reformatted to satisfy the repository checks. Before and after comparisons in separate scratch directories produced byte-identical CSV and PNG outputs. The archived model and figure directories were left unchanged.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OWP_LSTM_ROOT="$HOME/lstm_owp"
export NGEN_SAMPLE="$HOME/ngen/data/gauge_01073000"
export PYTHONPATH="$PWD/src:$HOME/NGIAB_data_preprocess/modules"
# Use a Python-enabled native executable with its embedded dependencies available.
export NGEN_EXE=/path/to/ngen
runs/carmel/prep-env/bin/python -B -m pytest -q -rs -p no:cacheprovider tests
ruff check src tests analysis scripts manuscript
ruff format --check src tests analysis scripts manuscript
```

The [manuscript data directory](../manuscript/data) stores the comparisons used for the paper. The analytical checks use prescribed runoff or training-period inputs. The deployment comparison uses a fixed epoch 9 export and the same seven-day meteorological input on all paths. Direct PyTorch, stand-alone Python BMI, and native NextGen simulations used external NeuralNgen routing. Restart at hour 73 exactly matched continuous native outputs for every one of the 13,608 divide-hours and reach-hours. The maximum absolute native versus batched outlet deviation was 6.3342 × 10⁻⁷ m³/s. The host build used NextGen revision 8ccd19b with its pinned submodules, GCC 13.3, Boost 1.86, SQLite 3.51.1 and UDUNITS 2.2.28 in an isolated build directory.

GPU routing for the additional 12 meshes reproduced separate execution exactly for 24,912 reach-hours, including gradients and final hydraulic states. The 125, 250, 500 and 1,000 m grid runs illustrate the influence of mesh size on the outlet and the backpropagated gradient. The grouped and individual checks use independent hydraulic time steps per network. They do not benchmark wall time. Several verification runs shared the device with the two-river training run.

The independent-basin evaluator rejected the two training networks as proposed holdouts. A separate controlled regression test changed all target observations while preserving forcing. The simulated outputs were identical. The checkpoint test used a two-by-two design with epoch restart and held-out weather and discharge perturbations. The model, optimizer, random state, selection and validation records matched the control in all conditions.

## The 30-epoch two-river fit fell short on Lopez Creek

The selected checkpoint came from epoch 27. The mean normalized validation error was 4.37690. All 30 epochs used CUDA for the LSTM and channel router. The optimizer made 6,270 updates, including 1,005 clipped gradients and 241 zero norms. The maximum hourly water balance residual in training was 1.15 × 10⁻⁹ m³. The epoch with the lowest validation loss still produced zero local runoff in 16 of 81 divides over the validation year. These counts are a diagnostic of the output constraint and available signal.

| Lopez Creek period | Valid hours | Hourly NSE | RMSE (m³/s) | Volume bias |
| --- | ---: | ---: | ---: | ---: |
| All post-spin-up hours | 46,159 | 0.281 | 0.992 | −38.38% |
| Oct 2018 to Sep 2022 | 32,698 | 0.216 | 0.221 | +27.83% |
| Oct 2022 to Sep 2023 | 8,207 | 0.240 | 2.255 | −60.08% |
| Oct 2023 to May 2024 | 5,254 | 0.289 | 0.630 | −57.63% |

An independent recomputation matched the paired-hour NSE and volume bias against the archived USGS record. The observed and simulated volumes on those hours were 41.144 and 25.353 million m³. The maximum absolute hourly channel balance residual was 4.37 × 10⁻¹¹ m³. The frozen weights and scaler digest is `7270f6afdb7a8d95f21b17292d14ff6fd1dc55be0dfd49d2cc4eaca37167eda1`. The [metrics](verification/coastal/round01/metrics.csv), [decision](verification/coastal/round01/decision.json), [training history](verification/coastal/round01/history.csv) and [validation by gauge](verification/coastal/round01/validation_history.csv) preserve the first attempt.

The driver started the next fit from scratch using 12 disjoint networks, 13 gauges, 400 divides and 4,303 channel cells. The verified training inventory uses IEEE single-precision recurrent products. Salsipuedes Creek remains outside this fit.

## The regional training data concentrate the loss in a few weeks

The [13 source gauge records](../manuscript/data/periods.csv) have higher mean discharge during validation than during training at every gauge. The median of the validation to training ratios is 5.15 for observed discharge on valid hours and 2.43 for upstream area-weighted precipitation on all calendar hours. At a constant prediction of zero, ten of the [209 training windows](../manuscript/data/windows.csv) account for 87.40% of the total residual loss. The last 13 account for 0.0035%. These statistics use only the 12 fitted networks.

The loss uses equal coefficients for equal standardized residuals. To estimate the contribution of a common physical error, set the residual depth to the same value at every observed hour. The coefficient at gauge g is proportional to the square of its area divided by the square of its discharge scale. Alamo Pintado Creek and San Lorenzo Creek below Bitterwater Creek jointly supply 77.62% of that coefficient. They have the two lowest training depth scales. At epoch 22 every validation gauge underestimated volume. The median signed bias was −84.28%.

### A paired experiment isolates the effect of gauge scaling

We retained a separate copy of the epoch 22 checkpoint before completion of epoch 23. The [scale comparison](../analysis/coastal_scale_check.py) reruns epochs 23 and 24 with the same input order, dropout sequence, initial optimizer state, recurrent precision, 209 windows, clipping and learning rate. During the training steps alone it sets the gauge scale to the mapped upstream area multiplied by the pooled training depth standard deviation divided by 3.6. We evaluate the original normalized loss, median hourly NSE and median absolute volume bias at all 13 validation gauges. Lower original validation loss, higher median NSE and lower median absolute volume bias provide evidence of improvement. The experiment writes validation diagnostics only and does not change any production checkpoint. No reserved gauge is evaluated in this comparison.

For replication, pause a separate repeat of the same 12-network run at epoch 22 or run it through epoch 22 and save its last checkpoint to `runs/coastal_scale_check/initial.pt`. Continue the original schedule for the control epochs. Run `PYTHONPATH=src python analysis/coastal_scale_check.py` with the GPU training environment. The script reads the two completed control epochs from `runs/coast_30_round_02/validation_history.csv`. The training loss magnitudes use different scales. Only the validation calculations share their reference units.

The initial checkpoint digest is `8914bcee96e940014769e4c168965a209e42db4c6180efc4171edbafbbae8228`. The [paired table](verification/coastal/scales/comparison.csv) and [epoch 23](verification/coastal/scales/pooled-23.csv) and [epoch 24](verification/coastal/scales/pooled-24.csv) records preserve the trial. The control gauges are in the full round 2 validation history.

| Epoch | Training scale | Original validation loss | Median hourly NSE | Median absolute volume bias |
| ---: | --- | ---: | ---: | ---: |
| 23 | Gauge | 11.3620 | 0.150 | 82.35% |
| 23 | Pooled depth | 10.0536 | 0.212 | 75.47% |
| 24 | Gauge | 11.4598 | 0.133 | 83.37% |
| 24 | Pooled depth | 9.9599 | 0.222 | 77.33% |

All 13 fitting gauges improved on both hourly NSE and absolute volume bias in both paired comparisons. The original validation loss declined by 11.52% and 13.09%, respectively. The magnitude of the volume error warrants further investigation. These are paired continuations of one checkpoint on the same validation year. They provide no direct test of performance on an independent basin.

### The late training scale changes for subsequent fits

We locked this decision before scoring Salsipuedes Creek. Rounds 1 and 2 keep the original training and validation scales throughout. Beginning in round 3, epochs 1 through 22 use the same gauge-specific training scales. Epochs 23 through 30 use the common training depth scale in the residual numerator's units, with the original per-gauge observation masks and counts. The paired trial determined the transition point. It provides two observed epochs of evidence for an eight-epoch schedule. Every epoch remains eligible for selection under the original validation criterion. No other optimization setting changes. This is an adaptive experiment, so the training procedure and source population both differ between rounds 2 and 3.

The coastal driver supplies `--pooled-depth-after 22` for these fits. This setting enters the training fingerprint. The study stores both sets of scales and the transition point. The driver verifies the actual scale history before scoring, and rejects checkpoint recovery under a changed schedule. The ordinary training command keeps the original objective when the setting is omitted.

### Additional coverage checks identify possible reserve basins

The [extended screening](verification/coastal/extended_screening.csv) uses the original three calendar partitions. We checked 82 source responses for seven additional direct matches and five earlier exclusions. Each page had a verified checksum and record count and no continuation link. Hourly coverage was below 80% in at least one period at 11136800, 11138500, 11140000 and 11140585. Two other gauges lie within the Los Angeles metropolitan area. We retained the original central coast corridor. The screening and mapping of potential reserves use station metadata, geometry and observation availability alone.

### Two unused stations underwent separate spatial screening

The [supplemental registry](../configs/coastal/supplemental.csv) records the reason for each exception to the direct gauge crosswalk. We required the station to fall inside the divide of the unique nearest terminal reach and within 110 m of its line, in addition to the original 5% area and 80% coverage screens. Both cases have complete hourly weather from NGIAB. The [separate geometry check](verification/coastal/geometry_supplemental.csv) verifies each against 15 other networks including both original rivers. The original geometry table and synthetic 12-network routing experiment keep their original membership.

Santa Barbara Canyon Creek has no gauge record in the national fabric. Its closest incoming reach is 57.38 m from the station. Its modeled outlet lies 1,029 m away and collects six terminal faces. The mapped area exceeds the reported area by 2.64%. Santa Paula Creek has a fabric entry on a different tributary. The source point falls within the main stem divide, 25.81 m from its flowpath. We selected the end of that reach, 2,088 m from the station, with mapped area 4.18% above the inventory. The earlier screening location at the upstream junction put the station outside the basin. Its cached screen is archived under the station directory. These boundary decisions introduce additional uncertainty in the timing and area represented by the two gauges.

To reproduce the separate checks, use the same preparation environment after the original cases are in place.

```sh
"$PREP" scripts/prepare_coastal.py 11136600
"$PREP" scripts/prepare_coastal.py 11113500
"$PREP" scripts/check_coastal_geometry.py --supplemental
```

## The original GPU launch settings retained their speed

We compared three CUDA launch policies using the same epoch 22 weights, 12 fitting basins, input order, gauge masks, dropout sequence and hydraulic kernel. We selected three wet training windows starting at 20 UTC on January 23, 2021, 09 UTC on December 11, 2021 and 20 UTC on January 13, 2019. Each replay used 24 antecedent hours and a forward and reverse pass without a parameter update. The [raw timings and checksums](verification/coastal/cuda_dispatch.jsonl) record the start dates, trace digests, step counts and comparisons. The location of the local reproduction scripts is `runs/coastal_launch_check`.

We excluded setup and warm-up. Two repetitions per window yielded six comparisons. Production uses 32 threads for meshes with at most 32 cells and 64 otherwise. Packing networks with 65 to 256 cells into one block took 96.98 s across six passes versus 97.60 s with production settings. Only three paired times improved and the median change was −0.19%. A single block for every mesh took 172.16 s. All 18 timed passes matched the reference on the checked hydraulic and neural states, step counts, runoff, discharge, balance residuals, lateral and parameter gradients and random state. The GB10 also ran the regional fit. These selected windows support keeping the existing launch settings. Their times depend on concurrent load and the hydraulic conditions of each window.

After adding the two explicit spatial mappings and seven regression cases, the [complete suite](verification/coastal/pytest_supplemental.txt) passed 422 tests in 141.73 seconds on December 22, 2026. It used the same native host, geospatial, OWP, BMI and CUDA dependencies described above. Lint and formatting checks passed for 98 Python files.

The [schedule and integration tests](verification/coastal/pytest_schedule.txt) passed all 432 tests with the same dependencies after adding the common depth transition. The new tests check the transition against both training histories, reproduce an uninterrupted run across the transition with exact optimizer and parameter equality, reject changed schedules on restart and exercise early stopping at every original reserve. The run coordinator was suspended while the 12-network worker finished. The queued replacement checks the worker exit state and all 30 epoch records before resuming the experiment with the updated code.

## The 12-network fit underestimated discharge at Salsipuedes Creek

All 30 epochs used the GB10 for training and routing, with 209 updates and 13 gauges available at validation in every epoch. The fit completed 6,270 updates, including 885 clipped gradients and 510 zero norms. The largest absolute hourly network balance residual during training was 2.30 × 10⁻⁹ m³. The minimum original validation loss of 10.31548 occurred at epoch 27. All 400 divides produced some runoff during that validation year. The median volume bias across the fitting gauges was −76.07%. The 30 epoch durations sum to 9.18 hours, including the intervals shared with the diagnostics.

| Salsipuedes Creek period | Valid hours | Hourly NSE | RMSE (m³/s) | Volume bias |
| --- | ---: | ---: | ---: | ---: |
| All post-spin-up hours | 48,432 | 0.158 | 4.336 | −59.49% |
| Oct 2018 to Sep 2022 | 34,585 | 0.109 | 2.159 | −33.49% |
| Oct 2022 to Sep 2023 | 8,419 | 0.160 | 7.736 | −68.91% |
| Oct 2023 to May 2024 | 5,428 | 0.151 | 6.728 | −67.42% |

The paired observations summed to 85.356 million m³. The model supplied 34.574 million m³ over the same hours. The largest absolute hourly channel balance residual was 1.60 × 10⁻¹⁰ m³. The [independent check](../manuscript/verify_regional.py) reconstructed all 30 selection losses directly from per-gauge validation RMSE. It paired predictions against the original station archive and reproduced all four NSE and bias calculations within 1.5 × 10⁻¹⁴. The frozen weights and scaler digest is `748d9edb91f4cc9ad9cb38fab6a3be9bb99d091b8c95a456101f5fb84c4009bf`. The [metrics](verification/coastal/round02/metrics.csv), [decision](verification/coastal/round02/decision.json), [training history](verification/coastal/round02/history.csv) and [validation by gauge](verification/coastal/round02/validation_history.csv) retain the second attempt.

The original worker exited successfully after epoch 30. We retired its suspended parent at the boundary. Status 143 in `runs/coastal_schedule.status` refers to this retired process. The historical record continues in `runs/coastal_schedule_v2.log`. The replacement driver verified the first decision and the 12-network checkpoint, then scored the second reserve once. The second fit failed both conditions. The next fit began with 13 independent networks, 14 gauges, 413 divides and 4,466 hydraulic cells. Salsipuedes Creek joined fitting and Big Sur River (11143000) remained outside fitting and selection. The new study recorded the planned optimizer scale transition after epoch 22.

## The Big Sur River transfer underestimated total runoff

The third fit completed 30 epochs in 8.31 hours of logged epoch time. It used 13 independent networks, 14 gauges, 413 divides and 4,466 channel cells. Of 6,270 optimizer updates, 821 required clipping and 724 had zero gradient norm. The largest absolute hourly water balance residual in training was 5.44 × 10⁻⁹ m³. Validation used all 14 gauges at every epoch. The change of training scale occurred on schedule at epoch 23. Validation loss declined from 11.1483 at epoch 22 to 9.1352 at the selected epoch 29. Each divide produced some runoff during the selected validation year. The median signed validation volume bias at that checkpoint was −71.15%.

| Big Sur River period | Valid hours | Hourly NSE | RMSE (m³/s) | Volume bias |
| --- | ---: | ---: | ---: | ---: |
| All post-spin-up hours | 48,575 | 0.212 | 6.086 | −80.88% |
| Oct 2018 to Sep 2022 | 35,014 | 0.211 | 3.897 | −83.95% |
| Oct 2022 to Sep 2023 | 7,715 | 0.113 | 12.251 | −80.47% |
| Oct 2023 to May 2024 | 5,846 | 0.092 | 4.324 | −72.62% |

Paired observations amounted to 562.610 million m³. The model delivered 107.583 million m³ on the same hours. The maximum absolute hourly channel balance residual was 1.60 × 10⁻¹⁰ m³. The [recalculation](../manuscript/data/regional_checks.csv) reproduced the original epoch selection and all four pairs of scores within 1.5 × 10⁻¹⁴. The frozen weights and scaler digest is `868f9aad9ba46920546af441fe09cce02c99b506b6256b0aa6acfa55a24d967a`. The [metrics](verification/coastal/round03/metrics.csv), [decision](verification/coastal/round03/decision.json), [training history](verification/coastal/round03/history.csv) and [validation by gauge](verification/coastal/round03/validation_history.csv) retain the third attempt.


## The input audit identified incomplete sampling of high flows

The [input audit](../analysis/coastal_inputs.py) used the 14 networks represented in the three completed fits and transfers, after the Big Sur evaluation. We compared only the fitting and validation periods. Prepared temperature and precipitation matched the expected labels from the hour-ending archive. An independent intersection of polygons with native [AORC cells](verification/coastal/inputs/aorc_peaks.csv) for 70 annual basin precipitation maxima reproduced 2,135 divide-hour inputs with maximum absolute differences of 1.48 × 10⁻⁷ mm and 5.59 × 10⁻⁸ K. Overlapping CAMELS precipitation series at five gauges also favored the expected hour-ending label.

The [daily discharge comparison](verification/coastal/inputs/usgs_daily.csv) used 24,364 gauge-days with all 24 accepted hourly values and an unqualified, approved USGS mean. Every gauge-period correlation exceeded 0.9999. Total volume on these paired days differed by at most 0.405%. To measure the volume covered by the original hourly masks, we compared accepted hourly volume with the total across all published approved daily means, including the qualified days. We used whole days at a fixed eight hours behind UTC and left missing hours unfilled. At Lopez Creek, 93.25% of fitting hours captured 64.20% of the approved daily volume. Only 34.95% of hours were available on days above the station's 95th percentile of daily discharge. Near Carmel, the corresponding percentages were 97.10%, 71.07% and 46.40%. We retained all original masks, including the quality restrictions applied before training.

The [CPU replay of the third fit](verification/coastal/round03/cpu_replay.csv) matched the validation discharges within 2.6 × 10⁻¹³ m³/s. In that export, the absolute sum of the readout weights together with the offset and transformation imposes a [maximum local rate](../manuscript/data/readout.csv) of 0.62342 mm/h in evaluation mode. Fourteen gauges have measured peak discharge equivalent to greater rates in the validation period. The upper bound applies to local production. Routed water may have entered storage at an earlier time. The median fitting and validation volume biases were −62.98% and −71.15%. Optimizing the relative lag over a two-day interval in each direction increased median paired correlation by about 0.002. Volume production and the concentration of loss in a few intervals merit further checks. The archived replay script and additional forcing comparisons are in `runs/coastal_cpu_audit`.
