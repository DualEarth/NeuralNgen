# The OWP snow sample reserves 27 gauges for spatial testing

[Read the nine-page training report](owp_snow_report.pdf) or [open the station and epoch workbook](owp_snow_results.xlsx).

The December 22, 2026 experiment uses the two supplied basin lists in `/data/CAMELS_US/basin_lists`. The [training file](../configs/owp_snow/train.txt) and [holdout file](../configs/owp_snow/holdout.txt) preserve first occurrence and all eight digits. The original lists remain unchanged.

## Upstream drainage determines the split

The 54 training entries include two repeats, 04224775 and 04256000. Gauges 04221000 and 04296000 occur in both files and remain in the holdout. All 63 divides above 11264500 also drain to 11266500, so 11264500 is excluded. The [inventory](verification/owp_snow/inventory.csv) records the original multiplicities, branch selections, roles, lake flags, valid hours and hydraulic cell counts.

| Experiment | Fitting gauges | Held-out gauges |
| --- | ---: | ---: |
| Basin-average LSTM | 49 | 27 |
| Distributed OWP LSTM | 41 | 26 |

Eight fitting gauges have upstream waterbodies that require lake routing. They are 01139000, 02246000, 05291000, 05362000, 05393500, 08086212, 08086290 and 09494000. Holdout 05057200 also requires lake routing. These nine gauges participate in the basin-average experiment only. The two nested holdout pairs are 01142500 within 01144000 and 08070000 within 08070200. Station summaries give each gauge one vote. These scores share some drainage area within the test group.

The [preparation script](../scripts/prepare_owp_snow.py) checks the gauge nexus against both hydrolocations and flowpath attributes. It traces all complete tributaries reaching that nexus. Exactly one combination per gauge matches the OWP area within relative tolerance 0.000001 or absolute tolerance 0.000001 km². At 26 gauges the linked reach lies outside this combination. The routing extract preserves the original tag and a table of all incident branch areas for verification. Routing uses only the matching tributaries. No area adjustment is fitted from discharge.

The [polygon check](../analysis/owp_snow_areas.py) found zero shared area between fitting and held-out drainage in both the NextGen and CAMELS HCDN polygons in EPSG 5070. [Footprint comparisons](verification/owp_snow/areas.csv) include their intersection divided by their union. For 05120500 that fraction is 0.509. Its NextGen area is 956.96 km², the HCDN polygon is 1,728.84 km², and the hourly depth normalization uses 737.83 km². Interpret this gauge separately. At 11151300 the two known local area discrepancies remain. The router uses the divide polygons.

## Both fits use hourly AORC and masked discharge

The common archive contains complete precipitation and temperature over this interval at all 77 stations. Each divide receives its basin's mean weather at the original hourly labels. Terrain, runoff, recurrent state and channel storage are resolved by divide in the distributed run. The input files stay in `/data/CAMELS_US`. Prepared geometry-free routing tables and attributes live in `/data/ngen/owp_snow`. The NLDAS forcing header area converts CAMELS hourly depth to measured m³/s. Each simulated depth uses the corresponding individual divide area.

| UTC interval | Role |
| --- | --- |
| December 2008 | 744 hours of initial weather |
| January 2009 through September 2011 | 24,072 fitting hours on source gauges |
| October 2011 through September 2012 | 8,784 validation hours on source gauges |
| October 2012 through September 2013 | 8,760 hours withheld in both space and time |

Spatial scores use every paired hour from January 2009 through September 2013. Water year 2013 is also reported separately. Missing and negative discharge values are masked. Among the distributed fitting gauges, median discharge coverage was 95.71% during fitting and 98.09% during validation. Gauge 02349900 has only 2,424 validation hours. Holdout 05120500 has 4,460 valid hours in water year 2013. Coverage and availability checks precede scoring. Holdout observations supply no gradients, scaling moments or checkpoint decisions.

## The basin-average fit completed 30 epochs

The [configuration](../configs/owp_snow/lumped.yml) uses a persistent spatial batch, 126 hidden units, 168-hour updates, six basin attributes and a mean squared residual loss. Each split starts with 744 hours of warm-up. Each epoch produced 144 updates. The highest median validation NSE occurred at epoch 5, with 0.132 across the 49 fitting gauges. The [selection record](verification/owp_snow/lumped_selection.json) includes the weight digest and all validation medians.

| Period | Gauges | Median hourly NSE | Median signed volume bias | Median absolute volume bias | Passed both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full spatial test | 27 | 0.145 | −4.54% | 29.76% | 0 |
| Water year 2013 | 27 | −0.084 | +13.46% | 43.14% | 0 |

The [paired scores](verification/owp_snow/lumped_metrics.csv) compare the raw linear predictions with observed depth in mm/h. About 0.69% of hourly predictions are negative. For each gauge we compute NSE and 100 times the sum of paired prediction errors divided by the sum of paired observations. A gauge passes when hourly NSE is at least 0.5 and absolute bias is at most 25%. The full test includes 1,017,068 paired hours. Recomputing both periods directly against the source USGS files changed NSE by at most 0.000000184 and bias by at most 0.000027 percentage points. All decisions agreed.

## The distributed fit uses 2,348 divides and 24,762 channel cells

The [launcher](../scripts/train_owp_snow.py) starts a fresh shared OWP LSTM on the GB10 and routes on CUDA. The 30-epoch schedule uses gauge-specific residual scales in epoch 1 and a common training runoff-depth scale in epochs 2 through 30. The early transition is experimental. It limits the influence of low-variance gauges in the fitting loss. The minimum original gauge-normalized validation error selects the frozen model. The LSTM has two local terrain attributes, a nonnegative output and continuous state through the validation replay. Differences in inputs, training population, objective and selection prevent attributing a performance difference to routing alone.

The [distributed scorer](../scripts/score_owp_snow.py) checks all epochs, weights, training inputs, network identities and clocks before evaluating the holdout. The launch record is `runs/owp_snow_distributed/study.json`. Completed epochs appear in `history.csv`. The scorer publishes `holdout/metrics.csv`, `holdout/summary.csv`, hourly hydrographs and provenance after completion. The table above covers the basin-average experiment only.

## The distributed run finished all 30 epochs

The GB10 completed 4,320 Adam updates in 68.97 logged epoch hours. Fitting ended at 11:29 a.m. Central on December 25, 2026. Holdout scoring finished at noon with exit status 0. The mean epoch took 2 hours 18 minutes. Clipping limited 1,965 updates (45.5%). Every update had a nonzero gradient norm. One divide produced no validation runoff in epoch 27. All 41 gauges had defined validation NSE in all 30 epochs.

All networks contributed to one update over each successive window with valid targets. The trainer split 24,072 hours into 144 windows of 167 or 168 hours. It carried recurrent and channel states between windows and detached the gradients at each boundary. Each epoch began from a new December 2008 warm-up. Training used seed 101, 126 hidden units, output dropout 0.10, a gradient norm limit of 1.0, and learning rates of 0.001 for epochs 1 and 2, 0.0008 for 3 and 4, and 0.0005 thereafter. No flow-duration or variogram term entered the loss.

The [epoch record](verification/owp_snow/epochs.csv) shows a 42.6% decline in pooled fitting loss from 0.74031 at epoch 2 to 0.42468 at epoch 30. The minimum was 0.42100 at epoch 26. The first epoch used different denominators. Fitting loss used predictions made while weights were changing, with dropout active. The validation metrics below used end-of-epoch weights with dropout disabled.

| Epoch | Selection loss | Pooled validation loss | Median NSE | Median bias | Median absolute bias | Passed both |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 0.4461 | 0.4020 | −0.102 | −64.9% | 77.2% | 1 / 41 |
| 5 | 0.6135 | 0.3203 | 0.233 | +6.8% | 26.6% | 1 / 41 |
| 9 | 0.4532 | 0.3063 | 0.254 | −8.6% | 39.7% | 4 / 41 |
| 11 | 0.5287 | 0.3294 | 0.116 | +32.2% | 34.9% | 8 / 41 |
| 26 | 0.5589 | 0.3106 | 0.164 | +59.3% | 59.3% | 7 / 41 |
| 30 | 0.9528 | 0.5150 | −0.614 | +105.5% | 105.5% | 2 / 41 |

Epoch 3 minimized official validation loss. Each gauge’s training depth standard deviation plus 10% of the pooled standard deviation determined its selection scale. Recomputing validation loss retrospectively with the common fitting scale of 0.13081 mm/h placed epoch 9 first. This epoch also maximized median NSE. It improved NSE at 25 gauges and absolute bias at 27 relative to epoch 3. Epoch 11 maximized the number passing both criteria. The three smallest training scales belonged to 08082700, 09484600 and 11151300. These gauges accounted for 23.3% of official loss at epoch 3 and 36.9% at epoch 9. Excluding them reversed the order of those epochs in a sensitivity check. All 41 contributed to the official decision. The recoverable weights cover epochs 1, 3 and 30. Only epoch 3 was scored on unseen watersheds.

## The selected model underestimated volume during fitting

The [frozen replay](verification/owp_snow/source.csv) used unchanged weights, continuous warm-up and evaluation mode across all 41 fitting gauges. The [spatial comparison](verification/owp_snow/unseen.csv) includes the original 26 distributed holdouts and the identical set of 26 gauges from the lumped run. All NSE values and biases in the table are station medians. Each gauge passes when hourly NSE ≥ 0.50 and absolute volume bias ≤ 25% simultaneously.

| Gauges | Calendar | Epoch | Paired hours | NSE | Signed bias | Absolute bias | Passed both |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fitting | Fitting dates | 3 | 913,496 | 0.192 | −68.7% | 69.8% | 0 / 41 |
| Fitting | WY 2012 | 3 | 338,107 | −0.102 | −64.9% | 77.2% | 1 / 41 |
| Fitting | WY 2013 | 3 | 335,380 | −0.051 | −69.2% | 77.2% | 2 / 41 |
| Fitting | Full record | 3 | 1,586,983 | 0.136 | −69.8% | 73.8% | 0 / 41 |
| Fitting | Fitting dates | 30 | 913,496 | 0.401 | +68.3% | 68.3% | 2 / 41 |
| Fitting | WY 2012 | 30 | 338,107 | −0.614 | +105.5% | 105.5% | 2 / 41 |
| Unseen | Fitting dates | 3 | 564,749 | 0.033 | −71.7% | 72.9% | 0 / 26 |
| Unseen | WY 2012 | 3 | 212,942 | −0.151 | −82.0% | 82.5% | 0 / 26 |
| Unseen | WY 2013 | 3 | 211,277 | −0.081 | −78.5% | 83.3% | 0 / 26 |
| Unseen | Full record | 3 | 988,968 | 0.037 | −75.4% | 77.2% | 0 / 26 |
| Matched lumped | WY 2013 | 5 | 211,277 | −0.016 | +12.2% | 42.0% | 0 / 26 |
| Matched lumped | Full record | 5 | 988,968 | 0.157 | −5.2% | 31.2% | 0 / 26 |

The epoch 3 model underestimated flow at 38 of 41 fitting gauges in the fitting period. At epoch 30, fitting NSE increased at 29 of 41 relative to epoch 3, and volume was overestimated at 41 fitting gauges during fitting and 40 during validation. The change from too little to too much water over training and the validation ranking both warrant investigation before attributing the outcome to spatial transfer. In water year 2013 the two fitting gauges passing both criteria with epoch 3 were North Fork Cache Creek (11451100) and Middle Fork Eel River (11473900).

The raw lumped baseline had higher full-record NSE at 19 of 26 shared gauges and smaller absolute bias at 19. For water year 2013 these counts were 22 and 20. No shared gauge achieved NSE 0.50 with either model in either period. After removing Wintering River and the two upstream members of the nested holdout pairs, median full-period NSE remained higher for the lumped fit (0.177 versus 0.047). Inputs, training sites, output constraints and model selection differed between fits.

## The deficit appeared before channel routing

The [runoff audit](verification/owp_snow/runoff.csv) used the frozen epoch 3 network to sum divide runoff in discharge units at each test basin. On hours with observed flow, median volume bias was −74.7% before routing and −75.4% at the outlet. Over all 41,616 post-warm-up hours including gaps, the median absolute change from summed lateral inflow volume to outlet volume was 0.071%, with a maximum of 0.857%. Storage changes affect the two endpoints. This result localizes the bulk deficit to runoff generation while leaving flow timing and travel time open for testing.

At each gauge, the high-flow ratio is the sum of simulated flows on hours at or above the observed 95th percentile divided by the sum of observations on those same hours. Its median was 0.207. The highest squared hourly correlation among all 26 gauges was 0.460. This bounds the NSE achievable by fitting a single slope and intercept to each gauge on its own full record. All test results use unadjusted predictions.

## Verification and the next experiment

All 207 recorded input digests and 28 output digests matched. The exported weights and scalers matched the selected checkpoint. Recomputing 104 station-period scores against source observations preserved all passing decisions. Maximum absolute hourly channel continuity residuals were 4.12 × 10⁻⁷ m³ during fitting and 1.51 × 10⁻⁷ m³ on the holdout. At 02298123 three of 46 divides had slopes beyond the training range. At 11266500 seven of 112 divides had elevations beyond it.

The frozen audit used the original CPU LSTM and a serial build of the forward channel equations. At two gauges (02350900 and 02361000), a runtime interruption led to an epoch 30 routing replay in overlapping segments. The LSTM state remained continuous. After 1,008 hours of overlap, the maximum difference in depth or velocity at segment boundaries was 1.12 × 10⁻¹⁴ or less in the respective SI units. The largest sum of absolute storage differences was below 2.61 × 10⁻⁸ m³. A continuous CUDA cross-check of the first 11,928 hours at both gauges agreed within 3.76 × 10⁻¹² m³/s. The [audit record](verification/owp_snow/report_checks.json) includes input checks and comparison errors. Epoch 3 validation discharge matched all 41 saved series within 1.31e-12 m³/s. The maximum absolute difference in validation RMSE for both replayed epochs was 1.42e-14 m³/s. The report scripts and intermediate results are in the local `runs/owp_snow_report` directory.

Before scaling up, verify fitting skill and volume on a well-observed network. Compare local runoff with routed flows under matched inputs, training stations and selection rules. Save each epoch, track validation NSE and bias together, and select using a separate validation group. Keep fresh basins for the next independent assessment.

## Run records and reproduction

The original basin-average run is `runs/owp_snow_lumped_20261222-142723-192149`. Its [summary](verification/owp_snow/lumped_summary.csv) and selected weights remain separate from the distributed job. The distributed session ran as `owp_snow`. Its standard output is in `runs/owp_snow_distributed.log`, diagnostics are in `runs/owp_snow_progress.log`, and the launch shell recorded the exit code in `runs/owp_snow_distributed.status` on exit.

Run from the project root with the neuralhydrology environment active. Preparation publishes to a fresh data directory. The distributed command uses a single-writer lock and resumes a matching checkpoint if present.

```sh
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Prepare once on a fresh installation with CAMELS and the v2.2 fabric.
python scripts/prepare_owp_snow.py
runs/carmel/prep-env/bin/python analysis/owp_snow_areas.py runs/owp_snow_areas.csv
python -u -m neuralngen.training.train --config configs/owp_snow/lumped.yml
# Use the new run directory printed by the previous command.
python scripts/score_owp_lumped.py "$LUMPED_RUN"
python -u scripts/train_owp_snow.py
```

The focused verification run passed 68 tests across preparation, both scoring scripts, CAMELS input handling and regional training, including synthetic CUDA replay.
