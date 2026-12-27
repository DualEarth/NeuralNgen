# NeuralNgen

NeuralNgen trains hydrological LSTMs for NextGen. The CAMELS-US workflow compares spatial and temporal batches. The distributed workflow learns local runoff through connected river networks. A regional fit can share one LSTM across independent basins.

## Distributed OWP LSTM

The [persistent regional workflow](docs/distributed.md#launch-the-persistent-owp-regional-run-v11) trains on ten years of hourly data with a separate hydraulic response per divide. The [technical report](development_logs_and_review/regional_training_report.md) covers routing, gauge supervision, state carry, validation and OWP handoff. The [PDF](development_logs_and_review/regional_training_report.pdf) presents the figures and methods alongside their interpretation. Use the [scorebook](development_logs_and_review/regional_scorebook.xlsx) to filter results by station and experiment.

The [OWP snow sample](development_logs_and_review/owp_snow.md) compares a basin-average control with distributed training and documents the fixed spatial holdout. The [follow-up review](development_logs_and_review/distributed_iteration.md) records the four-input controls, the new loss scaling and CUDA checks. The [short development pilot](docs/distributed.md#repeat-the-historical-owp-pilot-v9) uses only stations from the original training pool. The [twelve-gauge runoff benchmark](docs/distributed.md#measure-the-training-response-at-twelve-gauges) measures how quickly a shared model fits hourly training flows.

The [methods manuscript](manuscript/main.pdf) describes the training equations, numerical checks and NextGen interface. The [editable source and figure data](manuscript/README.md) accompany it. The [coastal experiment record](development_logs_and_review/coastal.md) documents the 30-epoch procedure, the independent basin sequence and the evaluation criteria.

On the GB10, [NextGen data](docs/distributed.md#workstation-data-directory) live in `/data/ngen`. The Carmel River case is `/data/ngen/carmel/inputs/case.json`. The [two-basin training guide](docs/distributed.md#train-carmel-and-arroyo-seco-together) pairs it with Arroyo Seco near Pasadena. Training outputs remain in `runs/`.

Follow the [distributed training and NextGen guide](docs/distributed.md) to fit hourly divide runoff from routed gauge observations, swap terrain attributes, export a BMI realization and route native outputs. For the two real CAMELS networks, use `./train_distributed_camels.sh` on the GB10. The [CAMELS guide](docs/distributed.md#train-with-the-camels-basin-weather) explains the shared basin weather, per-divide terrain and GPU training setup. The [GPU guide](docs/distributed.md#gpu-requirements) explains how to confirm CUDA routing and the [engineering log](development_logs_and_review/overnight.md) records weight checks. The CPU example below generates synthetic inputs in a new directory.

```sh
python -m pip install -e '.[distributed]'
python -m neuralngen.distributed example demo
python -m neuralngen.distributed train demo/case.json demo/run
```

The [development journal](development_logs_and_review/distributed.md) records numerical checks and integration results. The [three-hour review and follow-up](development_logs_and_review/distributed_review.md) covers defects, fixes and remaining risks. Field skill and official OWP attribute compatibility remain unverified.

## CAMELS-US quick start

Run from the repository root. The included CPU example uses gauges 01022500 and 01031500 under /data/CAMELS_US. Adjust data_dir and the basin files for a different installation. Use configs/config_hourly.yml for a temporal AORC example or configs/config_daily.yml for the 50-site GPU experiment. The tests generate small input files and require no external data.

```sh
python -m pip install -e '.[test,plot]'
python -m pytest -q
python -m neuralngen.training.train --config configs/config.yml
python -m neuralngen.utils.plot_batches --config configs/config.yml --num_batches 1
```

Use the run directory printed by training. Each checkpoint has a matching optimizer and random state sidecar, training scalers, resolved config, metadata and validation scores. To resume at an epoch boundary, increase epochs in the input YAML and pass --resume with the weights file. Keep the training data, ordered basin list, batching, objective, dropout and gradient clipping settings unchanged. Keep each weights file with its matching .state.pt sidecar. New sidecars check the weight file digest and basin order on resume. Older sidecars lack these checks. A new run directory keeps previous results intact.

```sh
RUN=runs/your_run_directory
python -m neuralngen.validate.validate --model "$RUN/model_epoch001.pt" --mode spatial --output "$RUN/spatial"
python -m neuralngen.validate.validate --model "$RUN/model_epoch001.pt" --mode temporal --output "$RUN/temporal"
python -m neuralngen.validate.validate --model "$RUN/model_epoch001.pt" --period test --output "$RUN/test"
```

Older weights require --config and the original scalers in the run directory. Verify the feature order and periods. Older runs ignored persistent_state. Specify false to evaluate with independent chunks, or true to evaluate a continuous stream. Validation never applies overlapping scoring windows.

## Choose the batching policy

| Setting | Meaning |
|---|---|
| batch_mode | spatial groups distinct basins with identical dates. temporal groups separate chunks of the same basin. |
| validation_batch_mode | Same choices, independent of training. Defaults to batch_mode if omitted. The CLI --mode overrides it. |
| batch_sites | Maximum number of rows per optimizer batch. A row is a site in spatial mode or a time window in temporal mode. |
| batch_timesteps | Maximum scored length per row. A shorter last chunk is allowed. |
| sequence_length | Warm-up length in days or hours. No loss or score is assigned to warm-up. |
| persistent_state | With true, each basin warms up once per continuous forcing segment. State is detached between chronological chunks. Temporal chunks run sequentially, one row per step. With false, every chunk starts with its own warm-up and training can shuffle windows. |
| train_stride | Defaults to batch_timesteps. Reduce it for overlapping stateless training, including 1 for sliding windows. Persistent training requires the full width. |
| epoch_coverage_factor | Positive integer number of complete passes per epoch. State resets between passes. |

Both modes operate on tensors of shape [rows, time, features]. Spatial batches also train temporal sequences. A change from sliding windows to consecutive chunks can sharply reduce the number of optimizer steps. Compare update counts and monitor convergence when choosing epochs. The 50-site daily example takes 22 updates per pass on the local data.

## Data and evaluation

Basin files contain one unique gauge ID per line, including leading zeros. Dates use DD/MM/YYYY and include the full final day. Splits may reuse a basin on disjoint dates. The example configurations use temporal holdouts. The 50-basin config retains its 2012–2014 validation period and uses October 2005 through September 2011 for a separate retrospective test.

- Place semicolon-delimited camels_*.txt files under camels_attributes_v2.0 with gauge_id, gauge_lat, gauge_lon, area_gages2 and the selected features.
- Daily runs use basin_mean_forcing/<forcings>/**/<id>_*_forcing_leap.txt and usgs_streamflow/**/<id>_streamflow_qc.txt. The third forcing header line gives area in m². QObs(mm/d) is computed from cfs using this area.
- Hourly runs use hourly/<forcings>/<id>_*.csv and hourly/usgs_streamflow/<id>-usgs-hourly.csv with date and QObs(mm/h). Supply ordered, unique, timezone-naive timestamps in a common time standard.
- A missing forcing breaks continuity and triggers fresh warm-up. Negative discharge is treated as missing. Missing observations retain their timestamp and forcing inputs. Scalers are fitted only on training data.
- predictions.csv records each predicted basin, date and target exactly once in physical units. Only discharge targets get additional cfs columns. metrics.csv reports NSE per basin and target, observation counts, coverage dates and exclusions. Means and medians use defined scores. Compare the same dates and state policy when evaluating batch layouts.

## Objectives

Use residual_loss mse, rmse or nse. NSE defaults to equal weighting of valid row-target scores within a batch. Constant rows have undefined NSE. Set nse_reduction to pooled for a single denominator across rows and time per target. FDC loss measures half the energy distance independently for each row and target. Variogram loss requires spatial batches with at least two basins. It compares paired valid dates using a shared random quantile, weighting pairs in proportion to their geographic distance. It has no contribution for singleton or zero-distance batches.

For signature analysis install the analysis extra. Set CAMELS_DIR and SIGNATURE_RESULTS for analysis/hyd_sig.ipynb. Only use trusted pickles. The notebook reports incomplete paired records and the number of basins contributing to each signature.
