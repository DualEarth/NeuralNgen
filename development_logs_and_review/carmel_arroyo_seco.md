# Carmel River and Arroyo Seco joint training

December 21, 2026 · NeuralNgen distributed recipe 8 · NGIAB data preprocessor 684e173

## Question

Does adding Arroyo Seco near Pasadena improve the fit on Carmel when initializing the OWP LSTM from scratch? The comparison uses the previous [Carmel-only scratch run](carmel.md#carmel-only-training-from-scratch) with the same dates, seed, schedule and routing mesh on Carmel. Both basins participate in fitting and validation. The test is temporal. The dates were previously inspected for Carmel. This is a single training seed and a partial test water year. Joint training also changes the normalization statistics and dropout draws.

## Preparing the second basin

The active case is `/data/ngen/arroyo_seco/inputs/case.json`. The new [preparation command](../scripts/prepare_arroyo_seco.py) uses the existing hourly USGS, hydrofabric and NOAA AORC adapters. The raw response checksums and API queries are in `/data/ngen/arroyo_seco/observations.json`. The weather archive is a partial Zarr cache. Keep it with the prepared case.

The [USGS station 11098000](https://waterdata.usgs.gov/monitoring-location/USGS-11098000/) drains 16 mi² (41.44 km²). The national v2.2 hydrofabric maps it to reach `wb-3333053` and junction `nex-3333054`. The four divides upstream of the reach end alone add to 35.10 km². The two other tributaries, `wb-3333059` and `wb-3333060`, enter the physical river above the gauge. Using all three incoming faces at the junction yields six divides and 42.5583 km², 2.7% above the reported area. The station projects about 20 m off the main stem and 1.27 km upstream along the mapped channel from the model junction. The downstream offset and representation of the tributaries at one junction limit timing accuracy.

All six divides have distinct weather series. Elevations range from 786 to 1,360 m and slopes from 430 to 497 m/km. Recomputed fractional areas in geographic coordinates from the source grid using 120 positive intersections across 85 unique cells. Decoded each annual archive independently using its timestamps and packed-value scale. For each UTC interval starting at t, the prepared input contains precipitation ending at t + 1 hour and temperature at t. The largest hourly differences over 50,400 hours were 2.20 × 10⁻⁸ mm and 8.29 × 10⁻⁸ K. Offline rebuilds of both basins reproduced the case files, hourly observations, attributes and forcing tensors.

An hourly observation requires all four approved and unqualified USGS samples. Among 201,600 quarter-hour slots at Pasadena, 2,629 were estimated and 280 were absent. Five off-grid readings were excluded. The longest missing stretch was 347 hours in May–June 2020. The archived CAMELS 15-minute files agreed with the API on all 49,642 overlapping hourly means within 3.56 × 10⁻¹⁵ m³/s. The API retained six additional hours at autumn daylight saving transitions. No missing flows were filled.

| Period (UTC) | Hours | Robles Del Rio | Near Carmel | Arroyo Seco |
|---|---:|---:|---:|---:|
| September 2018 spin-up | 720 | — | — | — |
| October 2018 – September 2022 fit | 35,064 | 34,932 | 34,033 | 34,384 |
| October 2022 – September 2023 validation | 8,760 | 8,658 | 8,662 | 8,688 |
| October 2023 – May 2024 test | 5,856 | 5,776 | 5,280 | 5,856 |

## Training controls

One seed-101 OWP LSTM learns across 75 Carmel and six Arroyo Seco divides. The basins have separate recurrent and hydraulic states, with 811 and 68 channel cells. Both training components passed CUDA preflight on the GB10. Each pass carries states through 209 chronological windows of up to 168 hours, detaching gradients between updates. A window without usable Pasadena measurements advances both basins while only the two Carmel gauges provide residuals. All other windows have measurements at all three gauges.

Each gauge contributes one third of the objective over its own valid training hours. The two nested Carmel gauges together account for two thirds. Normalize discharge residuals by training scales of 6.8600, 6.3591 and 0.51334 m³/s for Robles Del Rio, near Carmel and Pasadena respectively. A synthetic residual of one scale at just one station produced a loss of one third for each station independently using the actual observation masks. Use the minimum mean normalized validation MSE across all stations to choose one shared model. Diagnostics include NSE, volume bias and RMSE at each station. The optimizer sees only the routed discharge residuals.

The fresh initial checkpoint matched all tensors of a separately initialized model and had empty Adam state. There were no inherited regional or Carmel-only weights. The first four years supplied weather and target normalization statistics. The same fixed terrain inputs apply throughout. The nine-epoch Adam learning rate schedule was 0.001 for passes 1–2, 0.0008 for 3–4 and 0.0005 thereafter.

| Record | Digest |
|---|---|
| Carmel case | `2cbb6586a9aa39cc8c7398866f035bd61f8d1773e39c1b8c203c5c97c386bbd2` |
| Arroyo Seco case | `e80def1dada6c3a35f9ad7f55e7af09e5361f08681adb1eafd5798a680ebf8a5` |
| Joint fit | `4305c7896821e168e8df11a83a2aa51a591c10a2bfdf3184988f80143f175c5c` |
| Initial model | `c14820ab4e6d77d1345094578da2114341f157c9e24aa0cac200b749004465fc` |

## Reproduce

Follow the [joint training steps](../docs/distributed.md#train-carmel-and-arroyo-seco-together) from the repository root. The original run directory is `runs/carmel_arroyo_seco`. Retain the selected epoch folder as a unit for OWP and BMI reuse. The most recent optimizer state is separate in `latest.pt`.

## Selection and validation

The nine passes took 2,999.96 seconds (50.0 minutes) on the GB10, compared with 3,036.33 seconds for Carmel alone. The single measurements suggest similar wall time. They do not establish a speedup. The run performed 1,881 Adam steps, 343 with gradient clipping and 68 with zero gradient. Across 3,753 observed basin windows, 410 produced zero local runoff. The largest absolute hourly channel balance residual was 6.98 × 10⁻¹⁰ m³.

| Pass | Training loss | Validation loss | Robles Del Rio NSE | Near Carmel NSE | Pasadena NSE |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.836 | 6.726 | −0.147 | −0.133 | −0.097 |
| 2 | 0.733 | 6.891 | −0.172 | −0.178 | −0.104 |
| 3 | 0.737 | 6.794 | −0.162 | −0.165 | −0.077 |
| 4 | 0.713 | 6.332 | −0.080 | −0.070 | −0.029 |
| 5 | 0.700 | 6.268 | −0.072 | −0.067 | −0.003 |
| 6 | 0.685 | 5.652 | 0.022 | 0.035 | 0.111 |
| 7 | 0.674 | 6.112 | −0.070 | −0.068 | 0.087 |
| 8 | 0.698 | 6.173 | −0.068 | −0.065 | 0.044 |
| 9 | 0.672 | 5.418 | 0.058 | 0.081 | 0.146 |

[Optimizer history](verification/carmel_arroyo_seco/history.csv) · [All gauge scores](verification/carmel_arroyo_seco/validation_history.csv) · [Selected validation metrics](verification/carmel_arroyo_seco/validation_metrics.csv)

All three gauges contributed in every validation pass. Epoch 9 minimized validation loss overall and for each gauge. The selected configuration is `runs/carmel_arroyo_seco/epoch-009/config.yml` and the model digest is `47ec4803706f9020044643b8a3099ddc1a390f08cfbc5963944bd110b645fc88`. All 66,655 parameter values changed during training. The exported tensors exactly matched the best checkpoint and preserved all four training scalers. Independent recomputation from observations and simulated discharge reproduced each gauge's metrics and the joint validation loss. The 43 tests for data preparation, station selection and the regional trainer passed.

The corresponding Carmel-only scratch model selected epoch 8 and scored −0.036 and −0.018 on the two Carmel validation gauges. The two-basin fit improved both. Its validation discharge volumes were still 80.1%, 78.2% and 69.3% low at Robles Del Rio, near Carmel and Pasadena. The most recent epoch won after a decline on the preceding two passes. No plateau is established.

## Test comparison

After training and checkpoint selection, evaluated both case files with the same exported LSTM. For a baseline, used Carmel-only epoch 8 on both rivers. On Pasadena, this baseline is a spatial transfer from Carmel. To reproduce the additional replay and [paired analysis](../analysis/carmel_arroyo_seco.py) with the original run layout, use a fresh test destination or reuse the saved predictions.

```sh
python -u -m neuralngen.distributed test /data/ngen/arroyo_seco/inputs/case.json \
    runs/carmel/scratch/epoch-008/config.yml \
    runs/carmel_arroyo_seco/test-arroyo_seco-carmel-only --device cuda
runs/carmel/prep-env/bin/python analysis/carmel_arroyo_seco.py
```

[Hourly hydrographs](verification/carmel_arroyo_seco/test-hydrographs.png) · [Recomputed test scores](verification/carmel_arroyo_seco/paired_scores.csv)

| Gauge | Carmel-only NSE | Joint NSE | Joint RMSE (m³/s) | Carmel-only volume bias | Joint volume bias |
|---|---:|---:|---:|---:|---:|
| Robles Del Rio | −0.058 | 0.146 | 7.39 | −84.27% | −70.10% |
| Near Carmel | 0.009 | 0.183 | 7.82 | −83.24% | −69.68% |
| Arroyo Seco near Pasadena | 0.134 | 0.228 | 0.62 | −70.84% | −70.78% |

The comparison script checks every timestamp and observation against the archived USGS series before recalculating all paired-hour metrics. On Arroyo Seco, three of six elevations exceed the Carmel-only training range. The joint run includes all six divides during fitting. There is no Pasadena-only fit in this comparison. On Carmel, the [earlier fine-tuned model](carmel.md#frozen-evaluation) has higher NSE at both gauges (0.205 and 0.385) but greater volume deficits (80.27% and 74.44%).

On February 5, the largest observed hourly discharges at Robles Del Rio and near Carmel reached 99.39 and 113.13 m³/s. The joint model peaked at 14.73 and 15.72 m³/s, respectively 11 and 9 hours early. At Pasadena the observed maximum was 14.03 m³/s on March 2. The model maximum was 1.74 m³/s on February 5. The reported −635-hour separation compares two different storms. During March 1–4 the model reached only 1.10 m³/s.

Across the full 5,856-hour test, Carmel generated 35.03 million m³ locally and routed 35.01 million m³ to the outlet. Arroyo Seco generated 2.5825 million m³ and routed 2.5826 million m³, versus 8.8371 million m³ observed on a complete record. Differences between generated and routed volumes are small relative to the shortfall. The deficit is already present in the lateral runoff. The accounting alone cannot distinguish input, learning or missing-process errors.

The joint model improved NSE at all three stations over Carmel-only scratch training, with little change in total volume at Pasadena. Retain epoch 9 as the joint benchmark. For the next comparison, extend both training records through additional wet years while keeping both rivers, the gauge weighting and the residual-only objective fixed. Reserve a fresh set of years for confirmation.
