# Twelve of 20 withheld watersheds met both criteria

The [NGIAB fit](../../../docs/distributed.md#train-the-60-ngiab-watersheds) used 2,888 catchments in 60 watersheds. The [registry](../../../configs/ngiab_regional/stations.csv) reserved 951 catchments in 20 watersheds. Store gauge IDs as eight-digit strings.

## Each gauge contributes one score per period

Pair hourly simulation and observation at each valid gauge hour. Nash–Sutcliffe efficiency (NSE) equals one minus the ratio of squared error to squared deviation from the observed mean, both summed over paired hours. Signed bias equals 100 times the simulated volume divided by observed volume minus 100. A pass requires NSE ≥ 0.50 and absolute bias ≤ 25%.

## Source validation selected pass 14

The [source scores](sources.csv) give hourly NSE and volume bias for routed discharge at each gauge. The archived lateral inflow columns are diagnostics computed with the same weights. Rank [checkpoints](source_summary.csv) by most passes, highest median NSE, lowest median absolute bias and earliest pass in that order.

| Pass | Fitting median NSE | Validation median NSE | Validation median absolute bias | Validation passes |
|---|---:|---:|---:|---:|
| 7 | 0.404 | 0.009 | 44.05% | 6/60 |
| 10 | 0.614 | 0.413 | 32.02% | 17/60 |
| 14 | 0.677 | 0.585 | 26.94% | 18/60 |

At pass 14, 18 validation gauges met both criteria, 18 met the NSE criterion alone, eight met the volume criterion alone and 16 met neither.

## Every divide contributed a training signal in each pass

The [window counts](../../../manuscript/data/ngiab/signal_windows.csv) give one row per divide. A window is eligible when its outlet has at least one observed target hour. The absolute derivative of the loss must exceed one hundred millionth of its maximum magnitude for the divide and window at an hour with positive runoff. This measures sensitivity to a local prediction. Independent observations would be needed to verify its accuracy.

All 2,888 divides met the condition in at least one window during each pass. At pass 14, 2,879 met it in every eligible window. Across the 60 watersheds, 593,267 of 593,294 eligible divide and window combinations met the criterion. Run `python manuscript/prepare_signal.py --check` at the repository root to check the counts against the original audits.

## The test period withholds both location and time

Every [reserve score](holdout.csv) and [summary](holdout_summary.csv) uses withheld watersheds. September 2018 initializes state. All dates are UTC.

| Period | Dates inclusive | Median NSE | Median signed bias | Median absolute bias | Joint passes |
|---|---|---:|---:|---:|---:|
| Fitting dates | Oct 2018 to Sep 2022 | 0.608 | −19.85% | 22.71% | 10/20 |
| Validation dates | Oct 2022 to Sep 2023 | 0.515 | −20.82% | 24.51% | 8/20 |
| Test dates | Oct 2023 to May 2024 | 0.605 | −15.12% | 17.02% | 12/20 |
| Full record | Oct 2018 to May 2024 | 0.618 | −19.19% | 20.31% | 12/20 |

The test period had 115,129 paired hours of 117,120. Compute each series’ maximum over paired hours, then apply the volume bias formula to the two maxima. Eleven of the 12 passing gauges had underestimated maxima. Four were below half the observed maximum. The [climate groups](regimes.csv) follow the [station selection rules](../ngiab_regional/selection.md).

## Resampling quantifies sensitivity to basin composition

Use NumPy PCG64 seed 101. For each group draw 10,000 samples of the original size with replacement. Sample the 20 test gauges sorted by USGS ID first, retaining each draw for NSE and absolute bias medians and pass fraction. The archive also retains a separate sample of 60 validation gauges for an internal channel diagnostic. The demonstration uses the first three rows for the withheld watersheds. The [intervals](bootstrap.csv) use linearly interpolated 2.5th and 97.5th percentiles.

These descriptive ranges condition on the trained weights and dates. Spatial dependence, small climate groups and eight months of testing limit population inference. The maxima may occur during different events.

## The archived records reproduce the tables

Run `python verify.py --tables-only` here with NumPy and pandas to check the summaries from the station tables. On the GB10, `python verify.py` rebuilds all tables from `runs/ngiab_regional_v1/` and `/data/ngen/regional/`.

Checks cover station order and roles, 179 input and 22 output checksums, [gauge records](../ngiab_regional/README.md) and validation ranking. Hourly predictions reproduced NSE, bias and root mean squared error for 180 source validation and 80 reserve gauge-period records. The fitting and direct flow scores come from archived per-gauge histories.
