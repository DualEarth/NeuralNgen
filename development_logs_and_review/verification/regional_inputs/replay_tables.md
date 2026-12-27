# The 41 source gauges span fitting and one validation year

[Methods, timing checks and data provenance](../../regional_inputs.md)

Each score summarizes the same UTC record at all 41 stations. Direct flow is the area-weighted sum of local runoff. Routed flow is simulated gauge discharge. The hourly scores use each station's valid mask. The last two columns use identical complete 168-hour blocks for hourly and weekly scores.

| Pass | Flow | Period | NSE median | Absolute bias median | Meet both | Hourly on complete weeks | Weekly |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 72 | direct | train | 0.729 | 19.0% | 20 | 0.729 | 0.760 |
| 72 | direct | validation | 0.390 | 41.0% | 5 | 0.389 | 0.447 |
| 72 | routed | train | 0.597 | 18.9% | 18 | 0.591 | 0.746 |
| 72 | routed | validation | 0.227 | 41.0% | 5 | 0.255 | 0.401 |
| 144 | direct | train | 0.927 | 5.0% | 31 | 0.922 | 0.940 |
| 144 | direct | validation | 0.361 | 30.2% | 11 | 0.384 | 0.467 |
| 144 | routed | train | 0.749 | 5.1% | 30 | 0.739 | 0.908 |
| 144 | routed | validation | 0.242 | 30.2% | 7 | 0.229 | 0.462 |
| 162 | direct | train | 0.757 | 5.1% | 33 | 0.754 | 0.929 |
| 162 | direct | validation | 0.178 | 28.9% | 8 | 0.176 | 0.485 |
| 162 | routed | train | 0.890 | 5.1% | 36 | 0.888 | 0.939 |
| 162 | routed | validation | 0.336 | 28.6% | 10 | 0.346 | 0.490 |

## The validation residual separates into three terms

The first three percentages give station means of the fractions of squared error due to standardized mean error, scale mismatch and imperfect correlation. The correlation term includes both timing and hydrograph shape. The last columns report the median fraction of squared error in the worst consecutive 168 hours and the number of stations where a fitted affine transformation with nonnegative slope could not reach NSE 0.5 even on these same observations.

| Pass | Flow | Mean | Scale | Correlation | Largest week | Affine bound below 0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| 72 | direct | 17.0% | 25.6% | 57.4% | 41.7% | 19 |
| 72 | routed | 16.5% | 23.0% | 60.5% | 38.4% | 27 |
| 144 | direct | 11.4% | 24.1% | 64.6% | 35.3% | 16 |
| 144 | routed | 11.7% | 20.0% | 68.3% | 32.9% | 25 |
| 162 | direct | 5.7% | 24.1% | 70.2% | 40.7% | 21 |
| 162 | routed | 7.2% | 24.3% | 68.5% | 42.4% | 16 |

## Storm seasons contribute different shares of loss

Shares here use the unrounded v10 depth-normalized loss averaged across stations. The last columns show the fraction of this same fixed validation loss at hours when the current or previous 167 validation hours included a 1-, 3-, 7- or 30-day precipitation record relative to the named training history. Only that record definition changes.

| Pass | Flow | Oct–Dec | Jan–Mar | Apr–Jun | Jul–Sep | Original wet records | Decade wet records |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 72 | direct | 19.1% | 39.4% | 9.3% | 32.2% | 29.1% | 14.9% |
| 72 | routed | 25.0% | 43.2% | 10.2% | 21.7% | 18.8% | 8.3% |
| 144 | direct | 16.5% | 27.6% | 18.8% | 37.0% | 38.0% | 12.4% |
| 144 | routed | 22.6% | 33.7% | 17.5% | 26.1% | 27.5% | 8.2% |
| 162 | direct | 17.6% | 29.8% | 19.7% | 32.9% | 37.6% | 10.9% |
| 162 | routed | 19.7% | 32.3% | 20.2% | 27.9% | 32.4% | 9.1% |

## The ranking responds to omitted periods

Each row counts checkpoint selections when the same dates are deleted at all gauges. Moving 7-day omissions start at midnight daily. Calendar months and water-year quarters are omitted whole. Folds overlap, so counts are sensitivity checks. The paired criterion counts simultaneous successes, then favors higher median NSE and lower median absolute bias.

| Flow | Deletion | Rule | Folds | Select 72 | Select 144 | Select 162 |
| --- | --- | --- | --- | --- | --- | --- |
| direct | month | loss | 12 | 12 | 0 | 0 |
| direct | month | paired | 12 | 0 | 12 | 0 |
| direct | quarter | loss | 4 | 4 | 0 | 0 |
| direct | quarter | paired | 4 | 0 | 4 | 0 |
| direct | week | loss | 360 | 360 | 0 | 0 |
| direct | week | paired | 360 | 0 | 360 | 0 |
| routed | month | loss | 12 | 10 | 0 | 2 |
| routed | month | paired | 12 | 0 | 1 | 11 |
| routed | quarter | loss | 4 | 2 | 0 | 2 |
| routed | quarter | paired | 4 | 0 | 1 | 3 |
| routed | week | loss | 360 | 352 | 0 | 8 |
| routed | week | paired | 360 | 0 | 0 | 360 |
