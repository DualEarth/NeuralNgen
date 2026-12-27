# FDC improves some outlet scores while reducing spatial accuracy

27 December 2026

**Keep the hourly residual loss for the next OWP run.** Use flow duration curve (FDC) divergence to evaluate routed gauges. Record the spread of local FDCs alongside the observed curve. Allow the observed curve to fall outside the predicted range. The current regional trainer already implements this loss choice. The diagnostic scripts and all 18 pilot fits are isolated from the production model.

At weight 1.0 the outlet results warrant another comparison on a larger development panel. This weight gained three passes across the four separate watersheds and three seeds. In the controlled experiment, where we could check the runoff that the OWP weights must predict, it reduced spatial accuracy in 18 of 24 network and seed comparisons. The decline in median spatial skill repeated in every seed. That tradeoff determines the recommendation.

## More outlet predictions meet both goals at weight 1.0

The nine fits use the same eight watersheds, 116 incremental divides, three random seeds and 7,308 optimizer updates per fit. Only hourly precipitation, temperature, elevation and slope enter the LSTM. Each basin's divides share its observed forcing series. Training carries recurrent states through ten water years. A differentiable approximation routes local runoff during fitting. A full Saint-Venant simulation evaluates each frozen candidate.

We added weekly FDC divergence to the hourly loss at coefficients 0.1 and 1.0. The coefficients multiply a normalized divergence. They do not specify a percentage of total loss. The table uses the checkpoint selected by the eight familiar outlets in water year 2012. The four other watersheds had no role in fitting or selection. A pass requires both hourly NSE ≥ 0.50 and absolute volume bias ≤ 25%.

| Evaluation | FDC weight | Passes | Median NSE | Median absolute bias | Median normalized FDC divergence ↓ |
|---|---:|---:|---:|---:|---:|
| Fitting years, eight outlets | 0 | 16/24 | 0.681 | 17.5% | 0.00137 |
| | 0.1 | 13/24 | 0.650 | 21.2% | 0.00141 |
| | 1.0 | 15/24 | 0.660 | 18.9% | 0.00127 |
| Following year, same eight | 0 | 6/24 | 0.474 | 29.6% | 0.00705 |
| | 0.1 | 8/24 | 0.576 | 27.5% | 0.00363 |
| | 1.0 | 8/24 | 0.504 | 29.7% | 0.00480 |
| Following year, four other outlets | 0 | 4/12 | 0.426 | 23.8% | 0.01156 |
| | 0.1 | 4/12 | 0.458 | 31.5% | 0.01765 |
| | 1.0 | 7/12 | 0.572 | 13.5% | 0.00899 |

These counts repeat each watershed across three seeds. The four separate basins belong to the original regional development sample. The 26 formal spatial holdouts and WY2013 were left out of this study.

### Two watersheds account for all three extra passes

![Three-seed ranges for four watersheds excluded from fitting](transfer.png)

The [figure](transfer_figure.py) holds the evaluation hours fixed within each gauge. Each row shows the range and median across the three initializations. The dashed lines mark the two performance goals. The right axis uses a log scale for the full-year FDC discrepancy.

- **03439000** passed in one seed with hourly residuals and all three with weight 1.0. Median absolute volume bias decreased from 18.3% to 9.2%.
- **08023080** gained one pass in seed 211. Across all seeds its median absolute bias increased from 27.3% to 34.2%.
- **03456500** passed in every fit. **03364500** failed in every fit.

At weight 1.0, all four original passing cases still passed. Of the 12 matched gauge and seed pairs, eight improved FDC divergence, seven improved absolute bias and five improved NSE. Only four improved both FDC divergence and NSE. The median paired change in NSE was −0.005. The larger difference between the two pooled NSE medians reflects changes in which predictions occupy the middle of the ranking. The same weight improved NSE in 10 of 24 pairs at the familiar gauges in the next year, with a median paired change of −0.028.

All controls selected pass 14. Both FDC fits selected pass 10 for seed 211 and pass 14 for the other seeds. At a fixed pass 14 the weight-1.0 model passed 6/12 on the separate watersheds and 7/24 on the familiar ones. The selected checkpoint therefore contributed one additional pass in each group. The improvement on the separate watersheds remained positive after removing any single seed or watershed from the score table. These omissions hold trained weights and checkpoint choices fixed.

## Correct runoff can place the gauge outside the local range

![Two controlled examples of peaks below the range of local maxima](envelope.png)

At a given hour the area-weighted average lies between the minimum and maximum local runoff rates. Sorting the local series independently removes the common clock. Two equal-area catchments with rates [0, 2] and [2, 0] mm/h have identical sorted curves [2, 0]. Their simultaneous mean is [1, 1], outside both local curves at both ranks. Routing changes the relationship further by storing and releasing water.

In the [controlled experiment](truth/README.md), the correctly routed gauge lay outside the local min–max range at 11.30% of ranks under shared rainfall and 19.26% under variable rainfall. Gaps larger than 5% of the corresponding gauge rate occurred at 1.43% and 7.06% of ranks. Each weather case contains 34,944 ranks across eight watersheds. These are synthetic records with known runoff.

On the four separate real basins, the median percentage of measured ranks outside the predicted range fell from 70.2% to 64.5% with weight 1.0. The median width of that range grew from 0.0371 to 0.0446 mm/h. An expanded range can cover more of the gauge curve without assigning runoff to the correct divide. Coverage therefore needs an accompanying width and distance measure. A hard containment penalty would penalize some correct runoff fields.

## The controlled refits locate runoff more accurately with hourly residuals

Nine additional fits used spatially varying rainfall and a known snow, soil, quickflow and groundwater model. During training the shared LSTM saw the eight simulated outlet records as its only targets. It received the same four input variables as in the measured experiment. We kept all divide-level truth for evaluation. The table covers 26 subsequent weeks after fitting for 52 weeks.

At each hour, subtract the basin's area-weighted mean from both the predicted and true fields separately. Spatial skill measures how well the model reproduces these deviations. A uniform field scores zero and the correct pattern scores one. This directly evaluates which parts of the basin contribute more or less water than the basin mean.

| FDC weight | Outlet passes | Local passes | Median local NSE | Median local absolute bias | Median local FDC divergence ↓ | Median spatial skill ↑ |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 16/24 | 155/348 | 0.805 | 16.3% | 0.0228 | 0.801 |
| 0.1 | 19/24 | 185/348 | 0.797 | 19.4% | 0.0149 | 0.716 |
| 1.0 | 18/24 | 177/348 | 0.797 | 19.1% | 0.0158 | 0.745 |

Both additions improved median local FDC agreement and increased local pass counts. At weight 1.0 the net change of +22 local passes consists of −7, −8 and +37 for seeds 101, 211 and 353. At weight 0.1 the changes were +5, +1 and +24. Spatial skill declined in 18 of 24 comparisons at weight 1.0 and 16 of 24 at weight 0.1. For both weights, six of the eight networks had a negative median paired change across seeds.

The controlled experiment tests recovery under one constructed rainfall pattern and runoff law. Actual incremental runoff remains unobserved in the regional data. Better outlet agreement on the four development watersheds provides evidence for further gauge testing. The observed records cannot resolve whether the model assigned water to the right divides. OWP receives the runoff weights and supplies its own router, so that distinction affects transfer.

### The outlet gradient carries little information about spatial allocation

The [gradient check](credit/README.md) freezes the seed-101 residual model and holds each basin's generated runoff total fixed at every hour. It compares the update direction suggested by the outlet loss with the direction that would correct the local runoff field. Cosines near zero indicate very little alignment. At pass 100 the median across eight basins was 0.062 for the hourly residual, 0.0016 for weekly FDC alone and 0.0043 for one FDC spanning all 8,736 hours. Even the residual gives limited guidance under this constraint.

The calculation through the actual shared LSTM weights gives a related result. At pass 100 a small step down the residual gradient would improve total local squared error in 51 of 52 weeks, and spatial contrasts in 14 weeks. Adding the 1.0 FDC term gave 52 and 9 weeks, respectively. The gradient checks describe fixed weights. Only the weekly objective was used in the refits.

### Cost was a secondary issue

Across the real-data fits, each objective received 21,924 updates on the GB10. Fitting took 353 seconds for residuals, 361 seconds with weight 0.1 and 365 seconds with weight 1.0 in total across three seeds. The corresponding fractions of updates hitting the gradient clip were 19.3%, 19.5% and 31.9%. There were no zero-gradient updates. [Timings](time.csv) exclude calibration and hydraulic evaluation. CPU evaluation ran concurrently. These timings describe the pilot.

### Supporting records

- [Methods, equations and reproduction commands](methods.md)
- [Gauge results by seed](by_seed.csv), [by watershed](by_gauge.csv) and [in aggregate](summary.csv)
- [Paired differences](paired_delta.csv), [paired summary](paired_summary.csv) and [sensitivity to one omitted seed or gauge](sensitivity.csv)
- [Weekly and full-period discrepancies](decomposition.csv) and [controlled duration curves](truth/README.md)
- [Controlled outlet and divide scores](local_summary.csv), [seed comparisons](local_by_seed.csv) and [within-basin paired changes](local_delta.csv)

All three real-data controls reproduced the archived final tensors exactly. The seed-101 synthetic control reproduced all four benchmark checkpoints. The CPU hydraulic reference reproduced every synthetic outlet series within tolerance. The vectorized loss and its derivatives matched the original implementation on CPU and CUDA. All 21 focused tests passed with CUDA available. See the [methods](methods.md) for checks and commands.
