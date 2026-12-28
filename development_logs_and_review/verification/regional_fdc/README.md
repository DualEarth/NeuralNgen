# Flow duration curves describe outlet distributions

27 December 2026

The regional procedure trains on hourly residuals. Flow duration curve (FDC) divergence describes the distribution of routed gauge flows. These 18 pilot fits document outlet and local diagnostics. The production fit used separate weights.

Nine fits used measured outlet discharge. Nine used synthetic discharge with a known runoff rate for each divide. The measured records support outlet evaluation. The synthetic records also support a check on how the runoff was distributed within a watershed.

## Four watersheds supplied independent outlet records for each pilot fit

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

### The four outlet records span three initializations

![Three-seed ranges for four watersheds excluded from fitting](transfer.png)

The [figure](transfer_figure.py) holds the evaluation hours fixed within each gauge. Each row shows the range and median across the three initializations. The dashed lines mark the two performance goals. The right axis uses a log scale for the full-year FDC discrepancy.

- **03439000** met both criteria in one residual-only fit and three fits at weight 1.0. Median absolute volume biases were 18.3% and 9.2%, respectively.
- **08023080** had median absolute biases of 27.3% for the hourly objective and 34.2% at weight 1.0.
- **03456500** passed in every fit. **03364500** failed in every fit.

For each site and seed, the score table lists hourly efficiency, absolute volume bias and FDC divergence. The joint count uses only the efficiency and volume criteria. A median in each column can represent a different set of predictions.

All residual-only fits selected pass 14. Both FDC coefficients selected pass 10 for seed 211 and pass 14 for the other seeds. The table summarizes the selected checkpoints. The archive also includes results for the fixed pass 14.

## Correct runoff can place the gauge outside the local range

![Two controlled examples of peaks below the range of local maxima](envelope.png)

At a given hour the area-weighted average lies between the minimum and maximum local runoff rates. Sorting the local series independently removes the common clock. Two equal-area catchments with rates [0, 2] and [2, 0] mm/h have identical sorted curves [2, 0]. Their simultaneous mean is [1, 1], outside both local curves at both ranks. Routing changes the relationship further by storing and releasing water.

In the [controlled experiment](truth/README.md), the correctly routed gauge lay outside the local min–max range at 11.30% of ranks under shared rainfall and 19.26% under variable rainfall. Gaps larger than 5% of the corresponding gauge rate occurred at 1.43% and 7.06% of ranks. Each weather case contains 34,944 ranks across eight watersheds. These are synthetic records with known runoff.

On the four separate real basins, 70.2% of observed ranks fell outside the predicted local range at the median for the residual-only fit. The median width of the range was 0.0371 mm/h. At weight 1.0 the corresponding values were 64.5% and 0.0446 mm/h. The width of the range affects how often it contains the gauge value.

## Synthetic discharge permits a spatial check on 116 divides

Nine additional fits used spatially varying rainfall and a known snow, soil, quickflow and groundwater model. During training the shared LSTM saw the eight simulated outlet records as its only targets. It received the same four input variables as in the measured experiment. We kept all divide-level truth for evaluation. The table covers 26 subsequent weeks after fitting for 52 weeks.

At each hour, subtract the basin's area-weighted mean from both the predicted and true fields separately. Spatial skill measures how well the model reproduces these deviations. A uniform field scores zero and the correct pattern scores one. This directly evaluates which parts of the basin contribute more or less water than the basin mean.

| FDC weight | Outlet passes | Local passes | Median local NSE | Median local absolute bias | Median local FDC divergence ↓ | Median spatial skill ↑ |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 16/24 | 155/348 | 0.805 | 16.3% | 0.0228 | 0.801 |
| 0.1 | 19/24 | 185/348 | 0.797 | 19.4% | 0.0149 | 0.716 |
| 1.0 | 18/24 | 177/348 | 0.797 | 19.1% | 0.0158 | 0.745 |

Each entry for local passes counts 116 divides evaluated under three initializations. Spatial skill summarizes the deviations from the basin mean in 24 watershed and seed combinations. The two measurements describe different properties of the runoff field.

The controlled experiment tests recovery under one constructed rainfall pattern and runoff law. Actual incremental runoff remains unobserved in the regional data. Independent tributary observations would help evaluate how the model assigned water to each divide.

### The outlet gradient carries little information about spatial allocation

The [gradient check](credit/README.md) freezes the seed-101 residual model and holds each basin's generated runoff total fixed at every hour. It compares the update direction suggested by the outlet loss with the direction that would correct the local runoff field. Cosines near zero indicate very little alignment. At pass 100 the median across eight basins was 0.062 for the hourly residual, 0.0016 for weekly FDC alone and 0.0043 for one FDC spanning all 8,736 hours. Even the residual gives limited guidance under this constraint.

At pass 100, the residual gradient had positive alignment with the local squared error gradient in 51 of 52 weeks and with the spatial contrast gradient in 14 weeks. At coefficient 1.0 the counts were 52 and nine weeks. These checks use fixed weights.

### Each objective used 21,924 updates across seeds

Across the real-data fits, each objective received 21,924 updates on the GB10. Fitting took 353 seconds for residuals, 361 seconds with weight 0.1 and 365 seconds with weight 1.0 in total across three seeds. The corresponding fractions of updates hitting the gradient clip were 19.3%, 19.5% and 31.9%. There were no zero-gradient updates. [Timings](time.csv) exclude calibration and hydraulic evaluation. CPU evaluation ran concurrently. These timings describe the pilot.

### Supporting records

- [Methods, equations and reproduction commands](methods.md)
- [Gauge results by seed](by_seed.csv), [by watershed](by_gauge.csv) and [in aggregate](summary.csv)
- [Paired differences](paired_delta.csv), [paired summary](paired_summary.csv) and [sensitivity to one omitted seed or gauge](sensitivity.csv)
- [Weekly and full-period discrepancies](decomposition.csv) and [controlled duration curves](truth/README.md)
- [Controlled outlet and divide scores](local_summary.csv), [seed comparisons](local_by_seed.csv) and [within-basin paired changes](local_delta.csv)

All three real-data controls reproduced the archived final tensors exactly. The seed-101 synthetic control reproduced all four benchmark checkpoints. The CPU hydraulic reference reproduced every synthetic outlet series within tolerance. The vectorized loss and its derivatives matched the original implementation on CPU and CUDA. All 21 focused tests passed with CUDA available. See the [methods](methods.md) for checks and commands.
