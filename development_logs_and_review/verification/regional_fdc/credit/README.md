# Outlet losses give different directions for local runoff

## Residuals give the clearest weekly direction for local runoff

R is the hourly residual loss and F is the weekly flow duration curve (FDC) divergence. Both use the routed outlet. At frozen passes 25 and 100 the table reports the median weekly cosine between the outlet and true local mean squared error (MSE) gradients through all shared LSTM weights. A higher cosine indicates a better direction at equal step length. The last two columns count weeks with a favorable direction for the spatial pattern after removing hourly basin means.

| Outlet loss | Local at 25 | Local at 100 | Contrast at 25 | Contrast at 100 |
|---|---:|---:|---:|---:|
| R | 0.967 | 0.911 | 27/52 | 14/52 |
| R + 0.1 F | 0.963 | 0.887 | 27/52 | 14/52 |
| R + F | 0.924 | 0.857 | 27/52 | 9/52 |
| F | 0.714 | 0.837 | 21/52 | 8/52 |

Adding 0.1 F improved local alignment in 11 of 52 weeks at pass 25 and 15 of 52 at pass 100. Its median paired changes were small at −0.0020 and −0.0026, respectively. By pass 100 the median weekly gradient norm rose to 1.30 times R with the light addition and 4.04 times R with equal coefficients. At that checkpoint R pointed toward lower local MSE in 51 of 52 weeks, but toward lower spatial contrast error in only 14. Improving the bulk response can coexist with worse allocation among divides.

For directly adjustable local depths, adding 0.1 F reduced whole-record alignment in seven of eight basins at each checkpoint. When the same travel projection produced both the gauge target and prediction, the decrease occurred in all eight basins at both checkpoints. The loss of alignment persisted after controlling for differences between the hydraulic and training routers.

## FDC alone gives little guidance on spatial redistribution

Holding each basin's generated runoff fixed per hour isolates which divides should gain or lose runoff. Across the eight basins the median alignment with the true redistribution was 0.147 and 0.062 for R at passes 25 and 100. It was 0.145 and 0.060 for R + 0.1 F, 0.083 and 0.031 for R + F, and approximately 0.000 and 0.002 for F alone. At pass 100 with matched travel projections, median alignment rose to 0.167 for R and remained near 0.002 for F.

The average weekly parameter gradients of R and F were nearly parallel at pass 100 (cosine 0.998). Both pointed toward smaller total local error (cosines 0.936 and 0.934) and larger spatial contrast error (−0.389 and −0.388). In this experiment, the gauge FDC provided little additional information about the allocation of runoff among divides. The weak spatial result for R alone also limits what an improved outlet fit can establish about local accuracy.

## Pooling 8,736 hours leaves the spatial signal weak

The redistribution column gives the median cosine across eight basins after fixing each hourly basin mean. The last two columns compare the shared parameter gradients over the complete fitting period. Greater alignment with the contrast gradient means a stronger first-order correction of the spatial pattern.

| Pass | Gauge objective | Redistribution | Local MSE | Contrast MSE |
|---|---|---:|---:|---:|
| 25 | R | 0.14701 | 0.921 | −0.306 |
| 25 | Weekly F | 0.00002 | 0.752 | −0.543 |
| 25 | Full F | −0.01154 | 0.698 | −0.589 |
| 25 | R + 0.1 full F | 0.14610 | 0.903 | −0.347 |
| 100 | R | 0.06189 | 0.936 | −0.389 |
| 100 | Weekly F | 0.00155 | 0.934 | −0.388 |
| 100 | Full F | 0.00431 | 0.932 | −0.395 |
| 100 | R + 0.1 full F | 0.06186 | 0.935 | −0.390 |

The two FDC parameter gradients had cosines of 0.994 and 0.999 with one another. Using the same travel projection for prediction and target gave full-record redistribution cosines of −0.01153 and 0.00454. At pass 100 the light full-record addition slightly improved redistribution alignment in five basins. The median paired increase was 0.00008, while the median alignment across basins changed by −0.00003. These small differences give little support for using the longer FDC to identify which divides should contribute more runoff.

## The reference has known local runoff

The eight source watersheds contain 116 incremental divides. The [spatial experiment](../../regional_review/spatial_rain.py) sorts each basin into two equal-area halves by elevation. Rainfall multipliers of 1.8 and 0.2 switch after dry gaps of at least 24 h. The divide crossing the midpoint receives the area-weighted multiplier. This preserves each basin's hourly mean. A [synthetic snow, soil, groundwater and quickflow model](../../regional_trials/teacher.py) supplies the known pre-channel runoff. The saved Saint-Venant calculation supplies the gauge observations. Only the 52 fitting weeks (8,736 h from January 1, 2009 UTC) enter the comparisons. December 2008 initializes the LSTM. All checkpoints come from a single residual-only run with seed 101. Passes 25 and 100 are two views of the same training experiment.

## Four directions use the same trajectory

The production regional panel replays a frozen LSTM with dropout off, carries detached recurrent boundaries, recomputes 336 h of context and applies the three-layer travel projection. Every week includes all eight gauges. For a gauge with fitting depth standard deviation plus 0.05 mm/h equal to `s`, R is mean squared hourly residual divided by `s²`. F integrates the squared gap between the two empirical weekly runoff-depth CDFs over depth and divides by `s`. Both losses average gauges equally. The four directions are R, R + 0.1 F, R + F and F. Each uses the same incoming states, targets and simulated hydrograph.

The two oracle errors use the known runoff of each divide. Local MSE weights squared errors by incremental area fraction. Contrast MSE first subtracts the basin's area-weighted mean error at each hour, isolating the spatial pattern. Each gauge's MSE is divided by `s²` before averaging over the panel. A positive gradient cosine predicts that a sufficiently small step down the gauge loss lowers the corresponding oracle error. At equal step length the higher cosine gives a larger first-order decrease. A cosine measures direction alone. In the summary tables, each delta is the median of paired cosine differences from R and each win counts a strictly higher cosine.

* `weights_*.csv` compares gradients through all shared LSTM parameters for each 168 h update. The oracle scores the current 168 h. The gauge losses backpropagate through their full routing histories. `pooled_*.csv` compares parameters after averaging each gradient over the 52 frozen weekly windows. This keeps the same detached recurrent boundaries.
* `depth_*.csv` treats each positive divide-hour output as independently adjustable. The derivative for each output accumulates over all gauge weeks whose convolution used that output. Only fitting hours are scored. `hydraulic` uses the saved Saint-Venant targets. The `projection` control applies the same travel projection to the true local depths as to predictions, retaining the hydraulic target scales. `local_positive` counts divides with a favorable whole-record directional derivative.
* The fixed-mean test permits only redistribution between active divides. For a depth derivative `g_i` and area share `a_i`, use `g_i / a_i` and subtract its active area-weighted mean at each hour. Under an area-weighted squared-depth step budget, the resulting direction preserves every basin's hourly generated mean. `fixed_mean_energy_fraction` is the fraction of the squared gradient norm that survives. `cos_fixed_mean` compares that direction with the similarly centered true errors using the same area metric.

The checks validate timestamps and divide order, overlapping recurrent predictions, per-divide fitting RMSE against the saved evaluation, and conservation in the fixed-mean projection. Repeating both checkpoints produced identical weekly weight tables. No weights are updated. These derivatives describe local behavior at frozen solutions. Dropout, Adam moments, future errors and the quality of a refit require separate tests.

## The full-record check preserves the same recurrent boundaries

The long comparison computes one FDC gap per basin over all 8,736 hours. The weekly comparison averages 52 gaps per basin. Both use identical valid hours, scale and gauge weights. Each window contributes its own squared CDF gap in the weekly loss. The long loss squares the mean CDF gap across the 52 equal windows, allowing opposite seasonal distribution errors to cancel. This ordering bounds the long loss by the weekly loss even on the same simulated record. At pass 25 the respective losses were 0.09321 and 0.15537. At pass 100 they were 0.01235 and 0.04210. The runoff was identical within each comparison.

A first replay concatenates the 52 hydrograph segments. Autograd gives the derivative of the long loss with respect to each routed gauge-hour. A separate scalar implementation checks the value and every derivative. The second replay verifies exactly equal outlet predictions and applies the saved derivatives to each segment. Summing these contributions gives the frozen full-record derivative with the original detached boundaries. The implementation multiplies each contribution by 52 before averaging, canceling the window divisor once. Both residual and weekly FDC gradients are averaged over the same 52 windows. The pooled weight and active-depth comparisons reproduce the earlier weekly results.

The `long_weights_*.csv` tables contain shared-parameter comparisons. The loss values and `cos_fdc_to_weekly` describe the component objectives for that period. Norms and the remaining cosines describe each row's combined direction. Each `long_depth_*.csv` records the two aggregation periods and both target choices by basin. The `long_summary_*.csv` tables summarize those depth comparisons. Original `depth_*.csv` norms use sums over windows. Long comparisons use the corresponding averages, preserving all angles and ratios. A full-record gradient at fixed weights uses information from later fitting weeks. These tests describe a batch calculation and cannot predict what an optimizer updating after each week would do.

## The checks run on CPU

Run from the repository root with the neuralhydrology environment and the existing regional replay caches.

```bash
D=development_logs_and_review/verification
C="$D/regional_fdc/credit"
export PYTHONPATH="src:scripts:$D/regional_trials:$D/regional_replay:$D/regional_transfer:$D/regional_timing:$D/regional_fdc:$D/regional_review"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B "$C/credit.py" 25
python -B "$C/credit.py" 100
python -B "$C/summary.py"
python -B "$C/long_fdc.py" 25
python -B "$C/long_fdc.py" 100
```
