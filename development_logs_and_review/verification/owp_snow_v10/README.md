# The spatial test used pass 72, before timing refinement

December 27, 2026. The completed workstation run is `runs/owp_snow_distributed_v10`. The holdout provenance, best pointer, signed export and checkpoint agree on epoch 1, the first of three hydraulic evaluations. The workflow completed all 162 passes. This review used the existing predictions and model records.

## The final checkpoint improved 30 of 41 validation gauges

| Pass | Median fitting NSE | Fitting passes | Median validation NSE | Validation passes | Median absolute validation bias | Mean normalized validation MSE |
|---:|---:|---:|---:|---:|---:|---:|
| 72 | 0.597 | 18 | 0.227 | 5 | 41.01% | 0.09979 |
| 144 | 0.749 | 30 | 0.242 | 7 | 30.15% | 0.11494 |
| 162 | 0.890 | 36 | 0.336 | 10 | 28.62% | 0.10360 |

A pass at a gauge requires hourly NSE ≥ 0.5 and absolute volume bias ≤ 25%. The [paired validation results](validation.csv) use October 2011 through September 2012 at the original 41 fitting gauges. From pass 72 to 162, NSE increased at 30 gauges and absolute volume bias fell at 27. The median paired NSE increase was 0.145.

The training program selects the smallest mean normalized validation MSE. Each gauge contributes its squared RMSE divided by the square of the corresponding training discharge scale. That scale uses training depth standard deviation plus 0.1 mm/h. The change in summed normalized errors between passes 72 and 162 was +0.157. The contribution from gauge 02297310 alone rose by 0.515 as NSE fell from 0.556 to −5.376. Gauge 02472000 contributed another +0.221. This explains how the checkpoint preferred by mean loss could have fewer passing gauges. Both deteriorations merit investigation.

## The held-out hydrographs tended to arrive late

The holdout summary uses 26 spatially excluded gauges throughout. The train and validation rows identify source-model calendar periods. The test row also withholds time, covering October 2012 through September 2013. Recalculation on all 211,277 paired test hours matched the recorded NSE and bias at every gauge. Only 02450250 reached 0.5 NSE, with NSE 0.545 and +32.0% volume bias. Nine gauges met the bias threshold. None met both.

For each gauge, compare observed flow at hour t with simulated flow at t + k for integer offsets from −24 through +24 hours. Drop the outer 24 hours at each end and use the same finite observations at every offset. The offset maximizing Pearson correlation was positive at 38/41 [source validation gauges](source_validation.csv) and 21/26 [test gauges](test.csv). The median offsets were +9 and +8 hours. Four and five optima respectively reached the search boundary. A positive offset indicates later simulated flow. The statistic combines runoff production, forcing alignment and transport. It cannot isolate a routing error.

On a fixed set of hours, the greatest NSE attainable by rescaling simulated flow and adding a constant is the squared Pearson correlation. This follows by fitting a straight line with intercept to observed flow as a function of simulated flow. Across the full test year the median ceiling was 0.287. At 22 of 26 gauges it was below 0.5. Even maximizing that ceiling over the 49 shifts on the interior hours left 19 below 0.5, with a median ceiling of 0.428. These are optimistic diagnostics using the observed answers. No correction was applied.

## The regional benchmark improved but transfer remains weak

On the same 26 test gauges the [earlier scores](../owp_snow/unseen.csv) give median NSE −0.081 for the earlier completed distributed run and −0.016 for the historical lumped run. The new 0.160 exceeds the earlier distributed NSE at 17 gauges and the lumped NSE at 13. The earlier lumped run used six static inputs and a different training pool. The preceding v9 fit stopped at epoch 6. It has no completed spatial test.

The next comparison should use the 41 source basins. Replay all three fixed checkpoints on the validation year and compare area-mean upstream runoff and routed hydrographs on the same masks. Check peak timing, phase, volume and the two largest adverse changes. Use development folds to compare selection criteria before another regional fit. The original spatial test cannot establish how the unselected refined model would have performed.

To reproduce the checkpoint and hourly diagnostics from the repository root, run the following command with NumPy and pandas installed.

```sh
python development_logs_and_review/verification/owp_snow_v10/replay_scores.py
```
