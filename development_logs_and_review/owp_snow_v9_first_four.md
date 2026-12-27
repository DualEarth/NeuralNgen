# The updated OWP run improved early skill but overpredicted validation volume

December 26, 2026 · Distributed training version 9 · First four routed epochs

**Keep the run going.** Validation loss declined in each of the first four epochs. At epoch 4, 28 of 41 gauges had higher hourly NSE than at epoch 2, although median NSE fell. The same seven gauges passed both criteria at epochs 2, 3 and 4. Excess discharge remains the largest observed problem.

These results cover the 41 fitting watersheds on later dates. Training spans January 1, 2009 through September 30, 2011 after December 2008 warm-up. Validation spans October 1, 2011 through September 30, 2012. The 26 spatial holdouts have yet to be scored for this run.

## Epoch 4 minimizes the selection loss

The trainer selected the earliest minimum of the mean gauge-normalized squared error. Fitting NSE below comes from a replay with the epoch's final weights and dropout off. Bias columns are medians across validation gauges. A gauge passes if hourly NSE is at least 0.5 and absolute volume bias is at most 25% on that same gauge.

| Epoch | Online loss | Fitting NSE | Validation loss | Validation NSE | Signed bias | Absolute bias | Passed |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.5831 | 0.370 | 0.10335 | 0.280 | +35.7% | 47.7% | 4/41 |
| 2 | 0.5527 | 0.399 | 0.10057 | 0.303 | +37.5% | 46.3% | 7/41 |
| 3 | 0.5317 | 0.386 | 0.09922 | 0.296 | +36.7% | 39.4% | 7/41 |
| 4 | 0.5232 | 0.396 | 0.09869 | 0.247 | +36.6% | 39.9% | 7/41 |

From epoch 1 to 4, online loss fell 10.3% and validation loss fell 4.5%. The online objective uses a pooled runoff-depth scale. Frozen validation uses each gauge's fitting depth standard deviation plus 0.1 mm/h. Compare trends within each column.

Epoch 2 had the highest median NSE. The change in the median depends on the gauges near rank 21. Between epochs 3 and 4, gauge 02415000 remained in that position and fell from 0.296 to 0.247. Across all 41 gauges, the median of individual NSE changes was **+0.008** over that same step. The loss and the median describe different parts of the distribution.

![Median hourly validation NSE and paired mean discharge](verification/owp_snow_v9_first_four/progress.png)

## Seven gauges met both criteria

At epoch 4, 26 gauges had positive NSE. Eight reached NSE 0.5, 15 were within the volume tolerance and seven met both. Gauge 11451100 reached NSE 0.630 with +43.9% volume bias. On the fitting dates, 14 gauges met both criteria, the median absolute bias was 14.8% and the median signed bias was −3.2%.

| USGS gauge | Validation NSE | Volume bias |
| --- | ---: | ---: |
| 11468500 | 0.722 | +9.6% |
| 04197100 | 0.648 | −10.9% |
| 01169000 | 0.613 | −9.3% |
| 03456500 | 0.604 | −4.3% |
| 01181000 | 0.550 | −1.5% |
| 03340800 | 0.546 | +14.6% |
| 01170100 | 0.539 | +0.1% |

## Low-flow gauges show large volume errors

Epoch 4 overpredicted by more than 25% at 23 gauges and underpredicted by more than 25% at three. At ten gauges the simulated volume more than doubled the observed volume. Those ten include all seven gauges averaging below 0.1 m³/s. This threshold describes the observed results and has no role in checkpoint selection.

At 08082700, mean discharge reached 2.038 m³/s against 0.024 m³/s observed. At 11151300, it reached 5.012 m³/s against 0.059 m³/s observed. The small denominators magnify percentage errors, and the absolute differences are substantial. Both sites also had large positive fitting biases. The loader flagged two local area discrepancies at 11151300 and used divide areas, as in the previous run. The available evidence does not establish a single cause.

## The previous run provides a matched comparison

The original and updated runs have identical fitting-site signatures, clocks and validation counts. At epoch 4, median NSE rose from 0.159 to 0.247, with 26 of 41 individual NSE scores improving. Joint passes increased from three to seven. Median absolute bias worsened from 33.2% to 39.9%. The previous run's highest median NSE over 30 epochs was 0.254 at epoch 9. The updated run exceeded that at epochs 1, 2 and 3.

For a common loss comparison, divide each saved gauge RMSE by the corresponding version 9 scale in m³/s, square and average over gauges. The previous run's lowest rescored loss across 30 epochs was 0.10271 at epoch 9. The current epoch 4 value is 3.9% lower. Version 9 includes nine local initialization passes before routed training and a different update schedule. The comparison evaluates the combined changes.

## Training and routing are running on the GB10

The initialization passes took 120 seconds in total. The first four routed epochs took 8 h 51 min in the recorded loops, averaging 2 h 13 min each. Frozen evaluation accounted for 34.4% of this time. Mean epoch time was 3.7% shorter than the first four epochs of the previous run. The short pilot included fewer routed passes, so its larger total time saving does not carry over to this 30-epoch schedule.

All 576 optimizer updates had nonzero gradient norms. Clipping affected 258 updates (44.8%), down from 373 in the first four epochs of the previous run. No observed network window produced zero local runoff throughout, compared with 427 previously. The maximum absolute channel mass-balance residual stayed below 4.1 × 10⁻⁷ m³. This checks numerical continuity in the channel solver. Catchment runoff volume still needs independent evaluation.

Watch whether the pass count rises above seven and whether median signed bias moves toward zero as the learning rate drops from 0.00008 to 0.00005 in epoch 5. The spatial assessment after training will address performance on unseen watersheds.

## Saved measurements reproduce the four validation scores

The [epoch table](verification/owp_snow_v9_first_four/epochs.csv) preserves the first four training records. The [gauge table](verification/owp_snow_v9_first_four/gauges.csv) contains 164 station-epoch rows, with USGS IDs stored as eight-digit text. Across all four exports, timestamps, observations and missing-hour masks matched exactly. For each epoch, 338,107 paired gauge-hours were available. Recalculated hourly NSE, volume bias and RMSE agreed with the saved gauge scores to numerical precision. Volume bias is 100 times the sum of simulated minus observed flow divided by the observed sum over paired hours.

The figure compares median hourly NSE by routed epoch and shows the two paired means for each gauge at epoch 4. Both discharge axes use a logarithmic scale. Each mean uses only observed hours at that gauge. Points above the shaded band have simulated volume more than 25% above observations.
