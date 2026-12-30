# The 90-watershed run scored 20 held-out gauges

The [expanded workflow](../../../docs/distributed.md#train-the-90-ngiab-watersheds) completed on the GB10 on December 29, 2026 with exit code 0. The run took 3 h 35 min 32 s after hydraulic preparation. The model at pass 14 was selected using validation at the 90 training gauges. Of those, 27 met both thresholds. The selected export is `runs/ngiab_regional_v2/epoch-003/`.

## Eleven held-out gauges met both test criteria

All rows below describe the same 20 spatially held-out gauges. The period labels refer to dates. The test period also falls after the fitting and validation dates. Passing requires hourly NSE of at least 0.50 and absolute volume bias of at most 25% at the same gauge.

| Held-out record | Median hourly NSE | Median absolute volume bias | Passed |
|---|---:|---:|---:|
| October 2018 through May 2024 | 0.6053 | 16.89% | 14/20 |
| October 2018 through September 2022 | 0.6007 | 18.53% | 13/20 |
| October 2022 through September 2023 | 0.5084 | 23.79% | 9/20 |
| October 2023 through May 2024 | 0.6127 | 16.89% | 11/20 |

The [paired test scores](paired_test.csv) use identical observations, timestamps and gauge IDs across both fits. During the test period 13 gauges had higher NSE and 12 had smaller absolute volume bias in the expanded fit. The only change in joint pass status was Catoctin Creek at Taylorstown, Virginia (01638480). Its NSE was 0.531 and volume bias was +25.65%. In each run 16 of the 20 predicted test maxima were below the observed maxima. These are period maxima over hours with observations.

The audit recomputed NSE and volume bias for all four periods using finite paired hours and verified the saved summaries. For the [60-source run](../ngiab_result/README.md) it checked the hashes of 179 inputs and 22 outputs. For the expanded run it checked 209 inputs and 22 outputs. The two runs share the reserve and use one seed each. The paired results describe these fits. Estimating the effect of training set size requires replication across seeds and training sets.

## Martin Creek had a validation volume deficit before routing

Across 14 passes and 2,926 optimizer updates, every training divide had a detectable gradient at positive runoff in at least one window per pass. During the frozen pass-14 validation replay, 22 of 6,233 training divides produced zero runoff for the entire year. Sixteen of these belong to Martin Creek near Paradise Valley, Nevada (10329500). They account for 23.2% of its contributing area. The basin had a volume bias of −90.66% both before and after routing. This diagnostic concerns a training gauge and is separate from the held-out evaluation.

## The split retains the original reserve

The [split](../../../configs/ngiab_regional_v2/split.json) contains the original 60 sources in their previous order followed by the 30 additional gauges. The same 20 reserve gauges remain in the original order. The 90 training watersheds have 6,233 divides and 63,471 channel cells. The reserve has 951 divides. The source records contain 3,047,731 valid fitting gauge hours and 763,697 valid validation gauge hours.

The [expanded launcher](../../../scripts/train_ngiab_expanded.py) generated a separate input directory with links to both collections. All 60 previous source signatures matched the original study. The response recipe, calendar, seed, persistent state handling, residual objective and validation passes 7, 10 and 14 matched the original run. The archived source and export checksums passed verification.

## All 270 hydraulic calculations passed

The preparation command `bash scripts/run_ngiab_expanded.sh --prepare` finished with exit code 0. The calibration covers three runoff rates per watershed, 0.01, 0.1 and 1.0 mm/h. For the first 60 networks, all recalculated response tensors matched the original run exactly. Across all 90 networks, the largest relative outlet error at equilibrium was 7.59 × 10⁻⁷. The largest absolute difference between the sum of a normalized response and one was 8.88 × 10⁻¹⁶. The workstation retains the response table in `runs/ngiab_regional_v2/travel_response.csv`.

## Two consecutive GPU windows carried state across the full training batch

An in-memory check loaded the prepared kernels and a freshly initialized model. It ran the first two of 209 chronological windows, covering 167 and 168 target hours. Each produced finite predictions for 90 gauges and finite hidden and cell states for 6,233 divides. The gradient norms before clipping were 12.93 and 16.16. Peak PyTorch allocation was 35.74 GiB. The check compared parameters before and after both backward passes and verified that the checkpoint checksum was unchanged.

The focused test suite passed 110 tests. The [expanded workflow tests](../../../tests/test_train_ngiab_expanded.py) use small synthetic basins to exercise preparation with reserve discharge withheld, fitting, scoring and restart. They also reject changes in station roles, ordering, manifest paths and case links.
