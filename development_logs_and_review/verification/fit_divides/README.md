# Higher gauge skill coincides with more concentrated runoff

Refresh from the repository root in the neuralhydrology environment.

```bash
python -B development_logs_and_review/verification/fit_divides/divides.py
```

The CPU check reads completed 52-week `mixed` and `coast` runs under `runs/fit_dynamics/routed`. The [mixed](layout_mixed_0.csv) and [coastal](layout_coast_0.csv) layouts preserve divide order, upstream area weights by USGS gauge, fitting precipitation and the preceding 720 hours of precipitation. A new calendar requires the original `runs/fit_dynamics/panel.py` and its inputs once. The 8,736 fitting hours start on October 1 of 2009 or 2018, respectively, plus the offset in years. All hours enter the depth totals, including periods with missing gauge observations.

## The three-step heads shift the sources of flow

Seed 101, offset 0. The adjusted heads start from v9 epoch 3. The comparison checks that every recurrent tensor and scaler is identical. NSE uses routed flow. Shares use local runoff before transport.

| Panel | Head | Median NSE | Head norm | Zero divide-hours | Median effective area | Max depth / precipitation |
|---|---|---:|---:|---:|---:|---:|
| Mixed | v9 | 0.455 | 0.56 | 11.7% | 98.7% | 0.79 |
| Mixed | 3 steps | 0.632 | 5.36 | 55.3% | 91.6% | 1.08 |
| Mixed | 10 steps | 0.654 | 9.36 | 66.1% | 85.6% | 1.18 |
| Coast | v9 | 0.338 | 0.47 | 11.8% | 92.3% | 0.26 |
| Coast | 3 steps | 0.655 | 12.53 | 67.0% | 66.5% | 0.96 |
| Coast | 10 steps | 0.692 | 31.99 | 81.0% | 67.0% | 1.15 |

At Pasadena, the three-step head changes area-mean depth by −7.3% while the area-weighted absolute local difference reaches 65.7% of the same reference. Individual changes cancel during aggregation. In Arroyo Valle, `cat-3314949` produces 605.7 mm against 558.6 mm precipitation and 5.1 mm in warm-up. A finite window can draw on earlier storage. This LSTM has no measured initial storage or explicit local budget. Treat excesses and spatial sensitivity as review flags. Gauge fit alone cannot verify individual divide hydrographs.

## The tables separate local generation from gauge skill

- [Divides](divides.csv) gives accumulated depth R, R divided by fitting precipitation, and the fraction of hours at zero. Join the layout by divide within panel and offset.
- [Gauges](gauges.csv) uses normalized upstream area weights w, including for the gauge dry fraction. The volume shares c equal wR divided by the weighted mean depth. `area_tv` is half the sum of absolute differences between c and w. Effective area fraction equals the squared weighted mean depth divided by the weighted mean squared depth. Uniform depth gives one. Uniform generation confined to one fifth of the area gives 0.2. The script reconstructs hourly direct depths from the weights and checks them against each replay.
- [Panels](panels.csv) counts each divide once, including above nested gauges. Dry fraction averages all divide-hours and is checked against `scores.csv`. Head norm excludes the bias. Multiplication by the output standard deviation gives `head_norm_mm_h`.
- [Comparisons](comparisons.csv) pairs `head_eN_itK` at replay 0 with v9 epoch N and pairs seed 902 with 101 for matching tag, calendar and epoch. Both depth changes use the average of the two area-mean depths as denominator. The local difference takes absolute values before aggregation. `share_tv` is half the sum of absolute changes in c. Undefined ratios stay blank.
