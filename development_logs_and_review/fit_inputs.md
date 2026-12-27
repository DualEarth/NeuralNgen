# Coastal observations concentrate the fitting signal in three weeks

December 26, 2026 · [Training dynamics](fit_dynamics.md) · CPU input and routing checks

## Five networks supply six training gauges

The [coastal plan](../configs/coastal/plan.json) supplies eleven training networks with disjoint divide, reach and nexus IDs. The audit excluded all three coastal transfer gauges and the 26 OWP holdouts. Cases under `/data/ngen/carmel`, `/data/ngen/arroyo_seco` and `/data/ngen/coastal/<station>` share an October 2018 through September 2022 training period. All weather values were finite from September 2018 through training. By divide ID, prepared hourly precipitation at t matched archived AORC accumulation ending at t + 1 hour exactly. Temperature matched at t.

The panel uses September 2018 for 720 hours of warm-up and scores 8,736 hours from October 1, 2018 through September 29, 2019 UTC. Its 119 unique divides occupy 1,301 routing cells. The last row adds seven divides and 96 cells for a separate dry-basin test.

| USGS gauge | Upstream divides | Valid h | Missing h | Zero h | Rain mm | Wet coverage | Lag h | Peak week share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 11143200 Robles Del Rio | 61 | 8731 | 5 | 0 | 1279.1 | 100.0% | 11 | 42.9% |
| 11143250 Carmel outlet | 75 | 7799 | 937 | 1852 | 1227.6 | 78.8% | 15 | 41.9% |
| 11098000 Pasadena | 6 | 8729 | 7 | 312 | 886.8 | 100.0% | 3 | 43.1% |
| 11159200 Corralitos | 9 | 7971 | 765 | 1265 | 925.6 | 84.5% | 6 | 47.4% |
| 11120000 Atascadero | 11 | 8732 | 4 | 1807 | 696.1 | 100.0% | 2 | 81.6% |
| 11111500 Sespe | 18 | 7638 | 1098 | 1 | 950.2 | 97.7% | 4 | 58.5% |
| 11128250 Alamo Pintado | 7 | 8704 | 32 | 8448 | 603.7 | 92.8% | 8 | 46.1% |

Rain is the upstream area-weighted total. Wet coverage weights each hour by its preceding 24-hour precipitation sum, including the current hour and truncating at the panel start. The percentage gives the fraction of that weight with observed discharge. Lag maximizes Pearson correlation between rainfall and later discharge over offsets of −24 to +72 hours on available pairs. It includes runoff production and transport. Peak week share gives the largest fraction of the gauge's NSE denominator in one of 52 consecutive 168-hour blocks.

Reconstruction from archived USGS responses verified source checksums, station identifiers, parameter 00060 and statistic 00011. Each valid UTC hour averages four approved, unqualified, nonnegative readings at exact quarter hours and multiplies by 0.028316846592 for m³/s. Rebuilt masks matched exactly. Maximum absolute error across the 58,304 valid values including the stress test was below 2.85 × 10⁻¹⁴ m³/s. Incomplete hours remain missing. Estimated samples alone excluded 30 hours at Corralitos, four at Sespe and 31 at Alamo Pintado. All other missing hours lacked at least one required timestamp.

## Atascadero accounts for 47.8% of the pooled depth error

Use each gauge's own mean as a constant prediction. Convert observed flow Q to depth as 3.6 Q divided by upstream area in km². For each gauge and week, sum squared deviations from the gauge mean and divide by its valid hours over the whole panel. Sum these contributions over the six gauges.

Weeks beginning January 28, February 11 and January 14, 2019 account for 48.65%, 18.47% and 12.53% of that error, or 79.65% in total. Together they account for 76.40% after dividing each gauge's contributions by (σ + 0.1)², or 73.68% when dividing by σ². Here σ is the population standard deviation in mm/h. These shares describe the observed targets under a constant predictor. Comparing frozen replays on those weeks and on the remaining 49 weeks separates flood response from persistent bias.

## Carmel outlet gaps omit 39.7% of measured upstream volume

The [Robles Del Rio gauge](carmel.md) represents three faces at `nex-3326496`, draining 502.692 km². The outlet at `wb-3326500` drains 640.227 km² before a tributary junction. Its original crosswalk identified a 2.09 km² tributary. The modeled locations approximate both stations. See also the [Pasadena mapping](carmel_arroyo_seco.md) and [coastal geometry checks](verification/coastal/geometry.csv).

Use only hours observed at both gauges. Multiply each sum of hourly discharges by 3,600 to obtain m³. September ends on the 29th. Gaps at the outlet omit 64.309 million m³ measured upstream. Both Carmel stations lost hours to missing samples alone.

| Month | Paired h / total h | Upper mean m³/s | Outlet mean m³/s | Upper million m³ | Outlet million m³ |
|---|---:|---:|---:|---:|---:|
| 2018-10 | 744/744 | 0.1311 | 0.0000 | 0.351 | 0.000 |
| 2018-11 | 718/720 | 0.2820 | 0.0000 | 0.729 | 0.000 |
| 2018-12 | 743/744 | 0.8422 | 0.1965 | 2.253 | 0.526 |
| 2019-01 | 666/744 | 7.6100 | 9.1110 | 18.246 | 21.844 |
| 2019-02 | 257/672 | 40.5724 | 44.5364 | 37.538 | 41.205 |
| 2019-03 | 305/744 | 10.9426 | 11.7505 | 12.015 | 12.902 |
| 2019-04 | 716/720 | 4.3956 | 4.3481 | 11.330 | 11.208 |
| 2019-05 | 744/744 | 2.6765 | 2.6009 | 7.169 | 6.966 |
| 2019-06 | 720/720 | 1.4789 | 1.4737 | 3.833 | 3.820 |
| 2019-07 | 744/744 | 0.7195 | 0.5452 | 1.927 | 1.460 |
| 2019-08 | 743/744 | 0.4968 | 0.2100 | 1.329 | 0.562 |
| 2019-09 | 696/696 | 0.4305 | 0.1580 | 1.079 | 0.396 |
| Total | 7796/8736 | 3.4846 | 3.5948 | 97.798 | 100.889 |

Flow was lower at the outlet in 6,146 paired hours. Correlation rose from 0.950 at zero lag to 0.989 with the outlet four hours later, the maximum from −12 to +24 hours. Storage can shift individual peaks. Only continuous paired records support a storage balance.

## Conservative routing passes water during observed outlet drying

The outlet measured zero throughout two uninterrupted intervals beginning October 1, 2018 at 00:00 UTC and November 5, 2018 at 12:00 UTC. The upper gauge recorded 398,367 m³ in the first 850-hour interval and 1,410,951 m³ in the second 1,001-hour interval. Exact agreement at both stations with nonnegative local runoff and no sink would require storage increases at least that large. The 14 intervening reaches have an estimated bankfull volume of 524,222 m³ across 124 cells. Overbank storage can exceed this reference.

A single-thread CPU replay initialized each interval dry and injected only the measured upper flow as a mass source into the first cell of `wb-3326496`. The outlet passed 95.41% and 96.88% of inflow. Spreading the same source across the entry reach gave 95.85% and 97.17%. The first 12 hours of each serial replay matched PyTorch discharges within 6 × 10⁻¹⁹ m³/s. Maximum hourly continuity error stayed below 6.3 × 10⁻¹¹ m³.

The replay isolates transport using simplified inflow momentum. Identifying withdrawals, infiltration or gauge effects would require independent evidence. Copying upstream discharge to the outlet during those 1,851 hours with perfect agreement elsewhere would reduce outlet NSE by just 0.000257. Evaluate low-flow volume separately from the flood-dominated NSE.

## Local audit files preserve the calculations

The working directory `runs/fit_dynamics/inventory` contains the local scripts and CSV outputs. From the repository root in the neuralhydrology environment, the checks run in sequence using the existing CPU replay adapter at `runs/owp_snow_report/replay.py`.

```bash
d=runs/fit_dynamics/inventory
export TMPDIR="$PWD/$d" PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for audit in check raw nested dynamics carmel_route
do
  python "$d/$audit.py" || break
done
```

The wider inventory reproduces a warning about two flowpath areas in 11151300. The [geometry record](verification/coastal/geometry.csv) gives offsetting differences of 2.379 km² each. This station belongs to the separate mixed stress test.
