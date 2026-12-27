# A correctly routed gauge can fall outside the local flow-duration envelope

The eight development networks have 116 divides. The [synthetic generator](../../regional_trials/teacher.py) supplies known hourly runoff from snow, soil, fast and slow stores and a Saint-Venant simulation of the corresponding gauge discharge. Each basin has one shared-rain case and one [variable-rain case](../../regional_review/spatial_rain.py) that multiplies rain by 1.8 and 0.2 over equal-area elevation zones. The wetter zone switches after each dry gap of at least 24 hours. Hourly basin rainfall stays fixed.

## Sorting changes the relationship between local and basin runoff

Compare two equal-area divides with runoff [0, 2] and [2, 0] mm/h. Both duration curves read [2, 0]. Their simultaneous mean reads [1, 1], outside the local envelope at both ranks. Taking the area mean after sorting each series forces agreement with that envelope by construction. The sum of the largest *k* simultaneous means is at most the area-weighted sum of the *k* largest values of each divide, because each divide can select its own hours. The script verifies that inequality at every rank and checks equality over the entire record.

The common 26 weeks span 2009-12-31 00 UTC through 2010-06-30 23 UTC after 744 warm-up hours and 52 weeks. For **direct**, take each hour's area-weighted mean of the local runoff rates. For **routed**, multiply the synthetic gauge discharge in m³/s by 3.6 and divide by total area in km². Sort each series separately in descending order, retaining all 4,368 ranks including ties. Rank *k* starts at 1 and has exceedance fraction (*k* − 0.5)/4,368. At each rank compare the two rates in mm/h with the minimum and maximum across local curves. A second band uses the first local values reaching cumulative area fractions 0.05 and 0.95 in ascending order. Gaps at or below 10⁻¹⁰ mm/h count as zero.

## Both storm timing and routing move flows outside the envelope

Each row pools 34,944 gauge-rank pairs with equal gauge weight. Counts describe these records. Adjacent ranks are dependent.

| Rain | Series | Below minimum | Above maximum | Outside min–max | Outside area 5–95% | Gap > 0.01 mm/h from min–max |
|---|---|---:|---:|---:|---:|---:|
| Shared | Direct | 35 | 27 | 0.18% | 0.24% | 0 |
| Shared | Routed | 467 | 3,482 | 11.30% | 12.50% | 264 |
| Variable | Direct | 971 | 5,275 | 17.87% | 19.55% | 787 |
| Variable | Routed | 800 | 5,931 | 19.26% | 21.44% | 1,088 |

- At 03455500 with variable rain, divide maxima occurred in January and May. Maxima ranged from 15.164 to 19.586 mm/h. The synchronous basin peak reached 9.508 mm/h and the routed peak reached 9.228 mm/h.
- At 08050800 with shared rain all divide peaks coincided. Their range was 0.570 to 0.644 mm/h. The direct peak reached 0.597 mm/h. Routing lowered it to 0.460 mm/h and delayed it by 12 hours.
- Among the highest 44 ranks per gauge, 78 of 352 shared-rain and 36 of 352 variable-rain routed values fell below the minimum. In the lowest 44 ranks per gauge, 13 and 44 respectively exceeded the maximum. All these low-flow gaps were at most 0.01 mm/h and at most 5% of the gauge rate.

Channel storage can move volume across the evaluation boundaries. The largest absolute difference between direct and routed totals was 0.127% of direct volume. Testing numerical closure would also require the change in storage. These controlled examples support using the envelope as a diagnostic. A penalty for crossing it could push physically consistent runoff away from its known value. A gauge-duration loss can instead compare routed and measured gauge rates, while hourly residuals constrain timing. This experiment addresses the envelope assumption alone.

## Reproduction uses existing source caches

From the repository root with NumPy and pandas installed, reuse [regional trial caches](../../regional_trials/README.md) under `runs/regional_v11/trials/{synthetic,synthetic_spatial}`. The script reads only area, divide IDs, weights and gauge IDs from `runs/regional_v11/e3/*_local.npz` for these eight networks and checks areas against `regional_trials/truth.csv`. It requires no learning or routing runs.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B development_logs_and_review/verification/regional_fdc/truth/envelope.py
```

[Station ranks](station_ranks.csv) and [pooled ranks](pooled_ranks.csv) report counts. The 1% tails are subsets of the 5% tails. The relative gap uses the comparison series as denominator. For each station and segment, `gap_volume_pct` is 100 times the sum of absolute distances outside the band divided by summed comparison rates. [Checks](checks.csv) includes peak times in UTC, water depths and shared versus separate crossings. [Examples](examples.csv) records selected ranks in mm/h with signed routed gaps, positive above the maximum.
