# Three weeks account for most coastal runoff variance

From the repository root, refresh [gauges.csv](gauges.csv) and [panels.csv](panels.csv) with NumPy and pandas on CPU.

```bash
python -B development_logs_and_review/verification/fit_events/events.py
```

The script reads completed 52-week `mixed` and `coast` runs with a `done` marker in `runs/fit_dynamics/routed`. Each tag, seed and year offset stays separate. All hours belong to the fitting period. Both the upstream area-weighted prediction (`direct`) and channel output (`routed`) use the same valid observations. Checks cover observation identity, gauge order, hours, NSE and signed volume bias against `scores.csv`.

## The partitions preserve full-period NSE

- `top3` and `rest49` use common calendar weeks. Week 1 starts October 1 of 2009 for mixed and 2018 for coast, plus the year offset. For each 168-hour block, sum each gauge's squared deviations from its full-period mean, divide by that gauge's full valid hour count and sum across gauges. The three highest scores define `weeks` in descending order, following the [input audit](../../fit_inputs.md).
- `top1pct` and `rest99pct` use each gauge's own highest observed flows, rounding the count up and taking earlier hours first on ties. These hours can overlap the top weeks. Add only within a partition.
- For a subset S, `nse` equals (TSS_S − SSE_S) / TSS_all. TSS sums squared deviations from the full observed mean. SSE sums squared prediction errors in (mm/h)². `tss_fraction` equals TSS_S / TSS_all. `sse_saved` measures the reduction since epoch 0 for the same mode and subset. Dividing it by TSS_all gives `nse_change`. The script verifies both partitions sum to `all`. Panels average gauge NSE contributions and TSS fractions, and sum hours and SSE.
- `lag_h` on each gauge's `all` row maximizes Pearson correlation between observations at t and predictions at t + lag over ±24 hours. Positive means late. Dropping 24 hours at each edge keeps the same observations for every lag. Undefined correlations stay blank. Scores use unshifted predictions.

## The mixed model improved mainly outside peak hours

With tag `v9`, seed 101 and offset 0, the routed change from epoch 0 to 3 split as follows. Values are **mean gauge NSE changes**.

| Panel | Three weeks | Other 49 | Highest 1% | Other hours | All |
|---|---:|---:|---:|---:|---:|
| Mixed | +0.0791 | +0.7612 | −0.0068 | +0.8471 | +0.8403 |
| Coast | +0.0568 | +0.0452 | +0.0506 | +0.0513 | +0.1020 |

Mixed SSE fell by 168.35 overall while rising by 5.76 during each gauge's highest 1% of hours combined. Coastal SSE fell by 33.88 overall, including 18.14 during the highest 1%.
