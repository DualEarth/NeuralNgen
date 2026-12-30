# Eight of 26 withheld gauges met both targets in water year 2013

27 December 2026

The [regional procedure](../../../docs/distributed.md#each-pass-preserves-the-full-weather-history) trained one runoff LSTM on 2,348 catchments in 41 watersheds. Water year 2001 initialized recurrent state. Each of 14 passes fit water years 2002 through 2011, with 522 updates per pass. The hidden and cell states evolved continuously within a pass. Each update included the preceding 336 hours in gradient calculations. The model received basin-average hourly precipitation and temperature from the CAMELS archive and local elevation and slope.

## Source gauges selected pass 14

Fitting used hourly residuals after routing with a separate travel response for each catchment. With the weights fixed, the nonlinear channel solver replayed all three candidates. Selection used only the 41 source gauges in water year 2012. At each gauge a pass required hourly Nash–Sutcliffe efficiency (NSE) of at least 0.50 and absolute volume bias of at most 25%. The selection rule ranked the number passing first, then median NSE, then median absolute bias.

| Training pass | Source gauges passing | Median NSE | Median absolute volume bias |
|---:|---:|---:|---:|
| 7 | 10/41 | 0.402 | 27.9% |
| 10 | 10/41 | 0.331 | 33.7% |
| 14 | 12/41 | 0.474 | 21.6% |

The source records are in `runs/owp_snow_distributed_v11/history.csv` and `best.json` on the GB10. The third checkpoint corresponds to pass 14.

## The 26 withheld watersheds retain the same role on every date

The [archived station records](v10_v11_paired.csv) include columns for the selected v11 export. Each row below summarizes one period using those columns. Water year 2013 follows fitting and selection. The full record combines the three periods.

| Withheld dates | Median hourly NSE | Median absolute bias | Both criteria |
|---|---:|---:|---:|
| Jan 2009 through Sep 2011 | 0.457 | 28.2% | 7/26 |
| Water year 2012 | 0.357 | 31.1% | 4/26 |
| Water year 2013 | 0.320 | 14.7% | 8/26 |
| Jan 2009 through Sep 2013 | 0.445 | 19.9% | 8/26 |

Take the absolute value of each signed volume bias before computing its median. Count a joint pass only where the same gauge meets both thresholds. Seven test NSE values were negative.

## Gauge scores describe the routed system

The evaluation group had been examined in an earlier experiment. Stations 01142500 and 01144000 share upstream area, as do 08070000 and 08070200. These dependencies matter when interpreting the 26 gauge scores. Outlet scores alone provide limited evidence about individual catchment runoff. The [flow duration curve experiments](../regional_fdc/README.md) evaluated spatial accuracy separately with known synthetic runoff. The [new NGIAB collection](../ngiab_regional/selection.md) uses spatially varying weather and a later calendar. Its stations form a separate application of the procedure.
