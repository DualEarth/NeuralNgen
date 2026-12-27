# WY2012 runoff fell below the previous mean at all 13 probes

Median precipitation reached 89% of the historical mean and runoff reached 80% on matched hours. Only 03346000 and 04224775 produced less runoff than in every earlier paired year.

## Two low-flow probes account for 99.8% of the sum of 1 − NSE

These sites had the decade fit’s two smallest hourly RMSEs.

| Gauge | Observed hours of 8,784 | Paired precipitation (mm) | Observed runoff (mm) | Routed runoff (mm) | RMSE (mm/h) | NSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sycamore Creek 09510200 | 6,099 | 179.9 | 1.59 | 8.28 | 0.0171 | −262 |
| San Lorenzo Creek 11151300 | 8,783 | 405.8 | 3.07 | 49.81 | 0.0267 | −3,718 |

Sycamore’s gaps exclude 159 mm of precipitation (47%). Its 6.70 mm runoff excess covers scored hours only. San Lorenzo lacks one rainless hour.

Simulated hourly standard deviations reached 16.4 and 60.3 times the observed values, respectively. Squared differences in standard deviation explain 91% and 95% of mean squared error. Scaling MSE by historical runoff variance gives 0.070 and 3.19.

## The shift toward typical training runoff varies by basin

Six of 13 decade predictions had runoff-to-precipitation ratios (Q/P) closer to the panel training median than observed. Five mean hourly runoff rates did so. The short fit yielded seven on each comparison.

San Lorenzo’s earlier Q/P spanned 0.005 to 0.055, below its panel’s decade range of 0.098 to 0.688. The model predicted 0.123 against 0.0076 observed. Sycamore’s earlier range was 0.0009 to 0.382. Its prediction of 0.046 exceeded 0.0088 observed and remained below the panel minimum.

## Reproduction uses frozen seed 101 endpoints

Run `python development_logs_and_review/verification/regional_inputs/probes/diagnose_probes.py` from the repository root with NumPy, pandas and the source archives in `runs/regional_v11/history`. Prior probe labels serve only this retrospective diagnosis of saved Saint-Venant results.

- `training.csv` weights fitted gauges equally from January 2009 (short) or October 2001 (decade) through September 2011.
- `conditions.csv` and `predictions.csv` pair runoff and AORC precipitation on finite discharge hours. Outlet depth in mm/h equals 3.6 times discharge in m³/s divided by network area in km².
- `paired_years.csv` matches WY2002–2011 to WY2012 by UTC month, day and hour with observations in both years, excluding February 29. Each covered WY2012 hour shares its reference weight equally among available earlier years.
- `summary.csv` counts each probe once per endpoint and reports the share of total 1 − NSE from gauges with Q/P below 0.01.
