# The additional collection has an offline input check

Once collection verification has written `inventory.csv` and `manifest.json` under `/data/ngen/regional_additional/`, run this command from the NeuralNgen root.

```sh
runs/carmel/prep-env/bin/python development_logs_and_review/verification/ngiab_additional/audit.py
```

The [audit](audit.py) expects 30 distinct eight-digit USGS identifiers with the role `unassigned`. It checks the additional registry against the [original 80 stations](../../../configs/ngiab_regional/stations.csv), the manifest and the ordered inventory. The preparation workflow verifies network geometry, drainage area, shared catchments and discharge coverage before this check.

## The check reads the original observations and weather

The [USGS calculation](../ngiab_regional/audit_discharge.py) checks each cached response against its recorded SHA-256 digest. Four approved, unqualified, finite, nonnegative quarter-hour readings give one hourly average. Readings off the quarter-hour grid stay outside the averages. The verifier checks the outlet, UTC timestamps, missing-value mask and converted discharge at every hour.

The [weather calculation](../ngiab_regional/audit_weather.py) checks finite values, ranges and variation among divides. The additional audit compares every aligned value with its archived AORC value at the corresponding divide. For an hour starting at *t*, precipitation uses the total ending at *t* + 1 hour and temperature uses the value at *t*. The record covers 50,400 hours from September 1, 2018 through May 31, 2024 UTC.

After all checks pass, the script writes `inventory.csv`, `discharge_check.csv` and `weather.csv` beside the script. Each file uses registry order. The local data archive stays read-only.

## Historical inputs reproduced the archived tables

A rehearsal used the first 30 entries from the original station registry. A temporary manifest pointed to the existing cases, with the remaining 50 entries serving as the exclusion list. The temporary registry and inventory used the role `unassigned`. Matching by USGS ID with the same role substitution reproduced all three archived tables for these stations. The check covered 186 USGS responses, 1,486,968 complete gauge hours and 60,379,200 hours across 1,198 divides.

The audit rejected duplicate and previously registered gauges, assigned roles, a missing manifest group and changed inventory order. In temporary copies of station 02102908 it rejected changes to precipitation, temperature and UTC timestamps in either NetCDF file.
