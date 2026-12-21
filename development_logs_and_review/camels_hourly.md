# Distributed CAMELS hourly pilot

## Inputs checked on December 20, 2026

The [two manifests](../configs/distributed_camels) reuse the precipitation and temperature from the existing hourly configuration, with one broadcast view per basin. Individual divides have their own static attributes, recurrent state, area and channel. The target is hourly outlet discharge. No measured outlet values are distributed back to the tributaries. Basin-average precipitation cannot resolve differences in storms between divides.

The national GeoPackage at `/data/hydrofabric/conus_nextgen.gpkg` supplies terrain. The local v2.2 conversion in `NGIAB_data_preprocess/modules/data_processing/create_configs.py` (lines 76 and 232–233) uses `mean.elevation × 0.01` in m and `tan(radians(mean.slope)) × 10` in m/km. The catalog contained 830,357 attribute records. The HydroSHEDS BAS polygon file lacks these terrain fields. The [per-divide extract](verification/camels_terrain.csv) shows what the LSTM receives.

| USGS | NextGen outlet | Divides | Terminal faces | Cells | Fabric km² | Observation source km² | Elevation m | Slope m/km |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 11284400 | nex-3314041 | 7 | 2 | 63 | 41.640301 | 42.457648 | 898–1,008 | 91–145 |
| 14139800 | nex-2987637 | 6 | 1 | 59 | 40.769100 | 39.868767 | 506–925 | 92–200 |

Areas of the complete upstream networks matched the station records in `camels_owp.txt`. Intersection over union of projected basin footprints was 98.72% and 96.97%, respectively. Gauge-to-nexus distances were approximately 125 m and 692 m. For 11284400 the two faces entering the nexus must be summed.

The [hourly observation product](https://neuralhydrology.github.io/post/datasets/camels-us-hourly-nldas-and-streamflow/) provides depth per hour. Multiplying by the original CAMELS normalization area in m² from the third line of the corresponding daily NLDAS forcing file and dividing by 3,600,000 recovers m³/s. This agrees with independently binned instantaneous USGS flow in 8,774 and 8,704 paired hours in 2008. Missing and negative observation values are masked. The AORC CSV timestamps are taken exactly as used by the lumped loader. Precipitation accumulation conventions remain a separate source-data check.

## Preflight of the longer configuration

Both cases have 105,912 hourly records from September 1, 1999 through September 30, 2011 UTC. September 1999 supplies warm-up. Training, validation and test begin October 1 of 1999, 2005 and 2007, respectively. An earlier interval contained missing Oregon temperatures in October 1998. No interpolation was used. Every forcing value matched `HourlyCamelsDataset` in each case and all 13 divide views. The converted observations agreed to within 1.5 × 10⁻¹⁴ m³/s.

| USGS | Train available / total | Validation available / total | Test available / total |
|---|---:|---:|---:|
| 11284400 | 52,557 / 52,608 | 17,348 / 17,520 | 35,062 / 35,064 |
| 14139800 | 51,307 / 52,608 | 17,471 / 17,520 | 34,869 / 35,064 |

These checks loaded the studies and initialized the regional model on the GB10. They did not start the multi-year run. The launch command is `./train_distributed_camels.sh`.

## First short run, prior to the residual-only change

Local output is in `runs/camels_distributed_pilot_01`. To recreate the dates, copy the manifests to a new directory under `runs`, adjust their relative configuration path to `../../configs/config_hourly_full_persistent.yml` and use the following boundaries. The stop is exclusive.

| Start | Training | Validation | Test | Stop |
|---|---|---|---|---|
| 2003-12-01 | 2004-01-01 | 2004-02-01 | 2004-02-15 | 2004-03-01 |

```bash
pilot=runs/camels_distributed_pilot_01
python -m neuralngen.distributed train "$pilot/11284400.json" "$pilot/14139800.json" "$pilot/replay" --device cuda
```

Recipe 4 trained a shared CUDA LSTM through two compiled CPU channel models. It included an auxiliary penalty on negative raw runoff. Replaying the command with the current code uses the updated recipe. Nine epochs on the GB10 took 282.75 s summed over the epoch timers. There were 45 updates and 39 gradient clips. The maximum hourly volume error was 1.17 × 10⁻¹⁰ m³ or less. Validation selected epoch four with median NSE −0.6114.

| USGS | Validation NSE | Held-out hours paired / total | Held-out NSE | RMSE m³/s | Volume bias |
|---|---:|---:|---:|---:|---:|
| 11284400 | −1.077 | 360 / 360 | 0.225 | 1.082 | −73.5% |
| 14139800 | −0.146 | 248 / 360 | −0.043 | 2.475 | −13.4% |

A 96-hour native NextGen BMI run for 11284400 produced 672 divide-hour records. Compared with direct replay, maximum absolute differences were 8.93 × 10⁻⁸ mm/h in local runoff and 6.20 × 10⁻⁸ m³/s in routed discharge. This checks interoperability. The brief pilot and shared weather do not establish field skill. The held-out scores were excluded from optimizer and backend decisions.

See the [overnight record](overnight.md) for the change in objective, timing and additional verification.
