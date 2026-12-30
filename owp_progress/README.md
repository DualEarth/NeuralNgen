# Distributed LSTM training for NextGen

The 29 December 2026 report covers one regional model trained on 90 watersheds. The 20 held-out gauges remained separate from fitting, scaling and checkpoint selection. The selected weights come from pass 14 of the 90-watershed run.

The **NextGen CONUS hydrofabric v2.2** supplied the catchments, channel network and terrain attributes for all 110 watersheds. The [model guide](model/README.md#hydrofabric-source) gives the source filename and SHA-256 checksum for the exact GeoPackage.

## Start with the report

[OWP_progress_report.pdf](OWP_progress_report.pdf) gives the study design, test scores at all 20 gauges, three watershed profiles, an example BMI configuration and the training procedure. The hydrographs show discharge after routing. The maps show individual catchment predictions before routing.

## Run the independent model check

Use an environment with the official [NOAA-OWP LSTM](https://github.com/NOAA-OWP/lstm/tree/9d21f2c2a5c93dae8a33796ed9bf63b790762e3c) and its dependencies. From the extracted package directory, run

```sh
python model/check_bmi.py
```

Expect passing results for two synthetic sequences and one complete Hoh River catchment record. The [model guide](model/README.md) describes the input units and file paths. To test your own catchments, keep [the weights](model/model_epoch003.pt), [model configuration](model/config.yml) and [scalers](model/train_data/train_data_scaler.yml) together. Use [example_hoh.yml](model/example_hoh.yml) as a template for each catchment. The model produces local runoff. Supply it to your channel router once.

## Read the results

Read `gauge` as text to retain leading zeros in USGS station IDs. All dates are UTC. Blank observations indicate missing hours.

| File | Contents |
|---|---|
| [stations.csv](results/stations.csv) | Station names, roles, areas, outlet IDs and coordinates for all 110 gauges |
| [gauge_scores.csv](results/gauge_scores.csv) | NSE, RMSE, signed volume bias, paired hours and maxima for each held-out gauge and period |
| [hydrographs.csv](results/hydrographs.csv) | Observed and routed hourly flow in m³/s for the three examples, October 2023 through May 2024 |
| [catchment_maps.csv](results/catchment_maps.csv) | Area in km², elevation in m, slope in m/km and test-period precipitation and local runoff in mm for 172 mapped catchments |
| [interface_checks.csv](results/interface_checks.csv) | Maximum absolute differences from NeuralNgen for the first 336 hours, by gauge and execution path |

In `gauge_scores.csv`, `train` covers October 2018 through September 2022, `validation` covers October 2022 through September 2023, `test` covers October 2023 through May 2024, and `full` combines these dates. These calendar labels apply to held-out gauges in every row.
