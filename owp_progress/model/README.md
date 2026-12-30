# Hourly runoff model for the NOAA Office of Water Prediction

The 90-watershed fit selected pass 14. This was the third saved export.
Keep `epochs: 3` in `config.yml` so the OWP reader opens `model_epoch003.pt`.
The model produces local runoff for each divide. Channel routing is separate.

## Run the example

Use an environment with the [NOAA-OWP LSTM](https://github.com/NOAA-OWP/lstm/tree/9d21f2c2a5c93dae8a33796ed9bf63b790762e3c)
Python package and its dependencies. From this directory, run

```sh
python check_bmi.py
```

For a source checkout, put the repository root containing the `lstm` package
on `PYTHONPATH`. The check uses Python, bmipy, NumPy, pandas, PyYAML and PyTorch.
It runs on CPU with the official `lstm.bmi_lstm.bmi_LSTM` class.
The reference check used Python 3.10.20, PyTorch 2.11.0 and OWP revision
`9d21f2c2a5c93dae8a33796ed9bf63b790762e3c`.

The script runs three separate configurations. Expect one passing line for each.

| Configuration | Source | Hours |
|---|---|---:|
| `example_bmi.yml` | Synthetic lowland sequence in `transfer_check.csv` | 336 |
| `example_bmi_high.yml` | Synthetic highland sequence in `transfer_check.csv` | 336 |
| `example_hoh.yml` | Hoh River divide `cat-3050097` in `hoh_hourly.csv.gz` | 50,400 |

The Hoh example contains the actual hourly catchment inputs from 1 September 2018 through 31 May 2024 UTC. Its precipitation and temperature are already aligned. The expected outputs are the selected LSTM's local runoff and lateral flow for this one catchment. The stream gauge on page 3 of the report measures the routed response of 85 catchments.

Each instance starts from zero state. The check compares each BMI depth converted to mm and lateral flow in m³/s with `local_runoff_mm_h` and `lateral_m3_s`. The absolute tolerance is 0.00001 in each unit. The script compares implementations. Independent evaluation of the distributed predictions requires routing the catchment outputs to observed outlets.

To check the files before editing any paths, run `sha256sum -c SHA256SUMS` in the model directory.

## Hydrofabric source

Training and evaluation used the **NextGen CONUS hydrofabric v2.2**. The national GeoPackage supplied 6,233 training catchments and 951 held-out catchments. The source stores hydrolocations as coordinate fields `hl_x` and `hl_y`.

| Source property | Value |
|---|---|
| National GeoPackage | `conus_nextgen.gpkg` |
| Size | 4,596,146,176 bytes |
| Last change recorded for `divide-attributes` | 2024-10-02 21:43:31.277 UTC |
| SHA-256 | `4d889da6fa22c7add9c14e952de83b6d986673c9b476a5df8f94ef0c2cdc2ef0` |

To verify a copy, run `sha256sum conus_nextgen.gpkg` on the national file before subsetting. The 110 watershed subsets matched the source records for divides, divide attributes, flowpaths, flowpath attributes and nexuses.

## Configure a divide

1. Keep `model_epoch003.pt`, `config.yml` and `train_data/train_data_scaler.yml`
   together in this layout. For another working directory, set `run_dir` in
   `config.yml` to the absolute model directory visible to the host process.
2. Copy `example_bmi.yml` for each divide. Set `basin_id`, `area_sqkm`,
   `elev_mean` and `slope_mean` to the local divide values. Set `train_cfg_file`
   to a one-element list containing the host path to `config.yml`.
3. Initialize a separate BMI instance per divide. Supply the inputs below in
   physical units. The BMI applies the saved scalers. Advance chronologically
   in 3,600-second steps, retaining hidden and cell states between updates.
   The experiment used September 2018 for initialization before scoring.

| Field | Unit | Source and timing |
|---|---|---|
| `APCP_surface` | mm/h | NOAA AORC v1.1 area-weighted precipitation for the hour beginning at the UTC timestamp. Use the accumulation ending one hour later. |
| `TMP_2maboveground` | K | AORC v1.1 area-weighted 2 m air temperature at the start of that hour. |
| `elev_mean` | m | Hydrofabric v2.2 divide attributes, `mean.elevation / 100`. |
| `slope_mean` | m/km | NGIAB conversion for this v2.2 product, `10 * tan(mean.slope * pi / 180)`. |
| `area_sqkm` | km² | Local divide area for conversion to lateral flow. The LSTM uses the four fields above. |

The conversion formulas apply to the raw fields of the study hydrofabric.
Values already in the listed units go directly into the configuration.
The official BMI advertises eight weather fields to NextGen. This checkpoint
uses precipitation and temperature. A host requesting every advertised field
also needs pressure, specific humidity, longwave and shortwave radiation,
and both horizontal wind components.

The BMI reports `land_surface_water__runoff_depth` in meters for the hour and
`land_surface_water__runoff_volume_flux` in m³/s. Both represent the same
local runoff. Route this contribution once. In hourly units, lateral flow in
m³/s is runoff in mm/h multiplied by `area_sqkm` and divided by 3.6.
