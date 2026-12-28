# The OWP BMI reproduced hourly runoff on all 2,888 source divides

28 December 2026, Central time

The [selected export](../../../docs/distributed.md#train-the-60-ngiab-watersheds) came from training pass 14, the third frozen evaluation. The model digest in `runs/ngiab_regional_v1/handoff.json` is `7990756585dfff530f5cbf0e441a5d5b0b4d5f3f202df774b2a86e770b32714f`. A temporary copy contained exactly `config.yml`, `model_epoch003.pt` and `train_data/train_data_scaler.yml`. In the copy we set `run_dir` to the destination directory and verified the same model digest.

## The same weather drives both implementations

The [verification script](verify.py) reads the ordered list of 60 training watersheds, checks the exported network identifiers and areas, then loads the first 336 hours of each case starting at 00:00 UTC on 1 September 2018. The source weather and terrain are sufficient for this check. The 20 reserve records remain outside it.

The reference is a single CPU call per watershed over all 336 hours using batched NeuralNgen inference. We initialized each recurrent state at zero. For each divide we then created one instance of the official OWP Basic Model Interface (BMI), supplied the same weather one hour at a time and retained both recurrent states between updates. Each call advanced 3,600 seconds.

We multiplied the BMI depth in meters by 1,000 and compared it with reference depth in millimeters for that hour. We compared BMI flow with reference depth times local area in km² divided by 3.6. Each table entry is the largest absolute difference across the named execution path. State comparisons use the 126 coordinates of the final hidden and cell vectors.

## Both NextGen formulations reproduced the local outputs

| Execution path | Divides | Divide hours | Largest depth difference (mm) | Largest flow difference (m³/s) |
|---|---:|---:|---:|---:|
| [Official OWP Python BMI](direct.csv) | 2,888 | 970,368 | 9.58 × 10⁻⁷ | 5.23 × 10⁻⁶ |
| [NextGen hosting the official OWP BMI](native.csv) | 15 | 5,040 | 7.82 × 10⁻⁸ | 2.28 × 10⁻⁷ |
| [NextGen hosting NeuralNgen](native.csv) | 15 | 5,040 | 7.45 × 10⁻⁸ | 1.67 × 10⁻⁷ |

The direct OWP run produced positive depths at 597,016 divide hours. The largest absolute differences in final hidden and cell coordinates were 1.67 × 10⁻⁶ and 6.87 × 10⁻⁵.

The embedded runs covered Steptoe Creek (10244950, four divides) and Jacob Fork (02143040, eleven divides). These represent a single reach outlet and a junction with five incoming reaches. Each embedded path used a copy of the actual v2.2 GeoPackage and explicitly labeled hourly CSV inputs. We checked time alignment and consistency between depth and lateral flow for every divide. The table counts each divide hour once per path.

The official OWP BMI advertises eight weather inputs. The selected model reads precipitation and temperature from these fields, followed by elevation and slope from its configuration. We tested the other six host fields with the following two sets of **synthetic constants**. They serve only to check the interface. All output depths and flows in the two official native runs were identical.

| Ancillary host field | `owp_a` | `owp_b` | Unit |
|---|---:|---:|---|
| `DLWRF_surface` | 200 | 400 | W/m² |
| `PRES_surface` | 80000 | 100000 | Pa |
| `SPFH_2maboveground` | 0.005 | 0.015 | kg/kg |
| `DSWRF_surface` | 0 | 500 | W/m² |
| `UGRD_10maboveground` | −3 | 5 | m/s |
| `VGRD_10maboveground` | 3 | −5 | m/s |

## The receiving host resolves the three model files

The [NGIAB preprocessing code](https://github.com/CIROH-UA/NGIAB_data_preprocess/blob/684e173f88b5478ad7b0a16d432227896919e801/modules/data_processing/create_configs.py) converts hydrofabric elevation to meters and slope to m/km. Its [catchment template](https://github.com/CIROH-UA/NGIAB_data_preprocess/blob/684e173f88b5478ad7b0a16d432227896919e801/modules/data_sources/config/catchment/lstm.yml) lists six default models. For this export, replace the list in each generated catchment YAML with one path to the copied `config.yml` as seen by the host. Set the copied `run_dir` to the absolute directory containing the model file and the `train_data` directory. Use the local divide area for `area_sqkm`.

The [OWP Python BMI](https://github.com/NOAA-OWP/lstm/blob/9d21f2c2a5c93dae8a33796ed9bf63b790762e3c/lstm/bmi_lstm.py) reads the ordered features, standardized values and weights. The [NextGen Python formulation](https://github.com/NOAA-OWP/ngen/blob/8ccd19bf26c7bfa12e8bae7d2b4996d5b2c3fa94/src/realizations/catchment/Bmi_Module_Formulation.cpp) requests each advertised input before advancing the model. The official class is `lstm.bmi_lstm.bmi_LSTM`. The [NeuralNgen BMI](../../../src/neuralngen/distributed/bmi.py) is `neuralngen.distributed.bmi.CatchmentBMI` and takes two weather inputs. The exported model and scaling constants are identical for the two paths.

| Exchange | BMI identifier | Unit or interpretation |
|---|---|---|
| `APCP_surface` | `atmosphere_water__liquid_equivalent_precipitation_rate` | mm/h for the UTC interval beginning at the supplied timestamp |
| `TMP_2maboveground` | `land_surface_air__temperature` | K at the beginning of that interval |
| Main output | `land_surface_water__runoff_depth` | m during the hour |
| Local flux | `land_surface_water__runoff_volume_flux` | m³/s averaged over the hour |

[NextGen's area calculation](https://github.com/NOAA-OWP/ngen/blob/8ccd19bf26c7bfa12e8bae7d2b4996d5b2c3fa94/src/core/catchment/HY_CatchmentArea.cpp) takes the main output as a depth in meters. It converts this depth to volume using local area and then to flow using elapsed seconds. The BMI flux supplies the same local contribution. Pass it to the channel calculation once.

## The archive supports an offline replay

The reference used Python 3.10.20 and the embedded host used Python 3.13.12. Both used PyTorch 2.11.0 on CPU. The Python-enabled NextGen 0.3.0 executable was built with SQLite and UDUNITS. Its source and include trees match the local NextGen revision cited above. Both interpreters require the OWP checkout, PyYAML, bmipy and the NeuralNgen dependencies. The following workstation command compares fresh results with both archived CSVs.

```sh
cd ~/NeuralNgen
export HOST_TMP=/tmp/neuralngen-host-paWJFjUE
export NGEN_EXE="$HOST_TMP/run-nextgen" NGEN_PYTHONHOME="$HOME/miniconda3"
export UDUNITS2_XML_PATH="$HOST_TMP/units/usr/share/xml/udunits/udunits2.xml"
export OWP_LSTM_ROOT="$HOME/lstm_owp"
export PYTHONPATH="$PWD/src:/tmp/coastal-bmi-CKYUv4Qq:$OWP_LSTM_ROOT"
export PYTHONPATH="$PYTHONPATH:$HOME/miniconda3/pkgs/pyyaml-6.0.3-py310hbd8301c_0/lib/python3.10/site-packages"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
"$HOME/miniconda3/envs/neuralhydrology/bin/python" development_logs_and_review/verification/ngiab_handoff/verify.py
```

The paths under `/tmp` identify the local test installation. On a second host, supply the executable, Python modules and unit database from that installation and use absolute import paths. The embedded interpreter here loaded the pure Python implementation of PyYAML 6.0.3. To write separate comparison tables, add `--output` followed by a new directory name. This mode accommodates numerical differences across software and hardware builds.

## The comparison ends at lateral inflow

These tests measure local implementation agreement during initialization. They use the CSV forcing provider and the standalone NextGen executable. Operational deployment still requires a check of the NGIAB container, its NetCDF forcing clock, the target routing configuration, coupled restart and routed discharge. Hydrological accuracy at individual divides requires independent runoff measurements.
