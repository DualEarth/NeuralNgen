# Four-input checks for the distributed OWP model

December 25, 2026, starting at 20:11 UTC. The source revision is 0e8542192c806694af7ac0680e4cdf58ccb049c8. The checks use the 41 fitting gauges in the train section of /data/ngen/owp_snow/manifest.json. The comparison of forcings and observations uses January 2009 through September 2011. No new training or holdout scoring was performed for this review.

## Both readers agree on weather and measured flow

All 986,952 fitting gauge-hours had the same precipitation and temperature in the distributed and basin-average readers. The 913,496 paired discharge values agreed after conversion to m³/s. Both readers use the original hourly CAMELS labels. Missing and negative flow observations are masked. Each distributed network shares one weather series across its divides, with a separate recurrent state for each divide.

| Quantity | Input or transformation |
| --- | --- |
| Precipitation | APCP_surface from aorc_hourly_1980_2024 in mm/h |
| Temperature | TMP_2maboveground in K |
| Elevation | v2.2 mean.elevation multiplied by 0.01, in metres |
| Slope | 10 × tan(mean.slope in radians), converting the v2.2 angle stored in degrees to m/km |
| Measured discharge | USGS QObs in mm/h × NLDAS header area in m² / 3,600,000 |
| Gauge runoff depth | Measured m³/s × 3.6 / complete upstream NextGen area in km² |
| Local lateral flow | Local runoff in mm/h × individual divide area in km² / 3.6 |

The verification reordered the attribute table by exact divide ID for all 2,348 divides. The two terrain transformations reproduced the local NGIAB v2.2 implementation at revision 684e173f88b5478ad7b0a16d432227896919e801. The slope transformation is specific to this source. A slope already given in m/km needs no additional conversion.

The NLDAS header area divided by the NextGen upstream area is the multiplier from CAMELS depth to the distributed gauge depth. Its median absolute deviation from unity was 0.61%. The range was 0.8274 at 09492400 to 1.1244 at 09512280. For a matched control, use identical gauge depths in both models. These area factors are too small to explain the median 68.7% fitting volume deficit at epoch 3.

## Independent measurements support the discharge clock

The local USGS instantaneous-value files for 2010 contain discharge in ft³/s. I converted each timestamp to UTC using its recorded standard or daylight zone code, discarded missing and negative values, multiplied by 0.028316846592, and averaged available readings within each UTC hour. The union of paired observations across the 41 gauges contained 330,969 hours. The maximum absolute difference from the recovered CAMELS discharge was 1.14 × 10⁻¹³ m³/s. The minimum mean absolute error over lags of −2 to +2 hours occurred at zero lag at all gauges.

The two local AORC archives contain materially different values. Over January 2010 through September 2011, precipitation totals from aorc_hourly_2010_2024 relative to aorc_hourly_1980_2024 ranged from −27.9% at 11151300 to +27.1% at 09510200. For the earlier archive, all 41 station files ended at December 31, 2023 at 23:00 UTC despite the directory name. Both historical fits used the earlier archive.

For a secondary clock check I compared hourly Pearson correlations for precipitation and temperature at shifts of −3 through +3 hours. Zero lag maximized rainfall correlation between AORC archives at 40 of 41 stations and between the selected AORC archive and NLDAS at 36 of the 37 stations with NLDAS records. The temperature maximum was at zero lag at all available stations. The comparison supports using a common clock across the two fits. It cannot establish the start or end convention for the precipitation accumulation. Keep the archive fixed for paired experiments.

## The historical normalizers and OWP deployment agree

Reconstructing the original training moments reproduced all ten scaler values exactly. The distributed design weights weather by divide-hour, static attributes by divide, and runoff depth by valid gauge-hour. Equal weighting of the 41 weather series would change the precipitation mean from 0.14012 to 0.13749 mm/h and the temperature mean from 288.497 to 286.909 K. Both weighted and unweighted moments were computed on the same fitting dates. Document the weighting when comparing basin-average and distributed models.

For direct deployment parity I loaded the historical epoch 3 bundle in both NeuralNgen and the local NOAA-OWP BMI at revision 9d21f2c2a5c93dae8a33796ed9bf63b790762e3c. I selected the lowest and highest elevation divides at 03455500, 02296500 and 01134500. Each window contained 168 hours around that gauge’s largest fitting precipitation. Both models started from zero state. I compared a batched forward pass against one BMI update per hour. The largest absolute differences across 1,008 divide-hours were 7.97 × 10⁻⁸ mm/h for runoff depth and 2.09 × 10⁻⁷ m³/s for lateral discharge. Hidden and cell states passed the same numerical comparison with absolute tolerance 2 × 10⁻⁶ and relative tolerance 10⁻⁵.

## Strict row checks and interval filtering address different risks

The original generic CSV projection could silently reinterpret an extra field as plausible rainfall or discharge and drop the actual final field. An omitted trailing field could also look like a missing observation. The shared field reader now checks each logical row with a strict CSV reader before selecting columns. A quoted comma or newline in a metadata field remains valid, as does an explicit blank discharge. Column-count errors identify the source path and row.

The CAMELS reader accepted ISO hour labels separately but failed on mixed valid spellings within one block when pandas inferred one format. The clock parser now accepts the permitted spellings together after validating the syntax. Every CAMELS row is checked for width, calendar validity, chronological order and uniqueness. Only numerical cells inside the requested period are decoded. This permits unavailable values in unrelated years. Gaps in requested weather remain fatal, while missing observations retain their masks. Full-window and cropped selections agree across a leap day.

All 41 historical input fingerprints and all ten fitted scaler values still matched after the changes. The fingerprints cover the effective inputs through the end of validation. The real-data comparison also verified every pre-change diagnostic value other than elapsed time.

## Reader costs depend on the source format

Paired CPU timings used six repetitions per implementation after a warm-up, reversing execution order every other repetition. The benchmark pinned one process to logical CPU 2 on the GB10 and used one math-library thread. The original source came from the archived 0e85421 checkout. Before timing, the comparison checked clock and numerical equality, including masked values.

| Input | Original median | Revised median | Effect |
| --- | ---: | ---: | --- |
| Complete study 01134500, 42,360 requested hours from multi-decade CAMELS files | 1.677 s | 1.098 s | 34.5% shorter |
| Plain forcing CSV, 20 divides × 24,072 hours | 0.461 s | 0.658 s | 0.197 s added for structural checks and parsing |

The sum of the 41 sequential study load times fell from 34.90 to 23.98 seconds in two separate unpinned checks. Other local processes were active. These measurements describe loading and exclude all optimizer and hydraulic work. The generic CSV check costs an additional streaming scan. NetCDF forcing and broadcast CAMELS weather bypass this scan.

## Reproduction and test record

The documented run used Python 3.10 in the neuralhydrology environment, pandas 2.3.3, NumPy 2.2.5, PyTorch 2.11.0 and the existing local bmipy 2.0.1 package. The project tests run from the repository root with the test dependencies installed. OWP_LSTM_ROOT enables the optional upstream integration test.

~~~sh
export PYTHONPATH="$PWD/src" OWP_LSTM_ROOT="$HOME/lstm_owp" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -p no:cacheprovider tests/test_distributed_camels.py \
    tests/test_distributed_training.py tests/test_distributed_owp.py \
    tests/test_carmel_observations.py tests/test_prepare_owp_snow.py
ruff check src/neuralngen/distributed/{_inputs,camels}.py tests/test_distributed_{camels,training}.py
ruff format --check src/neuralngen/distributed/{_inputs,camels}.py tests/test_distributed_{camels,training}.py
~~~

- 20:11–20:16 UTC. Traced the local loaders, crosswalk, network, scaler order, OWP reference and transfer units. Recovered USGS flow and checked the 41 original fitting inputs.
- 20:17–20:20 UTC. Reproduced six distinct failing regression cases. Corrected CSV widths and mixed timestamps. Eleven focused checks passed, including duplicate headers. A generated set of 512 date, clock and offset combinations produced no acceptance or instant differences between the existing and vectorized parsers.
- 20:21–20:23 UTC. Verified upstream BMI agreement and the two archive versions. A broader suite passed 115 tests with one missing bmipy import. Added the existing bmipy package directory to PYTHONPATH for the subsequent test process. No environment changes were installed.
- 20:23–20:27 UTC. Tested block filtering and exact range filtering. Selected the faster exact range scan. Forty reader checks passed under strict warnings. The full five-file suite then passed all 146 tests in 104.03 seconds. Ruff formatting and lint checks passed. The local audit workspace at runs/owp_inputs holds the benchmark and comparison scripts, CSVs and outputs. The root run logs and trained weights remain unchanged.

The original [experiment](owp_snow.md), [input code](../src/neuralngen/distributed/camels.py), [clock and width checks](../src/neuralngen/distributed/_inputs.py), [CAMELS tests](../tests/test_distributed_camels.py) and [general input tests](../tests/test_distributed_training.py) provide the source contracts for future comparisons.

## Additional checks preserved compression and confirmed a dry interval

At 21:03–21:14 UTC a second review kept pandas compression inference for generic compressed CSV files and rejected embedded NUL characters in both readers. A NUL in a numeric field could otherwise silently truncate its value. Ten focused regressions passed. Direct probes covered Python 3.10.20 with pandas 2.3.3 and Python 3.13.12 with pandas 3.0.2. A second sequential comparison across the [41 original input cases](verification/iteration/loading.csv) took 34.56 s originally and 23.42 s with the changes. Input signatures agreed exactly. A 481,440-row generic CSV took 0.365 s with full width validation compared with 0.246 s previously. These timings depend on storage and cache state.

At 23:29–23:31 UTC the second probe period at Bayou Grand Cane near Stanley, Louisiana (08023080) showed a mean observed discharge of 0.00009387 m³/s. The preceding period averaged 1.46140 m³/s. The following independent checks preserved all reported hours in the results.

- Read `/data/CAMELS_US/hourly/usgs_streamflow/08023080-usgs-hourly.csv` for July 1 through December 29, 2010 UTC inclusive. Multiply QObs in mm/h by 187,693,872 m² and divide by 3,600,000. The resulting 4,368 hourly discharges agree with the pilot to 4.6 × 10⁻¹⁵ m³/s. This conversion uses the CAMELS drainage area. The distributed model converts depth and discharge using its own modeled upstream area.
- The hourly file reports 3,866 consecutive zeros beginning July 21 at 22:00 UTC. Of these, 1,719 carry a less-than qualifier and 15 carry an estimate flag. Treat them as reported low flows. The daily record at `/data/CAMELS_US/usgs_streamflow/12/08023080_streamflow_qc.txt` reports zero on 161 of the 182 local dates.
- Read field `63292_00060` from `/data/CAMELS_US/15min/usgs_15min_rdb_by_year/08023080_2010.rdb`. This gauge had 30-minute samples. Convert CDT and CST to UTC, average within each UTC hour and multiply by 0.028316846592 to obtain m³/s. The 4,367 available hourly means agree within 4.6 × 10⁻¹⁵ m³/s. November 7 at 06:00 UTC is absent from this source at the daylight saving time transition.

The reported seasonal volume totals about 1,476 m³. A simulation averaging 1.052 m³/s therefore yields a very large percentage error. The [station scores](verification/iteration/spatial.csv) retain the exact comparison. Absolute flow and the observed coverage help interpret this case.
