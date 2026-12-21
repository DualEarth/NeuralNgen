# Carmel River fine-tuning trial

December 21, 2026. The local worktree is based on NeuralNgen `ff0a9b1` with the distributed implementation and current changes. The local NGIAB_data_preprocess clone is at `684e173`. The trial inputs are in `/data/ngen/carmel/`. Model outputs remain in `runs/carmel/`. The regional parent is `runs/overnight_water_years/regional13/epoch-009/config.yml`. The large generated files stay out of Git.

[Fine-tuning review](#quality-review-of-the-selected-model) · [Illustrated report](verification/carmel/carmel-quality.pdf) · [Carmel-only training from scratch](#carmel-only-training-from-scratch)

## Data location

The workstation uses [the NextGen data directory](../docs/distributed.md#workstation-data-directory). The active case is `/data/ngen/carmel/inputs/case.json`. Both preparation scripts default to `/data/ngen/carmel`. The full case, observations and raw download caches move together. Keep the fitting environment, checkpoints and validation and test predictions under `runs/carmel`.

On December 21, 2026, moved the Carmel inputs, the earlier exploratory period, storm replay data and the national hydrofabric into `/data/ngen` on the same filesystem. Kept links at their former locations. Compared 1,918 file paths before and after the move. All 1,910 distinct files retained their inode, byte length and SHA-256 digest, including eight shared USGS files with hard links. The national GeoPackage digest was `4d889da6fa22c7add9c14e952de83b6d986673c9b476a5df8f94ef0c2cdc2ef0`. Confirmed identical Carmel case signatures through both paths and verified both selected models against their original training metadata. A temporary offline rebuild from the relocated caches reproduced the observation CSV byte for byte, every forcing and attribute value, and the study signature. Generated the five-page report using separate data and run directories. All regenerated diagnostic tables matched the originals. The 48 focused observation, forcing and CAMELS tests passed.

## Rebuild from the project root

Use the Python 3.10 neuralhydrology environment with PyTorch, CUDA and the optional distributed dependencies. The preprocessing packages live in an isolated virtual environment that inherits this Python. The default training environment and the two source repositories are unchanged. Use a fresh directory for new inputs. The existing pilot already has a complete preparation environment in `runs/carmel/prep-env`.

```sh
ROOT=/data/ngen/carmel-rebuild
python -m venv --system-site-packages runs/carmel-rebuild/prep-env
PREP=runs/carmel-rebuild/prep-env/bin/python
"$PREP" -m pip install -r scripts/requirements-carmel.txt
export PYTHONPATH="$PWD/src:$HOME/NGIAB_data_preprocess/modules"
"$PREP" scripts/carmel_observations.py "$ROOT"
"$PREP" scripts/prepare_carmel.py /data/ngen/hydrofabric/conus_nextgen.gpkg "$ROOT"
"$PREP" -m pytest -q tests/test_carmel_forcings.py tests/test_carmel_observations.py
```

The USGS adapter creates `observations.csv` and `observations.json`. The latter lists station IDs, raw service queries, acquisition times, checksums, counts and exclusions. The weather adapter stages `inputs/carmel.gpkg`, `inputs/aorc_hour_ending.nc`, `inputs/forcings.nc` and `inputs/case.json` together. The case resolves the observations one level above it. Raw archives are in `raw_usgs` and `aorc`. The Zarr cache contains only selected objects. Never treat it as a complete national dataset. See the [training and comparison commands](../docs/distributed.md#fine-tune-on-one-watershed-with-nested-gauges).

## One river, two observation points

Selected water leaving each station's full upstream network before examining fit quality. The [Robles Del Rio station](https://waterdata.usgs.gov/monitoring-location/USGS-11143200/) and [near Carmel station](https://waterdata.usgs.gov/monitoring-location/USGS-11143250/) report 193 and 247 square miles respectively.

| USGS | Observation location | Contributing divides | Model area km² | USGS area km² |
|---|---|---:|---:|---:|
| 11143200 | nex-3326496 | 61 | 502.692 | 499.868 |
| 11143250 | wb-3326500 | 75 | 640.227 | 639.727 |

- The upper station is represented by the sum of three faces. Both tributaries meet the main stem above the station location. The gauge is roughly 990 m above the snapped nexus along the channel.
- The lower hydrofabric crosswalk names wb-3326505, which drains only 2.09 km². Its tributary joins the main stem roughly 1,145 m downstream of the projected gauge point. Use the end of the main stem wb-3326500 immediately before this junction. The subset excludes the tributary and consequently its original station record. The explicit override lives in `scripts/carmel_observations.py`. Both locations approximate the actual gauge position. The lower reach uses a free-outfall boundary.
- A single graph contains 14 additional divides below the upper gauge. Running two independent upstream basins here would duplicate 61 divides. The distributed solver uses 811 finite-volume cells with compound sections and a 500 m maximum target spacing.
- NGIAB's template includes an optional geometry column missing from the source hydrolocations table. Used NGIAB's table subset routines for the fabric, preserved the original hydrolocation columns with null geometry, and created the template's empty spatial index for those rows. The selected network compares equal to the national source. SQLite integrity and foreign key checks pass. No writes to the national fabric.
- The fabric represents no lake within the closure. [Monterey Peninsula Water Management District](https://www.mpwmd.net/wp-content/uploads/July-21-2025-Special-and-Regular-BoD-Mtg.pdf#page=25) describes managed Los Padres Reservoir releases and diversions. These operations, channel infiltration and withdrawals are absent from this experiment. Downstream zero flows are genuine observations. With a nonnegative lateral source and conservative channel routing, sustained downstream drying despite upstream inflow poses a structural limitation.

## Weather and observations

Used the [NOAA AORC v1.1 archive](https://registry.opendata.aws/noaa-nws-aorc/) referenced by NGIAB. Retrieved only the annual metadata, coordinates and intersecting precipitation and 2 m temperature chunks. Reversed latitude to north-first order. NGIAB's `get_cell_weights` and `weighted_sum_of_cells` apply exact fractional pixel coverage for each divide. Calculated the terrain fields using `NGIAB_V22`. Across the target, mean elevation runs from 78.65 to 1,150.96 m and mean slope from 45.01 to 559.95 m/km. Of the 75 divides, 38 exceed a parent training range. No clipping.

The first attempted window had no AORC data in the study area on June 18, 2024 UTC and additional precipitation gaps in 2025. Moved the whole study period earlier before training. Retained the exploratory files under `trial_2022_2025` and the shared raw caches. The final inputs contain 50,401 source timestamps and 50,400 complete UTC intervals. For the interval starting at t, pair precipitation at t+1h with temperature at t per the [NOAA timing convention](https://hydrology.nws.noaa.gov/pub/AORC/V1.1/Documents/AORC-Version1.1-SourcesMethodsandVerifications.pdf#page=10). The case uses the already aligned file. Do not shift it again.

Checked 1,836 positive polygon intersections over 1,031 distinct AORC cells with a separate Shapely implementation. The maximum absolute difference in normalized cell weights was 9.30 × 10⁻⁹. Independently decoded 704 source weather chunks and reproduced the values within 6.3 × 10⁻⁸ mm or K. The difference from projecting grid corners into EPSG:5070 to compute areas was at most 0.00170 mm or 0.00131 K. No shared basin forcing, temporal interpolation or filled rainfall.

| Period | Min divide precipitation mm | Area-weighted mean mm | Max divide precipitation mm |
|---|---:|---:|---:|
| WY2019 | 696.68 | 1,227.60 | 1,902.55 |
| WY2020 | 475.43 | 714.54 | 1,097.03 |
| WY2021 | 229.32 | 451.93 | 847.83 |
| WY2022 | 384.05 | 665.18 | 1,583.98 |
| WY2023 | 807.85 | 1,425.82 | 3,089.95 |
| October 2023 through May 2024 | 626.75 | 1,080.55 | 2,607.21 |

Used the [USGS continuous data service](https://api.waterdata.usgs.gov/ogcapi/v1/collections/continuous) for discharge parameter 00060. An hourly value requires four approved, unqualified 15-minute readings at minutes 00, 15, 30 and 45. Mean flow in ft³/s is multiplied by 0.3048³. Excluded off-grid samples and left gaps blank. The longest missing stretches were 8 hours upstream and 116 hours downstream. Only available measurements enter the loss.

| UTC interval | Role | Hours | Valid upper | Valid lower |
|---|---|---:|---:|---:|
| September 2018 | Spin-up | 720 | — | — |
| October 2018 through September 2022 | Fit | 35,064 | 34,932 | 34,033 |
| October 2022 through September 2023 | Validation | 8,760 | 8,658 | 8,662 |
| October 2023 through May 2024 | Test | 5,856 | 5,776 | 5,280 |

## Model and controls

The parent used 13 regional basins. Its recorded cutoff is October 1, 2004 UTC. Epoch 0 replays the parent with its exact hidden size, tensors and scalers. Fine-tuning starts a fresh Adam optimizer, preserves all four scaler buffers, trains all parameters and derives the two gauge loss scales from the local training period. Used the original residual-only objective with training scales of 6.859 m³/s upstream and 6.358 m³/s downstream. Validation and test spin up using preceding meteorology without assimilating observed flows.

Specified three adaptation epochs with seed 101, chronological windows of at most 168 hours, recurrent and channel state carry, gradient clipping at 1 and learning rates 0.0001, 0.0001 and 0.00008. Both training components passed the CUDA preflight on the GB10. Validation uses the deployment CPU LSTM with the CUDA router. The original model remains an eligible winner. Selection minimizes mean normalized validation MSE across gauges. No test metric affects this decision.

Rebuilding from the raw caches in the separate preparation environment reproduced the entire aligned weather tensor, every observation CSV byte, the network, gauge assignments and all static inputs. The case signature is `2cbb6586a9aa39cc8c7398866f035bd61f8d1773e39c1b8c203c5c97c386bbd2`. The parent tensor and scaler digest matches epoch 0, `60ae0211857f8500ddbe62b281a105c5686f3944870228608cbcae97eff7aa02`. During review, corrected the unchanged baseline's export to preserve the parent terrain ranges. Republished its metadata from the initial checkpoint and verified all prediction, scaler and weight files were unchanged.

## Pilot results

The original weights overpredicted annual validation volume by 143% upstream and 197% downstream. Epoch 1 cut the normalized validation loss by 35.49%. Subsequent training loss declined while validation loss increased. The checkpoint at the end of the run tracks epoch 3 and the selected export points to epoch 1.

| Epoch | Training loss | Validation loss | NSE at Robles Del Rio | NSE near Carmel | Elapsed seconds |
|---|---:|---:|---:|---:|---:|
| 0, regional | — | 7.724 | 0.148 | −0.540 | 339 |
| 1, selected | 1.000 | 4.983 | 0.181 | 0.254 | 366 |
| 2 | 0.723 | 5.142 | 0.149 | 0.236 | 346 |
| 3 | 0.620 | 5.503 | 0.111 | 0.162 | 352 |

All three passes completed 209 updates each, with 80, 77 and 69 gradients clipped respectively. Only the third epoch had zero-gradient updates (10) and windows with zero runoff from every divide (6). The selected epoch had neither. The largest absolute hourly channel balance error during fitting was 6.58 × 10⁻⁹ m³. This measures numerical conservation of the supplied local runoff. It cannot establish the accuracy of the predicted runoff.

### Frozen evaluation

Evaluated both the regional and selected bundles after selection using the `test` command with `--device cuda`. The replay covers October 1, 2023 through May 31, 2024 UTC and excludes the subsequent dry season. Used all available observed hours separately at each site. The two models saw identical clocks, meteorology and observation masks. [Paired scores](verification/carmel_scores.csv) include the validation and test periods. Recomputed NSE, RMSE, volume bias and counts directly from the hourly predictions and original observations.

| Gauge | Regional NSE | Selected NSE | Regional RMSE m³/s | Selected RMSE m³/s | Selected volume bias |
|---|---:|---:|---:|---:|---:|
| Robles Del Rio | −3.458 | 0.205 | 16.89 | 7.13 | −80.27% |
| Near Carmel | −5.449 | 0.385 | 21.96 | 6.78 | −74.44% |

The selected model averaged 1.03 m³/s upstream and 1.26 m³/s downstream where observations averaged 5.24 and 4.93 m³/s respectively. The peak discharges on paired hours were only 46.8 and 56.2 m³/s, compared with observed peaks of 99.4 and 113.1 m³/s. The deficit already exists at the upper gauge. Modifying transmission loss below Robles Del Rio alone cannot resolve that problem.

The selected config is `runs/carmel/fit/epoch-001/config.yml`. Its model and scalers match the best tensors inside `latest.pt`. All four scaler buffers equal the parent's and 66,258 of 66,655 parameter values changed. The selected digest is `00094ec2db50543ffde37993c5c65d41ec70895ce7704a104adbf5ef60280b6a`. Hourly pairs and divide totals are under `runs/carmel/fit/test-parent/` and `runs/carmel/fit/test-selected/`. Keep the parent and the complete selected bundle for reproducibility.

### Deployment and review

- For a separate cold-start interoperability check, ran January 26 through February 1, 2021 UTC using the selected export at all 75 divides. This storm is in the fitting period. It tests deployment, with no gauge scoring. Ran the unmodified NOAA OWP BMI (`9d21f2c`) one divide at a time for 12,600 divide-hours. Compared to the spatially batched NeuralNgen implementation, maximum differences were 2.03 × 10⁻⁷ mm/h for runoff and 1.01 × 10⁻⁶ m³/s for local discharge.
- Executed the native NextGen build with the NeuralNgen BMI adapter and the NGIAB subset. Replayed the exported local runoff through the external channel solver. Maximum differences from direct prediction were 1.98 × 10⁻⁷ mm/h for runoff, 1.90 × 10⁻⁶ m³/s for reach discharge and 1.24 × 10⁻⁶ m³/s for the outlet. The cold-start realization and direct and routed CSVs are in `runs/carmel/native/`.
- The complete suite passed 380 tests in 138.56 seconds with warnings as errors, including NGIAB, native NextGen, OWP BMI, CPU and CUDA checks. Covered missing or changed selection provenance, validation cutoff, interrupted baseline, arbitrary parent relocation, preserved scaler buffers, exact resume, missing observations, time zones, fractional coverages, flipped raster rows and incomplete source data.

Use epoch 1 as a research benchmark. The next training experiment should prioritize recovering runoff volume on wet years at Robles Del Rio. Compare against the same architecture trained locally from scratch, using a fresh chronological holdout for any revised recipe. Examine the dry-window gradients and static-input extrapolation before adding loss components. Compare upstream and downstream behavior again before introducing any representation of managed flows or channel losses.

## Quality review of the selected model

[Five-page evaluation report](verification/carmel/carmel-quality.pdf) · [Hourly hydrographs](verification/carmel/01-hydrographs.png) · [Flood peaks](verification/carmel/02-february-flood.png) · [Flow duration and monthly volumes](verification/carmel/03-flow-duration.png) · [Maps of all 75 divides](verification/carmel/04-runoff-maps.png)

**Recommendation.** Retain the selected weights for comparison. Sustained runoff and flood timing need improvement before operational use. These results cover eight months from a single held-out year. They cannot establish summer performance or spatial transfer beyond Carmel.

Ran [the analysis script](../analysis/carmel_quality.py) on the frozen hourly files with no new training or changes to the weights. Reproduce it from the repository root with `runs/carmel/prep-env/bin/python analysis/carmel_quality.py`. It requires pandas, NumPy, Matplotlib and GeoPandas with a GeoPackage reader. It checks both prediction files against the observation archive and matches the original score files by gauge. All calendar groupings are UTC.

### What the improvements mean

| Hourly diagnostic | Robles Del Rio | Near Carmel |
|---|---:|---:|
| Fine-tuned / monthly baseline NSE | 0.205 / 0.202 | 0.385 / 0.080 |
| Fine-tuned / monthly baseline MAE (m³/s) | 4.32 / 3.26 | 3.96 / 3.65 |
| Fine-tuned correlation | 0.818 | 0.829 |
| Fine-tuned / observed median (m³/s) | 0.30 / 2.51 | 0.30 / 1.94 |
| Fraction of paired hours underestimated | 96.1% | 89.6% |
| March–May volume bias | −90.4% | −89.2% |

The [baseline](verification/carmel/scores.csv) uses the station's mean flow for each calendar month over the four fitting years. Only observations from October 2018 through September 2022 entered those estimates. The LSTM beat the monthly baseline on squared error at both gauges, with little advantage upstream. The baseline had a smaller mean absolute error at both. Over March–May, the LSTM underpredicted every one of the 2,186 valid upstream hours and 1,792 valid downstream hours. The [monthly volumes](verification/carmel/monthly.csv) exclude gaps from both sides of the comparison. The KGE column uses one minus the Euclidean distance of correlation, standard deviation ratio and mean ratio from (1, 1, 1).

### Sensitivity to the largest event

February 3–7 contains 120 complete hours at each station. Those hours contribute 57.9% and 66.8% of the sums of squared deviations around the respective test means. The [peak comparison](verification/carmel/peaks.csv) uses the separate unique maximum of each series in this window. The selected weights underestimated peak magnitude by 52.9% and 50.3% and peaked 11 and 9 hours early. The original regional model overestimated those peaks by 18.1% and 31.2% and peaked 9 and 2 hours early. Fine-tuning improved the overall fit but made both peak magnitude and peak timing worse on this particular flood.

The [sensitivity check](verification/carmel/sensitivity.csv) was chosen after seeing the event. It recalculates NSE using the mean of the remaining observations. Excluding February 3–7 reduces NSE to −0.318 and −0.260. Excluding three, seven or nine days centered on February 5 also gives negative NSE at both stations. The full-period scores remain the primary evaluation.

### Where to investigate first

The [runoff accounting](verification/carmel/runoff.csv) uses all 5,856 model hours. Over the 61 upstream divides, regional runoff was 421.13 million m³ and fine-tuned runoff was 21.64 million m³ under the same weather. The fine-tuned router exported 21.65 million m³ at the upper gauge. The small difference is consistent with changes in channel storage. Even the 5,776 available upstream USGS hours alone account for 108.91 million m³, so routing the existing lateral inputs differently cannot recover the missing volume.

Comparing stations requires the same timestamps. Across the 5,208 hours with both gauges available, observed volume increased from 88.02 to 93.12 million m³ downstream, and modeled volume increased from 19.11 to 23.84 million m³. The deficits are similar at both stations. Travel time, channel storage and missing intervals limit the interpretation of the difference as incremental runoff.

For the next experiment, compare the present warm start with a locally initialized model trained from scratch under the same residual loss and splits. Track the total generated depth above Robles Del Rio at each validation epoch and examine how quickly runoff falls after rainfall stops. Evaluate on fresh years before changing the deployment recipe. The current comparison locates the deficit in the simulated water supply but does not distinguish errors in forcing, runoff generation, storage or unrepresented management.

## Carmel-only training from scratch

Started December 21, 2026 with one connected Carmel study. The previous pilot and its test results remain under `runs/carmel/fit`. The new job uses `runs/carmel/scratch` and logs to `runs/carmel/scratch.log`. To reproduce from the repository root, use a fresh output directory and the neuralhydrology environment.

```sh
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u -m neuralngen.distributed train /data/ngen/carmel/inputs/case.json \
    runs/carmel/scratch --device cuda --epochs 9
```

The trainer initialized one shared OWP LSTM for the 75 divides. CUDA preflight succeeded for training and the 811-cell channel network. The case signature matched the fine-tuning experiment, including the train and validation arrays. The scratch fingerprint equals the case signature. Independently rebuilt the model from seed 101 on CPU and matched all ten tensors in the initial checkpoint exactly. Adam's state was empty. The starting model digest was `80a5a83a184504ca77de8e4dcf36cd182187f7b698140812c120675e2dda74f7`.

The new normalization uses Carmel training data. Across the 75 divides the mean terrain slope was 273.07 m/km with standard deviation 110.01 m/km. The regional transform had a mean of 48.42 m/km and standard deviation of 46.60 m/km. The local target mean and standard deviation were 0.01208 and 0.03930 mm/h, compared with 0.06503 and 0.17210 mm/h under the regional transform.

The objective averages two normalized mean squared routed discharge errors. Each gauge has a weight of one half over the full record. The upstream error compares the sum of three incoming faces with Robles Del Rio. The lower error compares total main-stem discharge with near Carmel. The model routes the upper catchments once. Both observations constrain upstream runoff, so the two errors are correlated. Each gauge uses its own valid hours and the same training scale as in the pilot. The model uses only the discharge residuals.

All 209 chronological windows contained measurements from each gauge. There were 33,903 hours with both measurements, 1,029 with only the upper, 130 with only the lower and two with neither. A numerical check over these windows set one gauge's residual to its training scale and the other's to zero, then reversed the roles. In each case the sum of the window contributions was 0.5 to floating-point precision. Only valid readings of the perturbed gauge produced nonzero derivatives with respect to predicted discharge.

Used the standard nine-epoch schedule, with learning rates 0.001 for epochs 1–2, 0.0008 for 3–4 and 0.0005 for 5–9. The LSTM and channel states carry across windows within a pass. The previous fine-tuning trial ran three epochs at a tenth of the corresponding learning rates. This comparison changes initialization, normalization and training schedule together.

`history.csv` tracks optimizer updates and joint validation loss. `validation_history.csv` reports each gauge's NSE, volume bias and normalized MSE. `best.json` selects the minimum average normalized MSE on water year 2023. An improvement in this average can coexist with deterioration at one gauge. The October 2023–May 2024 test data were already examined for the first pilot and are excluded from optimization and selection.

### Scratch run results

The GB10 finished nine passes and 1,881 optimizer steps in about 51 minutes. Epoch 8 had the smallest normalized MSE at each gauge and hence also the smallest combined validation loss, 6.552. Epoch 9 had the lowest training loss, but both validation errors increased. All 66,655 trainable parameter values changed from initialization. Reloaded the selected OWP export, verified all tensors against the checkpoint, and confirmed identical normalization to the fresh Carmel model. Its digest was `84d827390a0cb453db285d3c3107b813fa7428d4ea838844f000826b87047477`.

[Full training history](verification/carmel/scratch_history.csv) · [Per-gauge validation](verification/carmel/scratch_validation_history.csv) · [Paired comparison](verification/carmel/scratch_comparison.csv)

| Epoch | Joint validation loss | Robles Del Rio NSE | Near Carmel NSE | Zero-gradient steps |
|---|---:|---:|---:|---:|
| 1 | 7.673 | −0.198 | −0.206 | 7 |
| 2 | 7.620 | −0.193 | −0.195 | 0 |
| 3 | 7.408 | −0.161 | −0.161 | 10 |
| 4 | 7.499 | −0.175 | −0.175 | 23 |
| 5 | 7.243 | −0.135 | −0.135 | 4 |
| 6 | 7.447 | −0.164 | −0.170 | 10 |
| 7 | 6.795 | −0.070 | −0.060 | 6 |
| 8, selected | 6.552 | −0.036 | −0.018 | 6 |
| 9 | 7.038 | −0.107 | −0.099 | 7 |

During water year 2023, Robles Del Rio averaged 8.15 m³/s and near Carmel averaged 8.06 m³/s, respectively 3.82 and 5.15 times their training means. Epoch 8 underestimated total discharge on matched hours by 88.95% and 87.53%. The final 12 weeks of every chronological pass had very low targets, averaging 0.072 m³/s upstream and zero downstream on available hours. This timing suggests testing sensitivity to dry periods at the end of training.

Replayed the raw LSTM output on CPU through the end of validation and checked the sum of nonnegative predictions for each divide against the exported totals. The share of negative divide-hour outputs before clipping fell from 91.53% at epoch 1 to 66.40% at epoch 8. The selected model still yielded zero local runoff across the entire basin in 2,433 of 8,760 validation hours. Average runoff depth increased from 5.16 to 49.21 mm over 1,425.82 mm of precipitation. The fine-tuned model yielded 80.13 mm and had 800 hours of zero runoff basin-wide. These are diagnostics of the deficit before routing. Dry hours alone cannot establish the cause.

Frozen scratch export at `runs/carmel/scratch/epoch-008/config.yml`, with the optimizer saved separately at epoch 9 in `runs/carmel/scratch/latest.pt`. After selection, ran the same test interval as in the earlier evaluation. This provides a paired comparison on a previously examined time period. It cannot establish performance on fresh years.

```sh
python -u -m neuralngen.distributed test /data/ngen/carmel/inputs/case.json \
    runs/carmel/scratch/epoch-008/config.yml runs/carmel/scratch/test-selected --device cuda
```

Both replays used the same observation masks and clocks. Recomputed the per-gauge statistics from the archived observations and predictions. They agree with the exported metrics. The test spans October 2023 through May 2024 UTC.

| USGS | Valid hours | Scratch NSE | Fine-tuned NSE | Scratch volume bias | Fine-tuned volume bias |
|---|---:|---:|---:|---:|---:|
| 11143200 | 5,776 | −0.058 | 0.205 | −84.27% | −80.27% |
| 11143250 | 5,280 | 0.009 | 0.385 | −83.24% | −74.44% |

The scratch run produced only 19.26 million m³ of local runoff across all divides during the test period, versus 27.42 million m³ from fine-tuning. Its upstream and downstream peaks on matched hours were 9.50 and 11.07 m³/s compared with observations of 99.39 and 113.13 m³/s. The fine-tuned model remains the stronger benchmark at both gauges. Neither run is ready for operational use.

Across 1,881 steps, 329 gradients were clipped and 73 had zero norm. There were 47 windows with zero runoff from every divide. The largest absolute hourly channel volume residual was 3.93 × 10⁻¹⁰ m³. For a follow-up, keep the same two-gauge residual objective and compare the runoff response to wet events before and after each dry season during training. Track the signed LSTM output and gradient norms to test whether dry-season updates suppress storm response. Reserve new years for evaluating any revised method.
