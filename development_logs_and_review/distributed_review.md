# Distributed LSTM review and follow-up

## Scope and test baseline

The requested three-hour review point is 22:56:13 UTC on 20 December 2026. This review covers the new distributed package, its three benchmark and verification scripts, user documentation, packaging, example, tests and the edits to the existing CAMELS training path. The detailed experiment chronology and source references are in the [development journal](distributed.md). The [experiment tables](verification/README.md) predate this review. Results in those tables belong to the versions identified in the journal.

At entry, the training and embedded Python environments each passed 233 tests with warnings as errors. Repeated under the installed wheel outside the checkout, the 3.10 run passed in 93.05 seconds and the 3.13 run passed in 87.15 seconds. Native NextGen and upstream OWP parity checks were enabled. The source code, experiments and external checkouts remained separate.

### Review questions

- Can an input error in the hydrofabric, climate, terrain, gauge locations, units or observation clock silently change a catchment's identity or a fitted value?
- Are training and selection isolated from future time steps, are gradients and masks correct, and does failure recovery preserve a complete experiment?
- Does routing conserve water and respect boundaries across steep gradients, confluences, dry starts, overtopping and independent basins? Where does the discretization need a narrower claim?
- Can a host update and restart the BMI without copying the wrong state, shifting the clock or applying the channel operator twice?
- Are procedures reproducible from a fresh installation and do user-facing conclusions match the scope of the experiments?


## Routing and conservation

**High impact, corrected in `distributed/routing.py`.** Training checked the residual only during part of the workflow. A consumer calling the solver directly, a spin-up period and a native replay could bypass that check. Equal and opposite errors on two tributaries can also make the domain total look perfect. I reproduced a single missing fraction of the lateral input with an undetected 45 m³ deficit. Deliberately redistributing the same total inflow by +12.5% and −12.5% on two reaches is now a separate regression test.

Every forward call now reconciles each reach and interval using the change in its stored water, exported volume at its own face, signed volumes at all immediately upstream faces and its independently supplied lateral input. This calculation uses the reach graph separately from the cell flux accumulation. The check allows 10⁻⁶ m³ plus 10⁻¹⁰ times the sum of the absolute export, absolute net incoming volume and lateral volume. The original domain residual is retained and checked independently against 10⁻⁶ m³ plus 10⁻¹⁰ times the largest absolute reach export that interval. Diagnostics are detached from the gradient, with no change to the accepted hydraulic steps. Source, storage and export remain differentiable. The check reports the first failing reach and zero-based interval within the call.

**High impact, corrected.** A generic PyTorch `.float()` on the system downcast channel geometry. On a 24-reach, 12-hour uniform case the largest residual was 0.4140625 m³ in single precision, compared with 2.33 × 10⁻¹⁰ m³ in double precision. The solver rejects downcast geometry, promotes incoming real state vectors to double precision and rejects complex forcing. Cast the neural model independently. Rechecked dry and wet conditions, signed internal flow, compound overbanks and replay. The initial targeted suite passed all 52 checks.

### Repeated numerical checks after the changes

Generated 72 hours with `scripts.verify_channel_grid.hydrograph` on the selected CONUS networks. Ran one eager simulation and one compiled simulation, then continued the latter from the same dry initial condition in blocks of 5, 13, 17, 1 and 36 hours. Concatenating the blocks reproduced each compiled discharge series exactly. Eager and compiled step counts agreed throughout.

| Outlet | Reaches | Accepted steps | Maximum absolute Q difference, m³/s | Relative gradient norm difference | Maximum absolute hourly domain residual across both runs, m³ |
|---|---:|---:|---:|---:|---:|
| nex-18825 | 7 | 3,230 | 1.78e−14 | 8.12e−16 | 1.24e−10 |
| wb-247603 | 128 | 8,330 | 3.27e−13 | 1.05e−15 | 1.71e−8 |
| wb-1539695 | 511 | 10,389 | 1.88e−12 | 2.53e−15 | 1.65e−7 |

For the gradients, replayed the first 24 hours under activation checkpointing and differentiated the mean squared terminal hydrograph divided by a fixed squared peak. All 7, 128 and 511 input series had a nonzero derivative. The table compares two execution paths for the same discrete approximation. The [72 central-difference comparisons](verification/gradient_checks.csv) check the separate question of sensitivity to a perturbed forcing. The last six cover a 168-hour unroll at nex-18825 with 6,138 accepted steps in the baseline and maximum relative discrepancy 0.02835%.

**Remaining physics limits.** Adaptive durations are held fixed when differentiating. Limiting, wetting, drying and crossing a bank can change discrete decisions. Recheck gradients around new hydraulic regimes. Junctions share a receiving water level and exchange signed volume. The solver has no directional momentum balance at angled junctions. The terminal condition cannot reproduce tailwater forcing. Conservative channel routing cannot identify the true incremental runoff or compensate for missing reservoir operations.

## Existing CAMELS path

**High impact, corrected in `training/basetrainer.py`.** In an isolated reproduction, pairing weights from epoch 2 with the optimizer sidecar from epoch 1 was accepted. Resuming with a different loss (MSE to RMSE) and a changed dropout probability (0.1 to 0.5) also succeeded. A run labeled as a continuation could therefore change both its objective and its optimization state.

New sidecars identify the exact weights by file digest and retain the ordered list of training basin IDs. Resume also compares the objective, loss weights, NSE reduction, dropout, gradient clip and epoch coverage in addition to the existing model, batching, periods, schedules and scaler checks. Sidecars predating the new fields remain readable and cannot provide the two new identity checks. The six additional regressions passed with the other 20 checks in the targeted suite.

Traced the independent and persistent paths through the common calendar-aware batch scheduler, model state handling and validation. Spatial training retains per-basin state through changes in batch membership. Chronological chunks detach the recurrent state. Independent windows warm up separately. Existing CAMELS runs and configuration files are untouched. Continue to preserve original data and scaler files along with the weights. The digest detects accidental mixing and does not certify the provenance of an input archive.

## Training, selection and recovery

**High impact, corrected in `distributed/data.py` and `training.py`.** A manually constructed Python study could put the same hours in fitting and validation, bypassing the ordering enforced by the manifest reader. The study now validates time continuity, positive warm-up, adjacent nonempty train, validation and test slices, and agreement between the calendar and data shapes. The Python evaluator also checks the earliest permitted test hour on a loaded local selection. Independent spatial holdout remains possible with test-only observations. Never use a holdout score to choose the recipe.

**High impact, corrected at input.** Pandas can rename duplicate fields automatically, interpret numeric values as elapsed nanoseconds, fill in today's date for clock-only labels and normalize invalid offsets such as +00:60. Read required CSV headers before column selection. Require an explicit ISO calendar date and validate offsets before normalizing to UTC. Mixed UTC offsets now work across daylight saving transitions, and duplicate physical instants are rejected. Explicitly signed internal gauges still require a distinct source column. Terminal reverse flow would require a different downstream boundary.

**Moderate impact, corrected in diagnostics.** Signed totals near zero can leave a small positive rounding residue, which used to generate a huge percentage. Net observed volume below the expected summation error now gives an undefined bias. Peak timing requires unique maxima and a continuous, complete hourly series. Tests cover missing timestamps, signed cancellation and repeated maxima. A constant decimal series is excluded from NSE even when a floating-point mean differs slightly from the repeated value.

**High impact, corrected in bundle handling.** Matching parameter shapes alone allowed an unrelated scaler or selection record to accompany compatible weights. A new selected bundle carries a digest of named weights, scaler values and its selection metadata. Its epoch must match the OWP configuration. The standalone OWP three-file format remains readable, as do older local exports. A standalone third-party bundle cannot establish the last training hour. Keep local selection records with their exports. The adapter reads the three equivalent hourly target names recognized at line 332 of the local OWP BMI and exports just `QObs(mm/h)`. Numeric scalar checks reject ambiguous scaler data.

**Moderate impact, corrected in recovery.** A missing validation CSV regenerated under eager arithmetic after a compiled run could disagree at the last digit, even when the recovered model was identical. The observed change was from −27.02255580936306 to −27.022555809363062. Recovery records the effective backend per basin for the current and selected epochs and prepares the selected backend for reconstruction. A failed compiler check falls back to eager execution. Preparation preserves the dropout RNG. Exact reproduction still depends on compatible environments.

### Regional reproducibility and gradients

Repeated a fresh two-basin experiment with the seven and nine divides upstream of nex-18825 and wb-18913. Used the original synthetic series truncated to 14 days of spin-up, 14 training, five validation and seven test days. Compared a two-epoch fit with a separate one-epoch process followed by a new process using `--epochs 2 --resume`. Both basins used compiled hydraulics. The six-gauge validation medians were −0.6239955079441293 and −0.44086791929121805, with two updates per epoch. Both the data and update count are intentionally small. This experiment only checks recovery.

Compared all model and Adam state tensors, CPU RNG bytes and every history field except execution time. All matched exactly. Copied the resumed run without its three validation CSVs, resumed to its already completed epoch and compared the reconstructed files with the originals. All three matched byte for byte.

For a derivative check, loaded the selected two-epoch model. Primed each network from the 14-day forcing history. Held each resulting state fixed as at a truncated gradient boundary, disabled dropout and left the solver's backward recomputation enabled. Used the first 24 training hours of each basin, full training counts and gauge scales. The gauge term averaged over six gauges was 0.04276514960946892. Perturbed each parameter tensor separately along its unit gradient vector with central differences, holding the other five fixed. This exercises the LSTM, depth clamp, unit conversion, hydraulics, gauge aggregation and observation mask together.

| Parameter | Reverse mode directional derivative | Relative error at 0.001 | Relative error at 0.0005 |
|---|---:|---:|---:|
| lstm.weight_ih_l0 | 0.02804057 | 0.00209% | 0.00351% |
| lstm.weight_hh_l0 | 0.14504251 | 0.00486% | 0.00145% |
| lstm.bias_ih_l0 | 0.03160515 | 0.00665% | 0.00043% |
| lstm.bias_hh_l0 | 0.03160515 | 0.00804% | 0.00146% |
| head.weight | 0.33663920 | 0.01094% | 0.00436% |
| head.bias | 0.07618534 | 0.00339% | 0.00183% |

The new automated test in `tests/test_distributed_regional.py` perturbs the recurrent layer and the output layer separately on a small fixture with unequal gauge counts, a confluence and missing observations. Another test reconstructs the complete training loss including the negative-depth penalty from independent physical-unit calculations. These checks complement the separate channel-only finite differences.

## Native NextGen, BMI and replay

**High impact, corrected in `_bmi_state.py` and `bmi.py`.** A restored checkpoint could previously accept a realization with an eight-hour gap because the clock counted only elapsed hours. Now a generated configuration supplies the first UTC hour and model digest. The NGL2 record binds the next expected UTC hour to the model, site, static values and area. The 1,116-byte payload for a 126-cell LSTM is unchanged in length. NGL1 checkpoints remain usable with calendar-free manual configurations only. A host must supply the matching configuration and correct weather. No snapshot verifies future weather contents.

Rechecked three separate native processes covering four hours continuously and two consecutive two-hour windows through leap-day midnight. Their concatenated outputs matched. A negative restart test with an overlapping second window was rejected. Channel storage remains in NCR4 and must also be continued for a split simulation. The [restart procedure](bmi.md) explains both records and their limits.

**High impact, corrected.** A cached model could survive replacement of its weight or scaler files at a fixed path. Cache reuse now checks the source file identities and generated configurations verify the intended model. An outer CPU autocast context could produce a bfloat16 state that failed serialization. The BMI update keeps the intended fp32 recurrent precision. Masked forcing is rejected before conversion to dense arrays. Export and replay validate UTC offsets and repeated wall times.

**Moderate impact, corrected.** Failed writes could leave predictions apparently ready even if their channel checkpoint was missing. CLI prediction, routing and test outputs are staged as complete directories. A new realization stages all files including its feature selectors. An existing project with unrelated GeoJSONs can still receive a realization, with its manifest published last. Keep one writer per destination. A failure during publication to an existing directory may leave unreferenced folders.

**Native comparison.** Generated a realization from the selected regional model, passed both feature selectors with the national GeoPackage to the compiled NextGen executable and routed its catchment CSVs. The 960-hour seven-divide run contained 6,720 unique keys. Against the direct run, maximum absolute differences were 7.81 × 10⁻⁸ mm/h in local runoff and 1.76 × 10⁻⁷ m³/s in routed discharge. Largest hourly residual was 2.82 × 10⁻¹¹ m³ across both paths. The BMI provides catchment runoff. Channel replay runs once after the native simulation. It does not implement an online channel exchange with the host.

## Fabric, terrain and weather

**High impact, corrected in `fabric.py`.** Removing one incoming flowpath from the fixture changed the selected upstream area from 45 km² to 25 km² even though its contributing divide still existed. The loader now also walks divide-to-nexus connections into the selected reaches where available, including every sibling at a selected terminal nexus. It rejects orphaned contributions and preserves the ability to select a single smaller branch. A second waterbody indicator can no longer be masked by a null primary ID. If every record of a tributary has already been removed, the remaining subset alone cannot prove completeness. Independently check the gauge footprint and upstream area.

**High impact, source issue flagged.** The local CONUS product occasionally disagrees with itself on local area. This influences rainfall volume, runoff generation and conversion to m³/s. An outlet total may hide offsetting errors. A [read-only polygon audit](fabric.md#local-area-conflicts-in-the-national-fabric) found 98 out of 828,166 joined rows with a difference greater than one part per million. The independently measured polygon areas supported the divide value in all 98 cases. The loader issues one aggregate warning for affected selected reaches and retains the incremental divide area. It leaves source data untouched. Check the crosswalk for each warning before training.

**High impact, corrected in `attributes.py` and `terrain.py`.** A GeoPackage could evade the fabric comparison through a SQLite view or different capitalization. Matching area and receiving nexus could still mask a different declared flowpath. Cross-file checks now compare all these fields when supplied, including differently named tables and views. Raster unit checks include GDAL band units and explicit unit tags on both the band and dataset. Plain CSVs still carry no independent geometry. HydroSHEDS BAS is unsuitable as either required terrain input. The [field audit](fabric.md#hydrosheds-bas-inspection) explains the available attributes and missing reach IDs.

**High impact, corrected in `forcings.py`.** A legacy `epoch_start` of 01/01/70 could become 2070 under a moving date parser. The revised NetCDF reader follows the local NextGen year rule and rejects ambiguous time origins. Integer nanosecond counts remain integer through identity and integral packing. Tests inject a one-nanosecond discrepancy, an overflowing integer offset and a wrapped unsigned counter. Packed precipitation and temperature now use double precision for arithmetic while preserving the packed-domain masks, including unsigned encodings. The regression example of a raw −653 and integer scale 100 would otherwise wrap from −65,300 K to an apparently plausible 236 K.

**Moderate impact, corrected in AORC alignment.** Previously an unused masked first precipitation or final instantaneous temperature could invalidate all complete intervals. Alignment validates only retained weather while checking every selected clock. ID lookup is performed once per file, with weather read in blocks of up to 64 divides. The shift remains explicit. No algorithm can infer arbitrary missing timestamp conventions.

**Rechecked inputs.** Both national cuts retained their original counts and areas, with 9 reaches and 81.64462 km² for wb-18913 and 7 reaches and 53.66880 km² for nex-18825. Rechecked the two local NextGen example fabrics and the 5 × 720 × 2 sample weather matrix. The new warning was observed for wb-3338264, where the divide polygon represents 2.42505 km² against a flowpath value of 3.72780 km².

## Publication and provenance

**High impact, corrected in `training.py`.** Two first-epoch fits with identical training hours and different validation observations can produce identical weights. Swapping selected directories initially left validation CSVs from one experiment and the score and metadata of another. A reproduced case had NSE approximately −13,590 versus −22.71. Resume now checks the existing experiment signature as well as the model, regenerates validation records when selection provenance is absent, refuses a linked epoch directory and stages file replacements in unique temporary directories. Keep selection, weights, scalers and validation outputs together. The digest is a consistency check. It does not detect arbitrary edits to individual validation CSVs, and the workflow assumes one writer per run.

## Final verification

The reviewed code passed 297 tests in each environment with `-W error`. The run using the locally built wheel with Python 3.10.20 finished in 104.70 s. The source checkout with Python 3.13.12 finished in 92.25 s. These are two runs of the same suite. The external OWP checkpoint comparison, raster operations and real C++ NextGen tests were enabled. Ruff lint and formatting passed on all 60 Python files, and `git diff --check` passed.

**Dependency caveat.** An isolated invocation of the native GeoPackage test under a strict warnings filter can fail on first import of the local netCDF4 wheel. The extension emits a NumPy array size warning when the filter is reset after NumPy has loaded. Reproduced separately with netCDF4 1.7.2, 1.7.3 and 1.7.4 on this arm64 Python 3.13 installation. NumPy's ordinary import filters handle it during full test collection. Under ordinary warning settings the isolated run finished and agreed on all five divides and 720 hours. No project warning suppression was added. Verify the native dependencies together on the target deployment host. There was no change to the global Python installations.

Rebuilt a wheel in a clean temporary tree, installed it into a new path without modifying the active training environment and confirmed that the installed module paths were in use. Executed the full documented three-divide example outside the checkout. All nine epochs completed. Validation selected epoch 8, with median NSE −0.11402. Test NSEs were 0.13969 and 0.14077. The native run agreed with direct inference over all 3,312 divide-hour rows and 1,104 outlet-hour rows. Largest absolute discrepancies were 6.43 × 10⁻⁹ mm/h in local depth and 5.11 × 10⁻¹⁵ m³/s in discharge. Also repeated the regional resume, validation repair and national GeoPackage native test after the final edits. The values above were reproduced.

## Recommendations in priority order

1. **Verify one measured network before scaling up.** Start with an upstream closure that has no reservoir, diversion or downstream tidal constraint. Check the gauge face, incremental polygons, upstream drainage area, time convention, precipitation accumulation and source quality flags. Keep a separate group of entire basins and years out of model selection. Document the terrain source and unit transformations when the official OWP table arrives.
2. **Test whether the learned branches are credible.** Score independent tributary records as well as outlet discharge. Inspect volumes by divide, event lag and reversals. Compare with direct OWP and standard NeuralHydrology runs on identical dates, forcing, observation masks and validation rules. High fitted-basin NSE coexisted with large local errors and weak transfer in the [synthetic trials](verification/README.md).
3. **Evaluate the hydraulic boundaries independently.** Use surveyed sections or a separately verified hydraulic reference for a wetting event, a backwater event and a more ordinary recession. Include internal water levels and refine space and time near the event. Investigate forcing, geometry and tailwater before adding more equations. A higher-dimensional solver cannot supply absent boundary data.
4. **Profile production workloads before changing the recipe.** This implementation holds selected forcing in memory and runs a CPU channel solver with optional compilation. It supports multiple disjoint upstream networks. For much larger regional studies profile forcing I/O, substep counts, memory and recovery time first. Treat live channel coupling, reservoirs and continent-scale execution as separate development work.

The deliverable is a tested research workflow for training and deploying one local LSTM through connected networks. No field calibration or official OWP attribute validation was performed. The existing CAMELS work and external source repositories were preserved.
