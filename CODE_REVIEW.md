# NeuralNgen code review and quality control

Reviewed 20 December 2026 at b7672ed, including the untracked local configs/config_daily.yml. Paths below are relative to src/neuralngen unless stated otherwise. The findings below describe the original revision. See the implementation update for the current status.

## Implementation update

The working tree now includes the fixes and regression tests. [Training and evaluation guide](README.md). The original review is retained below for comparison.

| End-to-end check | Result |
|---|---|
| Existing daily epoch 3 checkpoint, CPU in both layouts | Both scored 50/50 basins. Mean NSE 0.48675 and median 0.51635. Maximum per-basin difference below 0.000001. |
| Coverage | Both produced the same 24,650 unique basin-day keys. There were 20,037 observations after warm-up, ranging from 149 to 493 per basin. |
| New 50-site GPU run | Three epochs, 22 updates each, final mean validation NSE 0.02879. Standalone temporal CPU and spatial GPU validation differed by at most 0.000159 NSE per basin. |
| Two-site CPU examples | Five epochs each for daily spatial and hourly temporal batches. Both validated in the opposite mode and produced scaling plots. Final means were −0.72557 daily and −0.40678 hourly. |
| Local checks | 25 pytest cases passed with warnings treated as errors. Ruff, whitespace checks, local wheel installation and import passed. The signature notebook calculations ran on synthetic observations and simulations with real precipitation. |

These short runs check software behavior. They do not establish convergence. The original checkpoint has no saved training config. The comparison used the local daily features, saved scalers and continuous state on the original validation dates. Do not infer an improvement or decline in skill from runs with different state policies, loss reductions, coverage or update budgets. Temporary training outputs were discarded. Existing checkpoints were left intact.

## Original review

**Recommendation** — Re-evaluate saved weights before comparing experiments. Fix coverage, timestamps and units first. Retrain when the training split, input sequences or objective changes. A reporting correction alone does not require retraining.

## What the current daily run measures

I loaded the local daily config against CAMELS and counted windows and dates after the loader's filtering. The 50 training basins produced 330,760 windows. No internal date gaps appeared in either daily split on this machine.

| Validation quantity | Observed |
|---|---:|
| Requested basins | 50 |
| Basins with a full 365-day warm-up and 320-day output window | 37 |
| Windows | 6,297 |
| Entries used by the current window scoring method | 2,015,040 |
| Distinct basin-days represented in those entries | 18,100 |
| Days available after filtering per basin | 514–858 |

The 13 excluded basins were 01123000, 01187300, 01195100, 01350000, 01350080, 01350140, 01365000, 01413500, 01414500, 01415000, 01423000, 01434025 and 01435000. All have more than 365 days. A validator that accepts shorter output periods could score them. Report their actual dates because periods differ.

### Controlled checkpoint comparison

I used runs/daily_persistent_test_residual_20260416-170745/model_epoch003.pt, its scalers and the local daily config on CPU for 01022500. The checkpoint loaded with matching dimensions. No archived config was present to confirm its original settings. These are diagnostic results for one basin.

| Evaluation on the same 493 post-warm-up days | Entries | NSE |
|---|---:|---:|
| Reset at each window start and flatten all outputs as in epoch validation | 55,680 | 0.669523 |
| Run once continuously and repeat those predictions with the same window weights | 55,680 | 0.669466 |
| Run once continuously and count each date once | 493 | 0.628338 |

I calculated NSE in scaled target space. A shared nonzero affine transformation leaves single-series NSE unchanged. To reproduce, use eval mode, feed all 858 rows, discard the first 365 outputs, then compare the continuous series with 174 slices of length 320 starting at offsets 0 through 173. For the first row, feed 174 separate 685-day input slices and discard each slice's first 365 outputs. The middle row isolates weighting. Almost all of this example's difference comes from counting central dates up to 174 times and endpoints once. The direction can vary by basin.

## Highest priority

1. **Define independent evaluation data.** Repository configs/config.yml lines 3–11 use the same basin file and dates for training and validation. This is an in-sample diagnostic. The local daily config separates validation by time, but its test file contains only 01350080, a training basin, and the test dates fall inside training. Both configs request only 62 test days, below their 512- and 685-day window requirements. Neither validation entry point selects test. Add a split audit for overlapping basin-date pairs, declared evaluation purpose, available history and scoreable periods. Permit shared basins for a temporal holdout. Keep final test observations out of fitting and model selection.

2. **Use one evaluator for training and standalone scoring.** validate/epoch_validation.py lines 33–94 skips empty basins and flattens overlapping windows. validate/validate.py lines 28–77 forces hourly loading, omits run_dir in both constructors and includes warm-up in scores. I reproduced the missing scaler directory error before checkpoint loading. Use a common dataset factory, load training scalers beside the checkpoint, and evaluate each contiguous basin series once with explicit warm-up. For long sequences carry state across ordered chunks. If window metrics are scientifically intended, report them separately. Return per-target scores, dates, valid counts and reasons for exclusions. Require that every requested basin appears in the result and that the two entry points agree.

3. **Correct discharge units.** dataset/normalization.py lines 24 and 105–112 have reciprocal but incorrect factors. For area A in km², hourly depth in mm/h equals 3.6 × Q in m³/s divided by A. Conversely Q equals depth × A / 3.6 for hourly data or depth × A / 86.4 for daily data. validate/epoch_validation.py lines 77–131 treats daily depths as hourly and labels both mm/hr. At the same area the displayed cfs is high by 12.96× hourly and 311.04× daily. Single-basin NSE is unaffected by that common multiplier. For 01022500 the daily forcing header uses 587.675987 km² while validation uses 573.6 km² from area_gages2. Preserve the source area to recover original discharge. Test known values independently in both directions since round trips alone pass. One mm/day over 86.4 km² must give 1 m³/s. Only convert discharge targets.

4. **Preserve elapsed time.** dataset/basedataset.py lines 109–120 and 157–168 drops rows before positional slicing. A missing target can remove a valid forcing step and join nonconsecutive dates. Validate sorted unique timestamps, reindex to expected cadence, split on missing forcings or apply a documented imputation policy, and mask missing labels. Return timestamps with samples. Date-only end bounds currently stop at midnight. An hourly AORC check on 01022500 for January 1–10, 2012 returned 193 hours through January 10 at 00:00. Use an exclusive next-day bound for inclusive calendar dates. Test 240 hours with complete data and a gap in the middle. Align the hourly negative-flow rule (< −1) with the documented data policy. Daily currently removes all negatives.

## Training and numerical behavior

5. **Make configuration effective and reproducible.** training/train.py lines 25–49 initializes weights before training/basetrainer.py lines 33 and 67–71 seeds the generators. Seed before model creation. Check matching initial weights and first batches across fresh CPU runs. The trainer logs epoch_coverage_factor but always iterates one full shuffle. It never applies clip_gradient_norm between backward and step. The local persistent_state setting has no consumer. models/ngenlstm.py lines 69–111 accepts no initial state and training shuffles independent windows. Treat these runs as stateless. Reject unsupported settings until implemented. Persistent training would require chronological chunks, detached state per basin and resets at gaps and split boundaries. Save resolved config, feature order, source revision, metrics and seed with each checkpoint. Use unique run directories to prevent same-second collisions. Include optimizer and RNG state for resumable training.

6. **Fix the optional variogram objective before enabling it.** training/basetrainer.py lines 111–122 supplies distances in data, but training/loss.py lines 80–83 and 146–168 only uses the constructor matrix. Predictions and observations draw independent quantiles and ignore the mask. With Python random seed 1, identical prediction and observation series [0,1,2,3] and [0,2,4,6], and a zero batch matrix, I measured loss 40.5. Draw one shared level, define quantile versus exceedance probability, respect paired valid samples and pass batch weights explicitly. Exclude self-pairs and decide how to handle repeated basins and different dates. Current shuffled windows do not guarantee distinct sites or simultaneous observations. Require zero loss for identical series across seeds and test that changing weights changes a nonzero loss.

7. **Specify aggregation for each objective.** training/loss.py lines 112–140 pools sites, dates and outputs for NSE. Between-basin differences can dominate that denominator. Validation reports basin scores, with multiple targets still pooled by utils/performance_measures.py. Document the intended weighting and compute separate target metrics. If basin performance is the goal, compare basin-normalized training against the pooled baseline. Explicitly flag constant series, invalid predictions and undefined scores instead of silently dropping failed basins from the aggregate.

8. **Bound FDC memory and define the population.** training/loss.py lines 170–200 compares pooled distributions. Swapping the two complete basin series above gave zero FDC loss. That is appropriate only for a pooled objective. At 50 × 320 valid scalar outputs a single 16,000² float32 matrix takes 1.024 GB before other intermediates and gradients. Both supplied configs disable FDC and variogram. For the same energy-distance objective use sorted values and prefix sums for absolute differences, with small-array value and gradient comparisons. Use separate distributions per basin and target if that is the desired objective.

9. **Guard loss and scaling edge cases.** training/loss.py lines 73–90 and 116–124 returns a Python integer with all weights off, a detached zero for all-missing residual data, and NaN gradients at exact RMSE fit in my CPU probe. Validate finite nonnegative weights and at least one active component, skip empty batches explicitly, use a stable norm and check finite loss and gradients. Replace the assert with ValueError and correct the residualloss typo in the fallback. dataset/normalization.py lines 26–100 should reject missing or nonfinite statistics and use the same effective scale in both directions for constant features. The current forward pass subtracts the mean at zero variance while the inverse collapses every value to the mean. Test an unseen value with a constant training feature.

## Cleanup and engineering priorities

| Area | Recommended change |
|---|---|
| Repository pyproject.toml and tests/test_dataset.py lines 7–25 | Declare torch, numpy, pandas, ruamel.yaml and tqdm. Add extras for plotting, notebook analysis and pytest. Replace import-time printing with assertions on temporary daily and hourly files. Verify installation in a clean environment and run CI. |
| training/train.py and training/basetrainer.py | Derive model dimensions from validated feature lists or one shared dataset. The CLI currently retains a full unscaled copy while the trainer loads another. Fail early on unknown dataset names and empty windows. Cache validation inputs across epochs. |
| dataset/basedataset.py, dataset/collate.py and validate/epoch_validation.py | Keep the metadata-preserving collator. Load each sample once instead of three times at validation lines 52–54. Stream shuffled index batches instead of copying the entire list and building another list of batches. Retain raw targets only where needed. |
| utils/distance.py lines 59–75 | Skip the unused nested distance loop when spatial loss is off. Otherwise precompute basin distances or vectorize, validate coordinates and clamp the haversine argument to [0,1]. |
| dataset/camelsus.py, dailycamelsus.py and hourlycamelsus.py | Remove unused forwarding constructors and mutable list/dict defaults. Index files once, require unambiguous matches and validate positive area. Deduplicate required metadata and selected features so gauge_lat as an input does not produce duplicate columns. Reject blank or duplicate basin IDs. Use raw regex strings in the daily reader. |
| dataset/parallel_load.py lines 5 and 34 | Import fails because hourlycamels does not exist. Even with the import fixed the helper requests scalers without a run directory and reloads all basins per task. Remove it if unused or extract a standalone single-basin reader. |
| models/ngenlstm.py | Document returned states as [batch,1,hidden]. Use expand before concatenation to avoid a repeated static tensor. Initialize under no_grad and account for both bias vectors if a fixed total forget bias is intended. |
| utils/config.py and utils/plot_batches.py | Validate required keys, sizes, dates and device at startup. Test nested path and date-list serialization. Use the shared dataset factory and sampler for plots. Plotting currently forces hourly input and distinct sites, unlike training. Guard the manual zero-variance calculation. |
| Repository analysis/hyd_sig.ipynb, cells 2–5 | Parameterize data paths, load only trusted pickle files and preserve original dates after dropna. Replacing dates with a continuous range shifts events across gaps. Build one aligned table by basin and signature with a common finite mask. Record failures and sample counts. Current exception handling can hide a missing basin or append twice to the FDC list if the second R² calculation fails. |
| Package initializers and READMEs | Keep public imports minimal, expose daily and hourly datasets consistently and remove stale path comments. Replace placeholder READMEs with installation, data layout, split conventions, units, runnable CPU commands and checkpoint evaluation. Remove unused imports and variables after behavior is covered. |

## Verification and order of work

I read all 24 Python files including tests and package initializers (2,123 logical lines), all five notebook code cells (107 lines), both configs, packaging metadata and the README files. I excluded generated artifacts and notebook outputs from source coverage.

Checks used the neuralhydrology environment with Python 3.10.20 and PyTorch 2.11.0 on CPU. Running `python -B -m pytest -q -p no:cacheprovider` stopped at collection on the missing /Users/jmframe/CAMELS_data_sample/train_basins.txt. No tests ran. The script also selects hourly data with a daily config and omits run_dir. A separate temporary one-basin daily smoke run with 10 days per split, 5 warm-up days, 3 output days and 4 hidden units completed one optimizer step, checkpoint save and epoch validation. I did not run full retraining, GPU checks, the notebook or a full checkpoint benchmark.

1. Establish portable fixtures and known-value unit tests. Archive current predictions and coverage as a baseline.
2. Repair splits, time handling, conversions and the shared evaluator. Re-score saved checkpoints on identical basin-date sets and publish exclusions alongside per-basin changes.
3. Enforce configuration behavior and loss invariants. Retrain affected experiments with saved provenance. Compare objectives only on the same evaluation protocol.
4. Profile loading, batching and optional losses, then simplify the public API and documentation. Require unchanged predictions for performance-only refactors.

