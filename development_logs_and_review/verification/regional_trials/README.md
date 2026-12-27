# Source-only regional development trials

These experiments reproduce the development comparisons in the [regional report](../../regional_training_report.md). For the complete regional run use the [launch guide](../../../docs/distributed.md#launch-the-persistent-owp-regional-run-v11). No command on this page starts a 41-gauge optimization or scores the 26 formal holdouts.

## Setup retains the two station roles

Use the GB10 workstation from the root of the repository, after the [reference reconstruction](../regional_replay/README.md), [input diagnostics](../../regional_inputs.md) and [t-route build](../regional_transfer/README.md). These commands need the original v10 source data, auxiliary CAMELS NetCDF, hydraulic responses, a CUDA-capable torch, CUDA bindings, NumPy, SciPy, pandas, netCDF4, ruamel.yaml, Matplotlib and a C++ compiler. The working archives reside under `runs/regional_v11`. Use an independent scratch copy for a fresh reconstruction. The drivers can reuse earlier results from the same experiment, including the exact model endpoints.

```bash
cd ~/NeuralNgen
export PATH="$HOME/miniconda3/envs/neuralhydrology/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
V="$PWD/development_logs_and_review/verification"
T="$V/regional_trials"
export PYTHONPATH="$PWD/src:$PWD/scripts:$T:$V/regional_replay:$V/regional_transfer:$V/regional_timing:$V/regional_review"
python "$T/panels.py"
python "$T/moments.py"
```

[panels.py](panels.py) checks weather clocks, ordered networks, outlet identities, disjoint closures and membership in the original source sample. The first panel uses eight training networks with 116 divides and four additional source gauges. The second uses 12 with 369 divides and nine additional gauges. The additional gauges are development probes. The earlier regional fit used all these gauges. Each probe's observations remain masked before WY2012 during the main screening trials. Within each panel only the fitting gauges supply moments, gradient targets or validation scores for selection.

## Replay of the small fits uses equal terminal budgets

The short clock begins December 2008. Fitting starts January 2009. The long clock begins October 2000 with fitting starting October 2001. Both end fitting on September 30, 2011 UTC. The short schedule has 51 × 144 = 7,344 potential updates and the long one 14 × 522 = 7,308. The spin control adds antecedent weather only. The stored row for each pass gives the actual update count. The projection screen uses the selected history for all sites. Terminal hydraulic comparisons and their matched lumped replays keep the original December 2008 start for development probes. Run GPU commands serially.

```bash
for seed in 101 211 353; do
    python "$T/search.py" carried lumped --clock short --seed "$seed"
    python "$T/search.py" carried lumped --clock decade --seed "$seed" --at 3 7 10 14
done
python "$T/search.py" pooled cached --clock short
python "$T/search.py" carried --clock spin
python "$T/search.py" carried --clock decade --at 7 14 21 28
python "$T/search.py" cached slow rotated weekly augmented soft averaged offset \
    deterministic taper light identity balance rain month area --clock decade --at 3 7 10 14
python "$T/search.py" carried lumped --clock short --panel confirm
python "$T/search.py" carried lumped offset rain month area \
    --clock decade --at 3 7 10 14 --panel confirm
python "$T/trial_table.py"
```

[lumped.py](lumped.py) replays the frozen final weights on CPU with the same input histories and temporal masks as the nonlinear endpoints. Its probe rows start in December 2008 for both clocks.

The [research driver](search.py) keeps experimental changes separate from the regional trainer. `carried` uses the candidate settings. `cached` substitutes pass-start states and shuffled windows, `rotated` changes the chronological starting point with a fresh spin at the wrap and `month` differentiates through four preceding weeks. `slow` initializes half the cells with longer nominal memories. `deterministic`, `light` and `taper` change head dropout. `soft` uses a temporary smooth nonnegative function. `averaged` evaluates smoothed parameters. `augmented` perturbs each divide's terrain once per pass. `area` gives each basin equal weight in the input statistics and each divide its own area fraction within that basin. `rain` presents each gauge's whole precipitation history once per pair of passes from each of AORC and NLDAS. The scoring inputs remain fixed.

`pooled` changes the residual scale. `offset` reduces the additive stabilizer to 0.01 mm/h. `balance` adds a transformed weekly-volume residual to that change. `weekly` averages the hourly residual loss with a weekly loss. `identity` compares distributed generation directly to the observed gauge depth during fitting. It uses the same transport as the other distributed screens at evaluation. `lumped` has one area-averaged terrain row per basin and a direct gauge target. Its runoff enters the identity operator for scoring.

The trial tables describe the stationary projection screen. They include candidate 3 in the short development schedule of 14 passes. Production considers only 7, 10 and 14 after nonlinear replay. For a fixed-budget comparison use the last pass, regardless of the selected indicator. The 28-pass run tests longer repetition with its own rescaled cosine schedule. The early one-year smoke tests are excluded from the screening tables.

## Full hydraulic and alternate routing checks reuse the same local histories

The next commands are CPU only. The independent driver uses the pinned five-minute Muskingum–Cunge routine. The nonlinear driver compiles the [same hourly hydraulic solver](../regional_timing/serial_channel.py) for serial execution and checks it against the original CUDA histories. The default nonlinear cross-check uses 90 days of channel warm-up with the full LSTM chronology. The `--full` run and the fixed-budget comparisons preserve the entire channel history. The two clocks share the same evaluation mask.

```bash
(
    export CUDA_VISIBLE_DEVICES=''
    main=(pilot_short_carried_101_51 pilot_decade_carried_101_14)
    extra=(pilot_decade_carried_211_14 pilot_short_carried_211_51
           pilot_decade_carried_353_14 pilot_short_carried_353_51
           pilot_decade_{taper,deterministic,light,identity,slow,cached,offset,balance,rain,month}_101_14
           pilot_spin_carried_101_51 confirm_decade_{carried,offset,rain,month}_101_14
           confirm_short_carried_101_51)
    python "$T/independent.py" --workers 4 "${main[@]}" "${extra[@]}"
    python "$T/hydraulic_score.py" --verify --full "${main[@]}"
    python "$T/hydraulic_score.py" "${extra[@]}"
    python "$T/budget.py"
    python "$T/budget.py" --panel confirm
    python "$T/lumped.py"
    python "$T/stability.py"
    python "$T/retention.py"
    python "$T/event_check.py"
    python "$T/gain_check.py"
)
```

[budget.py](budget.py) pairs final passes by gauge, period, seed and solver. Each pair must have equal observed counts, means and maxima. Its group labels describe the original fitting runoff ratios. [stability.py](stability.py) decomposes local forecast disagreement into the area mean and deviations about that mean. [retention.py](retention.py) restarts recurrent states on October 1, 2009 after nine years of exposure, evaluating subsequent seven-day periods. [event_check.py](event_check.py) separately substitutes validation precipitation or resets the LSTM at the start of WY2012. [gain_check.py](gain_check.py) estimates two global multiplicative changes on source fitting records and reevaluates the resulting hydrographs. Those changes are diagnostic.

## Temporal and internal-gauge experiments keep the fitted weights frozen

```bash
python "$T/hindcast.py"
CUDA_VISIBLE_DEVICES='' python "$T/hindcast_channel.py"
CUDA_VISIBLE_DEVICES='' python "$T/branch.py"
CUDA_VISIBLE_DEVICES='' python "$T/branch_rain.py"
CUDA_VISIBLE_DEVICES='' python "$T/branch_nldas.py"
```

The earlier fitting cutoff is October 1, 2008. Both periods begin with a full year of initialization. The 51 short passes start fitting January 1, 2006. The 20 extended passes start October 1, 2001. Forecasts continue through four subsequent water years without refitting or checkpoint choice. The files with `sv` in the name use the full nonlinear channel. The other hindcast files use the projected gauge depths.

Horse Creek has a separate interior record at 02297155 within 02297310. The [branch comparison](branch.py) holds downstream backwater intact. It validates three serial internal records against their CUDA versions and checks the two new matched endpoints. The [rainfall check](branch_rain.py) calculates the minimum required upper-branch adjustment when nonnegative rainfall elsewhere must preserve the outlet basin's hourly total. The [NLDAS experiment](branch_nldas.py) changes precipitation from December 2008 or from October 2011. The split preserves the basin total. It assigns the recorded upper weather up to the available total and allocates the remaining rain uniformly outside the branch. The AORC split uses these proportions when NLDAS precipitation is positive and retains uniform AORC elsewhere.

## Synthetic experiments measure local runoff directly

```bash
python "$T/teacher.py" local
python "$T/teacher.py" route
python "$T/recovery.py"
python "$T/teacher.py" local --spatial
python "$T/teacher.py" route --spatial
python "$T/recovery.py" --spatial
CUDA_VISIBLE_DEVICES='' python "$T/spatial_result.py"
```

The [teacher](teacher.py) simulates local water balances and routes them to synthetic gauges. Only those gauges train the two students. The four checkpoints record local scores. The final pass also has a nonlinear gauge score. The [spatial comparison](spatial_result.py) pairs both weather experiments with both sets of weights and an exact basin-mean control. The [timing audit](../regional_timing/README.md) measures pulse response, peak timing, alternate routing and adjustments that are invisible at the gauge.

## Production verification stops at a small panel

```bash
CUDA_VISIBLE_DEVICES='' python "$T/preflight.py" --device cpu
python "$T/preflight.py" --device cuda
python "$T/verify_workflow.py"
CUDA_VISIBLE_DEVICES='' python "$T/workflow_contrast.py"
CUDA_VISIBLE_DEVICES='' python "$T/signal_summary.py"
```

The 41-source preflight takes four backward steps with fixed parameters. The first GPU invocation calculates 123 operating points. Later calls can reuse matching calibrations. The [runtime table](calibration_runtime.csv) records the first run, with wall times as printed at each station. The [response table](calibration.csv) carries the separate checks for each operating point. The [workflow test](verify_workflow.py) runs the production implementation on eight source networks and four source probes only. The [signal summary](signal_summary.py) weights the measured depth associated with unavailable derivatives by each divide's area fraction. The same command accepts a completed run directory as its optional argument.

## Reassigning pre-channel depth tests what the gauge can detect

The following diagnostics require the full fixed-budget runs above. Each call compares a frozen model with controls on the source networks. The original model uses its own deployment arithmetic. The regional pilot controls use the terminal weights from each history.

```bash
(
    export CUDA_VISIBLE_DEVICES=''
    python "$T/placement.py" pilot
    python "$T/placement.py" confirm --workers 3
    python "$T/pulse_check.py" original
    python "$T/pulse_check.py" pilot
    python "$T/pulse_check.py" confirm --workers 2
    python "$T/pulse_path.py"
)
```

[placement.py](placement.py) maps each divide to an interval with length proportional to its incremental area, in order of the expected travel lag at 0.1 mm/h. It reflects that line around its midpoint. Each receiving divide gets an average depth weighted by how much of its interval comes from each original divide. A second control gives every divide the area-weighted mean depth at that hour. Both preserve every hourly total. The script tests the weights on one divide, three equal divides in a different order and three unequal divides. The recorded inputs pass an hourly volume check at 10⁻¹² absolute and relative tolerance. All replays use full hydraulic histories. For each gauge-period, the local absolute change sums absolute depth differences weighted by divide area. The outlet change uses annual absolute differences in flow. Each percentage uses the original local or channel volume. Transmission divides absolute outlet change by absolute local change in matching units.

[pulse_check.py](pulse_check.py) starts with the uninterrupted state at each of four quarter boundaries in WY2012. It adds 2 mm/h for six hours once per branch without changing the original history for later experiments. It records extra runoff through 6, 24, 168, 720 and 2,160 hours. Flags indicate a negative 90-day response below −0.6 mm or a response above 12.6 mm. These tolerances represent 5% of the added volume. Delayed water release and storage displacement affect the response. Use the results to prioritize inspection. The flags have no effect on training or selection.

## The full calendar test leaves the weights fixed

```bash
python "$T/whole_signal.py"
CUDA_VISIBLE_DEVICES='' python "$T/label_support.py"
```

[whole_signal.py](whole_signal.py) requires the 41-source GPU preflight and the same initial seed. It uses the production 522-window loop. The [label check](label_support.py) independently compares the recorded clock and observation counts with the source archives. A recorder takes the place of the optimizer. It checks an unchanged model digest across the entire experiment, counts the gauges with observations, matches the first four weeks against the preflight and records the first sensitive interval of each divide. No trained weights or holdout predictions are produced by this check.

## The receiving OWP repository verifies the frozen pilot

Use the neuralhydrology Python interpreter with the installed BMI dependencies and the trusted upstream clone. On this host the additional dependency directory is `/tmp/coastal-bmi-CKYUv4Qq`. The verification code runs on CPU. It reads model parameters, source forcing and terrain. It leaves the configured run directory untouched.

```bash
(
    export CUDA_VISIBLE_DEVICES='' OWP_LSTM_ROOT="$HOME/lstm_owp"
    export PYTHONPATH="$OWP_LSTM_ROOT:/tmp/coastal-bmi-CKYUv4Qq:$PWD/src:$PWD/scripts:$V/regional_memory"
    pilot=runs/regional_v11/trials/production_pilot
    cfg=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["config"])' "$pilot/best.json")
    key=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["model_sha256"])' "$pilot/handoff.json")
    python "$T/transfer_bmi.py" --original
    python "$T/transfer_bmi.py"
    python "$V/regional_memory/candidate_bmi.py" "$pilot/$cfg"
    cp "runs/regional_memory/candidate_bmi/$key/decade/hourly_bmi.csv" "$T/workflow_bmi.csv"
)
```

[transfer_bmi.py](transfer_bmi.py) copies just the three inference files, sets the absolute path on the receiving side and uses the unmodified OWP BMI. The first invocation checks the archived v10 models. The second also compares the generated test inputs and predictions with the selected pilot's serialized CSV. Both relocation checks also restart the BMI after 168 hours and count the second-week predictions that change by more than 0.00005 mm/h plus 0.02% of the continuously simulated value. The third command exercises hourly state evolution on the largest divide by area in each fitting basin for 105,192 hours.

## Initial history and error across seeds are separate diagnostics

After the fixed endpoints, hindcast, and the [common seed table](../regional_report/pairs.py) exist, run the following checks on CPU.

```bash
python "$V/regional_report/pairs.py"
CUDA_VISIBLE_DEVICES='' python "$T/probe_memory.py"
CUDA_VISIBLE_DEVICES='' python "$T/seed_error.py"
```

[probe_memory.py](probe_memory.py) starts the two decade models at the 13 development probes in October 2000 and December 2008. It keeps the weights, transforms, network and common observation dates the same. Differences include both initial storage and initial recurrent state. Only the final water year uses gauge measurements in this experiment.

[seed_error.py](seed_error.py) uses all three saved initializations of the eight-station fits. At every observed hour the mean squared discharge error over seeds equals the squared residual of their mean prediction plus their population variance. Sum both terms over valid hours, then divide the sum of variances by total squared error. The resulting percentage gives the contribution of variation across the three fits. The remaining contribution includes all errors shared by the ensemble mean, including meteorology, terrain, model structure, hydraulics and observations. A separate check averages each divide's hourly depths before one full hydraulic calculation. It keeps the observed label mask, channel and inputs unchanged. The deployed method remains one shared model.

## Controlled fits separate travel and state initialization

These checks use the same decade sources, seeds and 7,308 steps as the fixed-budget work. The default and alternate schedules must agree on all recorded settings except the treatment. The first command reuses existing fits when their configurations agree. For an independent rebuild use a separate scratch directory. Run only one GPU fit at a time.

```bash
for pair in pilot_101 pilot_211 pilot_353 confirm_101; do
    python "$T/search.py" identity slow --panel "${pair%_*}" --seed "${pair#*_}" \
        --clock decade --at 3 7 10 14
    CUDA_VISIBLE_DEVICES='' python "$T/transport_effect.py" --pair "$pair"
    CUDA_VISIBLE_DEVICES='' python "$T/long_gates.py" --pair "$pair"
done
CUDA_VISIBLE_DEVICES='' python "$T/transport_effect.py"
CUDA_VISIBLE_DEVICES='' python "$T/long_gates.py"
python "$T/trial_table.py"
python "$T/replay_updates.py"
```

[transport_effect.py](transport_effect.py) compares the area-summed loss with the travel-projected loss. Both models share the distributed terrain rows. A positive advance means the travel-trained response arrived earlier. An absolute lag gain reports a reduction in distance from zero. The [memory comparison](long_gates.py) changes only the starting biases of the input and forget gates in half the LSTM cells. Both models use chronological carry. Each gauge receives fresh continuous hydraulic and five-minute replays. The fixed training start and validation dates match. Only the 20 fitting stations undergo the additional nine-year state reset test. The common tables cover all 33 distinct development watersheds at seed 101. The larger tables include seeds 211 and 353 at the twelve first-panel watersheds.

The [update replay](replay_updates.py) requires the completed eight-source workflow and its 14-pass screening counterpart. After exact observation, forcing, terrain and clock checks, the production optimizer repeats the two fits with their respective stationary response tensors. It checks all 522 windows per pass, loss, clipping counts, final weights and the GPU random stream. The comparison isolates variation between the hydraulic response sets.


[workflow_contrast.py](workflow_contrast.py) freezes each selected pass for the 8-gauge pilot, reconstructs hourly upstream depths from local OWP outputs and runs the same nonlinear equations through the serial channel for all three model states. All passes check divide totals, NSE and volume bias. Record-setting checkpoints also retain the original hourly CUDA predictions for comparison. The remaining checkpoint has an additional check through the full validation path using `python "$T/check_replay.py"`. The contrast between direct and routed correlation lags is evaluated separately in fitting and validation. Only the original routed scores contribute to model selection.

Run `CUDA_VISIBLE_DEVICES='' python "$T/controller_effect.py"` after the budget, update and serial replay checks. The calculation crosses both learned weight sets with both step controllers on uninterrupted histories. It uses the same command-line environment as the other frozen CPU replays and checks the original production and screening scores. The [comparison](controller_effect.csv) includes paired absolute local depth and outlet flow differences using the same definition as the seed analysis. Each trajectory starts from zero at the documented archive boundary.

[controller_seeds.py](controller_seeds.py) repeats the production fitting steps at seeds 211 and 353 with the same saved hydraulic curves. These are sensitivity tests at the fixed terminal pass. The scoring command uses CPU inference on complete histories. The aggregate reuses the matched seed 101 records from the crossed comparison.

```bash
for seed in 211 353; do
    python "$T/controller_seeds.py" --fit "$seed"
    CUDA_VISIBLE_DEVICES='' python "$T/controller_seeds.py" --evaluate "$seed"
done
CUDA_VISIBLE_DEVICES='' python "$T/controller_seeds.py"
```

## Synthetic storm swaps keep hourly basin rain fixed

Run the following after both synthetic studies. The first command uses all eight source networks and the original seed 101 spatial fits at passes 1 and 100. The second examines the single event selected after inspecting the first comparison.

```bash
CUDA_VISIBLE_DEVICES='' python "$T/swap_storms.py"
CUDA_VISIBLE_DEVICES='' python "$T/april_event.py"
```

The [paired divide results](storm_swap_divides.csv) and [basin diagnostics](storm_swap_gauges.csv) include the original weather and reversals of precipitation contrasts before, after and on both sides of the evaluation boundary. The storage-model truth is recalculated for each case. In the [single-event comparison](april_event.csv), `original` keeps all days, `event` reverses the 52 hours starting at 02 UTC on April 16, 2010, `others` reverses the remaining evaluation hours and `uniform_event` gives the area mean to each divide in that interval only. All four input histories are identical through the end of fitting. The weekly window begins at the first wet hour of the selected event. Depth and timing refer to local generation. No experimental rain field enters regional training.

## A second panel checks the sensitivity of the deployment procedure

The [second-panel comparison](confirm_controller.py) uses the fixed 12-source and nine-probe groups and seed 101. It checks all effective training inputs against the earlier pilot data. Responses are loaded from the full-size calibration by study fingerprint and controller setting. The model uses the production panel and optimizer for 7,308 updates, then undergoes continuous nonlinear replay only at the terminal weights. The script expects the original preflight cache and the matched budget experiments.

```bash
python "$T/confirm_controller.py"
CUDA_VISIBLE_DEVICES='' python "$T/confirm_controller.py" --evaluate
CUDA_VISIBLE_DEVICES='' python "$T/paired_final.py"
```

[paired_final.py](paired_final.py) recalculates WY2012 station scores on identical measured hours, verifies them against the [second panel](controller_confirm.csv) and [repeated pilot](controller_seeds.csv) and joins the lumped and instantaneous controls. The [pairs](paired_final.csv) have one row per gauge and seed. The [summary](paired_summary.csv) retains the common seed across both panels, the first panel’s three seeds and the independent second group as distinct comparisons. The calibrated distributed models share the nonlinear evaluation controller, which uses the 0.995 proposal factor. The comparison uses no spatial test targets.
