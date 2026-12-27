# The source replays reproduce the three v10 checkpoints

The archived fit is in `runs/owp_snow_distributed_v10`. The experiment reads the 41 training entries in `/data/ngen/owp_snow/manifest.json` and uses the holdout ID list to exclude targets. Each prediction stops at the end of September 2012 UTC. Fitting hours span January 2009 through September 2011 after a 744-hour spin-up. The validation water year contains 8,784 hours including leap day. Decisions use the downstream gauge record. Direct runoff at that same location is an area integral before channel storage and is an imperfect proxy for local skill.

## The command sequence verifies the reference before comparison

Run from the repository root in the workstation's neuralhydrology environment. The GPU stages require access to the GB10 and its CUDA bindings. Scratch data stay in `runs/regional_v11`. Some scripts reuse completed intermediates. Use a new checkout with a copy of the archived run for a clean reconstruction. Retain the existing input files and original station order.

```bash
export PATH="$HOME/miniconda3/envs/neuralhydrology/bin:$PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
V=development_logs_and_review/verification/regional_replay
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/$V"
python "$V/replay.py" local 1 2 3
python "$V/replay.py" reference 1 2 3
python "$V/precision.py"
python "$V/replay.py" route 3 2 1
python "$V/diagnose.py"
python "$V/separation.py"
python "$V/local_fields.py"
python "$V/nested.py" local
python "$V/nested.py" route
python "$V/nested.py" compare
python "$V/coverage.py"
python "$V/archive_check.py"
python "$V/tangents.py"
python "$V/layout.py"
python "$V/batch_benchmark.py"
```

Run the [hydraulic checks](../../regional_router.md) before the next two commands. They supply the independent perturbation experiments and full-solver gradient files. The archive and the hydraulic gradient files must have the same ordered divides and weather.

```bash
python "$V/approximation.py"
python "$V/credit.py"
```

Use [the alternative channel driver](../regional_transfer/README.md) for the comparison with the pinned t-route segment implementation. The [source attribution audit](../../regional_inputs.md) makes the gauge history, sampling and rainfall comparisons. The [small trials](../regional_trials/README.md) use the source history and reference response files created above.

## Paired statistics use the same valid hours

- `precision.csv` compares two parameter settings under disabled gradient recording. The reference CPU setting matches the original training replay. The second setting freezes parameters as in standalone OWP evaluation. Each gauge has its own ordered divide rows and the same hours at every checkpoint.
- `scores.csv` has 492 records. Each gauge has three checkpoints, two periods and two predictions. The direct value in m³/s is the sum of area in km² times depth in mm/h divided by 3.6. The routed value sums the time-averaged fluxes on faces upstream of the gauge. Before promoting a replay, the archived number of observed hours must match exactly and routed NSE, bias and RMSE must meet relative tolerance 1e-9 and absolute tolerance 2e-10.
- `summary.csv` aggregates gauges with equal weight. The paired changes, selected complete storm windows and hourly channel accounting are in `changes.csv`, `storms.csv` and `hydraulics.csv`. Data span all available hours for scores. For correlation lags, indices exclude the first and last 24 hours. Positive lag means a later simulation. The maximum is over integer lags with ties resolved toward zero.
- `phase.csv` uses a separate 96-hour search and a fixed interior observation sample. It derives the applied shift from fitting only. The decomposition of one minus NSE adds squared standardized mean error, squared deviation of the standard deviation ratio from unity and twice that ratio times one minus correlation. Components add for each series. Their separate medians need not add. The aligned values are diagnostic because a positive shift can require future simulated flow.
- `nested.csv` measures one additional interior branch inside a source outlet. The crosswalk is in `nested.json`. The uniform-depth control retains each basin's hourly volume. The alternative forcing changes the weather only on the interior branch. The station supplies no labels to the model or checkpoint ranking.
- `archive.csv` and `replacements.csv` cover the training extension, including exact continuity checks on the shared v10 dates. `coverage.csv` is the preliminary annual inventory. `local_fields.csv` describes divide heterogeneity of the exported local predictions.
- `tangents.csv`, `tangent_pulse.csv` and `approximation.csv` test stationary hydrograph responses and their agreement with the nonlinear solver at fixed runoff. The screens use the original controller. The production preflight recalculates kernels with the updated proposal and measures changes.
- `credit.csv` compares the loss derivatives in individual lateral inflow space and in LSTM parameter space on 120-hour peak events. The initial recurrent and hydraulic states are fixed. The comparison using the full solver residual isolates timing derivatives. Using each approximation's own residual also includes hydrograph errors. Neither gradient comparison observes local physical truth.
- `batch_benchmark.csv` compares time, allocation and step counts on identical weekly inputs with a different grouping order for each week. It checks numerical identity of the outlet arrays before writing results.
