# Reproducing the v10 state checks

These scripts use the 41 source cases of the already-completed regional fit and its three exported OWP bundles. They run on CPU with one worker per process. The small optimizer probes run for one pass each on eight gauges. They publish no model. The analysis ends at 30 September 2012. The [technical note](../../regional_memory.md) describes the experiments and their interpretation.

## Inputs and software

Run from the NeuralNgen repository root in the `neuralhydrology` environment. The audit used PyTorch 2.11.0, NumPy 2.2.5 and pandas 2.3.3. The v10 study is in `runs/owp_snow_distributed_v10` and the source plan is `/data/ngen/owp_snow/manifest.json`. The repository checkout was based on `7e51a7d46b63ab43cff134a4a420b84c0e6122ae` with the original v10 `scripts/response_fit.py` SHA-256 `6bd7ad1b987657cdc1c3db43fabb1fa831b651bb7cdfa5f5d45e9c64791201b6`. The upstream OWP BMI checkout was `9d21f2c2a5c93dae8a33796ed9bf63b790762e3c` with `bmipy` 2.0.1.

| Training pass | OWPLSTM.digest, including scalers |
|---:|---|
| 72 | `431df62439d054f77945b0ba44a5a64cd2a7d337428ec26233a2a2d7c3f19fce` |
| 144 | `14d03692971a22546edfab95df8933c662d26bfd0a3781cb868f901db1a87ada` |
| 162 | `b86a02cd527121254a5ed792db116e50c19a975dbbf4dbacda4de3d3c8600afe` |

The diagnostics cache intermediate tensors and completed partitions under `runs/regional_memory`. A clean reproduction uses an empty directory there. Partial jobs resume completed partitions. Keep separate caches when changing the study, software, trials or checkpoints. The published CSV files contain computed metrics. Process timings in `boundary_steps.csv` are machine dependent.

## CPU commands

```bash
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD/src:$PWD/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
V=development_logs_and_review/verification/regional_memory
python -m pytest -q tests/test_regional_memory.py
python "$V/inventory.py"
```

The shared [regional replay](../regional_replay/replay.py) supplies the batch reference trajectories in `runs/regional_v11/e{1,2,3}/*_local.npz`. When these archives are absent, the separate CPU command `python "$V/../regional_replay/replay.py" local 1 2 3` generates them from the source cases. The chronological checks also use the previously prepared source-only weather archive in `runs/regional_v11/history`, the three hydraulic response layers in `runs/regional_v11/tangents` and the pass-12 and pass-38 checkpoints of `runs/regional_v11/trials/pilot_short_carried_101_51`.

```bash
python "$V/cache_drift.py"
python "$V/cache_drift.py" --summarize
python "$V/context.py"
python "$V/context.py" --summarize
export PYTHONPATH="$PWD/$V/../regional_trials:$PWD/$V/../regional_replay:$PYTHONPATH"
python "$V/carry_check.py" --fixed
python "$V/carry_check.py" --summarize

python "$V/history_probe.py" --pilot
python "$V/history_probe.py" --gauges 02297310 09492400 01137500 11468500 11176400 11151300 02472000 11473900
python "$V/history_probe.py" --summarize

python "$V/regime.py"
python "$V/long_dry.py"
python "$V/dry_check.py"
python "$V/dry_check.py" --summarize
python "$V/dry_temperature.py"
python "$V/dry_temperature.py" --summarize
python "$V/dry_temperature.py" --followups
python "$V/figures.py"

export OWP_LSTM_ROOT="$HOME/lstm_owp"
export PYTHONPATH="$OWP_LSTM_ROOT:$PYTHONPATH"
python "$V/regime.py" --bmi
python "$V/hourly_bmi.py"
```

For the last two commands, make `bmipy` available to the environment. The original run also placed its local `bmipy` package directory on `PYTHONPATH`. The two BMI checks require the v10 absolute bundle paths in the exported configurations to resolve on the host.

## Reading the evidence

* `inputs.csv` contains one row per source gauge. Keep identifiers as strings, including leading zeros.
* `boundary_*.csv` contains optimizer records, six-window state controls and aggregated metrics. `context_*.csv` extends the test to 24 stratified windows and varying differentiable history. Gauge-ID columns give RMS prediction shifts in gauge training standard deviations. `prior` identifies the starting weights and `updates` counts steps inside each controlled pass.
* `carry_fixed.csv` records every chronological boundary at frozen weights. Gradient and travel-projection columns are populated at the four windows used for derivative checks. The remaining `carry_*.csv` tables compare actual chronological carry and a substituted pass-start state at the same current weights. The reference path replays every preceding hour using those current weights.
* `weather_response.csv` lists probe and control differences by gauge and elapsed time interval. `from_day` is inclusive and `to_day` exclusive. State distances are measured at the beginning of each interval. Dates, duration and units are documented in the linked technical note.
* `regime.csv` records local perturbations. `above_03_since` and `daily_above_03_since` identify the start of the final uninterrupted interval with hourly or daily mean depth at least 0.30 mm/h. Dry trials have undefined precipitation ratios. `long_dry.csv` records state and gate diagnostics under constant dry weather.
* `dry_divides.csv.gz` holds the full source stress test. Columns named `day_N` are mean runoff in mm/h over the seven days ending on day N. `dry_temperature.csv.gz` supplies 278 K, 288 K and 298 K rates for the weeks ending on days 30 and 91. Read either compressed file directly with pandas.
* `regime_bmi.csv` and `hourly_bmi.csv` compare upstream hourly deployment with batch prediction. The hourly table compares states at the ends of batch chunks.

## Repeating the upstream BMI comparison for a decade candidate

The [candidate helper](candidate_bmi.py) accepts a pilot `pass*.pt` with its training scalers or an exported OWP `config.yml`. The first path exports to a temporary directory and verifies a lossless weight and scaler round trip. The second uses the original deployment configuration. Both paths reuse historical weather and static rows from the source archives.

For example, from the repository root in the same environment, with `bmipy` installed or on `PYTHONPATH`, run the following command after setting `candidate` to the intended file.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OWP_LSTM_ROOT="$HOME/lstm_owp"
export PYTHONPATH="$OWP_LSTM_ROOT:$PWD/src:$PWD/scripts:$PYTHONPATH"
V=development_logs_and_review/verification/regional_memory
candidate=runs/regional_v11/trials/pilot_decade_carried_101_14/pass14.pt
python -B -u "$V/candidate_bmi.py" "$candidate"
```

The local machine used `/tmp/coastal-bmi-CKYUv4Qq` on `PYTHONPATH` for `bmipy` 2.0.1. Add that directory when using this installation. The optional `--smoke` flag restricts the check to the first 336 hours. The full command checks every hour from 1 October 2000 to 30 September 2012 for the largest area divide at each of the eight source gauges, including spin-up through September 2001, fitting through September 2011 and the subsequent validation year. Each successful run prints the comparison table path under `runs/regional_memory/candidate_bmi/<digest>/decade/` or `smoke/`. Review `max_abs_mm_h`, `rms_mm_h`, `drift_mm`, `hidden_rms` and `cell_rms` for each gauge and period. A completed comparison can still reveal differences that need review.
