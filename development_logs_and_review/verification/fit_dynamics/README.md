# The tables preserve paired fitting trials

The [main report](../../fit_dynamics.md) explains the experiment. [Run the fixed benchmark](../../../docs/distributed.md#measure-the-training-response-at-twelve-gauges) to generate new hourly predictions. Treat USGS gauge IDs as strings to keep leading zeros. Every NSE here uses the original finite-hour masks. Depth is in mm/h. Bias is a percentage, positive when water volume is overestimated. Passes require both hourly NSE ≥ 0.5 and absolute bias ≤ 25%. Timings are wall seconds measured during development on a GB10 workstation. Concurrent CPU diagnostics and first-use compilation can affect timings.

## The final script reproduces the selected fitting schedule

The [benchmark table](benchmark.csv) gives one row per stage. `runoff` is the initial 144-pass model. `refined` applies 18 more passes to that model. The first three run names use the selected panel. The stress cases `larger_confirm` and `longer_confirm` change the training sample. [Gauge scores](benchmark_gauges.csv) and [divide totals](benchmark_divides.csv) use these same keys. `filter_nse_simulated` compares the frozen timing filter to simulated channel flow over complete 48-hour histories. The two peak columns are independent maxima over the paired hours. The summary columns `over_rain` and `max_ratio` count local totals above precipitation and give the maximum ratio over the fitting period. This check does not account for storage changes. [Update histories](benchmark_updates.csv) retain the learning rate, online loss, number of clipped updates and seconds for each pass. Stage costs in the benchmark table repeat on both rows. The total includes both replays, once per run.

- [Input records](panels.json) give the actual panel order, archive fingerprints, clocks, seeds, software and device. Full hourly predictions and model states reside under `runs/fit_dynamics/<run>/{runoff,refined}` on this workstation.
- [Matched comparisons](paired.csv) use the same gauges, seeds and masks as the lumped controls. Positive NSE changes favor the distributed model, while positive absolute bias changes indicate a larger error. `lumped144` uses the original area means, with new input normalization at gauge resolution. `lumped144_refined` uses an identity response at lag zero in place of channel transport.
- [Stress comparisons](extra_refinement.csv) report final routed scores from the original 18-pass refinement, a fresh 36-pass refinement and an 18-pass refinement giving four times the original squared residual weight to hours with zero observed flow. Each trial starts from the same initial runoff fit for that sample. Timings cover refinement and final scoring separately. These costs repeat across gauges.
- The [hourly BMI check](hourly_bmi.csv) compares local predictions on each network's largest divide to a fresh export through the original OWP model. For `hourly_bmi.py` use a Python environment that can import the OWP BMI and its dependencies, including `bmipy` from the distributed extra.

## Routed scores describe complete simulations

- [Routed gauges](routed_gauges.csv) and [routed summaries](routed.csv) come from fixed weights, continuous spin-up and the full hydraulic solver. Each row includes the direct projection of the same local depths. The model digest includes scalers. For a joint fit, both panel rows must have the same digest.
- `v9` applies the nine-pass production initializer followed by three routed epochs independently to each panel. `both_v9` uses a single set of weights for all twelve gauges, advancing the same offsets on two clocks. The training cost appears on both rows of a joint epoch. Count it once, then add the individual panel replay times. For these controls, epoch 0 is the checkpoint immediately after initialization.
- `shuffled72` uses 72 signed passes. `physical` adds 18 passes of clipped local depth with an identity timing filter. `delay` instead uses the 48 coefficients estimated from simulated direct and routed depths. `true_adam` and `true_small` start from the same 72-pass weights and apply one fully routed Adam pass. `head_eE_itK` refits only the output layer for K damped steps from routed control epoch E.
- A `both_` prefix identifies one shared model across the calendars. `five` applies five times the recurrent rate to the linear head during initialization. `twice` uses 144 passes and the same rate for both layers. `cross` combines 144 passes with a fivefold head rate. `_delay` adds timing refinement. For these standalone replays epoch 0 means evaluation of the supplied weights, with zero additional routed training seconds. The separate fitting stages have their own timings.
- [Event partitions](../fit_events/README.md) and [spatial allocation](../fit_divides/README.md) use the same saved gauge and divide arrays. The [Atascadero storm probes](../fit_atascadero/README.md) isolate a limiting case in the 72-pass coastal model.

## Local trials isolate optimizer behavior

The [settings file](settings.csv) records the experimental parameters. The [learning curves](direct_curves.csv) give selected passes and the [gauge scores](direct_gauges.csv) give the last pass at each gauge. Keys are family, panel, years, offset, seed and tag. Early prototype paths identify local scratch files. Several screens reuse the same initialization. Rows from the different families are paired comparisons.

- `local` trains on upstream area means. `signed` retains the linear output for training, `switch` applies the lower bound after nine passes and `late` disables head dropout beginning with the indicated pass. The scored runoff uses the OWP lower bound in every case. A lumped control uses the upstream mean weather and terrain of each gauge with local moments recomputed at that resolution. A numeric `sample` is a zero-based network index within its panel.
- `chron` visits targets chronologically and carries detached states. `cache` replays the full prefix and every training week under the current fixed weights before a pass, then shuffles the weekly targets. `mix` reconstructs each shuffled target's state using the 720 preceding hours. `overlap` counts earlier blocks recomputed with gradients. `width` is in hours.
- `pool` divides each residual by the common training-depth standard deviation. `root` uses the geometric mean of this and the gauge deviation. `start` adds 0.1 to the gauge deviation. A numeric scale adds the indicated mm/h to the gauge deviation. All standard deviations use the population convention. Full-record finite observation counts determine gauge weights.
- The base Adam schedule (label `flat`) uses 0.001 through pass 2, 0.0008 through pass 4 and 0.0005 subsequently. `cos` starts at 0.001 times the rate factor and approaches 5% of it. `head_rate` multiplies this value only for the head. `unclip` in the split test means the two parameter groups are clipped individually at one. `spectrum` spreads initial forget gate biases uniformly from 1 to 7.
- `blocks` batches four weekly targets with a common update. Spaced targets are thirteen weeks apart. `batch` uses full-record L-BFGS or Adam on physical depth after the nine-pass warm start. Its epoch is the requested iteration budget, which can include line searches or stalled steps. `lagged` scores the local timing approximation. `confirm` repeats the candidate initializer for independent implementation checks. Always use the routed tables for the resulting gauge performance.
- [Isolated gauge fits](independent.csv) preserve common moments and initialization and turn off head dropout. Each single-gauge arm uses all contributing divides at that gauge. `nested` retains both Carmel gauges. `low` retains Arroyo Valle and East Fork White River. The column `seconds` measures the indicated pass in this table.
- [Linear readouts](readout.csv) compare alternate output heads with the same recurrent state trajectories. Checkpoint −1 means random initialization. The [damped steps table](head_steps.csv) records the piecewise linear projection experiments. `gamma` multiplies the mean diagonal of the local normal matrix before solving for an increment. A negative floor denotes the pooled scale. [Filter checks](filter.csv) use NSE against **simulated** routed flow, including the constant left extension in the first 47 hours. These values describe the accuracy of the timing approximation.

## The figures use archived scores and series

Run from the repository root with Matplotlib, NumPy and pandas installed.

```sh
v=development_logs_and_review/verification/fit_dynamics
python -B "$v/compare.py" both_twice_delay
python -B "$v/learning.py"
python -B "$v/responses.py"
```

The [peak table](peaks.csv) gives independent maxima and the simulated depth at the first observed maximum. A positive offset means a later simulated peak. Ties use the first occurrence. The table includes all available observed pairs, so an unobserved hour cannot supply either maximum. The [response table](responses.csv) contains one daily or hourly mean per point, with missing prediction hours excluded by the observed mask. To refresh these means, rerun `responses.py --extract runs/fit_dynamics`. The extract, stress check and BMI replay require the original workstation files.

```sh
python -B "$v/stress.py"
OWP_LSTM_ROOT="$HOME/lstm_owp" python -B "$v/hourly_bmi.py" \
    runs/fit_dynamics/response_101/refined "$v/hourly_bmi.csv"
```
