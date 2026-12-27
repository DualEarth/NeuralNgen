# The paired trials change one term in the outlet loss

These are development experiments for the [regional OWP procedure](../../../scripts/owp_regional.py) on 27 December 2026. The [decision and results](README.md) use the same two performance goals as the regional review. An outlet passes when its hourly Nash–Sutcliffe efficiency (NSE) reaches 0.50 and the absolute error in paired discharge volume is at most 25%. The comparison favors an addition that improves this joint result across seeds on both familiar and separate watersheds while preserving known local runoff in a controlled experiment.

## The outlet supplies one observation per hour

An incremental divide i generates a depth rate rᵢ(t) in mm/h. With areas in km² and flows in m³/s, the lateral input to a reach is Aᵢrᵢ(t)/3.6. We compare the routed outlet flow Q(t) with the observed discharge on the same valid hours, converting each to basin depth by multiplying by 3.6 and dividing by total contributing area. Each local curve uses that divide's own depth rate.

In the envelope check, sort each divide independently from highest to lowest on the common hours. The minimum and maximum across the divides define the outer band at each rank. Sorting local values at a rank and accumulating area fractions gives the 5th and 95th area percentiles. A value crosses the outer band when its distance beyond the nearest boundary exceeds 10⁻¹⁰ mm/h. The 5% check also requires a gap larger than 5% of that rank's comparison flow. The integrated gap in percent is 100 times the sum of these distances, with zeros inside the band, divided by total measured depth. These measures depend on the distribution of the divides, the hydrograph and the mix of wet and dry hours.

The [known-runoff experiment](truth/README.md) tests these bands in a system with exact inputs. [Figure data](peak_ranks.csv) come from [the plotting script](envelope_figure.py). Rank 1 is the maximum of each series. The area mean is formed at each hour before sorting. Routed values include water entering or leaving channel storage during the comparison period.

## The additional objective integrates a difference in frequencies

For one outlet and one time window let p and y contain the simulated and observed depths on the same n valid hours. For each depth threshold u, compute the fraction of the n values at or below u. The FDC divergence D is the integral of the squared difference between those two fractions over u. Exceedance fractions give the same integral. The [NeuralNgen function](../../../src/neuralngen/training/loss.py) calls this half the one-dimensional energy distance. D has units of mm/h. It equals zero when the two sets of values match in any order.

[The pilot](fit_fdc.py) implements the same calculation for a batch of gauges. Sort both samples together, add mass +1/n at each simulated flow and −1/n at each observed flow, and multiply the squared running sum by the interval to the next sorted value. Sum these products. Paired missing entries have zero mass and contribute no interval. We compare values and gradients with the original function on CPU and CUDA, including incomplete records, an empty gauge, exact matches and permutations.

For each gauge g, N is the total number of paired fitting hours. The scale s is the population standard deviation of its fitting observations plus 0.05 mm/h. For W windows and G gauges, each window contributes this training loss.

```text
(W/G) × sum over gauges [
    sum over paired hours ((p − y) / s)² / N
    + λ × (n / N) × D(p, y) / s
]
```

An empty window for a gauge contributes zero. The values of λ are 0 (control), 0.1 (light) and 1 (equal coefficients). These coefficients allow different values and gradient magnitudes for each term. This scaling preserves equal total gauge weight per pass and keeps both components dimensionless. No local curve receives the observed gauge curve as a target.

The time support matters. For frozen predictions, the weighted mean of weekly D equals full-period D plus the integrated weighted variance of the weekly CDF differences. This follows by expanding the weighted mean of squares at each threshold, using n/N as weights. Weekly penalties can therefore respond to compensating errors across wet and dry weeks even when the annual FDC agrees. Reordering within a week leaves its divergence unchanged.

## Frozen replays use the complete channel history

Eight watersheds supply 116 incremental divides. Their outlet IDs are 01170100, 02395120, 02465493, 03455500, 08050800, 08082700, 09508300 and 11451100. Four additional development basins, 03364500, 03439000, 03456500 and 08023080, supply 76 divides. All 12 belong to the regional development sample. The four additional basins were excluded from these fits and from selection. The earlier regional study used them. The 26 formal spatial tests and the source test year WY2013 remain reserved.

The weather is the original hourly CAMELS forcing shared by the divides of each basin. Predictors are precipitation, air temperature, elevation and slope. One year of antecedent weather starts in October 2000. Fitting covers WY2002–2011. Each pass carries hidden and cell states forward chronologically. Each optimizer step differentiates through 336 hours of recomputed antecedent weather and a fresh 167 or 168 hours, then carries a detached boundary into the next window. Each new pass starts from the warm-up. Dropout is 0.1. Adam uses the production cosine schedule starting at 0.002 with gradient norm clipping at 1. The three hydraulic response levels for each divide cover 336 hours. The differentiable approximation supplies the outlet calculation during fitting.

Each of the seeds 101, 211 and 353 starts all three arms from the same initialization. The final CUDA generator states must agree within a seed. The control must exactly reproduce all archived pass-14 model tensors. Fourteen passes of 522 updates give 7,308 updates per fit. Timing includes the fitting loop and its diagnostics. Concurrent CPU replays and a fixed arm order limit the precision of small timing differences.

[Replays](replay_fdc.py) use frozen parameters, continuous recurrent states, and a CPU build of the same nonlinear Saint-Venant solver with the regional time-step proposal multiplier of 0.995. Each fitting basin runs for 105,192 hours. For the four separate basins we retain the archived December 2008 start and all 33,600 hours through September 2012. WY2012 is the common assessment period. No observed discharge initializes a state. Validation ranks passes 7, 10 and 14 on the eight fitting gauges by number passing, median NSE, lower median absolute volume bias and earliest pass in that order. Scoring the four other basins follows selection. We also compare all arms at a fixed pass 14.

## Skill and distribution scores answer separate questions

[Summaries](summarize_fdc.py) pool gauge and seed combinations with equal weight. Each seed repeats the same basins and weather. Counts are descriptive. Paired changes subtract the control for that same gauge, seed, period and selection rule. A median paired change can have a different sign from a change between pooled medians.

- NSE uses the sum of squared hourly errors divided by the observed sum of squares about its mean, subtracted from one. Volume bias is 100 times the simulated sum divided by the observed sum, minus 100. Both use the same finite observations.
- Lag maximizes the Pearson correlation over integer shifts from −24 to +24 h using a common trimmed observation mask. Positive shifts mean a late simulation. Timing summaries use the absolute lag.
- Reported D uses the full assessment period. The normalized value divides D by that period's observed standard deviation plus 0.05 mm/h for a common descriptive scale. Fitting uses only the fitting scale. W1 is the mean absolute gap between corresponding sorted rates. W1 in percent divides this by the observed mean and multiplies by 100. It bounds absolute volume bias from above.
- Flow errors at the 10th, 50th, 95th and 99th non-exceedance percentiles use the nearest rank to p(n−1) starting at zero, and divide absolute errors by the same reporting scale.
- [The decomposition](decompose.py) sorts the two hydrographs separately and computes the minimum squared error attainable by reordering the simulated hours. Its ratio to the original squared error gives the percentage left after the best possible reordering. The remainder reflects which hours carry which magnitudes, including differences in which storms produced high flows. It cannot be attributed solely to channel travel time. This lower bound uses measured values and has no role in generating predictions.

## Synthetic runoff reveals errors hidden at the outlet

[The controlled fits](local_fdc.py) reuse the [four-store synthetic benchmark](../regional_trials/teacher.py) and its [spatial rainfall field](../regional_review/spatial_rain.py). Rain alternates between wetter and drier halves of the basin while preserving each hour's mean. The benchmark produces one discharge record per outlet by routing the known local runoff through the nonlinear channel. The LSTM sees only those discharge targets. December 2008 initializes the states. Fitting uses 52 weeks beginning 1 January 2009, with 100 passes and 5,200 updates, following the benchmark schedule. The following 26 weeks measure transfer in time. Both assessment periods use the fixed pass-100 weights. Seed 101 must reproduce the archived control at passes 1, 25, 50 and 100.

[The hydraulic check](local_replay.py) reproduces the eight synthetic outlet histories with the original solver multiplier of 1.0. It then routes the frozen LSTM predictions. Local scores compare simulated and true incremental depths directly. Spatial skill removes the area-weighted mean from both sets of divide flows at each hour. Subtract the area-weighted squared error of these anomalies divided by the area-weighted sum of squared true anomalies from one. Zero is the score for a spatially uniform field. One means perfect recovery of the spatial differences. A basin-wide additive error cancels. The [gradient experiment](credit/README.md) examines how much of the gauge signal can guide this redistribution at frozen parameters.

## Reproduction uses the regional development caches

Use the NeuralNgen root, the neuralhydrology environment and the input, synthetic and archived control files from the [regional trials](../regional_trials/README.md). The two training scripts use CUDA. Replays use CPU. Model files, predictions and run logs are under `runs/regional_fdc/`. The scripts reuse completed trials there. For a fresh replication use a separate workspace with fresh output paths and the same upstream caches.

```bash
D=development_logs_and_review/verification
F="$D/regional_fdc"
export PYTHONPATH="src:scripts:$F:$D/regional_trials:$D/regional_replay:$D/regional_transfer:$D/regional_timing:$D/regional_review"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python -B "$F/fit_fdc.py"
CUDA_VISIBLE_DEVICES='' python -B "$F/replay_fdc.py"
python -B "$F/summarize_fdc.py"
python -B "$F/transfer_figure.py"
CUDA_VISIBLE_DEVICES='' python -B "$F/decompose.py"
for seed in 101 211 353; do
    python -B "$F/local_fdc.py" --seed "$seed"
done
CUDA_VISIBLE_DEVICES='' python -B "$F/local_replay.py"
python -B "$F/robustness.py"
python -B "$F/truth/envelope.py"
python -B "$F/envelope_figure.py"
python -B -m pytest -q -p no:cacheprovider tests/test_loss.py tests/test_regional_fit.py tests/test_regional_selection.py tests/test_regional_travel.py
```

The [frozen gradient checks](credit/README.md) have their own commands. Trial-level CSVs retain gauge identifiers as eight-digit strings. The production training script, configuration and checkpoint policy are unchanged.
