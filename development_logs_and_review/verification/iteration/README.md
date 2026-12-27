# Source-only checks for the OWP development iteration

These tables accompany the [development record](../../distributed_iteration.md). Each field experiment uses precipitation, air temperature, elevation and slope. Contributing area converts local depth to discharge. The hydraulic routing model also uses channel geometry. The 26 original spatial holdouts do not enter any calculation in this directory. All dates are in UTC. Keep USGS numbers as strings, including their leading zeros.

## Network and calendar controls

[Design](design.csv) gives abbreviated data hashes, the number of divides, upstream area in km², and the count, mean and population standard deviation of valid flow depths in each period. The first four rows supply the four-network set. The first eight supply the eight-network set. The final four supply spatial development checks. Each gauge is the outlet of a separate network. All 12 participated in the earlier 41-gauge historical fit.

- Warm-up starts December 1, 2008.
- Fitting spans 8,736 hours beginning January 1, 2009.
- Validation spans 4,368 hours beginning December 31, 2009.
- The later spatial comparison spans the next 4,368 hours beginning July 1, 2010. It ends at midnight on December 30, 2010, exclusive.

The [checked-in pilot](../../../scripts/verify_owp_snow_pilot.py) repeats the staged fit and paired lumped control on eight source stations, then both spatial periods on four probes. The fitted studies end with a masked placeholder hour on July 1. The probe studies extend the weather and observed records through the later comparison. All probe observations preceding the first spatial period are masked. The fitting data, input and target transforms and model selection use the source stations alone. Run the pilot with a new destination as described in the [training guide](../../../docs/distributed.md#repeat-the-owp-development-pilot).

## Each candidate is scored at frozen weights

A basin's NSE uses the observed mean on paired finite hourly measurements. A zero denominator gives an undefined score. Signed bias in percent is 100 times the sum of simulated minus measured discharge divided by the sum of measured discharge over the same hours. A positive number indicates excess simulated volume. The absolute statistic always takes absolute values before the median. In the tables, columns ending in `mad` refer to median absolute volume bias. Each pass requires both NSE ≥ 0.5 and absolute bias ≤ 25% at the same gauge. Correlation is the Pearson correlation of paired hours. Medians are taken over gauges within a run.

[Local controls](local_controls.csv) gives one row per CPU control. The station count is 4 or 8, the random seed is 101 or 902, and lr is a factor on the standard Adam schedule. The lumped control area-averages elevation and slope before its single LSTM evaluation per gauge. The local control evaluates each divide and area-averages the predicted depth. The first comparison holds the scaler fixed between the two resolutions. Neither control solves a channel. The linear variant scores signed output during fitting. The clamp variant enforces the deployment lower bound during fitting. All reported deployment scores use nonnegative local runoff.

The short scale codes describe the optimizer denominator in mm/h. Here σ is the gauge's fitting depth deviation and S is the pooled fitting depth deviation. The owp label means the historical NeuralNgen snow experiment.

| Code | Training denominator |
| --- | --- |
| owp | σ + 0.1 S for the first epoch, then S |
| nh | σ + 0.1 mm/h throughout |
| pool | S throughout |

The nh label denotes the relative weighting taken from the local NeuralHydrology loss. The full NeuralHydrology training setup differs in sampling, target standardization, dropout and other respects. For comparisons the reported loss is mean per-gauge squared residual divided by (σ + 0.1 mm/h)² using fitting-only σ. Each gauge receives equal weight after averaging its valid hours. A smaller score is better. The primary selection rule takes the earliest minimum validation loss.

[Input scaling and checkpoint averages](initial.csv) includes a separate lumped control with all four scaler moments estimated at basin resolution. Each row identifies the device and whether the final weekly weights or the mean of the epoch's weekly parameter vectors were scored. The mean is never fed back to the optimizer. The mix control shuffles scored weeks and initializes each with the preceding 744 actual hours. Other rows use chronological carry. CPU and GPU random-number streams and floating-point kernels can differ even under the same seed. Training seconds exclude replay and serialization, and include maintaining a diagnostic parameter mean in this control.

[Recurrent memory](memory.csv) repeats the divide-level clamped control with the physical offset. Lookback is the maximum number of preceding weeks replayed with current weights at each update. With gradient enabled, gradients also extend through the replayed weeks. Only the current week's targets enter the loss. The extra history uses dropout off. The zero-week control reproduces the original scores.

[Predictor moments](moments.csv) compares normalizing the weather and terrain with equal support for each divide against equal support for each basin and weights proportional to divide area within a basin. The same seed, labels, chronology, scales and clamped head are used within each pair. The pair key is the station count, seed and scale.

## Epoch selection is distinct from spatial transfer

[Selection sensitivity](selection.csv) reconstructs alternative decisions on a fixed prediction history. The reference error q is mean paired squared error in depth divided by (σ + 0.1 mm/h)². The physical rule uses q. The root rule uses √q. The bounded rule uses q/(1+q). The nnse rule uses 1 − 1/(2 − NSE). The previous rule uses the historical σ + 0.1 S. Each selects the first minimum of the arithmetic mean across stations. The original full run contributes stored validation rows only.

The in rows use all stations for selection. For out rows each station receives the score from the epoch chosen by omitting just its validation series from the decision. The station participated in fitting in both cases. Agreement is the fraction of omissions that kept the all-station choice. The epoch column always gives the all-station choice. Maximum fraction is the largest individual share of the all-station criterion at that choice. Comparisons across families and seeds share observations and are descriptive.

## Routed tests use independent networks and a shared LSTM

[Routed history](routed.csv) gives each candidate's fitting and validation medians, pass counts, loss, correlations, clipping and dry-window counts, maximum absolute balance residual in m³ and seconds per epoch. The four and eight suffixes specify the source networks in the design. The base prefix denotes the original schedule and original selection criterion. The nh prefix denotes the fixed physical offset for optimization and selection. Uniform means a pooled training denominator from the first step and fixed-offset selection. Official indicates the decision made by that recipe. Selected indicates minimum loss under common fixed-offset rescoring. The online mean loss uses varying weights. Cross-recipe comparisons use the frozen common loss or gauge statistics.

[Local and routed water](outlets.csv) replays the selected network with dropout off. The local series weights hourly divide depths by their incremental areas, then divides by total area. The routed series uses the sum of terminal face discharges converted to hourly basin depth. Delta subtracts the local result from the routed result at the same gauge. This comparison leaves the entire optimization history in place.

The [synthetic summary](synthetic.csv), [gauge scores](synthetic_gauges.csv) and [hidden local scores](synthetic_divides.csv) use the exact teacher in [verify_distributed_learning.py](../../../scripts/verify_distributed_learning.py). Both CPU fits use the same seed, storms and channel geometries. The two fitted networks and the third network all have future test periods. Old uses revision 0e85421 and its default gauge weights. Fixed uses the revised physical offset. This synthetic comparison has six fitting gauges and five spatial test gauges.

[Study loading](loading.csv) records individual load times over the original source cases. Each load checked its data signature outside the timer. Measurements share the machine with active CPU and GPU controls. Compare these timings with the [input audit](../../inputs_iteration.md) and [routing audit](../../routing_iteration.md).

## The staged pilot trades early routing work for local depth updates

[Selected comparisons](selected.csv) contains one row per routed prototype. Each row gives skill at the chosen epoch, the common validation loss and diagnostics accumulated over all routed updates. The four- and eight-network tests use 52 windows per epoch. `base`, `nh` and `uniform` have 468 routed updates each. The `warm` variants have 468 signed local updates followed by 156 routed updates. A missing seed suffix means 101. The `warm_902` runs repeat the same procedure with a different seed. The `warmfixed` variants use the fixed gauge offset for routed optimization. All staged variants reinitialize Adam for routed updates at one tenth of the usual rate. Their first-stage denominator is S. Their selected weights always come from a routed epoch.

The [initial replay](initial_routing.csv) applies the nonnegative head and routing immediately after the ninth local pass. It was a diagnostic in the prototypes. `seconds_including_init` sums initialization and recorded epoch times, including this extra replay for staged prototypes. The [validation figure](validation.png) uses cumulative times at the end of each epoch and adds initialization time to the staged trace. The outlined points use each recipe's own selection criterion. The two panels summarize the same eight gauges. The two medians can come from different gauges.

[Initialization history](pilot_initialization.csv), [routed epochs](pilot_history.csv), [fitting scores](pilot_fitting.csv) and [validation scores](pilot_validation.csv) come from the first integrated experiment. This implementation collects fitting metrics while spinning up for validation. It omits the extra pre-update replay. Each validation CSV has one row per gauge and epoch. The order within each epoch matches the first eight rows of the design. Loss in the initialization history uses linear output, fixed normalization, dropout and changing model weights. Validation reports use fixed weights and a nonnegative local output. Timers measure the optimization and evaluation loops. They exclude loading the studies, setting up the CUDA meshes, writing epoch packages and simulating the spatial probes.

In the [GPU and CPU controls](initial.csv), `local` uses a signed divide head with the gauge-specific offset, `local-pool` uses a signed divide head with the pooled scale, and `local-clamp` fits a clamped head with the gauge offset. `lump` is the signed basin-average control with the gauge offset and independent basin-scale input moments. The matched comparison uses `device=cuda` and `weight=last`. Final-week weights are selected by the earliest minimum across nine frozen validation scores. The [dropout tests](dropout.csv) compare mask probabilities 0.1 and 0.4 in the clamped divide runs with no channel.

The [replay benchmarks](replay_timings.csv) time two full frozen runs per implementation using the original four- and eight-gauge selected weights. The old implementation is the starting revision. Serial uses the revised CUDA channel kernel with serial evaluation of each CPU LSTM. Workers uses that kernel and up to four CPU workers with one intra-op thread. Each digest covers the validation discharge sequence and local runoff totals in network order. The GPU is synchronized at both ends. These timings include the entire spin-up. See the [routing diagnostics](../../routing_iteration.md) for separate wet-window measurements of the forward and reverse solver.

## The spatial tests use the same four independent networks twice

[Spatial scores](spatial.csv) and [summaries](spatial_summary.csv) use two consecutive 4,368-hour blocks without resetting recurrent or hydraulic state. `space` shares the validation calendar of the eight fitting sites. `space_time` starts the next hour and extends beyond all dates used for model selection. Both come from the historical fitting archive. Only four distinct spatial cases are present. The hourly records, valid-hour masks and paired observations agree across all six models. These development checks cannot establish skill on the original spatial holdout.

The `production` label in these tables denotes the integrated seed 101 pilot, with no operational deployment implied. `warm_902_eight` is the frozen second-seed comparison. `8-101-lump-cuda` and `8-902-lump-cuda` are the separately fitted basin-average controls. `base_eight` and `nh_eight` are direct routed runs. The 48 scores were recalculated from the saved hourly series with independent sums of squares and volume totals. The paired pilot additionally reports the [distributed and lumped station scores](paired.csv) and [lumped history](lumped_history.csv) directly from the checked-in command.

The [error components](error_components.csv) use Pearson correlation r, the ratio k of simulated to observed population deviations and the standardized difference d between simulated and observed means, divided by the observed population deviation. On the paired hours, 1 − NSE equals (1 − r²) + (k − r)² + d². The columns `shape_error`, `variability_error` and `mean_error` contain these respective terms. This is an algebraic check on prediction errors. Low correlation can have several causes, including event timing or a different shape.

The [probe routing check](probe_routing.csv) holds the selected distributed parameters, weather, terrain scaling and valid hours fixed. It compares the following calculations.

1. Apply the same LSTM once to basin-average elevation and slope. This measures the sensitivity of a fixed set of distributed weights to aggregation. The separately trained lumped control has its own fitted weights and moments.
2. Apply the LSTM to each divide. Multiply each nonnegative depth by incremental area in km², sum over the upstream network and divide by 3.6. This is the instantaneous sum of lateral inflows in m³/s.
3. Compare that sum with routed gauge discharge. The absolute shift in m³/s is the magnitude of the difference between the two paired means. The shift in percentage points is the absolute difference of volume biases. Partial records and different storage at the boundaries can affect this comparison.

[Daily increments](probe_daily_mm.csv) supply the [cumulative depth plot](probe_volume.png). Convert each paired hourly discharge to mm with 3.6 divided by the modeled upstream area in km². For each day sum all available increments for the gauge and both models over the same observed hours. Within each panel, plot the cumulative sum by day. Days without observations have gaps and shaded backgrounds. Accumulation resumes with the last available total. Every panel has its own vertical scale and starts a new sum. The slope of a curve indicates how rapidly water accumulates. The end-of-period vertical differences give signed volume errors in depth units. The plotted daily totals reproduce all sixteen paired percentage biases within rounding.

## The paired repeat checks the same model choices

The [second initialization trace](paired_initialization.csv) and [second routed history](paired_history.csv) cover a fresh execution of the integrated command with seed 101. The model selection objective and retained epoch for each control were fixed in advance. Only the short pilot runs the lumped optimization. The distributed checkpoint can be resumed. An interrupted comparison repeats the seeded lumped fit.

The [CPU and GPU comparison](lumped_precision.csv) reports the nine candidate validation losses, median NSE and pass counts under both devices for both lumped seeds. Lumped training and epoch selection use the GPU. The distributed model runs its frozen LSTM on CPU and its channel solver on GPU. All spatial evaluations use CPU LSTM outputs. The device comparison replays saved lumped states without retraining and uses the same measurements, area conversions and masks.

The pilot protocol records the source and probe IDs, both dates separating periods, the model digests and the SHA-256 checksums of all eight time-series files. A probe's ordinary case signature covers its input data through the first period. The series checksums cover both sets of predictions and both observation periods. The second block of weather is outside the case signature. Retain the original weather archive to reproduce the later predictions.

The [pilot BMI check](pilot_bmi.csv) exercises the selected epoch 3 OWP export from the paired repeat. At each of the eight source gauges, take the highest and lowest elevation divides and start a 168-hour window 72 hours before the largest fitting precipitation, clipped to the fitting interval. Initialize recurrent states to zero. Compare a single NeuralNgen batch with sequential updates of the local NOAA-OWP BMI at each hour. The table reports maxima of absolute depth and lateral discharge differences, then absolute final hidden and cell state differences. Every element passed an absolute tolerance of 2 × 10⁻⁶ plus a relative tolerance of 10⁻⁵. The export is shared across all 16 divides.
