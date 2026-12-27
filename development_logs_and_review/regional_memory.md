# Persistent state in the regional OWP runoff model

**Use chronological carry with two weeks of differentiable overlap and a dry check on every divide.** The original v10 model retained prior weather across weekly samples. Its training updates used increasingly stale boundary states. In the new candidate, every fixed-weight chronological boundary reproduced the uninterrupted reference. With updated weights, carry reduced median gradient error and upper-tail prediction drift in three controlled trials.

The exported pass-162 model also learned two self-sustaining runoff regimes upstream of the channel. A 13-week test with zero precipitation and fixed temperatures of 278 K and 288 K identified both. Total runoff in the third rainless year reached 1,133 mm in one divide and 5,878 mm in another. The evidence supports screening local outputs alongside gauge scores. It leaves the magnitude of any regional skill improvement to a separate training experiment.

## The fit preserves hour-by-hour history across shuffled weeks

The original OWP snow experiment has 41 source gauge networks and 2,348 divide rows. Each row receives the precipitation and temperature of its own basin and its own fixed elevation and slope. The [input inventory](verification/regional_memory/inputs.csv) verifies each case against the saved v10 fingerprint, including row order, pre-test weather, attributes and gauge records. The modeling clock has 33,600 hours through temporal validation. The calculation uses 913,496 valid training observations and 338,107 validation observations. The formal spatial holdout and subsequent test years play no role in these probes.

| Interval, UTC | Hours | Role |
| --- | ---: | --- |
| 1 Dec 2008 to 31 Dec 2008 | 744 | Initialize hidden and cell states from zero with actual hourly weather |
| 1 Jan 2009 to 30 Sep 2011 | 24,072 | Fit weekly targets, preserving the weather history of all divides |
| 1 Oct 2011 to 30 Sep 2012 | 8,784 | Measure temporal transfer after replay with fixed weights |

For a divide, the state just before hour t is the pair of 126-element vectors h and c obtained from all preceding weather and its fixed attributes. The model uses one shared single-layer LSTM. In [OWPLSTM.signed_runoff](../src/neuralngen/distributed/owp.py), weather and terrain are standardized in double precision, then the recurrent network runs in single precision. The [dropout layer](../src/neuralngen/models/ngenlstm.py) acts on the sequence sent to the linear projection. Hidden and cell states pass directly to the next time step. Training or deployment can clamp a negative prediction to zero after the projection. Neither dropout nor the clamp changes the state carried into the next hour.

The regional v10 entry point is [train_response](../scripts/owp_response.py). Its fitter is [response_fit._fit_arrays](../scripts/response_fit.py). Each pass first replays the archive chronologically with the pass-start weights and gradients disabled. The replay saves the hidden and cell states at the start of each training sample. A separate random stream permutes the weekly targets. Every sample retains the order of the same 2,348 divide rows. Weather from unscored periods participates in the replay. Each new pass starts at the beginning of the archive and recomputes all prefixes with the latest weights. This avoids joining September 2011 to December 2008 when reusing the data. Resume restores weights, optimizer, random state and permutation stream after a completed pass and rebuilds the prefixes.

The [window generator](../src/neuralngen/distributed/training.py) partitions the fit into 144 contiguous windows with boundaries at 744 + floor(i × 24,072 / 144). There are 120 windows of 167 hours and 24 of 168 hours.

* Passes 1 to 144 fit area-weighted signed divide runoff directly to gauge depth. The residual scale is the pooled training-depth standard deviation. Output dropout has probability 0.1. Each update differentiates through the 167 or 168 target hours.
* Passes 145 to 162 use nonnegative divide runoff and a fitted unit-sum 48-tap response at each gauge. Each gauge scale is its training-depth population standard deviation plus 0.01 mm/h. Dropout is off. Every cached start shifts back exactly 168 hours. The differentiable sequence spans 335 or 336 hours. The last 47 context predictions contribute to the first target by convolution. Earlier context still influences the target through the recurrent state.
* Both phases mask missing labels and divide each gauge's squared residual sum by its own count of valid training hours. The optimizer receives 144 times the mean gauge contribution for the selected window. The gradient norm is clipped to 1 before an Adam step. A week without any valid observations gets no optimizer step.

Validation uses the [regional replay](../src/neuralngen/distributed/training.py) at fixed weights. The spin-up begins at archive hour zero and tracks both the LSTM and channel states through every training hour. The same states continue through validation. Gauge labels measure errors only. The [scoring loop](../scripts/score_owp_snow.py) also advances one state per network and hands it from each chronological chunk to the next. The deployment [BMI implementation](../src/neuralngen/distributed/bmi.py) persists both LSTM components at hourly updates.

## A known two-year cell survives a year of missing labels

The [regression test](../tests/test_regional_memory.py) supplies two distinct one-hour impulses at archive hour zero to a one-cell version of the OWP model. The input and output gates are 0.5 and the forget multiplier is exp(−1 / 17,520). Subsequent precipitation is zero. A time tracer in temperature has zero weight. The test allows only three late labeled windows, freezes parameter updates and compares both states at their shuffled starts with the analytic decay. The cell before hour t equals 0.5 × tanh(pulse) × exp(−(t − 1) / 17,520).

Both phases retained the pulse to within the 0.2% tolerance for accumulated single-precision rounding. The tests also require nonzero precipitation derivatives at exactly the hours of each sampled sequence and zero derivatives through the detached prefix. This distinguishes the ability to carry a long-lived signal from the learning signal available for an individual update. A fitted forget gate can discard history quickly or sustain an erroneous state for years.

## A 4.38 km² divide can stay in a high-runoff state for years

The parent replay identified an anomalous contribution at gauge 11473900. Divide `cat-3309901` is 523.46 m above sea level with mean slope 179.41 m/km. The [controlled replay](verification/regional_memory/regime.py) compares that divide with the closest other row in this basin by Euclidean distance after standardizing elevation and slope with the model's training scalers. That row, `cat-3309877`, has elevation 574.96 m and slope 182.95 m/km. Both receive identical hourly meteorology. The small difference in incremental area influences downstream flux and has no effect on predicted depth.

The anomalous divide received 1,256.70 mm during temporal validation. Runoff divided by precipitation changed from 0.2421 at pass 72 to 0.0176 at pass 144 and 4.8746 at pass 162. At pass 162, median hourly runoff was 0.648 mm/h and the minimum across all 8,784 validation hours was 0.186 mm/h. Its largest absolute cell value rose from 869 on 1 March 2010 to 8,741 at validation start and 14,606 at validation end. These are dimensionless internal activations. Annual runoff can exceed precipitation through storage drawdown and external flows. The model's responses under controlled weather and state changes help identify the origin of this example.

| Intervention on the pass-162 divide | Validation runoff, mm |
| --- | ---: |
| Actual archive and original row | 6,125.90 |
| Actual weather, both recurrent states set to zero at validation start | 113.44 |
| Actual weather, both states copied from the neighboring terrain row at validation start | 2.75 |
| Original state, zero validation precipitation and actual temperature | 4,506.82 |
| Original state, zero validation precipitation and constant 288 K | 5,894.11 |
| Neighboring state, zero validation precipitation and constant 288 K | 0.00 |

The [individual interventions](verification/regional_memory/regime.csv) use identical meteorology after each historical perturbation. Increasing precipitation by 1% during 2009 alone reduced validation runoff to 2.61 mm. A 0.1 K increase during 2009 had essentially the same effect. The response is nonmonotonic. A 5% precipitation increase left the regime high. Increasing or decreasing slope by 5 m/km drove the runoff-to-precipitation ratio below 0.004, while either 1 m/km perturbation left it above 4.8. Removing the first 31 days, or prepending a synthetic extra year, each preserved the high regime. Changing the recurrent state alone at validation start switched the subsequent runoff trajectory with identical inputs, weights and future weather.

The [upstream OWP BMI](verification/regional_memory/regime_bmi.csv) at revision `9d21f2c` reproduced the high ratio of 4.8746 in 33,600 independent hourly calls for this divide. RMS depth disagreement with the batch replay was 0.0000255 mm/h. The comparison uses direct LSTM outputs before channel routing. A hydraulic solver cannot remove the cause of this failure. Its basin-wide signature can be small because the row occupies about 0.226% of the upstream area. The state swaps and synthetic weather are diagnostic interventions only.

![Direct runoff under terrain and state interventions](verification/regional_memory/regime.png)

Panel A shows each calendar month’s mean hourly depth multiplied by 24. The bars show the same conversion for basin precipitation. Panel B divides total validation runoff by total validation precipitation after each slope perturbation, replaying from the start of the archive each time. The dashed line is equality. Panel C sums all validation hours at the original terrain with each specified state or forcing change. The state controls use actual validation weather.

The [ten-year continuation](verification/regional_memory/long_dry.csv) tests whether the regime decays under sustained dry conditions. After a replay through September 2011, the same trained network receives zero rain and 288 K every hour for ten 365-day years. The anomalous trajectory yields 58,781.5 mm over 87,600 hours. Runoff averages 0.6701 mm/h in the first week, 0.6710 in the week ending day 30 and 0.6710 in the final week. The pass-72 model approaches 0.0199 mm/h and the pass-144 model approaches zero under the same test.

At pass 162, six forget-gate logits exceed 10 at the start and end under dry forcing, equivalent to multipliers above 0.99995. Five of those cells also have an input increment of magnitude above 0.25 with the same sign as the cell. The [gate calculation](verification/regional_memory/dry_check.py) uses both PyTorch bias vectors, both standardized input pairs and previous hidden activations in double precision. The [diagnostic](verification/regional_memory/long_dry.py) cross-checks the largest next-cell magnitude against an independent native forward step. The maximum absolute cell value reaches 73,211 by the end. The late dry rate remains high after clearing h alone, clearing c alone or clipping c to ±10 once at the start. Clearing both components or taking both from the other terrain row produced zero late flow. The result is consistent with feedback in the recurrent network maintaining the high-output regime. The finite test establishes persistence over its tested duration.

## Updating the weights can leave cached states stale

Three controlled CPU trials test sensitivity to changes in parameters between the start of a pass and a later update. The [trial code](verification/regional_memory/cache_drift.py) uses 116 divides in eight source networks, identified by the `PILOT` list in [inventory.py](verification/regional_memory/inventory.py). It retains v10 training scalers, actual weather, divide areas, gauge targets and the original fitted filters in refinement. Each trial takes one pass through the 144 windows, starting from seed-101 initial parameters, the pass-72 bundle or the pass-144 bundle. Respective learning rates are 0.002, 0.00105 and 0.0002. The optimizer moments begin empty in all three trials. CPU dropout draws, the eight-network subset and the fresh optimizer at pass 72 distinguish these probes from the archived run. The [optimizer records](verification/regional_memory/boundary_steps.csv) describe these probes only.

At steps 0, 18, 36, 72, 108 and 144, the [boundary audit](verification/regional_memory/boundary_audit.csv) fixes the current parameters, disables dropout, and differentiates the same masked residual with each of several boundary states. Six preselected target indices cover the fit. A *fresh* prefix replays all earlier weather at the current weights. A *cached* prefix reuses the state from the beginning of the pass. The *one* and *four* alternatives begin with an older cached state and replay one or four preceding balanced windows with current weights and gradients off. The *reset* control supplies zero hidden and cell states at the sample start. Step 144 shows accumulated drift before the next pass rebuilds all states. The production procedure discards this stale cache before another update. At step 0 all cached and replayed variants reproduced the fresh predictions and gradients exactly.

The [context audit](verification/regional_memory/context.py) independently chooses one target per six-window block using a fixed random seed of 311. For each of the 24 windows, sampled at two points along each trial, it recomputes the residual after retaining different amounts of differentiable history before the target. The shortest history includes zero hours during the signed fit or 47 hours during refinement so the 48-tap convolution has every required lag. Further probes retain exactly 168, 336 or 672 context hours. Only the target hours contribute labels. All fresh histories use the entire archive up to the differentiated segment and should yield the same outputs.

Gradient agreement is the cosine of two flattened parameter gradients before clipping. A value of one denotes parallel directions even if magnitudes differ. Relative error is the Euclidean norm of the difference divided by the reference norm. The state comparison holds the derivative length fixed and compares cached versus fresh histories. The truncation comparison holds the state fresh and compares each derivative against a 672-hour-context derivative. The combined comparison uses the cached derivative at the tested length and the fresh 672-hour reference. That reference is a sensitivity check. Its gradient norm reaches 10,403 for one target halfway through the initial pass, so longer differentiation can amplify instability. The [summary](verification/regional_memory/context_summary.csv) also reports the RMS shift in each predicted gauge series as a fraction of that gauge's training-depth standard deviation.


![Gradient agreement when changing the age of cached states and the length of differentiable context](verification/regional_memory/context.png)

Each point is the median across the same 24 weekly windows. Columns identify the initial weights for that trial. Rows identify the number of updates since the prefix cache was last refreshed. The curve for fresh states reaches one by construction at 672 hours.

| Trial at update 72 | Context in hours | Median cosine, stale vs fresh | Median cosine, fresh vs fresh 672 h | Gauge-weeks within 0.05 SD of fresh prediction | 90th percentile shift in SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Start at pass 72 | 168 | 0.727 | 0.967 | 40.6% | 0.459 |
| Start at pass 72 | 336 | 0.849 | 0.993 | 46.9% | 0.336 |
| Start at pass 144 | 168 | 0.893 | 0.964 | 76.0% | 0.108 |
| Start at pass 144 | 336 | 0.934 | 0.983 | 80.7% | 0.094 |

These percentages pool 192 gauge-weeks within each row, including unobserved target hours because the comparison uses model outputs only. The 0.05 SD diagnostic threshold describes the size of this shift. It does not define an acceptance criterion for runoff skill. At the end of the refinement trial two weeks of differentiable history brought 83.3% within 0.05 SD. At the end of the signed trial from pass 72 that fraction was 41.7%. In both trials the cosine comparing fresh two-week and fresh four-week context was at least 0.978 at the median. Improving prefix freshness can matter more than extending gradients to four weeks.

The first pass behaves differently. Halfway through, the combined cosine ranges from 0.070 to 0.118 across all four context lengths. A long derivative can become unstable under rapid early changes in weights. The same trial at step 144 has median combined cosine 0.732 at 336 hours. Keeping norm clipping, controlling early update size, and replaying enough current weather before a supervised target are distinct safeguards. None of these sensitivity experiments estimates how much gauge skill would change after retraining.

## A rain-free continuation identifies a severe local failure

The [dry census](verification/regional_memory/dry_check.py) replays the entire 24,816-hour spin-up and fitting interval of each source network with each saved model. The resulting 174,803,904 divide-hour values agree exactly with the independent batch archives. The stress test continues from the final training states with precipitation fixed at zero and temperature fixed at 288 K (14.85 °C). It requires no gauge targets and bypasses the channel. Each rate below is the average over the 168 hours ending on the stated day. A 365-day synthetic year differs from the 366-day validation interval used in the case study above.

| Pass | Rows > 0.10 mm/h on day 7 | Day 30 | Day 60 | Day 90 | Day 365 | Maximum day-365 rate (mm/h) | Day-365 rows > 0.05 mm/h |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 72 | 129 | 3 | 0 | 0 | 0 | 0.07387 | 44 |
| 144 | 82 | 0 | 0 | 0 | 0 | 0.05472 | 1 |
| 162 | 77 | 1 | 1 | 1 | 1 | 0.67102 | 1 |

The [aggregate results](verification/regional_memory/dry_summary.csv) and [individual divide records](verification/regional_memory/dry_divides.csv.gz) show why a short dry test needs time to drain the model's stores. All three day-30 flags at pass 72 occur in 03455500. By day 365 their rates range from 0.068 to 0.070 mm/h. A 0.10 mm/h flag at day 90 singles out the same extreme divide as at day 365 in these checkpoints. It misses smaller persistent outputs. A large absolute cell value is also an incomplete classifier. At validation start 8, 3 and 6 divides respectively exceed a maximum absolute cell magnitude of 1,000.

A [temperature sensitivity check](verification/regional_memory/dry_temperature.py) repeats the test at 278, 288 and 298 K with identical initial states. At day 30 the counts exceeding 0.10 mm/h at pass 162 are 1, 1 and 27. The anomalous divide alone exceeds 0.30 mm/h at all three temperatures. The stress forcing, duration and rate threshold are screening conventions. Real catchments may release water in rain-free periods. Passing this screen cannot establish local water balance, subcatchment runoff accuracy or unique parameter identification from an outlet record.

The [13-week comparison](verification/regional_memory/dry_temperature_summary.csv) identifies a second failure in cool conditions. At day 91, passes 72 and 144 have zero rows above 0.10 mm/h at all three temperatures. Pass 162 has two at 278 K, one at 288 K and one at 298 K. The extra cold-weather case, `cat-1016582` in 03456500, increases from 0.088 mm/h at day 30 to 0.127 at day 91. Its corresponding 288 K value at day 91 is 0.030. This divide's runoff-to-precipitation ratio in the actual validation year is 0.426.

The [follow-up experiment](verification/regional_memory/dry_followups.csv) continues every flagged divide at all three temperatures for three 365-day years, always with zero precipitation. In its third year `cat-1016582` produces 1,133 mm at 278 K. Divide `cat-3309901` produces 5,878 mm at 288 K. A practical screen branches from the state at the end of training into two dry continuations. It flags a divide if the mean depth in the thirteenth week exceeds 0.10 mm/h at either 278 K or 288 K. These branches use 4,368 additional forward hours per divide without routing. They represent 17.6% of the original 24,816-hour spin-up and fitting replay and can run together. The observed cases motivate this diagnostic. The two temperatures and cutoff need independent evaluation as a safeguard on new climates and models.


## Chronological overlap reproduces the uninterrupted trajectory at fixed weights

The newer candidate [one_pass and advance functions](verification/regional_trials/search.py) process weekly targets in calendar order with 336 preceding hours of differentiable context. For a target starting at hour t and containing n hours, the incoming state is just before t − 336. The code first runs n hours, then runs 336 more hours from the resulting state. The first segment's state remains connected to the second segment in the current derivative. The version handed to the next optimizer step is detached. Its time is exactly t + n − 336, the start of the next sample. This indexing matters because n varies between 167 and 168. Each target therefore differentiates through 503 or 504 hours. The score uses the last n hours of a 336-tap travel projection. The next sample reevaluates the overlapping 336 hours at the updated parameters.

The [boundary test](verification/regional_memory/carry_check.py) uses the eight source networks of the short-clock pilot, including 116 divide rows, and the pass-38 weights from `pilot_short_carried_101_51`. With dropout disabled, every incoming hidden and cell state matched the corresponding state from a complete chronological replay. All context and target depths agreed exactly over [144 boundaries](verification/regional_memory/carry_fixed.csv). At four windows covering both widths, the projected gauge depths agreed exactly with one unsplit LSTM call. The largest relative difference between gradients on the same residual was 0.0000114.

A second test samples the state passed by the actual chronological training loop. Each trial starts at initialization or from the pilot's pass-12 or pass-38 snapshot. It takes 144 Adam steps with fresh optimizer moments and the learning rate scheduled for the next pilot pass. Training uses its usual 0.1 projection dropout. The test captures weights and states immediately before 12 stratified weekly updates. At each target, dropout-free probes keep the parameters, weather, terrain, travel operator and target fixed. Only the incoming state varies. A chronological carry uses the live training state. The alternative substitutes the pass-start state at that time. The common reference recomputes all prior weather at the current weights.

Each trial yields 12 gradient comparisons and 96 gauge-week predictions per alternative. The [controlled comparison](verification/regional_memory/carry_audit.csv) isolates the state substitution along one trajectory. An entire training run with a different weekly permutation could follow different weights. The pilot uses its own training scalers and parameters. Pilot pass numbers are separate from the three archived 41-source v10 checkpoints.

| Pilot starting point | State | Median gradient cosine | Median relative gradient error | 90th percentile prediction shift in SD | Gauge-weeks within 0.05 SD |
| --- | --- | ---: | ---: | ---: | ---: |
| Initial weights | Carry | 1.000 | 0.002 | 0.0175 | 93.8% |
| Initial weights | Pass-start cache | 1.000 | 0.030 | 0.0426 | 89.6% |
| Pass 12 | Carry | 0.984 | 0.260 | 0.1193 | 77.1% |
| Pass 12 | Pass-start cache | 0.864 | 0.517 | 0.2392 | 61.5% |
| Pass 38 | Carry | 0.961 | 0.290 | 0.0262 | 93.8% |
| Pass 38 | Pass-start cache | 0.930 | 0.500 | 0.0723 | 87.5% |

The [summary](verification/regional_memory/carry_summary.csv) favors chronological carry with a two-week overlap for the next regional pilot. All three probes reduced median hidden-state drift, cell-state drift, relative gradient error and the 90th percentile prediction shift against the full replay. The near-unity median at initialization masks an individual chronological gradient cosine of 0.062. The [first pass](verification/regional_memory/carry_steps.csv) clipped 92 of 144 updates. Retain gradient clipping and monitor state drift during early optimization.

## A prior year can influence the forecast long after weather converges

The [weather intervention](verification/regional_memory/history_probe.py) uses all divides of 16 source networks. The eight-network pilot is supplemented by seven other source networks spanning different network sizes and the separately investigated 11473900 case. This targeted sample supports process diagnostics. Each frozen model starts from zero on 1 December 2008, consumes the real December and calendar 2009 meteorology, then receives alternative 2010 forcing. One variant replaces 2010 precipitation and temperature with the same 2009 calendar hours. Others increase 2010 precipitation by 20% or temperature by 2 K. A reset control zeroes h and c immediately before the first hour of 2011. The unmodified reference and an identical duplicate run in the same array. All rows receive identical future weather from 1 January 2011 onward.

For each gauge and time interval, the direct prediction is the sum of local nonnegative depths weighted by each divide's fraction of the upstream area, before channel routing. The direct response metric is the RMS difference between variant and reference divided by the reference direct runoff's population standard deviation over the full common 639-day period. A value of 0.01 represents an RMS change equal to 1% of one reference standard deviation. The separate local metric squares divide differences before area weighting to avoid cancellation. The [interval records](verification/regional_memory/weather_response.csv) also give unscaled hourly depth changes, cumulative depths, distances between states and normalization by observed gauge variability. Gauge observations contribute to that diagnostic scale only.


Across all 908 divides, the duplicate intervention produced zero change. Comparing the untouched trajectory to the separate batch archive over [432 interval volumes](verification/regional_memory/weather_control.csv) gives a maximum discrepancy of 0.000040 mm. The following medians use the same 16 gauges throughout. Every interval starts at its first listed elapsed day and stops just before its second.

| Pass | Days 1 to 7 | Days 28 to 84 | Days 84 to 182 | Days 182 to 273 | Days 365 to 548 | Largest response, days 365 to 548 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 72 | 0.8784 | 0.1433 | 0.0176 | 0.00109 | 0.000029 | 0.02601 |
| 144 | 0.6979 | 0.2191 | 0.0530 | 0.00458 | 0.000271 | 0.00145 |
| 162 | 0.6213 | 0.3261 | 0.0533 | 0.00371 | 0.000309 | 0.01760 |

The table shows the [previous-year weather substitution](verification/regional_memory/weather_summary.csv). At pass 162 the median response remains 0.326 standard deviations over days 28 to 84. Resetting h and c instead gives 0.440 over that interval. Thus one month of warm-up can leave detectable initial-condition effects. After a year of common weather the direct response falls below 0.01 standard deviations at 15 of the 16 networks. In 11473900 it reaches 0.0176 compared with a local response of 0.368 on the same denominator. The median response shrinks substantially over the first year while unusual internal trajectories can persist. Preserving history gives the LSTM the capacity for long memory. Whether it has learned a useful hydrologic process requires additional evidence.

One separate directional check sums the change in direct modeled runoff over calendar 2010 and the following 639 days and divides it by the added precipitation in 2010. All 48 gauge-checkpoint results increase under 20% more precipitation. The pass-162 ratios range from 0.060 to 0.834 with a median of 0.456. The positive regional response coexists with the nonmonotonic local response documented for `cat-3309901`.

## The upstream hourly BMI reproduces batch trajectories

For each of the eight pilot basins the [hourly audit](verification/regional_memory/hourly_bmi.py) picks the largest incremental divide by area before examining runoff. It runs the upstream OWP BMI from zero for 33,600 consecutive hourly calls at each checkpoint. Forcing and terrain match the batch reference. The test compares hourly runoff depth, checks volume flux as depth in mm/h times incremental area in km² divided by 3.6, and compares hidden and cell states at chunk ends. The [period summaries](verification/regional_memory/hourly_bmi.csv) cover 806,400 calls and 4,824 state comparisons. The largest absolute hourly depth difference is 0.0000266 mm/h. The largest period RMS difference is 0.000000407 mm/h. The separate two-row investigation in 11473900 adds 201,600 hourly calls. A model can reproduce its batch outputs accurately at deployment and still carry a physically implausible state.

The [reproduction guide](verification/regional_memory/README.md) includes a [decade candidate helper](verification/regional_memory/candidate_bmi.py) for the clock starting 1 October 2000. The short check ran 336 hours at eight sites with both an exported configuration and a pilot state dictionary. The pilot pass-14 check had a maximum error of 0.0000000272 mm/h. The full 105,192-hour audit of a future candidate remains a separate deployment check.

## Development record

All times below are UTC on 27 December 2026. The [scripts and evidence](verification/regional_memory/) use CPU workers with one thread per model. The probes generated no operational training run or changes to source weights.

| Time | Activity |
| --- | --- |
| 06:33 to 06:35 | Matched source signatures, row order, clocks and all three model digests. |
| 06:35 to 06:46 | Tested weather substitutions and reset controls on the first 15 source networks. Verified the two synthetic long-cell tests. |
| 06:43 to 06:55 | Ran controlled one-pass cache experiments from three starting weight sets. |
| 06:54 to 06:56 | Transplanted states, varied terrain and prior weather, and reproduced the extreme regime in upstream BMI. |
| 06:54 to 07:16 | Separated boundary drift and derivative truncation on 24 weekly targets per trial. |
| 07:00 to 07:30 | Tested the ten-year dry continuation and all 7,044 source checkpoint-divide combinations. Resumed the dry census from completed network records after two interrupted CPU sessions. |
| 07:27 to 07:49 | Verified fixed-weight chronological continuity and compared live carry with a pass-start cache at matched parameters. |
| 07:30 to 08:07 | Completed the 16-network weather panel at every checkpoint, checked 30-day and 13-week dry rates at three temperatures, and continued flagged states to three years. |
| 07:51 to 07:56 | Completed the broader hourly deployment comparison after correcting scalar area conversion in the diagnostic. |
| 08:07 to 08:10 | Added and checked the decade helper, rechecked the original benchmark after extracting its common comparison routine, and reviewed output counts and tests. |
