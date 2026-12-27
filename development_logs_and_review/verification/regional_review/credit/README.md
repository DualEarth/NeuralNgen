# Closed output gates mainly affect small measured flows in the decade pilot

The shared OWP LSTM produces signed depth, then clips it at zero before routing. A clipped divide can receive no local training gradient while other divides still influence the gauge. A gauge can also keep receiving a signal from earlier routed runoff after current local production has stopped. These checks on December 27, 2026 separate both effects. They use the [original plan](PLAN.md), eight source networks and 116 contributing divides. The [short pilot](../updates/README.md) used a different fitting clock.

## The replay reconstructs every observed fitting window

The carried decade trial used weather beginning October 1, 2000. Fitting began October 1, 2001 and ended September 30, 2011. Every pass includes 522 balanced windows of 167 or 168 hours. The procedure advances the boundary once per target, carries both hidden and cell state through the chronology and differentiates the preceding 336 hours together with each target. Runoff passes through the original frozen three-layer approximation to hydraulic routing. Each divide uses its own elevation and slope. All divides within one gauge use the same hourly precipitation and temperature. Head dropout during fitting has probability 0.10. Production activation is a nonnegative clamp.

For station i, let Nᵢ be the count of valid fitting hours and σᵢ the population standard deviation of observed depths over those hours. For a target week W containing valid pairs of predicted and measured depth rates q and y, the contribution to one joint training loss is

    Lᵢ(W) = 522 / (8 Nᵢ) × Σₜ∈W [(qᵢₜ − yᵢₜ) / (σᵢ + 0.05 mm/h)]².

A fully missing station-week contributes zero. The joint loss sums the eight terms. At fixed predictions averaging the joint loss over all 522 windows gives each gauge equal weight after this scale normalization. Using the same scale for the frozen comparisons below keeps the reported quantity consistent across modes.

The original experiment saved [model weights](../../regional_trials/search.py) at passes 3, 7, 10 and 14. The [CPU reconstruction](../gate_audit.py) uses each actual weight set throughout a fresh chronological pass. It includes each upstream divide in its original gauge's derivative, with the same area fractions, target masks and travel kernels. The four deterministic replays reproduced the 32 archived gauge fitting scores to within 0.000006 NSE and 0.0041 percentage points of volume bias. The comparison files are [pass 3](frozen_3_screen.csv), [pass 7](frozen_7_screen.csv), [pass 10](frozen_10_screen.csv) and [pass 14](frozen_14_screen.csv).

At each archived checkpoint the script also applies two independent dropout masks to the reconstructed recurrent outputs, redrawn at every divide, hour, hidden feature and window. It retains hidden state and uses the ordinary deployment clamp. The masks reuse common random numbers across checkpoints. A separate experiment below measures training dynamics on CPU.

## The local derivative separates routing from head closure

Let z denote the signed depth in mm/h, x = max(z, 0) the local routed input and L one station's contribution to the weekly normalized loss. Write λₜ = ∂L/∂qₜ for the outlet derivative. The causal marginal response K depends on divide and the local depth layer at emission. For every upstream divide d with area fraction w and emission hour s, the derivative with respect to x is

    ∂L/∂x(d,s) = w(d) × Σₜ K(d,layer(d,s),t−s) λₜ.

The sum includes valid observations with lags 0 through 335 hours. The earliest hour of the 336-hour overlap can still affect the recurrent state after direct routing eligibility ends. The signed-output derivative equals this value at z ≥ 0, and zero at z < 0 under the deployed clamp. Every check uses both sides of this operation. A zero derivative on every signed depth implies zero derivative on the shared parameters for that gauge. With dropout disabled, the script independently calculates the full parameter vector for every observed gauge-week and verifies exact agreement on zero status. The dropout and online checks additionally use the final linear bias derivative, the signed derivative sum times the model output scale, to witness nonzero parameter signal. If the sum cancels exactly, the gradient with respect to the readout weights provides a second check.

For each observed hour the calculation opens a unit perturbation on every available signed input at once. The resulting sum of active causal coefficients Jₜ is nonnegative. It gives the hourly sensitivity to a common additive perturbation. A separate convolution restricted to earlier emission hours isolates the part predating the target window. The script checks the identity Σₜ λₜ Jₜ = Σd,s ∂L/∂z(d,s). It reports Jₜ ≤ 10⁻⁸ as weak access to active outputs and magnitude at most 10⁻¹² mm/h as negligible projected flow. These are numerical cutoffs. The analysis distinguishes physically available local output, eligibility under travel time and a nonzero residual.

## Zero-gradient weeks represent 0.12% of measured depth at pass 14

Among 4,176 possible gauge-weeks, 3,790 have at least one observation and 3,218 have positive measured discharge at least once. A case means one gauge and one target week. All calculations below use the same records. The observed depth share sums depths in mm across gauges after dividing discharge by each total drainage area. The loss share divides the affected normalized weekly loss by the total over all cases. Both quantities describe the eight source networks. The [summary table](frozen_summary.csv) uses draw 0 for deterministic replay and draws 1 and 2 for sampled masks.

| Pass | Positive weeks with zero gradient | Share of positive weeks | Share of observed depth | Share of normalized loss | Positive weeks with weak gradient |
|---|---:|---:|---:|---:|---:|
| 3 | 107 | 3.33% | 0.298% | 0.038% | 310 |
| 7 | 171 | 5.31% | 0.143% | 0.023% | 353 |
| 10 | 220 | 6.84% | 0.165% | 0.027% | 396 |
| 14 | 210 | 6.53% | 0.120% | 0.025% | 371 |

The weak category includes every full parameter gradient with norm at most the larger of 10⁻¹² and 10⁻⁷ times the largest gauge norm in that step. It includes exact zeros. At pass 14 the weak group represented 0.345% of total measured gauge depths. Every zero-gradient positive case at all four checkpoints had a nonzero derivative at the routed input x. The clamp removed that derivative. At passes 7, 10 and 14 all signed outputs were strictly negative across the entire causal history in every such case. At pass 3 all but one had complete closure.

At pass 14, 337 more gauge-weeks had an exact match to an all-zero record. In 197 positive cases current local depth was zero throughout the week while earlier routed inflows preserved gradient signal. A training diagnostic that counts only current runoff misses this contribution. The two independent 10% dropout samples at each checkpoint gave every positive gauge-week some signed-output derivative. The shift in expected runoff under this same operator is documented in the [head dropout assessment](../README.md).

## Three outlets account for all completely blocked positive weeks at pass 14

The [per-station output](frozen_gauges.csv) gives the following deterministic results. The last column counts the measured depth share in positive observation hours with weak access, including observations within weeks that retained some gradient.

| Gauge | Observed weeks | Positive weeks | No gradient in positive weeks | Share of depth in blocked weeks | Share of depth in weak hours |
|---|---:|---:|---:|---:|---:|
| 01170100 | 470 | 470 | 0 | 0 | <0.001% |
| 02395120 | 509 | 509 | 13 | 0.693% | 4.467% |
| 02465493 | 522 | 522 | 0 | 0 | 0.042% |
| 03455500 | 522 | 522 | 0 | 0 | 0.001% |
| 08050800 | 208 | 115 | 0 | 0 | 0.490% |
| 08082700 | 519 | 195 | 39 | 0.758% | 2.885% |
| 09508300 | 522 | 385 | 158 | 0.994% | 6.451% |
| 11451100 | 518 | 500 | 0 | 0 | 0.005% |

At pass 14, 40,488 of the 505,459 positive observation hours had no open local head anywhere in the preceding 336-hour support including the current hour. Another 37,724 had at least one open head with total routed gain at most 10⁻⁸. These sets represent 8.01% and 7.46% of positive hours but only 0.194% and 0.580% of observed depth. The second count includes effectively exhausted tails from old inputs. The current weekly loss may still have a nonzero gradient from other hours.

## Every divide receives some gradient

A divide-week is counted as blocked when all its signed-output derivatives are zero over the current target plus overlap. The [divide-level summaries](frozen_local.csv) restrict the denominator to weeks with positive observed discharge at the corresponding outlet. At pass 14, 7,024 of 45,165 divide-weeks were blocked in deterministic replay, 15.55%. Weighting each by its divide area fraction gave 12.91%. Additionally weighting by the observed depth of its gauge gave 0.439%. The corresponding raw dropout counts were 243 and 218. Every divide received some gradient at every archived checkpoint during at least one positive gauge-week.

The largest blocked fraction at pass 14 was 62.34% at cat-2718419 upstream of 09508300. That describes sensitivity to the observed outlet. Local discharge observations would be required to assess whether a particular dry divide was modeled correctly. Per-divide files cover [pass 3](frozen_3_divides.csv.gz), [pass 7](frozen_7_divides.csv.gz), [pass 10](frozen_10_divides.csv.gz) and [pass 14](frozen_14_divides.csv.gz).

## Prior inflow sustains discharge after local production stops

[The timing calculation](../gate_pathways.py) takes the saved local predictions from the [independent pass 14 replay](../../regional_trials/independent.py). It verifies the model identifier, divide order, chronology, area-weighted sum of local depths and number of observed hours. All three calculations use the same incremental input sequence. The first directly sums local depth with area weights. The second applies the training projection. The third reads the five-minute t-route calculation from the same archive and converts hourly discharge back to catchment-average depth. This second reconstruction of the projection agreed with the first on the count of negligible predictions.

[The table](flow_totals.csv) counts modeled rates at or below each threshold during the 505,459 positive measured hours. The first threshold isolates numerical zeros. The other two illustrate the dependence on a chosen small flow scale. The comparison concerns low-flow occurrence. Timing and magnitude errors require separate metrics.

| Threshold, mm/h | Immediate lateral sum | Training projection | Five-minute t-route |
|---:|---:|---:|---:|
| 10⁻¹² | 101,403 | 76,906 | 50,251 |
| 10⁻⁵ | 102,063 | 87,034 | 68,398 |
| 10⁻³ | 134,230 | 125,774 | 121,298 |

Among the 76,906 projected numerical zeros, 273 hours had current lateral input above 10⁻¹² mm/h. Another 714 most recently had such input one to 24 hours earlier. For 35,431 hours the last input was 25 to 335 hours earlier. The remaining 40,488 had no input above threshold within the 336-hour support. The projection supplied discharge above threshold on 24,770 positive observed hours with negligible current input. The two routed series imply different recession durations for identical input. At the numerical threshold the projection missed 0.755% of the total measured depths during positive flow. The corresponding t-route fraction was 0.298%.

## A few gauges supply most of the gradient magnitude

The [concentration calculation](../gate_concentration.py) gives each active gauge a share proportional to the Euclidean norm of its exact parameter gradient. The reciprocal of the sum of squared shares gives an effective gauge count. Equal magnitudes at k active gauges give k. A single dominant gauge brings the result toward one. [The median effective count](concentration.csv) fell from 2.88 at pass 3 to 2.46 at pass 14. At pass 14, seven gauges had labels in the median week, six had nonzero gradients, and the leading gauge supplied 55.32% of the summed magnitudes in the median week. One gauge supplied over half in 305 of 522 weeks.

The 38 largest gauge-week gradients contributed 48.16% of the summed norms before clipping at pass 14. Global clipping multiplies all gauge gradients in a given week by the same scalar. This preserves their within-week proportions while changing relative weights across weeks. An independent bound follows from the triangle inequality. If S is the sum of the gauge norms in one week and M the largest, the norm of the vector sum lies between max(0, 2M − S) and S. These bounds give a feasible interval for the common clipping factor. To bound the share of a given subset, compare its clipped numerator with a proposed share times the clipped total. The difference is linear in each factor and its extrema occur at interval endpoints. Bisection gives [a pass-wide interval](concentration_gauges.csv) for each gauge. For the original 38 large gradients, the share after clipping must lie between 11.62% and 18.20%.

## Adverse directions have small first-order effects

An [independent vector replay](../gate_vectors.py) reconstructed every observed week of pass 14 at fixed weights. Each derivative included all 66,655 LSTM and head parameters. The result matched all 11,370 archived loss terms and zero-gradient indicators across the deterministic replay and the same two mask histories. The 3,790 deterministic norms also matched. The calculation verified the earlier triangle bounds for all eight gauge shares.

Let gᵢ denote one gauge's parameter gradient and G their vector sum for that week. The clipping multiplier at the ordinary cap is c = min(1, 1 / (‖G‖ + 10⁻⁶)). The share after clipping sums c‖gᵢ‖ over selected rows and divides by its sum over all rows. The largest 38 deterministic gradients supplied 13.63% of this magnitude after clipping. [At gauge 08050800](vector_gauges.csv), the fraction fell from 24.82% before clipping to 4.80% afterward. For 01170100 it rose from 13.28% to 21.75%.

The first-order gain for a small step in direction −cG is c gᵢ·G. Negative values identify weeks when the common direction locally increases that gauge's loss. The [direction counts](vector_summary.csv) use gradients above the weak threshold. The pair column counts negative dot products among supported gauge pairs in the same week. Each percentage weights all its eligible cases equally.

| Replay | Weeks clipped | Opposed gauge-weeks | Opposed share | Weeks with opposition | Opposed pairs |
|---|---:|---:|---:|---:|---:|
| Deterministic | 69 | 789 / 2,955 | 26.70% | 419 / 522 | 45.85% |
| Dropout draw 1 | 70 | 1,498 / 3,788 | 39.55% | 518 / 522 | 51.21% |
| Dropout draw 2 | 69 | 1,495 / 3,790 | 39.45% | 517 / 522 | 51.49% |

Requiring 84 valid hours in addition to gradient support changed the three percentages of opposed gauge-weeks to 26.45%, 39.51% and 39.38%. The deterministic opposed records contained 14.58% of total observed depths and 2.55% of normalized loss.

The [magnitude calculation](../gate_effects.py) includes every gradient, including weak ones, and checks that the sum of gᵢ·G over gauges equals ‖G‖² each week. Summing the absolute values of all [adverse first-order changes](effects.csv) and dividing by the sum of all favorable ones gave 0.22% without clipping and 0.91% with clipping in deterministic replay. Each dropout realization gave about 0.92% after clipping. The signed sums were favorable for [all eight stations](effects_gauges.csv) in all three replays. A large fraction of opposed directions can coexist with small effects on the residual objective.

The [weekly aggregate cosine](vector_agreement.csv) between deterministic and masked gradients had medians of 0.9964 and 0.9961. It was negative in five and three weeks respectively. For each mask history, summing the deterministic gain along the clipped sampled direction and dividing by the gain along its own clipped direction gave [99.41% and 99.40%](effects_cross.csv). These represent local sensitivity at fixed recurrent boundaries. A finite Adam step also depends on the gradient history, per-parameter scaling, curvature and subsequent changes in carried state. The [actual constrained optimization experiment](../updates/README.md) measured those consequences separately.

## Blocked weeks account for 0.11% of depth in the first CPU pass

The [training audit](../gate_fit.py) ran the first two CPU passes for seeds 101, 902 and 2026. It used the original 14-pass cosine schedule, with rates of 0.002000 and 0.001976 on these two passes. Each step included every station with labels in its target week. Adam used the joint gradient after clipping. The model dropped 10% of readout features in expectation. Gauge-specific derivatives come from separate blocks of the gradient of the vector of signed local rates. Each divide in this pilot contributes to just one gauge. This makes the split exact before the shared model transforms these derivatives into parameter updates.

Each entry below combines 3,218 positive gauge-weeks per seed. The columns for depth and normalized loss average the three seed-specific percentages. Each [observed trajectory](fit_summary.csv) has 522 updates. No step across these 12 passes had a zero aggregate gradient. The first ordinary row includes individual seed counts of 1, 55 and 28, in that order. The second ordinary row has 0, 20 and 21. Every blocked positive case across all four rows had a nonzero derivative at the clamped runoff input, followed by zero derivative at the signed depth.

| Initialization | Pass | Blocked positive gauge-weeks | Share of positive gauge-weeks | Share of depth | Share of normalized loss |
|---|---:|---:|---:|---:|---:|
| Ordinary | 1 | 84 / 9,654 | 0.87% | 0.1112% | 0.0111% |
| Ordinary | 2 | 41 / 9,654 | 0.42% | 0.0268% | 0.0026% |
| Pooled mean | 1 | 92 / 9,654 | 0.95% | 0.0752% | 0.0133% |
| Pooled mean | 2 | 44 / 9,654 | 0.46% | 0.0539% | 0.0143% |

The [gauge records](fit_gauges.csv) include occasional closures at wetter sites during optimization. At seed 902 in pass 1, 16 blocked weeks at 02465493 accounted for 33.77 mm. [Divide coverage](fit_local.csv) varied across the first ordinary passes. The fraction of blocked divide-weeks associated with observed positive discharge ranged from 0.83% to 4.31%. It ranged from 0.044% to 0.614% after weighting by divide area fraction and measured gauge depth. All 116 divides received a signal during at least one positive week in each pass.

## Moving loss falls as frozen predictions worsen

The [moving loss](fit_epochs.csv) averages the 522 weekly losses calculated during optimization, with dropout, changing parameters and a state inherited from preceding steps. The [frozen loss](fit_scores.csv) uses one weight set, warm-up from October 2000 and continuous inference through September 2012 with dropout disabled. It averages squared depth errors over each station's observed hours, divides each mean by the squared fitting scale and averages stations equally. Fitting and the following year are scored separately. The following year runs from October 2011 through September 2012 on these same eight source gauges. A joint pass requires hourly NSE ≥ 0.5 and absolute volume bias ≤ 25%.

| Ordinary seed | Moving pass 1 | Moving pass 2 | Frozen fit 1 | Frozen fit 2 | Following year 1 | Following year 2 |
|---|---:|---:|---:|---:|---:|---:|
| 101 | 0.3777 | 0.3355 | 0.3283 | 0.5066 | 0.1176 | 0.3174 |
| 902 | 0.3864 | 0.3435 | 0.3319 | 0.4107 | 0.1399 | 0.2424 |
| 2026 | 0.3904 | 0.3349 | 0.3566 | 0.4891 | 0.1410 | 0.3003 |

Each seed improved the moving objective and worsened the two frozen scores. The median absolute following-year volume bias across gauges rose from 54.60% to 196.06% at seed 101. These early endpoints show why checkpoint assessment requires a complete frozen replay. They precede the first archived candidate at pass 3.

## The pooled mean initialization gives mixed outcomes

The alternative initializes the linear head weights and bias at zero, producing the positive mean fitting depth at every divide. This removes the recurrent gradient on the very first update. Ordinary head fitting begins immediately. Subsequent steps allow the recurrent layers to adapt. Both paths used the same recurrent initialization and random stream, verified by a random state token on every update.

In the first pass the alternative improved fitting NSE on 3 of 24 [matched pairs of gauge and seed](fit_paired.csv) and increased mean frozen fitting loss from 0.3389 to 0.3941. At the planned second endpoint it improved fitting NSE on 12 of 24 pairs and following-year NSE on 13 of 24. Following-year mean loss fell from 0.2867 to 0.2482. The improvement came from seed 101, with higher loss at both other seeds. Median paired absolute bias increased by 3.06 percentage points and both paths met the following-year joint criteria on 2 of 24 cases. Retain ordinary initialization.

## Weather compression preserves the optimizer trajectory

The [small controls](../gate_checks.py) compared four analytic emission and travel patterns with the full Jacobian. The [first eight updates](prefix.csv) matched the production training pass exactly in gradients, model parameters, first and second moments and CPU generator state. Repeating updates 2 through 8 after restoring the first snapshot also gave exact agreement. The short experiments for [a missing week](../panel_match.csv) and [one-step effects](../one_step.csv) reproduced their original CSV files byte for byte after the weather cache changed.

The [full production comparison](../gate_panel.py) used one weather record per source gauge and expanded each requested window to the original 116 rows. The development control used the full weather array. Every weather read matched exactly, including warm-up. All 522 update tokens matched at seed 101. The [largest discrepancy](compressed_pass.csv) from the stored decimal CSV across 3,790 individual gauge losses was 3.18 × 10⁻¹¹. Frozen fitting and following-year results agreed within 1.81 × 10⁻¹¹ NSE and 2.00 × 10⁻⁹ percentage points of bias.

The production [signal monitor](../../../../scripts/owp_diagnostics.py) requires positive runoff and an absolute routing derivative above 10⁻⁸ of the maximum absolute derivative for that divide and window. It suppresses negligible values associated with the frequency-domain convolution. It marked 53,481 active divide-weeks across all observed weeks, versus 54,634 under the exact test for any nonzero signed derivative. Weighting by area and observed outlet depth, [the fraction of missed observations](signal_comparison.csv) increased from 0.0442% to 0.3121% under the operational threshold. Every divide passed the operational threshold at least once.

Three cases in these experiments required the weight derivative check. One came from ordinary fitting and two from the higher clipping cap. At seed 2026 in the first ordinary pass, gauge 01170100 at week 360 had a signed derivative sum of zero and a sum of absolute values of 1.36 × 10⁻²⁰. The actual masked features gave a readout weight derivative of norm 2.91 × 10⁻²¹. The initial diagnostic halted on this case. The corrected witness used the masked feature vector when the scalar bias derivative vanished. Resuming from week 312 retained all preceding observations, optimizer moments, random state and recurrent state. The exact count classifies this numerical trace as nonzero. Its signed derivative magnitude is below the 10⁻¹² reporting threshold.

## Low-flow losses concentrate within two stations

The [weekly comparison](../gate_strata.py) uses weeks with at least 84 observed hours. Gauge-specific quartiles split the positive weekly mean rates in mm/h. [The boundaries](flow_boundaries.csv) include all observed hours in each weekly mean. Ties remain in the lower bin and fully dry weeks have their own group 0. These groups describe sustained discharge.

In [deterministic replay at pass 14](flow_strata.csv), the output gate blocked 170 of 1,570 weeks in the lower half of positive discharge, and 4 of 785 weeks in the upper quartile. The four upper-quartile blockages were divided equally between 08082700 and 09508300. In the first ordinary pass with dropout, no upper-quartile case among 2,355 across three seeds was blocked. Two were blocked in the second pass.

The [per-gauge calculation](flow_gauges.csv) gives separate results for 09508300 in deterministic replay. The median positive weekly mean there was only 0.000467 mm/h. Of 193 weeks in the first two positive quartiles, 124 lost the entire gradient. Blocked weeks accounted for 66.83% and 65.08% of observed depths in these two quartiles. The corresponding fractions at 08082700 were 38.41% and 25.03%. An outlet can have a small affected share of total volume and still lose most of its low-flow signal.

## A higher gradient cap reduces clipping and weakens the first frozen fit

The [paired sensitivity trial](../gate_caps.py) increased the global gradient norm limit from 1 to 5 for one CPU pass, keeping the ordinary model and learning rate. All pairs matched in initial loss, gradient norm and zero-gradient counts. The random state tokens agreed after each of 522 updates per seed. Clipping uses one common scalar before Adam updates its moments. A clipped week therefore affects all contributing gauges, including those with small errors.

At the ordinary cap, [236 to 257 updates per seed](cap_updates.csv) exceeded the limit. Their targets accounted for 67.51% to 69.79% of observed depth and 90.48% to 91.61% of moving loss. Across seeds the number of clipped updates fell from 746 to 115 out of 1,566 at cap 5. Among upper-quartile flow weeks, the fraction on clipped steps fell from 75.33% to 11.85%. Positive weeks with no derivative increased from 84 to 143 out of 9,654. Their average share of observed depth rose from 0.111% to 0.264%.

The [per-seed endpoints](cap_scores.csv) show three increases in frozen fitting loss and two decreases in following-year loss. A higher cap reduced the median gauge NSE at every seed in both periods. The last two columns report following-year medians across eight gauges.

| Seed | Fit loss at 1 | Fit loss at 5 | Following loss at 1 | Following loss at 5 | NSE at 1 | NSE at 5 |
|---|---:|---:|---:|---:|---:|---:|
| 101 | 0.3283 | 0.3784 | 0.1176 | 0.1480 | 0.051 | −0.264 |
| 902 | 0.3319 | 0.3523 | 0.1399 | 0.1225 | −0.025 | −0.200 |
| 2026 | 0.3566 | 0.3579 | 0.1410 | 0.1276 | −0.058 | −0.280 |

Averaged over the [24 paired cases](cap_pairs.csv), frozen fitting loss increased by 7.06% while following-year loss decreased by 0.12%. The fit joint pass count fell from three to one. The following-year joint count rose from zero to three. Gauge 08050800 passed at seeds 902 and 2026 and 11451100 passed at seed 101. Fourteen of 24 pairs improved their following-year NSE, with a median paired change of +0.032. This statistic computes each change before taking the median. It can differ in sign from changes in the individual seed medians above. The median paired change in absolute bias was +5.45 percentage points.

These outcomes favor retaining the ordinary cap of 1 for the current procedure. Cap 5 permits larger high-flow gradients. The early loss of fitting skill and mixed subsequent outcomes leave its value over a complete training schedule unresolved.

## Interpretation and limits

1. Retain the deployed head and clamp and start pilot fitting with the ordinary initialization. Track the share of measured depth and count of weeks without usable signal for each gauge and divide. Use the operational threshold to exclude negligible responses and the exact calculation to diagnose complete closure.
2. Separate temporal skill at fixed weights from weekly fit with dropout and inherited state. Evaluate the two joint thresholds per gauge, and verify the shortlist with the intended channel system. Check intermittent outlets separately because whole-record depth shares can conceal low-flow errors.
3. A complete path to an outlet permits a training effect. Shared parameters can change many other hydrographs in that step. The observed outlet alone cannot determine a distinct true hydrograph for each upstream divide, or uniquely separate catchment storage from channel travel time. These experiments evaluate access and directional sensitivity.
4. Fixed-weight diagnostics condition on the saved models and a history reconstructed under those weights. The two independent mask histories illustrate variability. Original weekly parameter and random histories were unavailable. CPU and GPU trajectories may diverge. The new matched fits cover early passes only. Their clock repeats across seeds, so the 24 gauge and seed pairs are dependent. All later dates used here are on the same pilot training sites. Formal temporal and spatial tests remain reserved.

## The audit reproduces from the saved source arrays

The scripts use the pilot station list, source plan, prepared networks and local files under `runs/regional_v11`. The required caches include `history`, `e3`, `tangents` and `trials/pilot_decade_carried_101_14`. The trial directory supplies four weight files, `config.json`, `screen.csv` and `external14` for the independent flow replay. The fitting scripts use CPU and write the recorded results in this directory. Repeating these commands replaces the corresponding diagnostic CSVs. The archived fitting trial is read-only in these scripts. Earlier raw tables can omit the later `weight_witness` field. The aggregator treats missing values there as zero and requires a positive witness if cancellation occurs.

```bash
cd "$HOME/NeuralNgen"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate neuralhydrology
v="$PWD/development_logs_and_review/verification"
q="$v/regional_review"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/scripts:$v/regional_trials:$v/regional_replay:$v/regional_router"

for pass in 3 7 10 14
do
    python "$q/gate_audit.py" "$pass"
done
python "$q/gate_concentration.py"
python "$q/gate_vectors.py"
python "$q/gate_effects.py"
python "$q/gate_pathways.py"
python "$q/gate_checks.py"
for seed in 101 902 2026
do
    for mode in base mean cap5
    do
        python "$q/gate_fit.py" "$mode" "$seed"
    done
done
python "$q/gate_panel.py"
python "$q/gate_summary.py" all
python "$q/gate_caps.py"
python "$q/gate_strata.py"
```

The long-running scripts `gate_audit.py`, `gate_vectors.py` and `gate_fit.py` save temporary progress files ending in `.pt` in the credit directory. To continue the same interrupted trial, append `--resume` to that exact invocation if its temporary file exists. Successful completion clears it. `gate_vectors.py --summarize` rebuilds the vector summaries from the compressed event records.
