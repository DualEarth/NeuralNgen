# Runoff variability and routing shape the 41-gauge training response

December 26, 2026 · [Training dynamics](fit_dynamics.md) · Saved version 9 fitting records

The biggest differences in fitting skill track the variability and timing of runoff. The ten least variable rivers all missed the joint target. An equal gain in NSE receives over a thousand times as much reward at the most variable river as at the least variable one. Redistributing this reward can concentrate the gradient on a few intermittent streams. Each trial needs a count of simultaneous successes alongside its overall loss.

## Thirty-seven gauges improved and thirteen met both targets

The six completed epochs of `runs/owp_snow_distributed_v9` supply [246 routed training scores](verification/fit_diagnostics/routed_fit.csv). These cover 41 gauges on 2,348 divides. Seed 101 and nine passes on signed local depths preceded the first routed epoch. Each routed pass used the same 24,072 hours from January 1, 2009 through September 30, 2011 UTC, following 744 hours of December weather. The analysis uses 913,496 finite gauge-hours. Every check below uses fixed training observations and frozen models. The original run and spatial holdouts remain untouched.

| Epoch | Routed median NSE | NSE ≥ 0.5 | Absolute bias ≤ 25% | Both | Median absolute bias | Pooled depth loss | Clipped updates of 144 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.370 | 11 | 24 | 9 | 19.1% | 0.5395 | 71 |
| 2 | 0.399 | 14 | 27 | 13 | 18.1% | 0.5163 | 65 |
| 3 | 0.386 | 16 | 29 | 14 | 16.1% | 0.5043 | 60 |
| 4 | 0.396 | 16 | 29 | 14 | 14.8% | 0.4964 | 62 |
| 5 | 0.415 | 16 | 28 | 13 | 15.6% | 0.4914 | 61 |
| 6 | 0.418 | 16 | 28 | 13 | 15.4% | 0.4861 | 60 |

From epoch 1 to 6, NSE rose at 37 gauges and absolute volume bias fell at 26. NSE declined at 09484600, 11151300, 02350900 and 04213000. The training log records 379 clipped steps and zero steps with vanishing gradients across 864 updates. [Epoch totals](verification/fit_diagnostics/epochs.csv) distinguish the evolving online training loss from two normalizations of the same fixed-weight routed predictions. The saved `frozen_train_loss` uses the gauge scale. The optimizer used pooled depth throughout.

## Pooled loss gives less weight to rivers with low flow variability

Let σ be each station’s population SD of observed hourly depth, S the shared training SD of 0.130809 mm/h and D its residual denominator. For finite observations, depth equals 3.6 times discharge in m³/s divided by modeled upstream area in km². Averaging the squared scaled residuals within each gauge gives

$$L = \frac{1}{41}\sum_g \frac{\mathrm{MSE}_g}{D_g^2} = \frac{1}{41}\sum_g (1-\mathrm{NSE}_g)\frac{\sigma_g^2}{D_g^2}.$$

The coefficient σ²/D² gives the reward for the same NSE gain. The actual loss also depends on the size of each error. The ten smallest σ values span 0.00574 to 0.06424 mm/h. Their epoch 6 median NSE was 0.064 and median absolute bias 56.4%. None met both targets. Four of the ten largest σ gauges met both targets. Their median NSE was 0.465 and median absolute bias 19.6%. Across all 41 gauges, Spearman correlations of NSE with σ and upstream divide count were +0.425 and −0.020 respectively. These associations describe this sample.

| Denominator D, mm/h | Largest / smallest reward | Ten lowest σ reward share | Their epoch 6 loss share | Three lowest σ loss share |
|---|---:|---:|---:|---:|
| S | 1,046 | 2.50% | 6.31% | 2.87% |
| σ + 0.10 | 143.5 | 6.46% | 19.07% | 10.90% |
| √(σ S) | 32.3 | 7.46% | 29.01% | 20.83% |
| σ + 0.01 | 6.8 | 16.55% | 57.72% | 45.75% |

All rows reweight identical routed predictions. The [gradient and weighting table](verification/fit_diagnostics/gradient_summary.csv) uses the labels pooled for S, gauge for σ + 0.10, geometric for √(σ S) and offset01 for σ + 0.01. The three gauges with the smallest σ, 09484600, 08082700 and 11151300, had respective NSEs of −8.93, −28.69 and −15.96 and volume biases of +1,056%, +1,685% and +1,551%. Their observed mean depths were 0.000316, 0.001253 and 0.002892 mm/h. A small floor can move nearly half the objective onto these three rivers.

## The response learned by the LSTM depends on routing

At epochs 1 and 6 the [local replay](verification/fit_diagnostics/local_replay.csv) used the exported LSTM with dropout off, carrying hidden and cell state continuously. Each divide received the station’s hourly precipitation and temperature and its own elevation and slope. Local depth is the area-weighted mean of nonnegative divide depths **before channel transport**. The routed values come from the original frozen replay.

Local pooled loss fell from 0.52309 to 0.49893. Routed pooled loss fell by 0.05339, of which 0.02417 came from local improvement and the remaining 0.02922 from the changing difference between routed and local scores. The channel model stayed fixed. At 02427250 local NSE fell from 0.620 to 0.603 as routed NSE rose from 0.708 to 0.769. At epoch 6, routing improved NSE at 25 gauges. Its median absolute change in volume bias was only 0.084 percentage points.

[Exchanging the output layers](verification/fit_diagnostics/component_changes.csv) between these two checkpoints isolated how predictions depended on the 127 output coefficients. We applied each head to the other LSTM’s hidden states and kept the output clamp. Averaging both orders of changing the recurrent weights and the head apportioned 0.02075 of local loss reduction to the recurrent weights and 0.00342 to the head. This comparison describes the changes between checkpoints. It supplies no upper bound on a refitted head.

## The largest errors occur at different flow levels

For the local replay let r be the Pearson correlation, k the ratio of predicted to observed SD, and d the predicted minus observed mean divided by observed SD. Then 1 − NSE equals (1 − r²) + (k − r)² + d². The first term was largest at 36 gauges in epoch 6. Median r was 0.707 and median k was 0.732. A station-specific delay search from 0 to 72 hours, holding observed hours fixed after trimming 72 hours from each end, gave a median possible local NSE increase of 0.033. These same-record maxima measure sensitivity to timing.

| Epoch 6 medians by [group](verification/fit_diagnostics/groups.csv) | Local NSE | Share of local squared error on observed peaks | Bias on observed peaks | Bias on independently ranked peaks |
|---|---:|---:|---:|---:|
| All 41 | 0.390 | 39.8% | −45.8% | −30.1% |
| Lowest 10 σ | −0.532 | 13.0% | −45.4% | +55.9% |
| Middle 21 σ | 0.441 | 39.8% | −44.6% | −29.5% |
| Highest 10 σ | 0.500 | 58.5% | −57.7% | −41.6% |
| Five California gauges | 0.382 | 35.2% | −36.3% | −27.1% |
| Ten highest cold precipitation fractions | 0.370 | 39.4% | −63.3% | −40.6% |

Observed peaks include every paired hour at or above each observed 99th percentile. Independent ranking compares the largest 1% of each series separately, rounding counts up. This removes the requirement that the two peaks coincide. California and cold groups can overlap the σ groups. Cold fraction is the share of fitting precipitation at or below 273.15 K. Eight of the ten lowest σ gauges produced excessive independently ranked peaks. Only a median 25.4% of observed peak hours coincided with a simulated peak in this group.

The [zero and peak counts](verification/fit_diagnostics/zero_and_peak.csv) distinguish two mechanisms. All upstream divides were simultaneously dry during 6.17% of the 986,952 gauge-hours, including observation gaps. Those inactive hours held a median 0.0011% of each gauge’s paired squared error. Two rivers exceeded 5%, 02297310 and 02296500. At 08082700 observed flow was zero during 78.5% of paired hours. Predicted depth on those hours alone summed to 9.29 times the river’s entire observed depth.

[Time averaging](verification/fit_diagnostics/error_timescales.csv) separates short errors from persistent ones. For each time block b, replace the local hourly residuals by their paired mean and divide the resulting sum of squares, $\sum_b n_b \bar{e}_b^2$, by the original sum of squares. At the median station, 77.8% remained at daily resolution, 35.9% for the training windows and 22.4% for calendar months. At East Fork White River (09492400), 64.4% remained for calendar months. Averaged by month of year, observed depth peaked in May at 0.0658 mm/h. Simulated depth peaked in January at 0.0400 and averaged 0.0192 in May. Independent peak volumes agreed within 2.1%, yet none of the observed peak hours fell within 24 hours of a simulated peak. A small timing correction would leave a seasonal error.

## Basin terrain changes runoff more than most within-basin variation

[Three frozen evaluations](verification/fit_diagnostics/local_terrain.csv) at epoch 6 kept the same weather and weights. The full distributed local calculation gave pooled loss 0.49893. One LSTM row per basin using area-weighted terrain gave 0.50734. Replacing each basin’s terrain with the global training means gave 0.57852. The first substitution changed local NSE by a median absolute 0.00095, within 0.01 at 32 gauges. The largest changes occurred at 11151300 (−3.00) and 09484600 (+2.00). The second substitution changed local NSE by a median absolute 0.086 and reduced it at 37 gauges.

The model shares 66,655 trainable parameters across all divides. At one instant, k positive divide depths allow k − 1 independent adjustments preserving their area-weighted sum for fixed active support. At epoch 6 at least two divides contributed on 836,651 of 913,496 paired gauge-hours. This count describes the instantaneous aggregation. Shared weights, persistent states and travel times impose additional constraints. The near agreement of aggregate depths alone supplies little evidence of correct local runoff partitioning.

## The residual denominator changes which gauges benefit

For the [epoch 6 derivatives](verification/fit_diagnostics/local_gradients.csv), we carried the recurrent state through 144 balanced windows of 167 or 168 hours, detaching at each boundary. Each gauge-window contributed its local sum of squared depth errors divided by the gauge’s full fitting count and D². The joint weekly gradient is the sum across gauges times 144/41. Its average across weeks gives the full-record direction **with window-start states held fixed**. We used the nonnegative head and disabled dropout. These derivatives describe an instantaneous area mean. A companion audit addresses hydraulic transport separately. The frozen local gradients exclude dropout, changing weights and Adam’s adaptive step.

Of 5,904 gauge-windows, 235 lacked paired data and 76 had zero local predictions at every paired hour. Among the remaining 5,593, the pooled weekly direction opposed 31.7% of individual gradients. Of 106,361 same-week pairs, 44.4% had negative dot products. For the 127 head coefficients alone, [per-gauge derivatives](verification/fit_diagnostics/head_gradients.csv) gave [33.5% opposition](verification/fit_diagnostics/head_summary.csv) to pooled weekly directions. Allowing signed output restored a head gradient in the 76 flat windows. At 09512280 and 09484600 a single week supplied 67.6% and 63.8% of each gauge’s sum of gradient norms. These norms describe the size of the separate contributions before cancellation.

| D | Three lowest σ share of summed norms | Gauges aligned with full gradient | Lowest 10 σ aligned | Highest 10 σ aligned | Weekly norms > 1 |
|---|---:|---:|---:|---:|---:|
| S | 4.1% | 32 | 5 | 10 | 72 |
| σ + 0.10 | 13.8% | 27 | 9 | 4 | 26 |
| √(σ S) | 29.3% | 23 | 8 | 3 | 98 |
| σ + 0.01 | 52.8% | 17 | 8 | 1 | 118 |

[Alignment](verification/fit_diagnostics/gradient_directions.csv) means an infinitesimal joint descent decreases a gauge’s local error to first order. The 72 pooled clipping events are a frozen local diagnostic. The actual routed training log recorded 60 clipped steps in epoch 6. The pooled and σ + 0.01 directions had cosine −0.087. The [six mixed stations](verification/fit_diagnostics/gradient_subsets.csv) and the remaining 35 had cosine +0.402 pooled and −0.241 with the geometric denominator. This uses the complete version 9 fitting clock. A successful adjustment on a small panel can conflict with the larger objective.

## Eight spaced weeks better match the full-record gradient

[Regrouping the same derivatives](verification/fit_diagnostics/gradient_blocks.csv) preserved their full-record mean. For pooled depth, 35 of 144 weekly updates pointed against that mean. Averaging consecutive groups of eight left four of 18 opposed. Spacing eight windows 18 indices apart left zero of 18 opposed and raised median cosine from 0.277 for adjacent groups to 0.479. Clipping each group norm to one and then summing gave cosine 0.998 with the original mean, compared with 0.736 for individually clipped weeks. [Six cyclic shifts of the individual gauge calendars](verification/fit_diagnostics/gradient_phases.csv) left 25 to 39 opposing steps and 88 to 97 clipped steps. Each shift permuted offsets ⌊144k/41⌋ among gauges for k from 0 through 40.

These comparisons isolate direction and clipping. Averaging eight weeks also reduces the number of optimizer steps eightfold. Test that tradeoff with fixed compute and actual routed replay. Keep chronological state propagation even if gradients are combined across separated windows.

## The history needed to recover the same runoff varies by basin

The [state reset experiment](verification/fit_diagnostics/local_memory.csv) used all 263 divides in the six mixed stations and two stress cases. For each of 137 training windows with sufficient antecedent weather, we scored the final 24 hours, restarting the hidden and cell states at zero 24, 168, 672 or 2,016 hours before those probes. All tests used epoch 6 weights and the same weather after each restart. Relative error here is RMS difference from uninterrupted simulated depth divided by the SD of that uninterrupted simulation over the same 3,288 probe hours.

Median relative errors fell from 83.3% at one day to 33.9% at one week, 5.7% at four weeks and 1.4% at twelve weeks. East Fork White River changed by only 0.44% at four weeks despite its seasonal timing error. Arroyo Valle still changed by 11.8% at twelve weeks. These comparisons measure sensitivity to recurrent state initialization.

The [weekly reconstruction test](verification/fit_diagnostics/weekly_reconstruction.csv) separately restarted each of the 144 original fitting windows. All 24,072 fitting hours enter relative error. NSE uses the original observation mask. Providing zero, 168 or 720 hours of antecedent weather gave median relative errors of 62.8%, 18.7% and 4.22%. Median signed changes in local NSE were −0.268, −0.0272 and −0.00036. With 720 hours, seven gauges stayed within 0.01 NSE. At 11151300, NSE fell by 0.123. Arroyo Valle’s NSE rose 0.0087 while its volume bias increased 5.87 percentage points. A month of preceding weather supports a quick screen of shuffled local windows. Use continuous state for the decisive replay and retain actual channel integration when comparing training procedures.

## Checks reproduce the saved observations and activation counts

The inputs and v9 code path correspond to revision `7c98039`. The loader cropped each CAMELS case at October 1, 2011. We checked upstream area, divide order, constant weather across each network, finite observation counts, station SDs and all ten exported scaler values. Both endpoint replays reproduced the archived fractions of inactive divides and completely dry networks. Local depth differed by at most 3.4 × 10⁻¹⁶ mm/h between continuous and windowed calculations with carried states. The closed-form output derivative agreed with autograd within 3.7 × 10⁻⁶ relative error over 608 checks. The complete weekly head gradient stacks agreed within 3.8 × 10⁻⁶ relative error. State-reset controls replaying the full initial history agreed within 2.8 × 10⁻¹⁷ mm/h.

CPU only, two single-thread workers at most. Observed wall times were 22 s for input preparation, 512 s for the two local replays, 679 s for full derivatives including the first summary, 18 s for expanded weighting checks, 35 s for terrain controls, 467 s for state probes and 221 s for weekly reconstruction. These timings include concurrent work on the host. The local scratch entry point is `bash runs/fit_dynamics/diagnostics/run_checks.sh` in the neuralhydrology environment. The 18 linked CSV tables retain compact evidence. This audit used saved fitting outputs and frozen local calculations. It made no training updates, new regional routing calls or evaluations of spatial transfer.
