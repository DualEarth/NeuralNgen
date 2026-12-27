# Regional training and spatial attribution checks

These CPU checks on December 27, 2026 use the 41 source networks and the eight original pilot fitting basins. They preserve the 26 spatial holdouts and the source test year. The initial pilot procedure used chronological overlap, 336 hours of context, an hourly standard deviation offset of 0.05 mm/h and 10% head dropout. The primary transfer target is the LSTM producing incremental depth before routing. All synthetic and alternative rainfall fields below are diagnostic inputs.

## The pilot and production optimizers match on the real data prefix

[Eight updates](panel_match.csv) compared the proposed production Panel with the carried research driver at seed 101. Both used 116 divides in the same order, 8,760 h before the first label, 522 planned windows across the decade and a deliberately missing third week. The first target contained 167 hours. The next eight spanned 168 hours apiece. The test held the trial response tensors fixed. Every compared gradient after clipping, all 66,655 parameters, both Adam moments and the CPU random stream matched bitwise after every update. This check isolates the optimizer from calibration, device arithmetic and nonlinear channel replay.

## Weekly steps produce gains and losses across gauges

[The 52-step audit](one_step.csv) repeated the first 52 actual updates on the original data starting October 1, 2001. For each update the diagnostic replayed the two preceding weeks and scored the current target twice with dropout disabled. The two predictions use the same hidden and cell states entering the context. They differ in the weights before and after Adam. The error is each gauge's contribution to the projected residual objective with the full fitting count and training scale. Changes at most 10⁻¹² in absolute value count as ties.

Six or seven gauges had labels in each window. Gauge 08050800 had none during this early interval. Out of 359 observed gauge-weeks, 213 improved, 144 worsened and two tied. The sum over gauges fell on 38 of 52 steps. One step helped every observed gauge and 51 helped some while worsening others. Summing all pre-step and all post-step errors gave a 7.96% reduction. The weights and entering states varied between steps. This comparison measures immediate changes on those targets, conditional on the state. A learning curve requires separate frozen replays over the whole record.

## The scale offset changes the relative value of an NSE gain

[The 41-station calculation](scales.csv) uses 3,291,584 paired source training hours from October 2001 through September 2011. Write μ and σ for the mean and population standard deviation of valid gauge depths in mm/h. At fixed predictions each station's squared-error term equals (1 − NSE) times [σ/(σ + δ)]². The optimizer averages these terms over gauges. The offset δ dampens sensitivity to small σ.

| Offset in mm/h | Smallest multiplier | Median | Largest | Largest divided by smallest |
|---:|---:|---:|---:|---:|
| 0 | 1 | 1 | 1 | 1 |
| 0.01 | 0.1572 | 0.8519 | 0.9159 | 5.83 |
| 0.05 | 0.0135 | 0.4978 | 0.6668 | 49.43 |
| 0.10 | 0.0038 | 0.2971 | 0.4761 | 125.26 |

With δ = 0.05, the two extremes are 09484600 and 03455500. The eight pilot training gauges exclude the four smallest σ values of the regional set. A constant positive error of 0.25 μ gives exactly 25% volume bias. Its cost [0.25 μ/(σ + δ)]² ranges from 3.41 × 10⁻⁶ at 09484600 to 0.02480 at 03439000 for δ = 0.05, a factor of 7,280. With δ = 0 the range still spans a factor of 404. A smaller offset also gives very dry stations more influence over optimization. Report the offset with every loss. The original validation and frozen fitting losses use δ = 0.10. The joint pass count uses the two direct thresholds.

## The training clamp changes expected runoff under dropout

The OWP model applies head dropout to hidden features before a linear transformation and the nonnegative output clamp. Inverted dropout preserves the signed mean. Clipping negatives raises the expected rate when a distribution spans zero. The size of this difference depends on each site's state, terrain and weather.

[The fixed-weight experiment](dropout.py) used the decade pilot at passes 7, 10 and 14. At each hour and divide it kept the recurrent output and evaluated 80 masks in two groups of 40. In each group of ten draws, each of 126 features drops once, with independent choices for different features. Every feature therefore has exactly its intended mean multiplier. The primary estimate redraws the balanced masks independently for each divide and UTC day. A [coarser repeat](dropout_weekly.csv) reused each set of masks across one basin and a 168 h block. The common random numbers within blocks affect Monte Carlo precision. Their marginal distribution at each output matches 10% head dropout.

The calculation averages the three transport layers separately, applies the linear convolution to each averaged layer, and adds their contributions with the original area weights. This estimates expected hourly discharge under the training projection. Summing on observed hours gives expected paired bias. The procedure measures a change in expectation at fixed weights. It cannot predict the effect of refitting with a different dropout probability. The older v10 refinement disabled head dropout.

The [primary estimates](dropout.csv) show positive expected shifts for all eight fitting gauges at all three checkpoints. The median fitting bias shifts at passes 7, 10 and 14 were 4.02, 4.13 and 4.27 percentage points. At pass 14, 08050800 changed from −37.81% to −13.60% and 08082700 from −43.61% to −21.52%. On the validation record the median shift at this checkpoint was 11.01 points. At 08082700 the observed total of 2.675 mm magnifies the change from 7.567 to 10.555 mm into 111.67 points. The two independent groups of 40 masks differed by 1.35 points there and by 0.14 points or less on any fitting station and checkpoint. The signed-mean check agreed within 2.39 × 10⁻⁶ mm/h. The deterministic CPU bias agreed with the original GPU projection screen within 0.009 percentage points.

## Hydraulic timing separates some otherwise similar runoff patterns

[The sensitivity study](spatial_modes.csv) assigned a constant relative multiplier to each divide's entire hourly runoff series through September 2011, including spin-up. The base series came from the final v10 LSTM. Each column of the sensitivity matrix gives the response of paired hourly outlet depths to a unit perturbation in one multiplier. Immediate aggregation uses the column of local depths times its area fraction. The proposed transport uses each hour's marginal response according to its layer and the relevant divide's lag distribution. An independent central difference with step 10⁻⁷ on a deterministic vector tested the combined derivative. The largest relative error over 41 gauges was 1.02 × 10⁻⁷ or less.

The squared singular values measure how strongly each orthogonal pattern of multiplier changes affects the outlet. Across 41 networks, the median share in the largest mode fell from 96.30% for immediate aggregation to 90.17% with transport. The median number of modes covering 99% increased from three to five. The count rose at 38 gauges. Giving each active column unit norm put those medians at three and six. At 02472000 four physical modes carried 99% of squared response across 261 divides. At 11473900 the corresponding count was 99 among 279. These results describe the chosen local scaling perturbation and the approximate transport. They give neither the exact rank of the nonlinear inverse problem nor the number of recoverable LSTM parameters.

## The nonlinear outlet can tolerate changes in local allocation

[The redistribution check](redistribution.csv) used each final v10 source's largest generated hourly inflow peak with 192 preceding and 120 available fitting hours, including the peak in the latter interval. One simulation used its original incremental runoff. The other assigned the area-weighted mean depth to every divide at each of the 312 hours, conserving total lateral inflow every hour. Each started with dry channels and initialized independently. Both used the same production Saint-Venant clock as the [controller experiment](../regional_router/controller.py), with proposal factor 1 for initialization and 0.995 for the event.

For each 120-hour event the moved fraction is half the sum of absolute changes in local discharge divided by total lateral inflow. The outlet change is the sum of absolute hourly changes divided by total original routed flow. The median moved fraction was 5.31% across 41 cases. Median outlet change was 1.56%. At 11451100, 14.34% of the water moved and the outlet changed by 1.17%, with an NSE change of −0.00089. At 11176400, 30.96% moved and the outlet changed by 10.83%, with a 73.0% rise in squared error. The largest new hourly balance residual was below 3.26 × 10⁻⁷ m³.

Among the 35 events with complete observations, 25 changed NSE by at most 0.01 in absolute value and 20 had lower squared error under uniform allocation. At 02297310 the NSE change was −3.35 despite a 3.65% rise in squared error, illustrating sensitivity to a small observed variance over a short event. The events were chosen by modeled flow. This intervention tests local sensitivity to spatial aggregation. It supplies no observed local runoff truth.

## Uniform forcing makes the first synthetic benchmark easy to pass spatially

[The control](oracle.csv) uses the teacher's true hourly basin mean at every divide. On the original common rain and temperature the resulting local median NSE was 0.99796 over 52 fitting weeks and 0.99742 over 26 subsequent weeks. All 116 divides passed both criteria in each period even though this field has zero spatial variation. Median within-basin anomaly energy was 0.44% and 0.45% of area-weighted, temporally centered local energy. This oracle uses unavailable local truth and serves solely as a benchmark.

For each hour let y′ and x′ be teacher and predicted depths after subtracting each field's contemporaneous area-weighted mean. Define spatial skill as 1 − Σw(x′ − y′)² / Σw y′², over hours and divides with weights w equal to local area fractions. A spatially uniform field scores zero. Positive skill means the individual predictions reduce total area-weighted squared error relative to copying the learner's own basin mean to every divide. The script independently checks the weighted sum-of-squares identity. It also reports the relative norm and directional cosine of the anomalies, local scores and the basin mean NSE.

[The stress scenarios](spatial_rain.py) split each basin into equal areas ordered by elevation. A divide crossing the median contains parts of both zones. At the first storm the upper half receives 40% more rain and the lower half 40% less. Every gap of at least 24 consecutive dry hours reverses the next storm's orientation. A second case uses ±80%. Both preserve the original hourly basin mean. Synthetic weather changes start at the validation boundary for the control. The teacher recomputes runoff through that boundary from the original history. Before the boundary its outputs need to agree with the stored teacher. Under those two contrasts the uniform oracle passed 92 and 66 divides respectively, with median NSE 0.802 and 0.568. The contrasts are imposed tests of known spatial differences.

[The training adapter check](spatial_rain.csv) generates 80% contrast from the beginning of warm-up through validation, with one continuing storm sequence. Its synthetic studies mask all real gauge labels. The adapter preserves 116 forcing rows through the training and evaluation paths. The largest hourly discrepancy in mean rain was 1.43 × 10⁻¹⁴ mm/h or less and the largest teacher storage residual was 3.22 × 10⁻¹² mm or less. The median spatial energy fraction increased to 46.69% in fitting and 45.16% in the next 26 weeks.

## Shared descent improves individual updates and loses later skill

The [three-seed common descent study](updates/README.md) compared ordinary Adam with a constraint on every eligible outlet gradient. The correction helped more gauges in the next week. Four-pass tests increased the following 26-week loss for all six matched initialization and dropout pairs. Retain ordinary Adam and monitor dry output gates and fixed-weight replays.

## Output closure concentrates in small observed flows

The [decade gradient audit](credit/README.md) separates the effect of the output clamp, prior inflows and the timing of the training projection. At the last saved checkpoint 6.53% of positive gauge-weeks lost all gradient in deterministic replay. They represented 0.120% of summed observed depths. The corresponding fractions in two new ordinary CPU passes with dropout were 0.87% and 0.42%. Every divide received some signal. Frozen fitting and following-year losses increased across these two early passes in all three seeds despite lower moving loss. A first-pass change from gradient cap 1 to 5 increased mean frozen fitting loss 7.06% with mixed following-year results. The study also verifies the compressed weather cache against all 522 updates of the original first CPU pass.

## The checks run from the repository root

These commands use the original source-only replay caches, tangent arrays, archive extension, pilot training checkpoints, synthetic teacher and CPU controller records. The in-memory optimizer tests refer to the provisional regional recipe including the 0.05 offset and 10% dropout. Repeating them after a recipe change checks that later implementation. The saved-weight analysis uses the original uniform-forcing synthetic trial and the imposed validation weather. Keep any all-period spatial training experiment separate.

```bash
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate neuralhydrology
cd "$HOME/NeuralNgen"
v="$PWD/development_logs_and_review/verification"
q="$v/regional_review"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/scripts:$v/regional_trials:$v/regional_replay:$v/regional_router"
python "$q/panel_match.py"
python "$q/one_step.py"
python "$q/scales.py"
python "$q/dropout.py"
python "$q/dropout.py" --weekly
python "$q/spatial_modes.py"
python "$q/redistribution.py"
python "$q/check_spatial.py"
python "$q/anomaly.py"
# After both synthetic candidates exist
python "$q/anomaly.py" --saved --seed 101 --passes 100
```
