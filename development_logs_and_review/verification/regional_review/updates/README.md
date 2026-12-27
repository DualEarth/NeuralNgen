# Shared gradients can help several gauges in the same step

This CPU experiment on December 27, 2026 tested how a single shared LSTM responds to simultaneous gauge errors. Each step started with identical parameters, optimizer memory, recurrent state and data for the two candidate decrements. Four separate checks measured the local linearization, the actual update on that week, its effect on the following week and the accumulated change over a whole fitting pass. [The comparison plan](PLAN.md) sets out the original criteria. [The four-pass extension](REPEAT.md) checks whether individual gains persist after further training.

## Eight training gauges contribute 407 observed gauge-weeks

The [pilot](../../regional_trials/panels.py) used 116 contributing divides for 03455500, 02465493, 08050800, 02395120, 09508300, 01170100, 11451100 and 08082700. All eight stations belong to the original 41 fitting networks. The archive starts here at December 1, 2008 with 744 hours of weather before the first target. The 52 fitting weeks span January 1 through December 30, 2009 inclusive. The next 26 weeks span December 31, 2009 through June 30, 2010 inclusive. All dates fall within the original v10 fitting years. The development probes, spatial holdouts and source test year remain outside this analysis.

Precipitation and temperature are constant across divides at each hour within a basin. Elevation and slope vary by divide. The deployed nonnegative LSTM output passes through the three-layer hourly hydraulic response projection. Fixed-weight replays carry hidden and cell state from the beginning of the archive. During a fitting pass, a 168-hour step advances the carried boundary by 168 hours at the old weights. Training then uses a 336-hour overlap before the target, giving 504 differentiable hours. The recurrent boundary remains detached from previous steps. Input statistics, runoff scaling and gauge scales use fitting data exclusively.

For a gauge with n valid fitting hours, the weekly contribution is 52 / (8n) times the sum of squared hourly depth residuals divided by (σ + 0.05)². The population standard deviation σ and the offset are in mm/h. Averaging the 52 weekly sums at fixed parameters gives equal weight to each gauge's normalized mean squared error. Nine of the 416 possible gauge-weeks had no labels. Another nine had fewer than 84 valid hours. The analysis includes every observed gauge-week in its primary comparisons. Reusing the same weather under three initializations gives 1,221 paired cases and 156 optimizer steps per trajectory type. There are 52 distinct weather weeks.

## The correction rotates the Adam step toward a common descent direction

[The pilot optimizer](../joint.py) clips the joint gradient at norm 1 and uses Adam with learning rate 0.002. Seeds 101, 902 and 2026 start from scratch. One trajectory applies ordinary Adam throughout. Another applies a constrained decrement throughout. Both use deterministic head outputs for all derivatives and scores. An additional ordinary trajectory uses 10% head dropout for training and deterministic outputs for scoring. The optimizer's two moment vectors follow the ordinary clipped gradient at each trajectory's actual parameters.

For each observed gauge i, let gᵢ be the gradient of its current weekly term. A gauge contributes a directional constraint when it has at least 84 valid hours and its gradient norm exceeds the larger of 10⁻¹² and 10⁻⁷ times the week's largest norm. Every observed term still contributes to Adam. Normalize the eligible gradients as rows aᵢ of A. Let q be the smallest-norm convex combination of the rows. Moving q toward any aᵢ cannot reduce its squared norm at a minimum. This gives aᵢ·q ≥ ‖q‖² for every row. When q is nonzero, subtracting a small positive multiple of q from the parameters therefore reduces every eligible loss to first order.

Define the available common cosine r as the smallest aᵢ·q / ‖q‖. With d equal to the old parameters minus Adam's proposed parameters, first project d / ‖d‖ onto all half-spaces aᵢ·v ≥ 0.2r. The implementation solves a small nonnegative least-squares dual with a 10⁻¹² diagonal regularizer. Cap the result at unit length and multiply by ‖d‖. Recheck all directional signs after assigning float32 parameters. If no eligible rows exist, apply Adam. The script checks orthogonal, repeated, opposing and empty sets. Its results describe a single selected margin.

On the ordinary Adam trajectories a common direction existed in [all 147 steps with eligible gauges](geometry.csv). The smallest observed r was 0.0368. The [797 eligible gauge-weeks](finite.csv) had 557 positive first-order reductions for Adam and 797 for the correction. The actual finite steps improved 468 and 622 respectively. All eligible losses fell together in 23 steps for Adam and 55 for the correction. In 175 cases, a projected decrease to first order became an increase after taking the full step.

## More gauge losses decline in the current and following weeks

[The paired comparisons](paired.csv) start each branch at the parameters of the ordinary Adam trajectory. Each branch recalculates the complete overlap, the current target and the following target from the same incoming state. A reduction must exceed 10⁻¹² in the individual normalized contribution. Ties include inactive runoff. The last column compares the sum of post-step losses across both branches. Negative values favor the correction.

| Target | Adam improved | Correction improved | Adam worsened | Correction worsened | Change in summed loss |
|---|---:|---:|---:|---:|---:|
| Current week | 489 | 642 | 354 | 199 | −1.34% |
| Following week | 484 | 596 | 362 | 251 | −1.91% |

The [total across gauges](steps.csv) decreased relative to the pre-step weights on 114 of 156 current weeks for Adam and 132 for the correction. Every observed gauge improved on 1 and 9 weeks respectively. On following targets the counts were 96 and 116 for the aggregate, and 1 and 4 for every observed gauge. The absolute improvement in the fraction of gauge-weeks helped was 12.53 percentage points on current targets and 9.17 points on subsequent targets. Requiring gains greater than 1% of each [pre-step error](material.csv) left 471 versus 615 current gains and 455 versus 564 subsequent gains.

The following-week loss changes were −2.29%, −2.51% and −0.96% across the three seeds. [All eight gauges](influence.csv) had lower summed following-week loss across seeds. [Omitting any one gauge](omissions.csv) left a reduction between 1.09% and 2.31%. Omitting any four-week block left a reduction between 1.46% and 2.22%. In 5,000 resamples of the 13 consecutive four-week blocks, the central 95% range was −3.84% to −0.72%. Each draw kept gauges, seeds and methods together. This range describes sensitivity to the observed weeks. The repeated weather, overlapping history, seasonal sequence and use of all fitting weeks for normalization limit inference about other years.

[Shorter steps](controls.csv) at seed 101 separated size from direction. Matching the Adam step length to the projection preserved 217 current and 221 subsequent improvements for Adam. The correction gave 281 and 260. At a quarter of their respective lengths the counts were 238 and 224 for Adam, 336 and 279 for the correction. The quarter correction helped every observed gauge in 19 of 52 current weeks and 2 of 52 subsequent weeks. A higher count can coexist with a smaller reduction in the total. The current loss fell 6.67% for the quarter correction and 8.78% for the full correction.

## The nonnegative head can remove a gauge's learning signal

Here a dry gauge-week means that predicted local depth was zero at every contributing divide throughout the current week before the step. Some such weeks still have gradients through earlier channel inflows. The [weekly counts](dry.csv) on ordinary paths show 411 dry cases, 361 entirely zero gauge gradients and 404 below the numerical support threshold. One of the weak cases had positive predicted local runoff. Of the 27 short records across seeds, 20 carried usable gradients but missed the 84-hour threshold. This leaves 797 constraints. The nine empty steps all occurred in seed 902. In seven, the joint gradient was exactly zero and Adam's moments still moved the parameters by a median Euclidean length of 0.0800.

[The observed-depth check](water.csv) found positive measured flow in 270 of the 361 zero-gradient cases, with more than 1 mm over measured hours in 203. The denominator in the depth share below sums each gauge's measured depth over its valid fitting hours. Each basin contributes in mm regardless of area. The error share uses that trajectory's changing pre-step residuals.

| Path | Seed | Zero gauge gradients | Share of measured depth | Share of pre-step error |
|---|---:|---:|---:|---:|
| Adam | 101 | 31 | 2.42% | 1.26% |
| Adam | 902 | 100 | 26.81% | 25.99% |
| Adam | 2026 | 230 | 43.82% | 46.70% |
| Constrained | 101 | 10 | 0.34% | 0.05% |
| Constrained | 902 | 35 | 2.29% | 0.97% |
| Constrained | 2026 | 3 | 0.06% | 0.002% |

The independently constrained paths experienced 106 dry gauge-weeks and 48 zero gradients. Those paths encountered different parameters and recurrent states. A step with zero gauge gradient has no local directional information for that gauge. Later runoff can resume through a change in weather, history or shared weights driven by other gauges. An aggregate count of zero-gradient updates conceals dry outlets when at least one other gauge remains responsive.

## A frozen year gives different evidence from individual steps

The [fixed endpoints](endpoint.csv) use a fresh archive replay at the weights after update 52. Each cell below is the median of eight hourly gauge NSE values. The separate 10% dropout training run uses ordinary Adam.

| Seed | Adam fit | Constrained fit | Dropout fit | Adam later | Constrained later | Dropout later |
|---|---:|---:|---:|---:|---:|---:|
| 101 | −0.272 | 0.121 | 0.069 | −0.359 | 0.109 | 0.018 |
| 902 | 0.153 | 0.076 | 0.102 | 0.166 | 0.083 | 0.089 |
| 2026 | 0.052 | 0.063 | 0.055 | 0.015 | 0.094 | 0.015 |

The correction improved both periods in two seeds. Seed 902 lost skill and its subsequent median absolute volume bias rose from 26.38% to 71.35%. Across the three seeds each deterministic method produced zero later gauge cases meeting both NSE ≥ 0.5 and absolute volume bias ≤ 25%. The dropout control passed once. The [interim replays](frozen_all.csv) at weeks 13, 26 and 39 score the complete fitting year, including dates later than the current update. They were diagnostic observations. All endpoints were fixed in advance.

## Six paired fits lost later-year skill on the normalized objective

[The four-pass extension](../joint_repeat.py) used the same 52 weeks in chronological order at each pass, with the archive prefix replayed at every pass boundary. It shortened the proposed cosine learning-rate schedule to four passes, with learning rate 0.002 on pass one and 0.002 × [0.05 + 0.95 × (1 + cos(3π/4))/2] on pass four. Both methods used the same disjoint batches for differentiation, the same clipping rule, and one shared Adam update per week. Both also used the same output dropout masks within a matched pair. The summary script checks the first objective, initial gradient norm and CPU random stream on every paired path.

[At the fixed fourth endpoint](repeat_endpoint.csv), the correction increased the subsequent normalized loss in each seed under both dropout settings. The [pooled comparisons](repeat_pair.csv) use 24 gauge-seed pairs per period and setting. Changes in NSE and absolute bias are medians of within-pair differences. The loss change is the relative change in the mean of the 24 normalized losses.

| Dropout | Period | Change in loss | Median change in NSE | Median change in absolute bias, points | Joint passes, Adam → correction |
|---|---|---:|---:|---:|---:|
| 0% | Fitting | −2.41% | +0.040 | −9.39 | 2 → 2 |
| 0% | Subsequent | +3.48% | −0.025 | −9.33 | 1 → 1 |
| 10% | Fitting | −3.55% | −0.029 | −10.70 | 0 → 1 |
| 10% | Subsequent | +6.11% | −0.054 | −22.99 | 0 → 0 |

The correction reduced absolute bias in 15 of 24 subsequent cases with no dropout and 16 of 24 with 10% dropout. Only 10 and 9 had higher NSE. At 10% dropout [all 4,618 eligible constraints](repeat_update_totals.csv) predicted a first-order benefit on the constrained paths. Dry gauge-week counts during fitting went from 1,094 to 666 without dropout and from 84 to 157 with dropout. These counts cover every modeled week, including those lacking observations. They use the sampled output during training. The one-pass dry counts above use the deterministic output at observed weeks.

## Small numerical differences can grow over a fitting pass

The first experiment formed the clipped optimizer gradient by differentiating the simultaneous batch. The constrained direction used individual gauge gradients from repeated backward evaluations of that batch for seed 101. For seeds 902 and 2026 an equivalent computation evaluated each disjoint watershed separately. [Twenty direct cross-checks](derivatives.csv) included one zero-gradient case. The largest relative matrix difference was 1.40 × 10⁻⁵. All measured minimum individual directional cosines exceeded 0.99999999 for gradients with norm above 10⁻¹⁰. The median CPU time ratio for the repeated versus disjoint derivative evaluations was 3.47. This comparison covers the derivatives alone.

In the extension, the disjoint computations supplied both the carried state and the gradients. Their sum was accumulated in float64 and then returned to float32 for the ordinary optimizer step. Comparing [the two deterministic first passes](arithmetic.csv), the relative differences in initial loss were below 7.47 × 10⁻⁹ and in initial gradient norm below 1.25 × 10⁻⁵. The weekly losses first differed by more than 10% between updates 4 and 20. For example, the subsequent median NSE at seed 902 for ordinary Adam changed from 0.166 to −0.115. The forward batch shape, backward reductions and accumulated states changed together. This comparison supports matching arithmetic within an experiment and checking multiple initializations before adopting any change.

## The entering recurrent state can reverse an apparent improvement

[The boundary replay](../joint_state.py) held the incoming state for the next optimizer step fixed at the boundary produced by the old weights. It applied each candidate and replayed the following 336-hour overlap plus 168-hour target. At each of the first 51 steps the ordinary branch had to reproduce the loss recorded before the next optimizer update. At step 52 the same calculation looked ahead into the first subsequent week. In [1,221 paired comparisons](boundary.csv), 490 losses improved for Adam and 609 for the correction. The summed following-week loss after correction was 1.87% lower. This check addresses the shorter interval between the actual carried boundary and the following target.

[Four checkpoints](state_effect.csv) at weeks 13, 26, 39 and 52 separated the effect of old recurrent state from that of changing the parameters. The first calculation reused the same carried state before and after each Adam step. The second rebuilt the incoming state from the archive start with the pre-step parameters and kept it fixed under both predictions. The third rebuilt the entire prefix separately with each parameter set. All scores disabled dropout. A sign reversal requires a measured decrease in one case and increase in the other, both exceeding 10⁻¹².

| Training path | Target | Carried and fully rebuilt steps with opposite effects | Pre-step shift by seed, % |
|---|---|---:|---|
| Deterministic Adam | Current | 7 / 96 | 61.71, 0.11, 2.33 |
| Deterministic Adam | Following | 10 / 96 | 114.30, 0.29, 3.00 |
| Adam with 10% dropout | Current | 13 / 96 | 4.56, 0.55, 2.18 |
| Adam with 10% dropout | Following | 11 / 96 | 7.40, 2.04, 2.24 |

The shift divides the sum of absolute pre-step loss differences by the sum of pre-step carried losses. The seed order is 101, 902 and 2026. At [gauge 08082700 in week 52 at seed 101](rebuild_adam_101.csv), the carried-state loss fell from 0.2220 to 0.0598 under ordinary deterministic Adam. Rebuilding from the archive gave 1.2862 before the update and 1.3157 afterwards. Reusing a refreshed old state after the update also gave 1.3157. In this example the accumulated discrepancy entering the window dominated the additional effect of the single parameter change. Recurrent state continues through all forcing hours in these experiments.

## Ordinary Adam remains the reference optimizer

The constrained step provides a diagnostic of disagreement and available shared descent. Its immediate benefit was robust on the observed weeks. Its later normalized loss increased on every four-pass pair, and the count of joint passes was unchanged on subsequent dates. Retain ordinary Adam for the regional procedure and run fixed-weight evaluations with a fresh chronology. Track per-gauge activation and observed depth in zero-credit windows alongside the aggregate gradient norm. The nearest admissible direction can help several outlet losses at a given parameter state. Outlet records alone give no independent measurement of the correct local response at each divide. These tests use a short source record, one projected transport approximation and basin-wide meteorology. The full nonlinear route and unseen locations require separate evidence.

## The CPU experiment runs from the repository root

The commands use the same source-only caches as the [regional review](../README.md), including the archived weather and stationary hydraulic responses. Each process uses one CPU thread. The original runs used up to four independent workers. The loop below runs them sequentially. The compressed weekly files preserve individual updates. The summary scripts regenerate the small comparison tables.

```bash
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate neuralhydrology
cd "$HOME/NeuralNgen"
v="$PWD/development_logs_and_review/verification"
q="$v/regional_review"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/scripts:$v/regional_trials:$v/regional_replay:$v/regional_router"
for seed in 101 902 2026; do
  options=()
  if ((seed != 101)); then options+=(--separate); fi
  for method in adam projected dropout; do
    python "$q/joint.py" "$method" --seed "$seed" "${options[@]}"
  done
  for method in adam projected; do
    for rate in 0 10; do
      python "$q/joint_repeat.py" "$method" "$seed" "$rate"
    done
  done
  for method in adam dropout; do
    python "$q/joint_state.py" "$method" --seed "$seed"
  done
done
python "$q/joint_summary.py"
python "$q/joint_risks.py"
python "$q/joint_repeat_summary.py"
python "$q/joint_state.py" summary
```

The pilot scripts contain the original control rates and schedule. Three interrupted CPU jobs were rerun from initialization, the dropout control at seed 902, the four-pass deterministic Adam control at seed 2026 and the state reconstruction at seed 101. Only complete runs enter the tables.
