# Recurrent history changes which divides drive the gradient

On December 26, 2026 I used CPU replays of historical fitting data at revision `7c98039` to isolate how residual derivatives reach upstream runoff. The weights stayed fixed, dropout stayed off and the original run and formal holdouts stayed untouched.

## Continuous trajectories separate the effects of two gradient cutoffs

I reused the [eight diagnostic watersheds](optimization_audit.md) from the 41 fitting gauges and `runs/owp_snow_distributed_v9/epoch-006`. The 116 divides share CAMELS hourly precipitation and temperature within each basin and have individual elevations and slopes. After the December 2008 spin-up, 144 blocks of 167 or 168 hours cover January 1, 2009 through September 30, 2011 UTC. All eight [replays](verification/fit_credit/routing.csv) match the saved fitting RMSE and NSE within 10⁻¹³.

I averaged each gauge’s squared discharge residuals over its finite fitting labels, dividing by the square of `area_km2 × output_std / 3.6`. Pooling averages the eight gradients. Forward states stay continuous. The reference propagates derivatives through LSTM hidden and cell states and channel depth and velocity over the entire fitting period. It holds the spin-up result and accepted hydraulic time steps fixed.

For the derivative calculation I treated the 66,655 weights in each source block as separate identical copies. Stacking the vectors by block measures changes in temporal attribution. Summing them gives the shared parameter gradient. Cosine measures directional agreement. Relative error divides the norm of the difference by the reference norm.

| Derivatives retained across blocks | Stacked cosine | Relative error | Summed cosine |
|---|---:|---:|---:|
| Neither (`weekly`) | 0.788 | 0.621 | 0.852 |
| Hydraulics (`route`) | 0.797 | 0.608 | 0.858 |
| LSTM for one prior block (`next`) | 0.929 | 0.372 | 0.968 |
| Hydraulics and one prior LSTM block (`route_next`) | 0.931 | 0.367 | 0.969 |
| LSTM for the record (`recurrent`) | 0.999 | 0.050 | 0.999 |

At the local signed runoff output the channel cutoff changes the derivative by 5.0% to 27.7% relative to the full derivative through the clamp. With both weekly cutoffs the [pooled gradient cosine](verification/fit_credit/gradients.csv) is 0.9994 for the output head and 0.7405 for the LSTM weights.

## Two earlier blocks recover most of the shared direction

The [overlap control](verification/fit_credit/overlap.csv) keeps hydraulic derivatives inside the current block. It propagates each target block’s residual gradient through up to `n` earlier LSTM blocks. Grouping the derivatives by source (`source`) gives the same comparison as above. Grouping them by the loss block (`target`) gives a proxy for individual optimizer inputs. Its reference uses 13 earlier blocks. The source gradient with this limit differs by less than 0.008% in norm at every gauge relative to carrying the LSTM derivative throughout the record with the same hydraulic cutoff (`tail`).

| Earlier blocks | Source cosine | Target cosine | After clipping | After Adam moments |
|---:|---:|---:|---:|---:|
| 0 | 0.788 | 0.792 | 0.828 | 0.808 |
| 1 | 0.929 | 0.909 | 0.960 | 0.956 |
| 2 | 0.985 | 0.985 | 0.986 | 0.984 |
| 4 | 0.999 | 0.999 | 0.999 | 0.999 |

For the [optimizer calculation](verification/fit_credit/optimizer.csv) I multiplied the average gauge gradient by 144 as in the trainer, clipped its norm at 1 and applied bias-corrected Adam moments in chronological order with zero initial moments, decay factors 0.9 and 0.999 and epsilon 10⁻⁸. Each stage compares to the same stage at 13 earlier blocks. I kept weights fixed. With no overlap, the five largest targets contributed 45.6% of the summed squared gradient norms before clipping and 5.0% afterwards. Disjoint groups of 2, 4, 8 and 12 blocks (`group`) gave source cosines 0.857, 0.960, 0.982 and 0.988. One update per group would reduce the number of updates per pass.

[Gauge conflicts](verification/fit_credit/conflicts.csv) remain. With weekly detachment, the raw pooled descent direction opposed 305 of 1,093 active gauge gradients at their own weekly horizon. Two earlier blocks reduced this to 280. The 13-block horizon also gave 280. Against the same fixed 13-block gauge derivatives, using two prior blocks introduced seven conflicts and removed seven. A negative dot product indicates an uphill direction for an infinitesimal step on that gauge’s frozen loss.

## One small divide dominates the long-history gradient in a large basin

I repeated the calculation for January 1 through April 22, 2009 at 10:00 UTC, exclusive. Each case has 2,674 valid fitting hours. These [short scale checks](verification/fit_credit/large_history.csv) use 16 targets, the same spin-up and a complete reverse pass over that interval.

| Station | Divides | Weekly source cosine | Two prior blocks | Four prior blocks | Full LSTM history with weekly channel cutoff |
|---|---:|---:|---:|---:|---:|
| 11473900 | 279 | 0.168 | 0.374 | 0.973 | 0.99994 |
| 02472000 | 261 | 0.691 | 0.986 | 0.987 | 0.987 |

At 02472000 the hydraulic cutoff changes local runoff derivatives by 43.6% relative to the uninterrupted result. At 11473900 the target beginning February 11 at 19:00 UTC contributes 79.6% of the squared norms of the 16 target gradients with complete recurrent history and weekly channel cuts. Using each network’s strongest such target, I [separated the parameter gradient by divide](verification/fit_credit/divide_contributions.csv). Each divide receives its own routed derivative and the recurrent state derivatives from later blocks. Summing the independently computed vectors reproduces the joint result within 0.002% relative error. I measured each vector’s squared norm as a fraction of the sum of squared norms. The `all` row first sums over source blocks for each divide. Block indices start at zero.

At 11473900 the leading fraction in the target block alone is 8.7%. Including preceding blocks gives 99.98% to `cat-3310066`, which covers 0.237% of the area. The largest source contribution occurs three blocks before the target. At 02472000 the corresponding fraction across all preceding blocks peaks at 3.22%.

To test the stability of this result, I varied only the elevation of `cat-3310066` in memory, starting from the same post-spin-up LSTM state. The [local probe](verification/fit_credit/elevation_probe.csv) holds the outlet derivative fixed and includes `cat-3309977` as a comparison. I then [rerouted the event](verification/fit_credit/rerouted_probe.csv) with the selected divide evaluated in double precision, the same entering channel state and all other lateral flows fixed. A central difference with a 10⁻⁶ m step recovered the elevation derivative within 2 × 10⁻⁸ relative error.

| Elevation perturbation | Norm of this divide’s parameter gradient | Change in gauge loss |
|---|---:|---:|
| −1 m | 0.203 | +0.078% |
| −0.01 m | 24.50 | +0.013% |
| 0 m | 53.05 | 0 |
| +0.01 m | 679.62 | +0.044% |
| +1 m | 0.022 | +0.041% |

These synthetic perturbations show a steep local derivative in the recurrent model. The loss barely changes across the same perturbations. A training procedure that pursues exact long-history derivatives can put disproportionate weight on one divide in this event.

## Timing controls recover the shared gradient more closely than the local derivatives

I estimated two controls using physically simulated gauge depth and upstream area-mean clamped runoff from the first 48 fitting blocks. I selected the integer lag from 0 to 47 hours with least squared error and separately fit 48 nonnegative lag coefficients by least squares, normalizing their sum to one. Prior inputs enter each block as constants. I applied the transpose of each filter to the weekly residual derivative.

For the next [96 fitting blocks](verification/fit_credit/timing.csv) the reference is the actual weekly routed parameter gradient. The `earlier` control estimates filters from epoch 1 simulations and applies them at epoch 6. The `same` control uses epoch 6 throughout.

| Method | Pooled stacked cosine | Pooled relative error |
|---|---:|---:|
| Signed area average | 0.962 | 0.281 |
| Clamped area average | 0.963 | 0.277 |
| Integer delay | 0.997 | 0.074 |
| Nonnegative filter | 0.999 | 0.053 |
| Filter from epoch 1 | 0.999 | 0.054 |

At 08050800 a nine-hour shift increased cosine from 0.488 to 0.955. In the table file `flow_rel_rmse` divides the root mean squared flow difference by the population standard deviation of routed flow. For two gauges the reference variance pools departures from each gauge’s own mean.

For the two larger networks I estimated timing from the first eight blocks and evaluated the next eight. The filtered parameter cosine reached 0.999 at both. For the spatially varying Carmel case below I used the same pooled depth objective and estimated one filter per gauge from the first 48 blocks. Across the next 161 blocks the joint cosine was 0.258 signed, 0.979 clamped, 0.998 with integer delays and 0.996 with filters. Of 138 weeks with nonzero signed and routed gradients, 49 had a negative dot product. The clamped comparison had six.

[Local runoff derivatives](verification/fit_credit/spatial_gradients.csv) show why a good shared gradient can coexist with spatial uncertainty. At each hour I projected the routed gradient with respect to signed divide depth onto upstream area weights restricted to active divides. For Carmel I used separate upper and lower area vectors, equivalent to the span of the two gauge vectors. The `projection_share` column gives the fraction of squared sensitivity recovered even with an independently optimized scalar per gauge and hour. It ranges from 79.5% to 97.8%. The filtered local gradient cosine ranges from 0.854 to 0.985.

## The two Carmel gauges separate upper and lower runoff contributions

I used the [Carmel network](carmel.md), spatial NGIAB weather and `runs/coast_30_pair/epoch-027`. For water years 2019 to 2022 I selected each year’s complete paired-observation training block with greatest upstream area-mean precipitation. Each block lies within one water year. I carried the forward states from September 2018. The [four windows](verification/fit_credit/carmel_windows.csv) span 671 hours with exclusive stops. Rain and runoff totals use mm. Peak discharge uses m³/s.

The 61 divides above Robles Del Rio (11143200) account for 78.5% of the area at the outlet (11143250) and 94.5% to 98.3% of modeled lateral water in these windows. The 14 intervening divides supply the rest. For each zone I multiplied its modeled hydrographs by `1 ± 0.001/f`, where `f` is its fraction of event runoff. This adds or removes equal volumes in either zone. Central differences of hourly discharge depth give [two columns](verification/fit_credit/carmel_zones.csv). Their difference redistributes water between zones. Their sum adds water to both.

| Observations | Column cosine | Smaller / larger singular value | Norm of difference / norm of sum |
|---|---:|---:|---:|
| Outlet | 0.972 to 0.984 | 0.091 to 0.117 | 0.092 to 0.135 |
| Both gauges | 0.600 to 0.629 | 0.426 to 0.449 | 0.511 to 0.546 |

The interior gauge makes redistribution easier to distinguish. To check finer spatial resolution I assigned a proportional perturbation to each divide and stacked hourly derivatives from all four events. In the [spectrum](verification/fit_credit/carmel_spectrum.csv) 61 of 75 columns exceed 10⁻¹² times the largest column norm. Six combinations at the outlet and seven with both gauges capture 99% of squared sensitivity (`modes99`). After giving each active column unit norm, those counts rise to 18 and 23. The counts depend on the events and scaling. The LSTM shares parameters across divides. Good outlet fit alone cannot establish the accuracy of individual runoff contributions.

## Training trials should measure fit alongside gradient direction

These replays support testing one or two earlier recurrent blocks with the usual weekly update frequency and norm clipping. I would retain both Carmel gauges and use the physical clamp when evaluating the direct initializer. A filter can screen timing changes cheaply. Final comparisons need the hydraulic solver, individual fitting scores and time to reach them. The frozen calculations omit parameter drift and stochastic dropout. They measure local sensitivity at the archived weights and provide no out-of-basin skill estimate.

## Independent checks recover the derivatives

[Direct PyTorch autograd](verification/fit_credit/checks.csv) reproduced all six recurrent variants with zero difference over blocks 36 to 39 at 03455500. The check differentiates the four-block unrolled model against the same hourly local runoff sensitivities as the manual reverse pass. At Carmel, six hours spanning the simulated peak of the 2020 event required 599 hydraulic steps. The serial adjoint agreed with PyTorch on lateral inflow and both entering hydraulic states to relative error below 1.1 × 10⁻¹⁴. Splitting the six hours in two and passing both state derivatives back recovered the uninterrupted result exactly. Doubling the two-zone finite difference to 0.002 changed the response matrices by less than 0.07% in norm. The directional adjoint check against the finite differences differed by less than 0.009%.

## Reproduction uses the archived fitting inputs and two CPU slots

The local scripts are in `runs/fit_dynamics/credit` and depend on `runs/owp_snow_report/replay.py` for a serial C++ build of `_routing.cu`. They use the original data under `/data/ngen` and the archived bundles above. These ignored scratch files are local to the training machine. Run from the repository root. Worker times included 263 s for the eight hydraulic derivatives, 339 s for their six parameter variants, 811 s for the lag decomposition and 414 s and 314 s for the two large-network checks. The Carmel filter check took 296 s. The commands below are sequential. The original checks ran at most two single-threaded diagnostics at a time.

```bash
(
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
python_bin="$HOME/miniconda3/envs/neuralhydrology/bin/python"
credit_dir=$(mktemp -d runs/fit_dynamics/credit/replay.XXXXXXXX)
cp runs/fit_dynamics/credit/*.py "$credit_dir/"
for task in shared theta zones spatial check memory direct transfer optimizer
do
    "$python_bin" -u "$credit_dir/$task.py"
done
"$python_bin" -u "$credit_dir/large.py" 11473900
"$python_bin" -u "$credit_dir/large.py" 02472000
"$python_bin" -u "$credit_dir/wide.py"
"$python_bin" -u "$credit_dir/fidelity.py"
"$python_bin" -u "$credit_dir/leverage.py" 11473900
"$python_bin" -u "$credit_dir/leverage.py" 02472000
"$python_bin" -u "$credit_dir/sensitivity.py"
"$python_bin" -u "$credit_dir/reroute.py"
"$python_bin" -u "$credit_dir/pack.py"
)
```
