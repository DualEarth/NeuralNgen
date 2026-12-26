# Source-gauge optimization audit

This review starts from NeuralNgen revision 0e85421, the distributed OWP snow study in `runs/owp_snow_distributed` and its archived fixed-weight replay. All new measurements use the original fitting watersheds. The replay diagnostics use the fitting years and the archived validation period. The short optimization experiments use only part of the original fitting period. Each test uses precipitation, temperature, elevation and slope. The scratch experiments run on CPU with one PyTorch thread per worker and preserve the saved training files.

## The OWP configuration targets a different sampling regime

The reference configuration under `/home/dualearth8/lstm_owp/trained_neuralhydrology_models/nh_AORC_hourly_slope_elev_precip_temp_seq999_seed101_2801_191806` uses a 126-unit single-layer LSTM with a linear output, a forget bias setting of 3, Adam, gradient clipping at 1, and targets in mm/h. Its training settings include 515 stations, 999 input hours, a score on the last hour, 256 samples per batch, NSE loss and 0.4 output dropout. The OWP BMI code scales the linear output back into mm/h before imposing the zero lower bound. See `lstm/bmi_lstm.py` in OWP revision 9d21f2c.

The NeuralNgen regional fit pooled 41 independent watersheds per update. It carried detached LSTM and channel state through 144 consecutive windows with 167 or 168 hours per window. Its loss used every available gauge-hour and its output dropout probability was 0.1. The earlier lumped control used 49 stations, six static attributes, a linear output, a common residual scale, and a constant learning rate. These comparisons motivate controls with matched predictors, stations, normalizers and sampling. OWP export retains the required linear head and physical clamp.

## A fixed physical offset limits dry-gauge leverage

The saved OWP configuration names NeuralHydrology 1.10.0. In local tag `v1.10.0` (2a57873), `neuralhydrology/datasetzoo/basedataset.py` lines 501–511 and 724–731 compute the gauge standard deviation before normalizing the target. The NSE objective in `neuralhydrology/training/loss.py` lines 239–257 then divides squared standardized errors by the square of (depth standard deviation + 0.1). For hourly target depth this offset corresponds to 0.1 mm/h. The exact source commit recorded in the example configuration (a2e9bb2) was unavailable in the local checkout. The version tag and local checkout d6d7aa5 agree on the ordering and offset.

For the distributed replay I converted each gauge's RMSE to mm/h using its NextGen contributing area. Each score averages the squared ratio of that RMSE to a denominator fixed by fitting data. The physical calculation uses only the relative weighting from the NeuralHydrology formula. It omits the common extra factor from globally standardizing the residual. That factor would affect gradient clipping during optimization. The diagnostic compares epoch rankings within each row. Loss magnitudes differ across denominators.

| Denominator in mm/h | Largest / smallest weight | Five lowest-loss epochs | Winner after leaving out one gauge | Winner in 10,000 resamples |
| --- | ---: | --- | ---: | ---: |
| Gauge SD + 0.013081, original selection | 111.38 | 3, 9, 6, 4, 11 | 37 / 41 | 44.53% |
| Regional SD of 0.130809, fitting from epoch 2 | 1.00 | 9, 26, 4, 5, 6 | 35 / 41 | 47.44% |
| Gauge SD + 0.1 | 7.29 | 9, 6, 4, 5, 26 | 41 / 41 | 58.73% |

The leave-one-out column counts occasions when the original winner under each rule retained first place after removing one validation station from the score. The resampling column uses 41 stations sampled with replacement, maintaining the same draw across all epochs and rules, NumPy seed 101. The maximum weight ratio compares equal depth residuals when averaging per-gauge mean losses. Neither operation updates any fitted parameter. The results quantify sensitivity of the already fitted checkpoints to the mix of scoring stations.

The three smallest depth variances belonged to 09484600, 08082700 and 11151300. Together they contributed 36.86% of the epoch 9 validation loss under the original rule, 8.28% under the physical offset, and 2.15% under the regional denominator. Epoch 9 improved on epoch 3 by 17.38% under the physical offset and had lower loss in 99.54% of paired resamples. Converting the physical comparison to the original NLDAS header areas preserved the five leading epochs. The archived epoch 9 weights are unavailable, so these checks concern validation exclusively.

## Negative local outputs were widespread at the selected epoch

I replayed the saved epoch 3 and 30 models from the original 744-hour warm-up over the 24,072 fitting hours at all 2,348 divides. The network used evaluation mode. Its denormalized linear head was recorded before applying the OWP lower bound. The area-weighted depth after clamping reproduced the prior independent local runoff series to within 2.7 × 10⁻¹⁵ mm/h. A negative pre-clamp value produces zero derivative of that local runoff with respect to the linear head at that instant. Other hours, other divides and storage can still contribute to the network gradient.

| Diagnostic | Epoch 3 | Epoch 30 |
| --- | ---: | ---: |
| Fraction of all divide-hours below zero | 80.98% | 28.51% |
| Median fraction below zero, area-weighted within basin | 84.16% | 24.81% |
| Median fraction of hours with every upstream divide below zero | 72.94% | 4.92% |
| Watersheds with every divide below zero for over half the hours | 34 / 41 | 1 / 41 |
| Watersheds with negative total signed depth on observed hours | 31 / 41 | 3 / 41 |
| Median area fraction below zero during concurrent top 5% observed flow hours | 37.23% | 0.00% |

The final row includes observed flows at or above each station’s 95th percentile, including ties. It identifies coincident local activity. Travel time and channel storage separate local generation from an outlet peak. The diagnostic cannot establish a required local response at the same hour.

For a paired dropout test, I selected one hour per fitting day using hour `(13 × day + 7) mod 24` with zero-based day index. At each of the 1,003 sampled hours, I applied 24 independent 0.1 dropout masks to the fixed hidden output, then recomputed the linear head and OWP clamp. Relative to the deterministic output at the identical hours, median basin volume increased by 2.37% in epoch 3 and 0.66% in epoch 30. This isolates the direct mask effect with weights held constant. It leaves the influence of training regularization open.

## The final training weeks had unusually low flow

For the original 41 fitting gauges, the mean observed depth over all valid fitting hours was 0.05457 mm/h. It was 0.02393 mm/h over the final 13 optimizer windows. For the 38 gauges with at least 80% coverage in that tail, 32 had lower mean flow than over their own fitting record. The median station ratio was 0.169. The final four windows yielded a median ratio of 0.126 across 37 eligible gauges.

The ten highest-error weeks accounted for 36.5% of full fitting loss at epoch 3 and 30.2% at epoch 30 under the pooled scale. I used the frozen routed prediction, original mask, original counts and exact balanced training windows. The final 13 windows still showed negative mean residual at epoch 3 and positive mean residual at epoch 30. The seasonal pattern alone cannot explain the reversal of volume bias.

## Matched calendar controls give different winners by metric

The small controls use 03455500, 02465493, 08050800, 02395120, 09508300, 01170100, 11451100 and 08082700. These eight disjoint networks were in the original fitting set. Each uses 744 hours of warm-up starting December 1, 2008, then 52 complete weeks of fitting starting January 1, 2009. The following 26 weeks from December 31, 2009 through June 30, 2010 supply an internal validation interval. All dates are UTC. Each of the eight epochs contains 52 Adam updates. No routing occurs in these controls, so the comparison isolates the local recurrent model.

The single-unit control averages divide elevation and slope by area within each basin. It standardizes these averages across eight basins, with one hourly weather series for each basin. The local control evaluates each of 116 divides with its original terrain and basin-average hourly weather and sums the resulting depths by contributing area. The local model uses the archived regional scaling implementation. I fit moments on the short fitting interval alone. Both models use a 126-unit OWP LSTM and nonnegative runoff. Each gauge contributes equally after normalizing by its valid fitting hours and dividing residual depth by its fitting standard deviation plus 0.1 mm/h.

I paired the initial weights and dropout masks across schedules within each seed and resolution. A mask belongs to a particular divide, hour and epoch, independent of when the optimizer processes that sample. Adam uses 0.001 for two epochs, 0.0008 for two epochs, then 0.0005. The gradient norm limit is 1. At the end of each epoch the model replays the entire chronology with dropout disabled. Selection uses minimum internal validation loss. Each quoted NSE or volume bias aggregates by taking the median first over eight stations, then over seeds. A smaller selection loss need not improve either median.

Each schedule covers every target hour exactly once per epoch. Each restart uses actual weather from the preceding 744 hours. A block contains 13 consecutive weeks. The four blocks are calendar segments of equal duration, independent of the exact dates of the meteorological seasons.

| Schedule | Order and state | Extra warm-up work per site and epoch |
| --- | --- | ---: |
| Continuous | All gauges in chronological order with persistent state | 0 h |
| Restart | All gauges in calendar order with state reinitialized before each block | 2,232 h |
| Rotate | A common starting block advances by one each epoch, with a restart before each block | 2,232 h |
| Stagger | Two gauges per starting block, with the starting block advancing each epoch and a restart before each block | 2,232 h |
| Offset | Same order as stagger, with carried state across consecutive blocks and restarts only when the clock wraps | 558 h on average |

The single-unit sweep used seeds 101, 202, 303 and 404. These controls used independently generated masks, so specific fitted scores are comparable within this sweep. They do not replicate the production RNG trajectory.

| Schedule | Selected loss | NSE | Absolute bias | Seeds improving loss | Seeds improving NSE | Seeds improving absolute bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Continuous | 0.8522 | 0.359 | 47.7% | Reference | Reference | Reference |
| Restart | 0.8653 | 0.358 | 50.8% | 2 / 4 | 2 / 4 | 1 / 4 |
| Rotate | 0.8527 | 0.319 | 36.3% | 3 / 4 | 0 / 4 | 4 / 4 |
| Stagger | 0.8360 | 0.302 | 47.9% | 4 / 4 | 1 / 4 | 2 / 4 |
| Offset | 0.8476 | 0.353 | 52.4% | 3 / 4 | 2 / 4 | 1 / 4 |

Rotating the last block improved absolute volume bias across all seeds, while median NSE fell in all four paired comparisons. Staggering stations reduced the minimum loss in each seed. Averaging losses over the final three epochs before taking the median over seeds gave 0.8803 for staggered training and 0.8658 for continuous chronology. The selected improvement is sensitive to which epoch represents the fit. At seed 101, the continuous model's median signed validation bias across the eight epochs was −6.9% immediately after the second block and −45.3% after the fourth. The same ending quarter can combine a change in weather, accumulated updates and a particular sequence of target errors. These comparisons support keeping chronology and monitoring fluctuations.

## Updating the weights changes the state that past weather would produce

To test the error introduced when carrying a detached state between optimizer steps, I used the single-unit continuous model with seeds 101 and 202. In epochs 1, 4 and 8 I sampled updates 2, 10, 18, 26, 34, 42, 50 and 52. Each reference state comes from replaying the actual weather from the beginning of warm-up to the current hour under the current weights. The reference uses no observation and no dropout during this initialization. It is a diagnostic for the cost of carrying a state produced by earlier weights.

For the next 168 hours I compared deterministic runoff and, separately, parameter gradients of the residual loss with the same dropout mask. Both gradient calculations detach the starting state and truncate at the same weekly boundary. Cosine similarity measures alignment of the two parameter gradients before clipping. I also computed the norm of their difference divided by the norm of the reference gradient. The diagnostic side branch never updates the production trajectory of the control. Each seed's eight logged fitting losses agree with its independent chronological run within relative tolerance 10⁻⁹.

For the same frozen comparisons I tested one- and four-week refreshes. Each reuses the cached detached state at the beginning of the lookback, runs only the recurrent model forward over the actual preceding weather at the current weights, then detaches before computing the current gradient. The refresh uses the available weeks if fewer than four have elapsed. The four-week maximum is 672 hours. Each cell below is the median over 16 sampled updates.

| Epoch | Replayed weeks | Mean absolute shift in next week's hourly runoff (mm/h) | Gradient cosine | Relative gradient difference |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0.009118 | 0.6531 | 0.8601 |
| 1 | 1 | 0.004287 | 0.8399 | 0.5423 |
| 1 | 4 | 0.000545 | 0.9928 | 0.1264 |
| 4 | 0 | 0.004674 | 0.8886 | 0.4792 |
| 4 | 1 | 0.002178 | 0.9694 | 0.2664 |
| 4 | 4 | 0.000866 | 0.9896 | 0.1239 |
| 8 | 0 | 0.001903 | 0.9964 | 0.0895 |
| 8 | 1 | 0.000488 | 0.9994 | 0.0346 |
| 8 | 4 | 0.000028 | 1.0000 | 0.0054 |

The held-parameter test measures state consistency with a full weather replay. It does not measure the skill of weights trained with the refresh active. In a routed run, changing the local recurrent state would also leave the hydraulic state reflecting runoff generated at earlier parameter values.

## The refresh improves state agreement more consistently than validation skill

I repeated the entire single-unit optimization with each refresh active before every update after the first. Weights, masks, target hours, optimizer and validation conditions match the continuous control for each seed. These are new fits subject to the same eight-epoch budget. The extra forward hours count recurrent work at each site within an epoch. They exclude the unchanged warm-up, fitting and validation passes.

| Replayed weeks | Extra forward hours | Selected fitting NSE | Selected validation loss | Validation NSE | Validation absolute bias | Seeds improving loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0.281 | 0.8522 | 0.359 | 47.7% | Reference |
| 1 | 8,568 | 0.317 | 0.8625 | 0.356 | 49.8% | 1 / 4 |
| 4 | 33,264 | 0.325 | 0.8439 | 0.346 | 44.5% | 2 / 4 |

The four-week refresh increased validation NSE in two seeds and reduced absolute bias in three. The median across seeds of mean validation loss in epochs 6 through 8 was 0.8700 with the four-week refresh and 0.8658 with ordinary state carry. Refreshing would add another recurrent forward computation to each update and require a distinct decision about channel state consistency. Given the small and variable gains, retain detached state carry.

## Divide-level offsets improved selected volume errors in two seeds

The divide-resolved control used all 116 terrain rows at the same eight gauges, with seeds 101 and 202. The local fluxes were area weighted at the outlet. The test compared continuous training with three alternatives. Offset preserves state across contiguous windows while staggering the starting week by a quarter across gauges. The checkpoint rule and scoring periods remained fixed.

| Schedule | Selected loss | Validation NSE | Validation absolute bias | Last-three-epoch mean loss | Last-three-epoch absolute bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Continuous | 0.8429 | 0.316 | 50.4% | 0.8620 | 53.3% |
| Restart | 0.8593 | 0.387 | 46.2% | 0.8687 | 46.6% |
| Rotate | 0.8067 | 0.308 | 40.3% | 0.8522 | 34.6% |
| Offset | 0.8103 | 0.328 | 33.7% | 0.8463 | 51.6% |

For the last two columns I averaged the epoch-level metrics from epochs 6, 7 and 8 within a seed, then took the median across seeds. Offset lowered selected loss and absolute bias in both seeds. Median NSE went from 0.254 to 0.371 at seed 101 and from 0.377 to 0.285 at seed 202. The bias gap shrank from 16.7 to 1.8 percentage points when comparing the final three epochs together. Both resolutions covered exactly 52 updates per epoch. Restart and rotate produced identical validation losses at epoch 1 whenever their order was identical. Across 11,648 updates in the two schedule sweeps there was one zero-gradient step, under staggered single-unit training.

## The first routed comparison tested the physical offset

The first controlled comparison used a fixed physical residual scale of training depth standard deviation plus 0.1 mm/h throughout, including checkpoint ranking. The [completed comparison](distributed_iteration.md) retained the physical offset for model selection and adopted pooled depth for both stages of the OWP optimizer. Retain a common validation denominator across epochs and recompute the scores from gauge data in physical units. Save recoverable weights and scaler references at each epoch. Record frozen fitting scores, paired validation scores, signed and absolute volume bias, joint passes, and inactive divide- and network-hours. Tracking only fully inactive watersheds over an entire validation year misses the high fraction of hours affected by clipping.

Preserve chronological detached carry and the OWP linear head with a physical lower bound in deployment. State refresh improved agreement with a freshly initialized model while adding work and yielding mixed skill. A separate routed check could test cyclic offsets if volume fluctuations persist. It would need actual prior weather at each new start and a reset of both the recurrent and hydraulic states whenever a basin's clock wraps. The small CPU controls cannot isolate the influence of channel travel times or establish skill on new watersheds.

## Local reproduction record

The analysis ran on December 25, 2026 from approximately 20:12 through 20:32 UTC. The recorded study and training logs remain unchanged. The experiment scripts and detailed tables are local scratch artifacts in `runs/optimization_audit`. The CPU controls used the `runs/dev_iteration` source snapshot of the starting revision, the `cases.py` helper from that directory, the original inputs and the archived source replay. The examples assume the neuralhydrology environment is active and the working directory is the project root.

```sh
export PYTHONPATH="$PWD/runs/dev_iteration/src:$PWD/src"
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
audit=runs/optimization_audit
python "$audit/scales.py"
python "$audit/frozen_head.py"
python "$audit/season.py"
python "$audit/order.py" single 101,202,303,404 8 chron,reprime,rotate,stagger,offset 3
python "$audit/order.py" local 101,202 8 chron,reprime,rotate,offset 4
python "$audit/order_summary.py"
python "$audit/state.py"
python "$audit/refresh.py"
python "$audit/refresh_summary.py"
```

The archived comparisons are in `scales.csv`, `head.csv` and `season.csv`. The complete schedule tables are `order_single_8.csv` and `order_local_8.csv`. State diagnostics are in `state.csv`, `probe_single_101.csv` and `probe_single_202.csv`. The selected state-refresh conditions are in `refresh_winners.csv`. The scripts reuse completed scratch outputs when present. Use a fresh scratch directory for an independent repeat.
