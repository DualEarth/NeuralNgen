# Training fit depends on precipitation timing and recurrent state

Run from the repository root with the neuralhydrology environment and the original local checkpoints.

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 python -B development_logs_and_review/verification/fit_sensitivity/sensitivity.py
```

The two-thread CPU replay loads the [training panels](../../../scripts/verify_training_response.py) from `/data/ngen`. The separate seed 101 checkpoints come from `runs/fit_dynamics/routed/{panel}-1-0-101-v9/check_003.pt` and `runs/fit_dynamics/local/{panel}-1-0-101-shuffled72/072.pt`. Each model runs in evaluation mode with its saved weights and normalization buffers. Scaling moments are identical within each training design. Joint training uses pooled moments from both panels. Nonnegative divide runoff enters the gauge average directly, weighted by upstream area before channel transport.

## A one-week precipitation delay reduces median fitting NSE below zero for shuffled72

Each entry is median hourly NSE over six gauges and 52 weeks. Scores use each gauge's original valid hours and observed depth throughout.

| Probe | Mixed v9 | Mixed shuffled72 | Coast v9 | Coast shuffled72 |
|---|---:|---:|---:|---:|
| Continuous | 0.466 | 0.948 | 0.338 | 0.878 |
| Delay precipitation | 0.048 | −0.039 | 0.048 | −0.316 |
| Delay temperature | 0.463 | 0.823 | 0.334 | 0.847 |
| Mean weather | 0.466 | 0.948 | 0.347 | 0.838 |
| Mean terrain | 0.464 | 0.923 | 0.333 | 0.841 |
| Reset weekly | 0.354 | −0.164 | 0.300 | 0.376 |

- Each delay replaces one field at scored hour t with its value 168 hours earlier. The original 720-hour spin-up supplies the first week's delayed values.
- Each spatial probe gives every divide the network's area-weighted mean weather or terrain for spin-up and scoring. Carmel uses one mean across 75 unique divides for both gauges. Mixed-panel weather already repeats across each network. Its mean reproduces every input exactly.
- Resetting both recurrent states before weeks 2 through 52 preserves spin-up and the first week. With shuffled72, 11 gauges pass continuously and zero pass under resets. A pass needs NSE ≥ 0.5 and absolute volume bias ≤ 25%.

Coastal median absolute volume bias for shuffled72 rose from 10.4% to 19.1% with mean terrain. At Corralitos, terrain averaging reduced NSE by 0.105. At Ammonoosuc, delayed temperature reduced NSE by 0.389. These probes measure sensitivity on the fitting record. The checkpoints differ in training procedure and update count. Causal attribution and forecast skill require separate tests.

## A weekly reset leaves at most two passing gauges with the shared model

We repeated the same six probes on shared twelve-gauge models from `runs/fit_dynamics/routed/{panel}-1-0-{seed}-{tag}/`. The joint version 9 reference uses `both_v9/check_003.pt` with seed 101. The selected procedure uses `both_twice_delay/check_000.pt` with seeds 101 and 902. Each tag is part of the directory name. Predictions in this table use the direct upstream projection before routing.

| Probe | Mixed 101 | Mixed 902 | Coast 101 | Coast 902 | Passing across both panels 101 / 902 |
|---|---:|---:|---:|---:|---:|
| Continuous | 0.933 | 0.930 | 0.753 | 0.717 | 12 / 12 |
| Delay precipitation | −0.017 | −0.055 | −0.547 | −0.364 | 1 / 1 |
| Delay temperature | 0.741 | 0.755 | 0.717 | 0.659 | 10 / 11 |
| Mean weather | 0.933 | 0.930 | 0.660 | 0.647 | 12 / 11 |
| Mean terrain | 0.885 | 0.864 | 0.749 | 0.724 | 11 / 12 |
| Reset weekly | −0.142 | 0.034 | 0.040 | 0.258 | 2 / 1 |

Both coastal repetitions lost median NSE after spatially averaging weather. Terrain averaging had a larger effect on the mixed-panel medians. A frozen perturbation measures dependence on the learned inputs. A lumped model trained from scratch can adapt its weights to area means.

[Gauges](gauges.csv) gives paired changes from continuous replay. `response_sd` divides the RMS change in predicted flow by the observed population standard deviation. [Panels](panels.csv) reports medians of individual scores and paired changes. Across 60 control gauge scores, the maximum absolute discrepancy from archived direct scores was 0.00000123 NSE and 0.000454 percentage points of volume bias, rounded up.
