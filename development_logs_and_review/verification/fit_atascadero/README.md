# Two flood hours explain most of Atascadero’s remaining error

Atascadero Creek (11120000) has 11 upstream divides and 50.584 km² of modeled area. The seed 101 coastal experiment covers October 1, 2018 through September 29, 2019 UTC, with 8,732 paired training hours. All depths are in mm/h unless labeled as daily totals.

## The February 2 storm supplies a clear precipitation signal

The [hourly trace](storm_trace.csv) shows area-mean rain of 17.62 and 21.34 at 15 and 16 UTC on February 2, 2019. Observed discharge depth reached 8.11 and 9.41 at 17 and 18 UTC. These two hours carry 65.3% of observed squared deviations and 81.6% of the delay model’s routed squared error. Recomputing its NSE and observed mean without these hours gives 0.658. Omitting that day gives 0.728. These sensitivity checks leave the complete record as the scoring target.

| [Saved replay](replay.csv) | Local NSE | Routed NSE | Bias | Best shift | Shifted NSE | Local depth cap | Direct NSE upper bound |
|---|---:|---:|---:|---:|---:|---:|---:|
| v9 warm start | 0.072 | 0.050 | −72.6% | −4 h | 0.068 | 0.453 | 0.257 |
| v9 routed epoch 3 | 0.092 | 0.075 | −39.6% | −3 h | 0.089 | 0.462 | 0.260 |
| shuffled72 | 0.450 | 0.291 | −2.5% | −3 h | 0.441 | 1.559 | 0.511 |
| physical | 0.457 | 0.283 | −4.9% | −3 h | 0.449 | 1.667 | 0.529 |
| delay | 0.446 | 0.354 | −5.8% | −2 h | 0.436 | 1.651 | 0.526 |

Local scores use area-weighted runoff before transport. Each new initializer received a full hydraulic replay at routed epoch zero. Timing sensitivity maximizes NSE over integer shifts from −24 to +24 hours on a common interior record. Negative shifts advance the simulation.

## The frozen linear head limits storm runoff

With dropout disabled each LSTM hidden value lies in [−1, 1]. The maximum possible nonnegative local depth for an unchanged head is bounded by $U=\max(0,\mu+\sigma(b+\sum_j |w_j|))$, using the output mean and SD, bias and weights. The area-weighted local mean obeys the same bound. Replacing every observation y by min(y, U) gives an optimistic direct NSE ceiling. Channel storage requires a separate routed assessment.

The delay model produced 11.15 mm local runoff on 70.31 mm of rain. Observed flow totaled 31.33 mm. Its local peak of 1.420 reached 86.0% of U. At that instant 75.2% of the combined divide-area and absolute head-weight share had hidden activation above 0.9 in its maximizing direction. [Doubling only that day’s precipitation](rain_response.csv) raised the crest to 1.506. Removing the rain reduced it to 0.0048. Temperature, terrain, antecedent weather and weights stayed fixed.

## The channel transmits sharp pulses

[Dry-start pulse tests](pulses.csv) delivered 1, 5, 10 or 20 mm uniformly over all divides for one hour. [Outlet peaks](pulse_response.csv) were 0.268, 1.874, 3.592 and 10.083 after 2, 2, 2 and 1 hours.

The [storm reroute](storm_cases.csv) carried the preceding 120 hours of saved delay runoff through the CPU Saint-Venant solver. The next 72 hours reproduced saved discharge within 7.2 × 10⁻¹⁴ mm/h. The original peak was 1.34 at 20 UTC. Concentrating each divide’s daily runoff into the two wettest consecutive hours gave 4.55 at 17 UTC. Passing half the recorded rain directly into the channels for one day gave 8.62 at 17 UTC. These imposed pulses diagnose timing and magnitude. The first redistribution uses the full day’s total and both interventions bypass the learned head.

Prioritize a test of faster growth in output amplitude while retaining simultaneous checks of bias and low flows at the other gauges. A constant timing shift alone leaves every saved replay below 0.5 NSE.

## Reproduction uses saved training inputs

From the repository root in the neuralhydrology environment, run `PYTHONPATH=src CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B development_logs_and_review/verification/fit_atascadero/reproduce.py`. The [script](reproduce.py) reads the local `runs/fit_dynamics` archive and checks checkpoint identity, original scores, hourly pairing and constituent divide weights. Two runs reproduced all six tables byte for byte. The second took 11.0 seconds on CPU. No model updates or holdout evaluations were performed.
