# Channel routing retained its gradients and ran faster on the GB10

This review started on December 25, 2026 at 20:11 UTC from revision `0e85421`. It covers the [channel equations](../src/neuralngen/distributed/routing.py), [CUDA interface](../src/neuralngen/distributed/_cuda.py), [forward and reverse kernel](../src/neuralngen/distributed/_routing.cu) and [channel tests](../tests/test_channel_cuda.py). All field networks came from the historical fitting set. The checks used small replays, synthetic lateral inflows or frozen weights. No optimizer updates were made in this review.

## Two changes reduced work per hydraulic step

The full calculation of floodplain Manning conveyance included a fractional power even when the floodplain was dry. Below bankfull depth the floodplain area and its depth derivative are both zero. The revised kernel skips that calculation. At bankfull it retains the reference derivative of the increasing limb of the clamped flood depth. Above bankfull, a channel with zero floodplain width continues to include the exposed vertical walls in main-channel friction.

Each step formerly recomputed the wetted area of every cell from its depth and then synchronized the entire grid before reconstructing fluxes. The revised kernel initializes area with depth at the start of an hour and writes the next area alongside the new depth, before the existing barrier. A rejected Courant trial writes only the proposed next values. A retry reads the unchanged current state. Replay retains the original tape size, equations, solver precision, Courant limit and sequence of operations used to evaluate each area.

The [bankfull regression](../tests/test_channel_cuda.py) compares CPU and GPU velocities and their sensitivities to lateral discharge and initial depth after one second. Six independent 500 m channels start at rest. Paired channels at 0.25, 1.0 and 1.25 m have bankfull depth 1 m, with and without floodplains. Initial discharge, and therefore the first-step depth change, is zero. This isolates the behavior of the drag derivative at the threshold. The suite also checks rest, reverse flow, flood waves, per-reach storage, confluences, dry starts and state carry.

## Paired replays reduced routing time by 6% to 10% on two wet windows

The [paired records](verification/routing_iteration/paired.csv) include all timed passes. The comparison used the original and revised kernels on a GB10 with PyTorch 2.11.0+cu128. Each timed interval includes channel forward calculation, host water balance checks and reverse propagation to input flows. Times exclude model evaluation, setup, compilation and a first untimed pass. Both kernels received identical states and inputs. Their execution order alternated. The scalar objective summed, over networks, the mean squared reach-end flow plus 0.01 times mean squared final cell depth.

| Case | Networks | Hours | Paired repetitions | Original median | Revised median | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| August 21, 2010 at 17 UTC | 5 | 6 | 5 | 67.45 ms | 60.75 ms | 9.94% |
| March 28, 2009 at 12 UTC | 4 | 6 | 5 | 402.62 ms | 377.55 ms | 6.23% |
| Bank overtopping and reverse velocities | 4 | 2 | 2 | 283.27 ms | 275.75 ms | 2.65% |

For each real group, the start maximized six-hour precipitation averaged equally across its gauges on the historical fitting calendar. The frozen epoch 3 model used precipitation and temperature with elevation and slope, beginning 168 hours before each window. The last 12 antecedent hours initialized the channels from rest. The stress case used synthetic inflows and initial depths cycling through 70%, 100% and 130% of bankfull. Internal velocities included −0.3 m/s. SHA-256 digests of both state tensors, integrated discharge, balance residuals and lateral gradients matched exactly in every comparison. All accepted step counts matched. The measurements quantify routing cost on the sampled windows. Whole-epoch time also includes the LSTM, validation, hydrograph processing, I/O and optimizer.

### Other launch and arithmetic changes gave mixed results

- The [dispatch test](verification/routing_iteration/dispatch.csv) used two synthetic hours, four uniform meshes of 64 to 2,048 cells and six actual geometries. It compared the original 32 or 64 threads per block with fixed warp, 128-thread, 256-thread and single-block launches. A single block sped up the 80-cell network but required 0.619 s on the 1,716-cell network versus 0.123 s with the original policy. Keep the existing launch settings.
- The [first arithmetic sweep](verification/routing_iteration/variants.csv) compared skipping dry floodplain work, storing wetted areas, fusing velocity and wave-speed evaluation, and removing a synchronization from the wave-speed reduction. The [second sweep](verification/routing_iteration/lean.csv) narrowed the dry-floodplain calculation to the branch needed for overbank flow. The chosen variant is `leancache`. It avoids duplicating the main-channel formula. The joint five-network synthetic case fell from 0.13770 to 0.11655 s.
- A [final sweep](verification/routing_iteration/sweep.csv) repeated the paired events with five further variants, each compared with the revised kernel (`candidate`). These reused internal donor areas (`interior`), skipped inactive velocity directions (`directional`), guarded drag at a dry face (`dry`), stored reverse drag derivatives (`rev`), or combined directional and derivative changes (`revdir`). None produced a consistent gain. The stored derivative made the four-network wet case 3.9% slower. These variants remain outside the production kernel.

## Low background runoff delayed a weekly pulse

The [pulse experiment](verification/routing_iteration/pulse.csv) covers all 41 historical fitting networks. A serial build of the CUDA forward equations applied a spatially uniform 0.1 mm increment during one hour. One run started from dry channels with no further runoff. A second used a uniform 0.03 mm/h background over a 24-hour warm-up and the following 168 hours. The second case subtracts the discharge of a matching run without the pulse. Divide area converted each depth to lateral flow. At hour k the fraction is the sum of incremental outlet volumes through that hour divided by pulse volume. Multiple terminal faces are summed. Hour 1 is the injection hour. Empty half-arrival values indicate less than half the pulse reached the outlet by hour 168.

| Background | Median peak hour | Median fraction by hour 24 | By hour 72 | By hour 168 |
| --- | ---: | ---: | ---: | ---: |
| Dry | 34 | 9.47% | 63.58% | 89.67% |
| 0.03 mm/h | 10 | 98.49% | 100.00% | 100.00% |

Seven dry-start networks released less than half of the pulse within 168 hours. At 02472000 the dry-start result was 9.53%. With the imposed background, all networks released at least 99.67% by that hour. The background case measures incremental discharge, so storage differences can produce small transient excursions above 100%. Maximum absolute hourly continuity residual in the pulse runs was 3.71 × 10⁻⁹ m³. The loader reported the two known local area discrepancies at 11151300 and used the divide polygons.

The trainer carries hydraulic storage across successive windows and detaches the gradient at each boundary. A late pulse can therefore influence flow in the following window while supplying little direct gradient to the earlier runoff. The diagnostic describes two idealized initial conditions. Real low-flow behavior depends on prior weather, network geometry and continuing inflows.

## The fixed-clock derivative followed a 168-hour volume perturbation

The [gradient check](verification/routing_iteration/gradient.csv) used four small development networks and four larger networks under each of the two pulse conditions. The reverse solver differentiated the sum of hourly outlet discharges with respect to the injection depth, with the accepted time increments held fixed. Divide-area weighting converted lateral derivatives to a derivative of outlet volume with respect to input volume. Central differences with ±10⁻⁵ mm and ±10⁻⁶ mm reran the adaptive solver independently, including its step-size decisions.

Across 16 cases the median absolute derivative discrepancies were 8.03 × 10⁻¹¹ and 5.80 × 10⁻¹⁰, respectively. The largest was 0.00177 at 02296500 under the background flow, where the accepted substep count changed in 15 hourly intervals. The dry result for 02472000 gave a derivative near 0.300 even though the fraction of the original pulse delivered was 0.0953. The derivative measures a small change around the imposed pulse and includes the nonlinear response of flow speed to depth. Hourly event errors can have different sensitivities from this integrated measure.

## Independent CPU calls preserved the deployment batch size

A [CPU replay comparison](verification/routing_iteration/replay_throughput.csv) held the exported model, inputs and initial state fixed. Twelve successive 168-hour windows used the [four- and eight-network development groups](distributed_iteration.md). Combining basins into a single LSTM call changed runoff by up to 1.19 × 10⁻⁷ mm/h and recurrent state by 7.63 × 10⁻⁶. Running independent networks in four threads preserved the original batch shape and matched the serial outputs exactly.

The [window-by-window replay](verification/routing_iteration/window_cpu.csv) timed `DistributedLSTM.runoff` in the same order as validation, with a synchronization between windows. The four-network trial used 16 windows and three rotating repetitions. Serial median runtime was 2.819 s, a persistent four-thread pool took 1.034 s, and a fresh pool each window took 1.065 s. For eight networks over 12 windows the respective medians were 5.169, 1.843 and 1.861 s. Runoff, lateral inputs and both recurrent states agreed exactly. The test left the router outside the timed region.

Projecting the four-network timing difference onto 83 windows gives a possible saving of 9.26 s, about 16% of the first three baseline validation passes’ median of 58.52 s. The earlier CPU comparison under different load suggests a smaller saving of about 5 s. The [complete timed comparison](#whole-validation-confirmed-the-four-worker-choice) below measures this saving with the channel solver included.

## Reproduction and verification

The source changes are confined to the CUDA hydraulic kernel and its bankfull test. The original and revised kernel SHA-256 digests are `78cf5de41ea322fdce9674201332a7384baae4b6b54acb26adc05a9a05c812e5` and `f2d86514042268cec2c45309f6949294d2a07d55c0047c6e8bdfc4e006130e9a`. The shared worktree contains the original model in `runs/owp_snow_distributed/epoch-003`, data manifests in `/data/ngen/owp_snow`, and local timing scripts and raw logs in `runs/dev_iteration/routing`. The archived tables are independent of these scratch files.

```sh
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q -W error tests/test_channel_cuda.py tests/test_channel_routing.py
ruff check tests/test_channel_cuda.py
ruff format --check tests/test_channel_cuda.py
for tool in synccheck memcheck racecheck
do
    compute-sanitizer --tool "$tool" --error-exitcode 66 --kernel-name kne=route \
        python -m pytest -q -W error tests/test_channel_cuda.py
done
```

All 47 channel tests passed. All 13 CUDA tests passed in each of the three sanitizer runs. The filter scoped checks to the routing kernel. The tools reported zero errors and the race check reported zero hazards. Ruff passed. The original benchmark harness needed an explicit device allocation to initialize the CUDA context before the standalone runtime compiler call. A missing frozen model argument in the scratch timing harness was corrected before collecting the per-window CPU results. Neither issue affected the production code.

The local benchmark scripts expect the neuralhydrology environment, source tree and files above. The serial derivative check uses the adapter in `runs/owp_snow_report/replay.py` to compile the forward and reverse stencil with sequential loops in place of parallel grid traversal. The benchmark records remain local to this workspace. The following commands reproduce the principal comparisons from the root of that checkout.

```sh
d=runs/dev_iteration/routing
python "$d/paired.py"
python "$d/pulse.py"
python "$d/gradient.py"
python "$d/replay_throughput.py"
python "$d/window_cpu.py"
```

## Four CPU workers reduced local replay time by 36% to 59%

A follow-up on December 25 from 20:31 to 20:39 UTC tested validation in an isolated source copy. Each process built a frozen CPU LSTM from the four-network epoch 3 diagnostic weights and shared that model across its networks. Inputs were precipitation, temperature, elevation and slope. Each network kept its own batch shape and recurrent state. The group advanced once per window in its original order, with a fresh pool of at most four workers in the proposed patch. A pass-through returned each network’s lateral flow in place of the router. The experiment used no GPU, hydraulic solve, scoring or weight update.

The four- and eight-network groups followed `runs/dev_iteration/cases.py`. Their 83 windows covered a 744-hour warm-up, 52 fitting weeks and 26 validation weeks. A larger group used 1,680 hours from the beginning of the historical fitting records for 02296500, 03346000, 04197100, 02469800, 03340800, 03364500, 03439000 and 03456500. These networks supplied only weather, static attributes and geometry for a timing check. The groups covered 400, 1,244 and 3,613 channel cells respectively, within the 4,096-cell grouping limit.

The table gives medians of three fresh processes per setting in rotating order. Each entry pairs elapsed seconds with the increase in peak resident memory in MiB. The timer sums calls to `_advance`, including pool startup, worker completion, depth conversion and assembly of the results. It excludes loading, group construction and output hashing. Peak growth uses Linux `VmHWM` after replay minus `VmRSS` before the first window. The estimate can include earlier allocations, memory held by the allocator and transient digest buffers.

| Networks | Divides | Hours | Serial | 2 workers | 4 workers | 8 workers |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 45 | 13,848 | 7.43 s / 18 MiB | 4.96 s / 33 MiB | 4.76 s / 49 MiB | 5.15 s / 50 MiB |
| 8 | 116 | 13,848 | 17.79 s / 34 MiB | 11.77 s / 45 MiB | 8.78 s / 75 MiB | 7.66 s / 110 MiB |
| 8 | 342 | 1,680 | 5.25 s / 105 MiB | 3.27 s / 169 MiB | 2.14 s / 214 MiB | 1.64 s / 252 MiB |

The worker count was capped by the number of networks, so the final two settings on the first row repeat the same four-worker comparison. The four-worker range was 4.64 to 4.86 s on the first row, 8.42 to 10.32 s on the second and 2.03 to 2.24 s on the third. The 2.67 s local saving on four networks equals 5.3% of the median 50.11 s for nine earlier full validation passes. This supersedes the projection from short windows above. Only a paired comparison including routing can establish the total benefit.

The four-worker cap balances the 9.00 s saving for the eight development networks against another 1.13 s for eight workers, which required 35 MiB more peak host memory. Four workers needed roughly 109 MiB more than serial on the largest group. Restricted CPU affinity, concurrent jobs, larger hidden states and other CPU libraries can change that trade. The complete replay below uses this cap.

### Ordering, gradients and random state were preserved in the CPU checks

All 36 trials produced the same digest within each group. The digest covers runoff, lateral discharge, hidden and cell states in network and window order, including tensor bytes, shapes, strides, data types and gradient flags. The CPU random state remained unchanged during frozen replay. Separate controls checked deliberately reordered worker completion, error propagation, thread cleanup, float32 and float64 weights, unchanged shared model state, and bfloat16 autocast on the serial path. A mixed supervised window reproduced gradients and the dropout random state exactly. Each worker sets gradient mode explicitly. The serial branch handles training, active dropout, inference mode, CPU autocast, multiple intra-op threads and CUDA device metadata. The CUDA guard used simulated device metadata with actual CPU tensors.

The CLI's `torch.set_num_threads(1)` reached all four workers on this installation with OpenMP and MKL thread counts set to 1, 2 or 4, and with both variables unset. Separate checks with PyTorch intra-op counts of 2 and 4 stayed serial and matched the original implementation. The prototype assumes the standard read-only OWP forward path and a model that stays frozen until the group completes. Custom hooks that mutate shared state would need separate review.

### The initial CPU benchmarks used an isolated prototype

The scratch source, optional `cpu_replay.diff` and `cpu_replay_test.diff`, 36 timing records in `main.jsonl` and `rounds.jsonl`, and control logs reside in `runs/routing_iteration`. The checkpoint `runs/dev_iteration/base_four/check_003.pt` had SHA-256 `d4d484fb1dfc32e3a8917c8bc2f6c3cb26da1454ac86ceb215edf502c37aa79a`. The optional regression passed on the isolated source, and both changed files passed Ruff checks. The harness switched to hashing raw bytes after NumPy rejected bfloat16 conversion. Pytest’s cache was disabled for the isolated invocation because using `/dev/null` as the test configuration otherwise put the cache in `/dev`.

```sh
cd runs/routing_iteration
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 3 python run.py
nice -n 3 python rounds.py
python summary.py
python -W error verify.py
python -W error extra.py
python -m pytest -c /dev/null -p no:cacheprovider -W error -q tests/test_distributed_regional.py::test_grouped_cpu_replay_keeps_order_and_training_gradients
```

### Whole validation confirmed the four-worker choice

Two complete replays for each combination of solver and worker count are in the [timing table](verification/iteration/replay_timings.csv). On the eight-network test, mean time fell from 69.87 s with the original implementation to 59.71 s with the revised kernel and 47.98 s with four CPU workers evaluating independent LSTMs. On four networks, the corresponding times were 46.90, 40.13 and 36.56 s. Validation discharge and divide runoff totals were byte-identical across all six replays per size. The main trainer now uses the guarded four-worker branch during frozen replay. Training keeps its original order. The earlier sandbox test was archived as `tests/test_distributed_regional.py.txt` inside the scratch copy to avoid duplicate pytest collection. The current repository regression is in [the regional tests](../tests/test_distributed_regional.py).
