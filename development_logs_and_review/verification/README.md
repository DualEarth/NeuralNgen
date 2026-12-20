# Verification record for the distributed OWP workflow

All weather, hidden runoff and gauge observations in the training comparisons are synthetic. The basin geometries and provisional terrain values come from the inspected CONUS GeoPackage, except for the self-contained example. The full system is being tested for numerical behavior and recoverability. **These experiments cannot estimate real gauge skill.**

## What the standard case reveals

Epoch 7 of the 365-day fit selected at `nex-18825` achieved a median gauge NSE of 0.992 over 91 held-out days. Divide runoff skill was weaker, with median 0.786 and minimum −1.546. The generator's divide response depends on site order. Weather is strongly correlated among divides. The LSTM has neither the generator coefficients nor the hidden local runoff as inputs.

This diagram shows local runoff volume bias in each divide upstream of the junction. The rectangles correspond to local sources. Rounded nodes show routed gauge measurements. The receiving channel integrates runoff, tributary flow and storage.

```mermaid
flowchart LR
  a["cat-18842<br/>+0.9%"] --> g1("wb-18842<br/>NSE 0.996")
  b["cat-18843<br/>−7.0%"] --> out("nex-18825<br/>NSE 0.992")
  c["cat-18844<br/>+33.7%"] --> d["cat-18823<br/>−11.5%"]
  d --> g2("wb-18823<br/>NSE 0.990")
  g2 --> n["nex-18824"]
  e["cat-18845<br/>+75.3%"] --> n
  f["cat-18846<br/>−17.0%"] --> n
  n --> h["cat-18824<br/>−27.3%"]
  h --> out
  g1 --> out
```

The +75% and −27% sources both first encounter the same downstream observation. Collect additional branch measurements, check their catchments and validate withheld locations before interpreting these local outputs. A very small routing mass residual establishes only that the channel accounts for the water supplied to it.

## How well did the model transfer?

| Fit | Test basin | Divides | Training days | Median gauge NSE | Median hidden divide NSE |
|---|---|---:|---:|---:|---:|
| Seven-divide fit | nex-18825 | 7 | 365 | 0.992 | 0.786 |
| Same bundle on an unseen basin | wb-18913 | 9 | 365 | 0.430 | 0.705 |
| Regional fit | nex-18825 | 7 | 365 | 0.992 | 0.849 |
| Regional fit | wb-18913 | 9 | 365 | 0.981 | 0.903 |
| Short fit on the larger basin | wb-247603 | 128 | 56 | 0.192 | −0.040 |

Only the second row withholds the entire test basin during fitting and model selection. Its worst gauge scored −8.038. Eight of its nine mean elevations and five terrain slopes fall outside the seven-divide training ranges. The regional model uses labels from both basins. Its relatively high test scores measure temporal holdout performance on those basins. They cannot establish skill at new locations.

In the 128-divide experiment the selected model missed all 12 hours of reverse flow at wb-247799. Replacing predicted lateral runoff with the generator's exact local series recovered 11 hours and gave 0.993 NSE there. The 500 m routing approximation alone cannot explain this model's poor result. A practical next assessment would reserve entire independent field basins and longer weather records, verify field units and inspect internal gauge and water balance errors alongside the outlet.

## Evidence files

| File | How to read it |
|---|---|
| [learning_curves.csv](learning_curves.csv) | One row per completed epoch per fitted model. `median_nse` is validation skill, `selected` marks its earliest maximum. `mean_loss` includes the negative-depth penalty. `seconds` reflects CPU contention. Empty fields were unrecorded in earlier code. |
| [held_out_gauges.csv](held_out_gauges.csv) | Matched test hours per gauge in m³/s. `training_gauge` distinguishes temporal holdouts at fitted locations from withheld sites. Peak bias uses paired valid hours. A missing peak lag means incomplete coverage or tied maxima. |
| [held_out_divides.csv](held_out_divides.csv) | Test-period local hourly depth NSE and total runoff volume bias relative to the synthetic generator. `first_downstream_training_gauge` partitions the local sources by first fitted downstream observation. It is blank on the independent transfer basin. |
| [native_replay.csv](native_replay.csv) | Max absolute differences for all seven local sources, routed reaches and terminal nexus after a 13,464-hour native NextGen simulation. Direct and replay predictions are each compared with the selected model's separate test command. The last column is the full network residual. |
| [native_replay_128.csv](native_replay_128.csv) | Same native comparison for 128 divides, 67 nexuses and 2,352 hours. The terminal reach carries the single domain balance entry per mode. |
| [reference_runoff.csv](reference_runoff.csv) | Route known generated lateral runoff at 500 m over the complete clock and compare the test-period result with the 125 m teacher. Counts of reversals and coincident reversals use paired valid hours. |
| [grid_refinement.csv](grid_refinement.csv) | Separate grid studies grouped by location, hours and method. `relative_l1_pct` is 100 times the sum of absolute hourly outlet differences divided by the sum of the finest reference. `peak_difference_pct` is signed. `total_error_m3` is cumulative inflow minus outlet export minus final storage after starting dry. |
| [gradient_checks.csv](gradient_checks.csv) | 72 comparisons, one row per perturbation and size. The final six extend the earlier 66 checks with a 168-hour simulation at nex-18825. `fixed_clock` holds the adaptive accepted durations fixed in reverse mode. Each central finite difference recomputes its own durations. `relative_error` is a fraction. Different step counts are recorded explicitly. |

Each training curve was checked against the selected bundle. Gauge scores were recomputed from aligned prediction and observation series. Local scores were independently evaluated with each selected bundle and the generated runoff series. Where early tables named the gauge column `reach_id` it was renamed `location_id` for aggregation. The original simulations were retained separately during verification. Only small summaries are included in this repository.

## Which runs can be compared

| Trial | Scope |
|---|---|
| `example` | Three schematic reaches and 36 optimizer steps in a wheel-based example. A smoke test with poor skill. |
| `old_long`, `revised_long`, `single_long` | Nine reaches at wb-18913. All use the same 1,095 training days and two 273-day holdouts generated early in development. The first two compare the original and revised rectangular solver and batching. The third uses the revised method and only the outlet during training and selection. |
| `rect_1000`, `rect_500` | Seven reaches at nex-18825. Same rectangular reference, different student grids in metres. |
| `compound_500`, `limited_500` | Same seven reaches and one first-order compound reference. Compare first-order transport and limited area reconstruction at 500 m. |
| `dynamic_compile`, `joint`, `terminal` | Use the same reference as `limited_500`. Compare a dynamic compilation prototype, the selected fixed-mesh compilation method and a fit supervised only at the terminal junction. The last two use different gauge sets for validation. |
| `canonical`, `final` | Same seven reaches, with limited-area reconstruction on **both** the 125 m reference and the 500 m student. The second includes the junction time-step safeguard and a cross-process restart after one epoch. Both select epoch 7. |
| `transfer` | Apply the `final` model unchanged to the disjoint nine-reach case. Withhold every earlier observation from this second case. The training table remains the one for `final`. |
| `regional` | One jointly fitted shared network, independent channel and recurrent states for the two closures, six training gauges and a single validation ranking. This evaluates temporal holdouts. |
| `scale` | 128 connected divides and three gauges at wb-247603. Fourteen days of spin-up, 56 days to fit and 14 days each for validation and test. All 12 hours of reverse flow at wb-247799 are included. |

These are evolving development runs. Comparisons across groups may change the teacher, observation operator, forcing, geometry or objective. The earlier solver variants are recorded for traceability. The training interface offers a single recipe.

## Reproduce the main comparison

Run from the repository root with the dependencies in the [guide](../../docs/distributed.md). Start in an environment where the national fabric is present and the new directories do not exist. The generator uses the provisional NGIAB mapping, a 14-day spin-up, a different segment of the seeded storm process in each basin and periodic missing observations. Its coefficient indexed by divide is intentionally hidden from the learner.

```sh
python - <<'PY'
from pathlib import Path
import torch
from scripts.benchmark_distributed import make_case

torch.set_num_threads(1)
fabric = Path("/data/hydrofabric/conus_nextgen.gpkg")
make_case(Path("basin-a"), fabric, "nex-18825", 365)
make_case(Path("basin-b"), fabric, "wb-18913", 365, weather_offset_hours=17520)
PY
python -m neuralngen.distributed train basin-a/case.json one --epochs 1
python -m neuralngen.distributed train basin-a/case.json one --resume
python -m neuralngen.distributed train basin-a/case.json basin-b/case.json two
for run in one two; do
  config=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]+"/best.json"))["config"])' "$run")
  for basin in basin-a basin-b; do
    python -m neuralngen.distributed test "$basin/case.json" "$run/$config" "$run-$basin"
  done
done
```

The `one-basin-b` test reads only the scores for its test window. For the recorded transfer run I also removed every row before `test_start` from a separate copy of that observation CSV. This verifies that transfer does not require calibration observations. Do not use any of these test results for checkpoint selection. A future field assessment needs new independent stations and years.

To repeat the 128-divide check, use `python scripts/benchmark_distributed.py scale --days 56 --fabric /data/hydrofabric/conus_nextgen.gpkg --outlet wb-247603`. This creates 2,352 forced hours per divide. The signed reference series retain reversals at internal faces.

See the [journal](../distributed.md) for tested source revisions, numerical assumptions, correction history and actual run times.

