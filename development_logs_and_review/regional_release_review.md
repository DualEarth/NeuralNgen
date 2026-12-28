# The reviewed code loads and verifies the selected export

28 December 2026 · NeuralNgen · distributed branch

The reviewed experiment is `runs/ngiab_regional_v1`. It trained one LSTM on 2,888 divides in 60 watersheds. The selected pass was 14. The 20 reserve watersheds contributed 951 other divides. This review used the completed run, archived scores and short inference checks. The review added no sites, optimizer steps or replacement weights.

## The training decision stays fixed

| Component | Reviewed setting |
|---|---|
| Model | One 126-unit LSTM with readout dropout 0.1, a linear head and nonnegative local runoff after reversing the output scaling |
| Predictors | Hourly precipitation in mm/h, air temperature in K, mean elevation in m and land slope in m/km |
| State | Separate hidden and cell values for each divide. Zero initialization in September 2018 at each pass. Detached boundaries advance by 167 or 168 hours. Each update recomputes 336 hours before its target |
| Objective | Hourly outlet depth residuals with fitting dispersion and a 0.05 mm/h offset. Each gauge has equal weight over a pass |
| Channel | Three responses per divide for fitting. The nonlinear solver evaluates frozen weights from initialization at passes 7, 10 and 14 |
| Selection | Maximize the number of source gauges with hourly NSE ≥ 0.50 and absolute volume bias ≤ 25% in water year 2023. Break ties by median NSE, median absolute bias and earlier pass |
| Export | Third evaluation, `epoch-003`. Keep the scaler and configuration with the weights |
| Evaluation | The registry fixes spatial roles for every hour. October 2023 through May 2024 also follows the selection period |

[The reproducibility record](verification/lockdown/README.md) identifies the code, configurations, three original model files, selection and loaded tensors. Revision `1238b47` precedes the local NGIAB additions. The 93-file snapshot covers the reviewed working files and the recorded fit signature verifies the effective inputs. A historical source checkout at launch cannot be inferred solely from that signature. The review left the branch and existing worktree changes in place.

## Input checks address the code risks found in review

| Risk | Action and evidence |
|---|---|
| A valid table could describe the wrong period, units or parameter | [The regional reader](../scripts/ngiab_cases.py) checks the observation start and exclusive end, discharge parameter, units and forcing clock marker. Station, outlet and checksum checks still apply. |
| A source could pass with too few labels or constant discharge | The reader checks coverage and variation independently on fitting and validation dates. Two controls show that changes confined to the later test period do not select a source. See [regression tests](../tests/test_train_ngiab_regional.py). |
| An existing run might change under a revised reader | All 60 input signatures and the selected model matched the prior run. The independent [scoring audit](verification/ngiab_result/README.md) checked 179 input and 22 output digests and recomputed 180 source validation and 80 reserve gauge-period records. Direct-flow and fitting scores are saved summary statistics. |
| The nominal package Python version could be used for regional scripts | The regional scripts use `zip(..., strict=True)` and require Python 3.10 or newer. The guide gives the tested version. Keep the broader package support decision separate from this result. |
| A correct model could be applied with another scaler, an extra model in the ensemble or an extra routing step | [The transfer experiment](verification/ngiab_handoff/README.md) checks one relocated configuration with the official OWP BMI and two native NextGen cases. Section 4 of the [OWP report](regional_training_report.pdf) gives the required host fields, transformations and file names. |

The optimizer, travel kernels, state boundaries, nonlinear routing arithmetic and scoring criteria remain unchanged in this review. The full suite passed 633 tests. The 14 warnings are PyTorch deprecations. The [test log](verification/lockdown/integration.log.txt) and snapshot record include the integration environment, launcher checks and wheel inspection.

## The experiment identifies separate deployment and science questions

1. **Check transport independently.** The selected weights met both criteria at 18 of 60 source gauges in water year 2023. The scoring procedure evaluates the complete runoff and channel simulation. Repeating the same inflows through the receiving router can expose timing and storage differences. Check NetCDF time alignment, operational channel behavior and a coupled restart in the actual NGIAB image before operational use.
2. **Keep high flows visible.** Among the 12 of 20 reserves meeting both criteria, 11 simulated maxima fell below their observed maxima. Independent event windows, timing and complete water years would test high flows beyond this eight-month sample.
3. **Evaluate local runoff separately.** All 2,888 divides received a derivative at positive runoff in every pass. That measure establishes sensitivity. Tributary observations or independent balances are needed to verify the spatial allocation. The [controlled flow-duration trials](verification/regional_fdc/README.md) support keeping the divergence as a diagnostic.
4. **Protect an independent evaluation.** The [terrain comparison](verification/ngiab_terrain/README.md) was performed after scoring. All three snow-dominated reserves had negative test NSE. Most of the area of two exceeded the training elevation range. A future study of basin count needs common evaluation rivers, equal calendars, replicated fits and a fresh confirmation group if these results influence design.

## The reports share the same supporting tables

The [short technical note](../manuscript/technical_note.pdf) documents the reach of gauge derivatives, source validation and discharge at the 20 withheld outlets. The [technical report](regional_training_report.pdf) opens with training, integration and release checks and preserves the 55-page [CAMELS analysis](regional_training_report.md) as Appendix A. The [methods manuscript](../manuscript/main.pdf) includes the hydraulic equations, synthetic reference and codebase.

The [build guide](../manuscript/README.md) covers all three documents. The source kits were extracted separately, the regional summary checks and plots were rerun, and the rebuilt PDF text matched each reference document. The report check also verified the 55 appendix pages, 101 linked files and 19 worksheets of the original scorebook. The publication draft leaves authors, affiliations and journal selection open.
