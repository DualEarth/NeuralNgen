# An independent routing calculation tests the same lateral runoff

[The locally pinned t-route revision](https://github.com/NOAA-OWP/t-route/tree/6f8033b713f5c8ce4a59ef20b93851500a79c12c) provides a single-segment Muskingum-Cunge kernel. The development calculation calls that routine from [a network driver](transfer.f90) that orders tributaries upstream to downstream. Discharge enters in m³/s. The graph, divide areas, channel lengths, widths, bed slopes and Manning values come from the original v10 source inventory. The calculation reads incremental rates from the complete, frozen fitting and validation replay. Hour zero starts with dry channels. Lateral rates remain constant for each one-hour interval, matching the original channel experiment.

### The channel cross section determines the side-slope conversion

Let the channel have bottom width $b$, top width $T$ at bankfull, and bankfull depth $Y$. In all 2,348 source reaches the hydrofabric value of `ChSlp` equals $z=(T-b)/(2Y)$ within the specified tolerance. The [Fortran kernel](https://github.com/NOAA-OWP/t-route/blob/6f8033b713f5c8ce4a59ef20b93851500a79c12c/src/fortran_routing/mc_pylink_v00/MC_singleSeg_singleTS/MCsingleSegStime_f2py_NOLOOP.f90#L50-L61) internally computes $z=1/c_s$. Passing $c_s=1/z$ preserves the measured section. Passing the raw field instead multiplies the implied depth by $z^2$. In this sample that changes depth by more than 25% on 1,408 reaches. The [station table](sections.csv) lists the range of these ratios within each basin.

The main calculation passes the previous and current upstream discharges separately. It updates reaches in graph order so that tributaries can influence their downstream neighbor during the same substep. The reference collects the arithmetic mean of the 12 successive endpoint discharges each hour. The perturbations describe sensitivities to integration, output and input conventions. They leave the fitted weights and hourly lateral loading unchanged.

| Mode | Discharge rule | Comparison |
|---|---|---|
| sv | NeuralNgen hydraulic solver with adaptive explicit steps and hourly means | Reference |
| mc5 | Five-minute Muskingum-Cunge, geometry preserved | sv |
| mc10 | Ten-minute Muskingum-Cunge | mc5 |
| raw5 | Five-minute kernel fed the raw ChSlp number | mc5 |
| delay5 | Use previous upstream discharge for both upstream inputs at every reach | mc5 |
| trap5 | Trapezoidal mean of the same five-minute series | mc5 |
| end5 | Last time sample of each hour | mc5 |

### Tests cover steady flow, individual segment calls and pulses

The driver compiles the original kernel with the flags in [compile.sh](compile.sh). An early build produced different answers in the batch and individual drivers. In the pinned source, a secant iteration reads the previous residual in estimating the coefficient. Local real initialization with `-finit-real=zero` gave reproducible outputs. The network calculation then agreed with 56,160 separate upstream C-binding calls over 12 test configurations. [validate_mc.py](validate_mc.py) uses one, four and eight reaches, both upstream time conventions, two substep counts and positive and zero lateral flows. The comparison covers the hourly means, end samples and trapezoidal reconstructions. It uses relative tolerance 10⁻¹² and absolute tolerance 10⁻¹³ on the accumulated hourly values.

A symmetric confluence with two 1 km headwaters and a 2 km trunk reproduced a steady 1.35 m³/s outlet under equal 0.45 m³/s inputs within 0.0002%. Swapping wet and dry headwaters preserved the series exactly. In a separate test each initially dry system received a three-hour square pulse at one headwater. The [pulse table](mc_checks.csv) reports net outflow minus inflow as a percentage of input through hour 720. At five minutes the signed differences ranged from −7.76% to +65.62%. The 1 m³/s pulse gave +22.99%. Final flow was effectively zero. The independent kernel tests sensitivity to one external routing scheme. Its own volume behavior limits its use as an independent physical standard.

### The transfer comparison keeps all discharge hours paired

The [station results](comparisons.csv) pair reference and alternative simulations with every valid gauge observation at the same UTC hour. NSE and percent bias refer to observations. In columns referring to the routing reference, the numerator compares the two simulated discharges on *all* hours in the period, including missing observation hours. Integrated change is 100 times the sum of absolute simulation differences divided by total reference discharge. A positive time offset means the alternative was later. Each correlation search uses an identical interior interval for every offset from −24 to +24 hours. The full-record volume difference compares total routed discharge to total lateral input over 33,600 hours. Retained storage contributes to this statistic. It differs from the Saint-Venant continuity residual, which explicitly includes the storage change.

The [summary table](transfer_summary.csv) aggregates stations separately for each checkpoint, period and comparison. The following figure ranks the 41 stations by integrated change between mc5 and sv during pass-162 validation. Rank 21 is the median. Ranks 40 and 41 show the largest two changes. Each 121-hour window spans 48 hours before through 72 hours after the largest instantaneous disagreement. Percentages describe the full validation year. Observations provide context for the selected events.

![Gauge comparison with identical hourly runoff](transfer.png)

At pass 162, the median integrated change was 2.55%. At the two most sensitive sites it was 34.78% and 39.21%. Moving from five to ten minutes while retaining the same kernel changed flow by 0.33% at the median. Feeding raw bank slope changed it by 6.54%. Using lagged inflow changed it by 12.26%. All statistics use the first-reference convention in the table. The pass-162 model met both validation targets at the same ten stations under sv and mc5. The reported outcome pertains to a pinned kernel, explicit coupling, a specified geometry conversion and the regional forcing sample. The OWP operational version, network mapping, coupling and assimilation settings require a separate transfer check.

### Reproduction uses a scratch checkout

Start in the NeuralNgen root in the neuralhydrology environment. The scripts expect the validated source files from [the hydraulic replay](../regional_replay/replay.py) and a GNU Fortran compiler. An existing checkout at the correct revision can be reused. The original NextGen clone remains unchanged.

```bash
D=runs/regional_v11
X=development_logs_and_review/verification/regional_transfer
V=development_logs_and_review/verification/regional_replay
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/$X:$PWD/$V"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if ! test -d "$D/.troute/.git"; then
    git init -q "$D/.troute"
    rev=6f8033b713f5c8ce4a59ef20b93851500a79c12c
    git -C "$D/.troute" fetch --no-tags --depth=1 https://github.com/noaa-owp/t-route.git "$rev"
    git -C "$D/.troute" checkout --detach "$rev"
fi
bash "$X/compile.sh"
python "$X/validate_mc.py"
python "$X/mc.py" --check
python "$X/mc.py" --settings mc5 mc10 raw5 delay5
python "$X/compare_mc.py"
python "$X/transfer_plot.py"
```
