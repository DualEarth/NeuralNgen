# Distributed LSTM runoff for NextGen

| Document | Editable source | Scope |
|---|---|---|
| [Short technical note](technical_note.pdf) | [technical_note.tex](technical_note.tex) | Training on 2,888 catchments from 60 outlets, checkpoint selection and evaluation in 20 withheld watersheds |
| [OWP technical report](../development_logs_and_review/regional_training_report.pdf) | [owp_report.tex](owp_report.tex) and [Appendix A](../development_logs_and_review/regional_training_report.md) | Training, export, NGIAB inputs, NextGen realization, OWP BMI checks and the existing CAMELS diagnostics |
| [Full methods manuscript](main.pdf) | [main.tex](main.tex) | Distributed training and the codebase, hydraulic derivation, controlled trials and both regional experiments |

The note is a submission draft with authors, affiliations and venue open. The note and report use [a single-column preprint style](preprint.sty). All three use pdfLaTeX and BibTeX with [external author-year references](references.bib). The manuscript and report share the new results and deployment sections. The [repository review](../development_logs_and_review/regional_release_review.md) links the tests and input checks. The [workstation storage inventory](../docs/distributed.md#workstation-data-directory) is maintained separately.

## The methods manuscript connects each result to its calculation

- **Sections 2 and 6** cover the California networks, derivative checks, state continuity, spatial evaluation and the coastal experiments.
- **Sections 3 and 7** describe the [CAMELS application with 41 source and 26 withheld gauges](../development_logs_and_review/verification/regional_v11_result/README.md), [flow-duration study](../development_logs_and_review/verification/regional_fdc/README.md) and [gradient comparisons](../development_logs_and_review/verification/regional_fdc/credit/README.md).
- **Sections 4 and 8** cover [NGIAB assignment](../development_logs_and_review/verification/ngiab_regional/selection.md), training, the [reserve evaluation](../development_logs_and_review/verification/ngiab_result/README.md) and [terrain check](../development_logs_and_review/verification/ngiab_terrain/README.md).
- **Section 5** describes the codebase, the hourly interface and the [OWP transfer test](../development_logs_and_review/verification/ngiab_handoff/README.md).
- **Appendices A and B** describe the hydraulic update and the synthetic reference model.

## Build the documents

From this directory, use a recent TeX Live distribution with pdfLaTeX and BibTeX. The report also uses ReportLab and DejaVu fonts to render the Markdown appendix. The workstation has these in `/usr/bin/python3`. Set `REPORT_PYTHON` to another interpreter if needed.

```sh
bash compile.sh                  # main.pdf
bash compile.sh technical_note   # technical_note.pdf
bash compile.sh owp_report       # ../development_logs_and_review/regional_training_report.pdf
bash compile.sh all              # all three
python package.py               # rebuild and test three source kits in temporary directories
```

The build checks for undefined references and overflowing lines before copying the PDFs. The original Markdown page numbers now appear as A1 through A55. The [appendix verification guide](../development_logs_and_review/verification/regional_report/README.md) describes the original plots and scorebook. Each numbered appendix page has its own bookmark.

The packaging step uses Python with NumPy, pandas, Matplotlib and Poppler. It checks the bundled NGIAB tables against the verification directories, reruns the regional summary checks and plots, then compares the text of each rebuilt PDF with the corresponding document. The generated files are `NeuralNgen-note-source.zip`, `NeuralNgen-OWP-source.zip` and `NeuralNgen-source.zip`. Upload a single kit to Overleaf and choose the root TeX file listed above. The kits include the required figures. The report kit includes the rendered appendix, index, Markdown, plots and renderer. A TeX-only build uses the supplied graphics and requires no model dependencies.

## Rebuild the figures

Use Python with Matplotlib, NumPy and pandas. The plots use the data in this directory. They require no private paths or network access.

```sh
python make_figures.py
bash compile.sh
```

| Figure | Inputs | Quantity |
| --- | --- | --- |
| Network maps | `data/networks.json` | UTM coordinates in km relative to each panel origin, mean elevation in m, and model gauge sections |
| Recurrent state | Fixed start hours, 168-hour stride and 336-hour context in Section 3.3 | Saved hidden and cell states for the next update |
| Channel derivatives | `data/routing.csv` | Larger relative error across devices for each direction and perturbation |
| Weight derivatives | `data/training_gradient.csv` | Centered difference compared with gradient norm by layer, wet window, perturbation size and cuDNN arithmetic |
| Optimizer diagnostics | `data/optimization.csv` | Counts of clipped updates, zero gradient norms and basin windows producing zero runoff |
| Regional inputs | `data/geometry.csv` | Mapped area discrepancy and percentage of observations retained in each calendar partition |
| Training windows and validation climate | `data/periods.csv` and `data/windows.csv` | Ratios of mean hourly precipitation and measured discharge, and cumulative normalized error for a zero prediction |
| Hourly masks and volume | `data/usgs_daily.csv` | Accepted training hours on all days and high-flow days, and hourly volume as a fraction of approved daily volume |
| Regional transfer | `data/transfer.csv` | Hourly NSE and signed volume bias for the v11 export at 26 withheld gauges in water year 2013 |
| Training coverage and validation | `data/ngiab/signal_windows.csv`, `passes.csv` and `sources.csv` | Fraction of divides with a derivative at positive runoff in every eligible window of each pass, and source gauge counts by the two validation criteria |
| Withheld watersheds | `data/ngiab/holdout.csv` | Test NSE, signed volume bias and relative error of period maxima on common valid hours |

The other CSV files contain numerical verification results. Multipliers of 100 in the manuscript convert fractions to percentages. Times use UTC. A divide is a single incremental catchment. Reaches in each model run are in upstream order. The maps use simplified lines and polygon outlines for printing. The area checks use the original polygons.

## Reproduce the regional tables

The [window counts](data/ngiab/signal_windows.csv) come from the 14 original divide audits. From the repository root on the training workstation, run `python manuscript/prepare_signal.py --check` to verify every record. Each row gives the number of observed windows at the outlet and, for each pass, the number meeting the derivative criterion at that divide. The [plot script](plot_ngiab.py) checks these counts against the pass log and computes the validation groups directly from the gauge scores.

From the repository root, run `python development_logs_and_review/verification/ngiab_result/verify.py --tables-only` to reproduce the summary statistics and gauge resampling intervals. The [verification guide](../development_logs_and_review/verification/ngiab_result/README.md) describes the independent hourly checks on the workstation. The source kit includes a copy beside the tables. The [plot script](plot_ngiab.py) draws the two new figures. The `passes.csv` and `travel_response.csv` tables come from the completed `runs/ngiab_regional_v1/` run.

Run the commands below from the NeuralNgen root. The CAMELS figure displays only the selected v11 weights and reads the packaged CSV for a normal build. Its check mode compares all 26 records and joint decisions with the archived period table.

~~~sh
python manuscript/plot_transfer.py --check
python manuscript/verify_v11.py
~~~

The second script checks the archived v10 and v11 run directories on the GB10. It recomputes source checkpoint selection before reading evaluation data. It checks the paired hourly clocks and observations, computes scores from the discharge series and tests the WY2013 values against the plot data. It writes five compact tables in the manuscript data directory.

| Table | Contents |
|---|---|
| v11_sources.csv | Station and cell counts, weather substitutions, selected fitting scores and dry-response audit |
| v11_signals.csv | Updates and the number of divide windows with a derivative at positive runoff |
| v11_responses.csv | Travel times and checks before kernel normalization for all 123 reference flows |
| v11_selection.csv | Source validation scores and mean scaled error for both procedures |
| v11_transfer.csv | Reconstructed paired scores across four calendars |

The tables under **data/fdc/** are a copy of the corresponding summaries in [the FDC verification directory](../development_logs_and_review/verification/regional_fdc/). The [experiment methods](../development_logs_and_review/verification/regional_fdc/methods.md) give the commands for the measured and synthetic trials. Use the selected rows for measured outlets, the future rows for synthetic local runoff and the min–max band over all ranks for each reference rainfall case. **data/fdc/credit/** contains the weekly gradient comparisons and the full-record checks at passes 25 and 100. The three random seeds share the same underlying watersheds.

## Repeat the numerical experiments

The scripts below access local study inputs or the NeuralNgen implementation. Use the repository with its test, terrain, distributed and CUDA dependencies. For geospatial preparation use the NGIAB environment. The geometry and station inventory are in the parent repository. The prepared weather and discharge archives and model weights are separate from the source package.

Run from the repository root with the active environment on the executable path.

```sh
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python manuscript/verify_masks.py
python manuscript/verify_restart.py
python manuscript/prepare_routing.py
python manuscript/verify_refinement.py
python manuscript/verify_training_gradient.py
python manuscript/verify_bmi.py
python manuscript/verify_native.py
python manuscript/verify_pool.py
python manuscript/verify_periods.py
python manuscript/verify_regional.py
python manuscript/verify_readout.py
```

- `verify_masks.py` reads the two studies and evaluates the production residual function using controlled errors.
- `verify_restart.py` uses the regional fixtures in `tests/`. It needs pytest. It writes a comparison table for the four combinations of restart and held-out data perturbation.
- `prepare_routing.py` invokes the repository's channel verification script on both CPU and GPU for each of the two original basins.
- `verify_refinement.py` reuses the pulse generator in `verify_pool.py`. The objective denominator is the peak on the 125 m mesh for every resolution.
- `verify_training_gradient.py` requires CUDA with TF32 enabled by default for cuDNN and disabled by default for the matrix multiplication used by the readout. It uses the original joint fit's epoch 9 at `runs/carmel_arroyo_seco/epoch-009/config.yml` for both comparisons.
- `verify_bmi.py` and `verify_native.py` use that same export on the CPU. For the native study set `NGEN_EXE` to a Python-enabled NextGen executable with UDUNITS and SQLite. The embedded Python must import NeuralNgen, PyTorch and bmipy. An optional `NGEN_PYTHONHOME` can identify a separate embedded installation.
- `verify_pool.py` needs the 12 coastal GeoPackages under `/data/ngen/coastal` and the geometry table. It supplies synthetic lateral inputs to each graph. All model and discharge data stay outside this calculation.
- `verify_periods.py` reads the 12-network fit inventory and its training and validation inputs. It checks upstream areas and observation counts, then calculates the period ratios and loss contributions for the training windows figure. It also reads the archived two-epoch scale comparison and reconstructs each validation loss using the original discharge scales.
- `verify_regional.py` uses the published decision from each completed fit, its validation table and the original hourly gauge archive. It verifies the checkpoint selection, time alignment and paired scores independently of the trainer. It writes technical diagnostics without predictive scores to `data/regional_checks.csv`.

- `verify_readout.py` reads the round 3 selected export and the validation gauge series. It computes the local generation bound and the observation counts and volume shares above this value.
- `analysis/coastal_inputs.py` recomputes the native grid and daily observation checks in the preparation environment with PyArrow. Its header gives the command. Copy `aorc_peaks.csv` and `usgs_daily.csv` from `development_logs_and_review/verification/coastal/inputs/` to `manuscript/data/` for the observation coverage figure and the input checks.

Run `python manuscript/prepare_maps.py` and `python scripts/check_coastal_geometry.py` in the NGIAB preparation environment. Copy the resulting `development_logs_and_review/verification/coastal/geometry.csv` to `manuscript/data/`. Run `python manuscript/prepare_optimization.py` to extract the optimizer diagnostics from the completed two-river run.

The spatial transfer study has its own [experiment record](../development_logs_and_review/coastal.md). It keeps the conditions for network verification separate from the decision to expand training. Model selection uses the fitting basins only.
