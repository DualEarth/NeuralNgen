# Distributed LSTM training through channel routing on the NextGen hydrofabric

[Read the manuscript](main.pdf) or edit [main.tex](main.tex). The source uses pdfLaTeX and BibTeX with author-year references. No author list, affiliations or journal metadata have been assigned.

## Build the manuscript

The seven vector figures and their source tables ship with the manuscript. On Overleaf, upload the source archive, use `main.tex` as the root document and select pdfLaTeX. For a local build run the following commands from the manuscript directory.

```sh
bash compile.sh
```

The build writes intermediate files to `build/` and publishes `main.pdf` after checking for unresolved citations, references and overflowing lines. A complete TeX Live distribution includes the dependencies. The paper can be compiled directly from the supplied figures on a computer without PyTorch or CUDA.

## Rebuild the figures

Use Python with Matplotlib, NumPy and pandas. The plots use the data in this directory. They require no private paths or network access.

```sh
python make_figures.py
bash compile.sh
```

| Figure | Inputs | Quantity |
| --- | --- | --- |
| Network maps | `data/networks.json` | UTM coordinates in km relative to each panel origin, mean elevation in m, and model gauge sections |
| Channel derivatives | `data/routing.csv` | Larger relative error across devices for each direction and perturbation |
| Weight derivatives | `data/training_gradient.csv` | Centered difference compared with gradient norm by layer, wet window, perturbation size and cuDNN arithmetic |
| Optimizer diagnostics | `data/optimization.csv` | Counts of clipped updates, zero gradient norms and basin windows producing zero runoff |
| Regional inputs | `data/geometry.csv` | Mapped area discrepancy and percentage of observations retained in each calendar partition |
| Training windows and validation climate | `data/periods.csv` and `data/windows.csv` | Ratios of mean hourly precipitation and measured discharge, and cumulative normalized error for a zero prediction |
| Hourly masks and volume | `data/usgs_daily.csv` | Accepted training hours on all days and high-flow days, and hourly volume as a fraction of approved daily volume |

The other CSV files contain numerical verification results. Multipliers of 100 in the manuscript convert fractions to percentages. Times use UTC. A divide is a single incremental catchment. Reaches in each model run are in upstream order. The maps use simplified lines and polygon outlines for printing. The area checks use the original polygons.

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
- `verify_periods.py` reads the 12-network fit inventory and its training and validation inputs. It checks upstream areas and observation counts, then calculates the period ratios and loss contributions for Figure 6. It also reads the archived two-epoch scale comparison and reconstructs each validation loss using the original discharge scales.
- `verify_regional.py` uses the published decision from each completed fit, its validation table and the original hourly gauge archive. It verifies the checkpoint selection, time alignment and paired scores independently of the trainer. It writes technical diagnostics without predictive scores to `data/regional_checks.csv`.

- `verify_readout.py` reads the round 3 selected export and the validation gauge series. It computes the local generation bound and the observation counts and volume shares above this value.
- `analysis/coastal_inputs.py` recomputes the native grid and daily observation checks in the preparation environment with PyArrow. Its header gives the command. Copy `aorc_peaks.csv` and `usgs_daily.csv` from `development_logs_and_review/verification/coastal/inputs/` to `manuscript/data/` for Figure 7 and the input checks.

Run `python manuscript/prepare_maps.py` and `python scripts/check_coastal_geometry.py` in the NGIAB preparation environment. Copy the resulting `development_logs_and_review/verification/coastal/geometry.csv` to `manuscript/data/`. Run `python manuscript/prepare_optimization.py` to extract the optimizer diagnostics from the completed two-river run.

The spatial transfer study has its own [experiment record](../development_logs_and_review/coastal.md). It keeps the conditions for network verification separate from the decision to expand training. Model selection uses the fitting basins only.
