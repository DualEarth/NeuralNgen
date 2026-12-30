# The regional report uses saved source evidence

The [OWP report](../../regional_training_report.pdf) combines the [technical text](../../../manuscript/owp_report.tex) and [CAMELS appendix](../../regional_training_report.md). The [scorebook](../../regional_scorebook.xlsx) covers the earlier source networks and development panels. The [selected run](../ngiab_result/README.md), [terrain comparison](../ngiab_terrain/README.md) and [OWP checks](../ngiab_handoff/README.md) supply the new sections.

## The upstream experiments provide the tables

1. The [checkpoint reconstruction](../regional_replay/README.md) supplies hourly score pairs and hydraulic sensitivities. See the [router checks](../../regional_router.md) and the [alternative channel](../regional_transfer/README.md) for additional tests.
2. The [input analysis](../../regional_inputs.md) and [clock comparison](../regional_inputs/probes/README.md) describe station support. The probe script requires completed paired endpoints.
3. The [pilot instructions](../regional_trials/README.md) describe the fits, synthetic teacher, independent channel calculations, [memory checks](../../regional_memory.md) and perturbations. The [gradient studies](../regional_review/README.md) and [timing checks](../regional_timing/README.md) provide the supplemental evidence.
4. [pairs.py](pairs.py) combines the two disjoint panels with seed 101 only. A paired regional resample measures how the mix of stations affects the reported differences. The other initializations of the smaller panel remain separate in the analysis.

## The build leaves training artifacts in place

Run at the repository root. The scorebook and structural checks use the reviewed CSV files. The Millers Creek plot additionally reads the hourly event archive created by `regional_trials/event_check.py` in `runs/regional_v11/trials/hydraulic/event/`. Existing images suffice for PDF rendering. Matplotlib, NumPy, pandas and openpyxl are installed in the neuralhydrology environment. The system Python on this workstation provides ReportLab. The renderer uses DejaVu fonts. The PDF quality check uses Poppler.

```bash
cd ~/NeuralNgen
export PATH="$HOME/miniconda3/envs/neuralhydrology/bin:$PATH"
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R=development_logs_and_review/verification/regional_report
python "$R/pairs.py"
python "$R/figures.py"
python "$R/workbook.py"
bash manuscript/compile.sh owp_report
python "$R/check.py"
```

The workbook contains stored measurements with text station IDs, sheet navigation and frozen filters. Negative NSE appears in red parentheses. The compilation script calls the renderer for the 55 appendix pages and imports them with bookmarks in the LaTeX document. For a PDF-only rebuild use the final two commands with the existing figures. Each level-two Markdown heading starts a page. The PDF renderer rejects overflow. The Markdown edition preserves relative links to the calculation scripts, profiles, tables and supplementary reports.

## The software snapshot identifies the reviewed implementation

The workstation used the NeuralNgen checkout based on `7e51a7d` with uncommitted development. The [reviewed file inventory](reviewed_files.csv) covers code, tests, supporting scripts and sample configuration. Run `python "$R/inventory.py"` to compare a local copy to this snapshot. A changed hash identifies a different file version. The [integration log](integration.txt) supplies the native and GPU test outcome.

| Local checkout | Revision at review |
| --- | --- |
| OWP LSTM | `9d21f2c` |
| NextGen | `8ccd19bf26` |
| NGIAB data preprocess | `684e173` |

The optimization environment used Python 3.10.20, torch 2.11.0+cu128, cuda-bindings 12.9.4, neuralhydrology 1.13.0, numpy 2.2.5, pandas 2.3.3, scipy 1.15.3 and netCDF4 1.7.2. Matplotlib 3.10.8 and openpyxl 3.1.5 produced the charts and workbook. The integration run used pytest 9.0.2 in the preparation environment with CUDA and the native host enabled.

The [native checks](../../../docs/distributed.md) depend on the Python-enabled NextGen executable with SQLite and on the local OWP and preprocessing checkouts. The working host sets `NGEN_EXE` to a wrapper around that executable and `NGEN_SAMPLE` to its `data/gauge_01073000`. The wrapper supplies the embedded Python environment. The following invocation assumes the host, shared libraries, BMI packages and UDUNITS data are already configured. The regional launcher has its own environment and does not use the temporary native test build.

```bash
export OWP_LSTM_ROOT="$HOME/lstm_owp"
export NGEN_SAMPLE="$HOME/ngen/data/gauge_01073000"
export PYTHONPATH="$PWD/src:$HOME/NGIAB_data_preprocess/modules:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
runs/carmel/prep-env/bin/python -m pytest -q -rs --durations=6
```
