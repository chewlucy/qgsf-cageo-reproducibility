# qGSF-CAGEO reproducibility repository

This repository is a public, repository-ready code bundle prepared for the
resubmission of the manuscript **"A q-Gaussian-Inspired Kernel Score Filter for
Nonlinear Geoscience Data Assimilation"** to *Computers & Geosciences*.

## What is included

- Individual Python source files for the Lorenz-96 qGSF/LPF/LEnKF cases used in
  the manuscript.
- Example spreadsheet outputs corresponding to the manuscript cases.
- A lightweight quick test that regenerates RMSE summaries and plots from the
  bundled example outputs.
- A simple runner for launching one manuscript case at a time.
- Documentation mapping manuscript results to source files.

## Repository layout

- `cases/`: manuscript case scripts with English filenames.
- `analysis/`: post-processing scripts.
- `examples/paper_outputs/`: bundled spreadsheet outputs from the manuscript
  workflow.
- `scripts/quick_test.py`: fast validation example requested by the journal.
- `scripts/run_case.py`: wrapper to launch one selected case.

## Quick test

```bash
python scripts/quick_test.py
```

This reads the example spreadsheet outputs in `examples/paper_outputs/` and
recreates summary CSV files and RMSE plots in `examples/expected_outputs/`.
This is the recommended anonymous-download smoke test for editorial checks.

## How to run a manuscript case

```bash
python scripts/run_case.py qsf_lpf_hx_clean
python scripts/run_case.py lenkf_hx_outlier
```

Available case keys:

- `qsf_lpf_hx_clean`
- `qsf_lpf_hx_outlier`
- `qsf_lpf_hx3_clean`
- `qsf_lpf_hx3_outlier`
- `lenkf_hx_clean`
- `lenkf_hx_outlier`
- `lenkf_hx3_clean`
- `lenkf_hx3_outlier`

## Runtime note

The full qGSF case scripts can be computationally expensive and may require
many hours on CPU, depending on the machine and chosen hyperparameters. The
quick test is intentionally lightweight and should finish within minutes.

## Before making the repository public

1. Upload this directory to a **public** GitHub or Bitbucket repository.
2. Keep the individual source files; do **not** replace them with a single zip.
3. Confirm anonymous download works.
4. Insert the public repository URL into the manuscript section named
   **Computer Code Availability**.
5. Optionally create an archived release (for example via Zenodo).
