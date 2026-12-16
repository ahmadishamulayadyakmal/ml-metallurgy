# Data

## Full data (not in this repo)

Download from Zenodo (CC BY 4.0, no registration needed):

- **DOI:** [10.5281/zenodo.8035720](https://doi.org/10.5281/zenodo.8035720)
- **File:** `Complete Reinforcement Database - FINAL.xlsx` (694 KB)
- **Also useful:** `Database Key.pdf` — the variable definitions manual.

**Notebook 01 downloads this file automatically** (via the Zenodo API file
URL) and saves the cleaned table as `01_Data/corroded_rebar_clean.csv` —
on Drive if you run in Colab, in `data/` if you run locally. You do not
need to download anything by hand unless you want to inspect the raw file.

Expected contents after Notebook 01: 1,387 rows, 42 columns
(`corroded_rebar_clean.csv`); after Notebook 02: 47 columns
(`corroded_rebar_features.csv`, with the physics features).

## Sample data (in this repo)

- `corroded_rebar_sample.csv` — **500 rows**, stratified by corrosion
  method (IC 255, Natural 99, EI 85, Control 60, Acid Bath 1), all 26
  studies represented, 486 rows with the target. Use it for a smoke test
  of the notebooks without downloading the full file: point Notebook 02's
  loader at it, or just open it and check the columns.

## Why the full data is not in the repo

The full table is 1,387 rows — small, but the convention here
(Project 1 does the same) is that the repo holds code, a sample, and
verified outputs, while the full dataset lives at its canonical source
(Zenodo) with a download step in Notebook 01. That keeps the repo light
and the data provenance unambiguous.
