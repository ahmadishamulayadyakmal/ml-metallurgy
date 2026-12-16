# Corroded Reinforcing Steel — Predicting Residual Yield Strength

> **Location:** this folder was the repository `fatigue-corrosion`; it now lives
> in `ml-metallurgy/corrosion/` with its commit history. Despite the old name,
> it uses no fatigue data (the Materials Cloud fatigue dataset is only a roadmap
> idea). Run every command in this README from inside `corrosion/`.

Predict the **residual engineering yield strength (MPa)** of corroded
reinforcing steel bars from corrosion damage and bar properties, using open
data. A materials/structural-engineering project, and the companion
to the [ML Metallurgy project](../README.md)
(composition → yield strength of new steels). Here the question is the
opposite end of a structure's life: *how much strength is left after
corrosion?*

> **Live notebooks:** open any notebook in `notebooks/` with
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmadishamulayadyakmal/ml-metallurgy/blob/main/corrosion/notebooks/04_Honest_Evaluation_SHAP.ipynb)
> or import it into Kaggle (free CPU is enough — no GPU needed).
> Replace `ahmadishamulayadyakmal` in the badge link above with your GitHub
> username if you fork this repo.

## Results at a glance

| Test | Best model | R² | RMSE (MPa) |
|---|---|---|---|
| Random 80/20 split (Notebook 03; n_train 1,082, n_test 271 of 1,353 rows) | XGBoost, untuned | **0.923** | **35.2** |
| 5-fold GroupKFold by study (1,353 rows, 26 studies) — no study in train and test | XGBoost, untuned | **0.547** | **81.4** |
| Leave-one-study-out (26 folds, 1,353 rows), tuned XGBoost | XGBoost, Optuna (5 trials) | 0.537 | 82.4 |

The gap between the first and second rows **is the finding**: a random split
leaks study identity (same lab, grade and protocol in train and test) and
flatters the model. GroupKFold by study is the number to trust for a new
lab's bars. Tuning on grouped folds does **not** beat the untuned model on
the honest metric (tuned XGBoost GroupKFold R² 0.533 vs untuned 0.547) — with
only 5 Optuna trials, that is an honest null result, not a failure to report.

Top SHAP features: **residual area ratio, mass loss, exposure duration,
bar grade (Ks60)** — consistent with corrosion physics: strength is lost
because cross-section is lost.

Full tables: `outputs/nb03_random_split_comparison.csv`,
`outputs/nb04_groupcv_comparison.csv`, `outputs/nb04_loso_by_study.csv`.
Plots: `figures/nb04_shap_bar.svg` (mean |SHAP|, replotted from the values
printed by Notebook 04). The actual-vs-predicted scatter (Notebook 03) and
the SHAP beeswarm (Notebook 04) are embedded in the executed notebooks —
their underlying per-row predictions / per-sample SHAP values were never
saved to a file, and the PNGs rendered during the Colab run are not stored
in this repo, so there is no standalone copy of those two figures.

## Data

| Dataset | Rows used | Source |
|---|---|---|
| Monotonic Tensile Testing of Corroded Reinforcing Steel Bars Database | 1,387 tests (1,353 with the target) | Zenodo, DOI: 10.5281/zenodo.8035720, CC BY 4.0 |

1,387 monotonic tensile tests from **26 experimental programs** (1,255
corroded bars, 132 uncorroded controls). Corrosion methods: impressed
current 707, natural 274, environmentally induced 237, control 166, acid
bath 3. Bar diameters 6–32 mm. Mass loss: mean 11.0%, median 8.1%, max
82.4%. Target — engineering yield stress: mean 446 MPa, range 21–750 MPa.
Each data entry is one independent test (per the database authors).

The full files (694 KB Excel) are **not** in this repo. Notebook 01
downloads them from Zenodo automatically, or download them yourself — see
`data/README.md`. A 500-row stratified sample is in
`data/corroded_rebar_sample.csv` for a smoke test.

## Notebooks — run in order

| # | Notebook | What it does |
|---|---|---|
| 01 | `01_Data_Exploration_and_Cleaning.ipynb` | Download from Zenodo, rename, extract study, missingness, one typo cell, save clean data |
| 02 | `02_Feature_Engineering.ipynb` | Physics features: residual area ratio, penetration ratio, log mass loss, grouped bar grade |
| 03 | `03_Model_Training_and_Evaluation.ipynb` | Ridge / RF / HistGB / XGBoost / LightGBM on a random 80/20 split + secondary target (ultimate stress) |
| 04 | `04_Honest_Evaluation_SHAP.ipynb` | GroupKFold by study, Optuna tuning (5 trials, seeded), leave-one-study-out, SHAP |

Each notebook installs its own dependencies in its first cell and can run
standalone: if the clean data is not on Drive or in `data/`, it downloads
the raw file from Zenodo and rebuilds it.

## How to run

### Option A — Google Colab (free, recommended)

1. Create the Drive folder `Colab Notebooks/Metallurgy/Corrosion_Fatigue_Project/`
   with subfolders `01_Data/`, `02_Notebooks/`, `04_Outputs/`.
2. Upload the notebooks to `02_Notebooks/` and open Notebook 01 with Colab.
3. Run all, in order. Notebook 01 downloads the data from Zenodo itself.
   **No GPU needed** — CPU is fine; Notebooks 01–04 take ~3 minutes total.
4. Outputs land in Drive `04_Outputs/`.

### Option B — Kaggle (free)

1. Create a Kaggle notebook, turn **Internet: On** (Notebook 01 downloads
   from Zenodo), Accelerator: **None** (CPU is enough).
2. Import the notebooks and run in order, or upload
   `corroded_rebar_clean.csv` as a dataset and the notebooks will find it.

### Option C — Local

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

## Project structure

```
corrosion/
├── README.md
├── requirements.txt
├── notebooks/          # 01-04, run in order (executed outputs included)
├── data/
│   ├── README.md       # where to get the full data
│   └── corroded_rebar_sample.csv   # 500 rows, stratified by corrosion method
├── src/
│   ├── features.py     # clean_raw, add_physics_features — same code as the notebooks
│   └── __init__.py
├── outputs/            # verified comparison tables (no .pkl — retrain)
├── figures/            # standalone figures (SHAP bar chart as SVG; other
│                       # plots are embedded in the executed notebooks)
└── docs/
    ├── model-card.md
    └── REFERENCES.md
```

## Methods — why three evaluations?

- **Random 80/20:** comparable to the paper's own ML baseline, but optimistic.
- **GroupKFold by study (5 folds):** no source program appears in both train
  and test. This is the honest generalisation number.
- **Leave-one-study-out:** train on 25 studies, test on the 26th, for every
  study. The hardest test — it shows *which* studies the model fails on
  (worst: Zhang et al. 2012, RMSE 159 MPa, n=66; Fernandez & Berrocal 2019,
  RMSE 145 MPa, n=126; lowest RMSE: Apostolopoulos & Matikis 2016,
  RMSE 21 MPa, n=15, then Chen et al. 2020, RMSE 28 MPa, n=61; among
  studies with n ≥ 100, This Study 2023 is lowest at RMSE 31 MPa, n=284 —
  full per-study table in `outputs/nb04_loso_by_study.csv`).

Tuning uses Optuna with a fixed seed (42), optimising GroupKFold RMSE by
study (not the random split), so tuning cannot exploit study leakage. A
guard assert in Notebook 04 verifies the tuned model actually carries its
Optuna hyperparameters.

## Leakage rule

Post-test outcomes are **never** features: no yield/ultimate force, no
elastic modulus, no strain or elongation, no residual-stress ratios
($R_y$, $R_u$), no ductility, no yield-plateau length. They are measured in
the same tensile test as the target, so they would leak it. The target's
own siblings (effective yield stress, ultimate stress) are likewise excluded
— ultimate stress is only used as a *secondary target* in Notebook 03, never
as an input.

## Limitations — stated honestly

- Cross-study generalisation is modest (GroupKFold R² 0.55): studies differ
  in steel grade, lab, corrosion protocol and reporting, and the model has
  no chemistry or microstructure inputs — only geometry and corrosion
  measures. Do not deploy this as an assessment tool for real structures.
- `area_ratio` and `mass_loss_pct` measure the same damage two ways
  (r = −0.98), so SHAP/permutation credit is split between them — read them
  together, not as independent effects.
- Exposure duration is missing in 28.8% of rows and gauge length in 30.6%;
  both are median-imputed inside the pipeline.
- One typo cell in the raw file (Corroded Length `.20.1`, row 480) is coerced
  to NaN, not silently corrected — see Notebook 01.
- 12 specimen names appear more than once (names reused across programs);
  rows are treated as independent tests, as the database authors state.

## Roadmap

- [x] Notebooks 01–04, verified end-to-end on the real data (29 Nov 2026)
- [ ] Notebook 05 — multi-output (yield + ultimate + elongation) and a
      ductility classifier (brittle vs ductile after corrosion)
- [ ] Notebook 06 — pitting vs uniform corrosion: does penetration ratio
      add anything once mass loss is known?
- [ ] Add the Materials Cloud multiaxial fatigue dataset as a second,
      time-series project in the same repo

## References

Full list in `docs/REFERENCES.md`. Key sources: Matthews, Palermo, Logan &
Scott (2024) *Construction and Building Materials* 438, 137023
(DOI: 10.1016/j.conbuildmat.2024.137023); Matthews, Palermo & Scott (2023),
Zenodo DOI: 10.5281/zenodo.8035720.

## License

MIT — see `LICENSE`.
