# ML Metallurgy — Predicting Steel Yield Strength from Composition

Predict steel **yield strength (MPa)** from chemical composition and heat-treatment
temperatures, using open data. A materials-informatics project:
composition → mechanical properties, evaluated honestly — not just on a random split.

> **Live notebooks:** open any notebook in `notebooks/` with
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmadishamulayadyakmal/ml-metallurgy/blob/main/notebooks/06_Tuning_Honest_Evaluation_SHAP.ipynb)
> or import it into Kaggle (free 2× T4 GPU, ~30 h/week).
> Replace `ahmadishamulayadyakmal` in the badge link above with your GitHub
> username if you fork this repo.

## Results at a glance

| Test | Best model | R² | RMSE (MPa) |
|---|---|---|---|
| Random 80/20 split (Notebook 04/05 headline) | Random Forest, untuned | **0.801** | **183** |
| 5-fold GroupKFold by DOI — no paper in train and test | LightGBM, tuned | **0.374** | **321** |
| Leave-one-family-out, AHSS hold-out | LightGBM, tuned | 0.275 | 290 |

The gap between the first and second rows **is the finding**: a random split
leaks papers (same DOI in train and test) and flatters the model. GroupKFold
by DOI is the number to trust for a new paper. Leave-one-family-out is still
poor (mean R² ≈ 0.04 across families; Tool & Special Steels R² ≈ −0.95),
so the next gain is better physics features, not more tuning — see Notebook 07
in [Roadmap](#roadmap).

Top SHAP / permutation features: **C, CE_IIW, Ti, Cr** — consistent with
metallurgy theory.

Full tables: `outputs/nb06_random_split_comparison.csv`,
`outputs/nb06_groupcv_comparison.csv`, `outputs/nb06_lofo_comparison.csv`.
Plots: `outputs/nb06_shap_bar.png`, `outputs/nb06_shap_beeswarm.png`.

## Data

| Dataset | Rows used | Source |
|---|---|---|
| MatBench Steels | 312 | `matminer.datasets.load_dataset('matbench_steels')` |
| SteelProBench (2026) | 12,308 clean rows from 14,825 | Research Square preprint, DOI: 10.21203/rs.3.rs-9983833/v1 |

SteelProBench is LLM-extracted, so it is noisy: Fe is missing in ~47% of rows
(`Fe == 0` means *not reported*, not 0% Fe — see `has_Fe` in Notebook 02),
and processing is free text. Notebook 05 extracts real heat-treatment
temperatures from the structured JSON: 46.0% of rows have any HT temperature.

The full CSVs (3.3 MB each) are **not** in this repo. Download them from the
source in `data/README.md` and place them in `data/`, or run with the
500-row sample in `data/steelprobench_sample.csv` for a smoke test.
See `docs/STEELPROBENCH_GUIDE.md` for the full data notes.

## Notebooks — run in order

| # | Notebook | What it does |
|---|---|---|
| 01 | `01_Data_Exploration_and_Cleaning.ipynb` | MatBench Steels: load, clean, parse composition to wt% |
| 02 | `02_Feature_Engineering_Metallurgy.ipynb` | CE_IIW, total alloy, C/Mn, `has_Fe` |
| 03 | `03_Model_Training_and_Evaluation.ipynb` | Ridge / RF / HistGB on MatBench |
| 04 | `04_SteelProBench_ScaleUp.ipynb` | Scale-up to 12,308 SteelProBench rows |
| 05 | `05_HeatTreatment_Temperatures.ipynb` | Extract real HT temperatures from JSON |
| 06 | `06_Tuning_Honest_Evaluation_SHAP.ipynb` | Optuna tuning + GroupKFold + LOFO + SHAP |
| 06-GPU | `06_Tuning_Honest_Evaluation_SHAP_GPU.ipynb` | Same as 06, free-GPU version (Kaggle 2×T4 / Colab T4) |

Each notebook installs its own dependencies in its first cell — a Colab
notebook has its own runtime, so installs do not carry over between notebooks.

## How to run

### Option A — Kaggle (recommended, free GPU)

1. Create a Kaggle account and verify your phone number (required for GPU).
   You get ~30 GPU hours/week, 2× T4, 12 h sessions.
2. Upload `steelprobench_ht.csv` and `steelprobench_clean.csv` as a dataset
   named `ml-metallurgy-project`, or use the 500-row sample for a test.
3. Import `notebooks/06_Tuning_Honest_Evaluation_SHAP_GPU.ipynb`,
   Settings → Accelerator → **GPU T4 x2**, then **Save & Run All**.
4. Outputs land in `/kaggle/working/04_Outputs` — download them after the run.

### Option B — Google Colab (free)

1. Open a notebook from this repo in Colab.
2. Runtime → Change runtime type → **T4 GPU** → Save.
3. Run all. The notebook mounts Google Drive for the full CSVs
   (`Colab Notebooks / Metallurgy / ML_Metallurgy_Project/01_Data/`).

### Option C — Local

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

CPU-only is fine for Notebooks 01–05. Notebook 06 with `N_TRIALS = 5`
took ~94 minutes on a 1.5-CPU VM; the GPU version with `N_TRIALS = 15`
is the practical way to run it. See `docs/model-card.md`.

## Project structure

```
ml-metallurgy/
├── README.md
├── requirements.txt
├── notebooks/          # 01-06 + 06-GPU, run in order
├── data/
│   ├── README.md       # where to get the full data
│   └── steelprobench_sample.csv   # 500 rows, for smoke tests
├── src/
│   └── features.py     # CE_IIW, total_alloy, has_Fe — same logic as Notebook 02
├── outputs/            # verified Notebook 06 tables + SHAP plots (no .pkl — retrain)
└── docs/
    ├── model-card.md
    ├── REFERENCES.md
    └── STEELPROBENCH_GUIDE.md
```

## Methods — why three evaluations?

- **Random 80/20:** comparable to earlier notebooks, but optimistic.
- **GroupKFold by DOI (5 folds):** no source paper appears in both train
  and test. This is the honest generalisation number.
- **Leave-one-family-out:** train on 4 steel families, test on the 5th.
  The hardest test — it checks whether the model learned physics or
  memorised families.

Tuning uses Optuna, optimising GroupKFold RMSE by DOI (not the random
split), so tuning cannot exploit paper leakage. A guard assert in
Notebook 06 Section 6a verifies tuned models actually carry their
Optuna hyperparameters — an earlier version silently ignored them.

## Limitations — stated honestly

- SteelProBench is LLM-extracted and noisy; `confidence_score` mean ≈ 0.51.
- Fe missing ~47%, C missing in 1,793 rows.
- Heat-treatment coverage is partial (46% have any HT temperature).
- LOFO generalisation is poor — do not deploy this model as a design tool.
  It predicts; it does not replace tensile testing or standards.

## Roadmap

- [x] Notebooks 01–06, verified end-to-end on real data
- [x] GPU version for free Kaggle / Colab
- [ ] Notebook 07 — physics features (Ms, Ac3, Pcm, Magpie) + multi-output
      (yield + tensile + elongation) + `confidence_score` filtering
- [ ] Notebook 08 — inverse design, and plugging the model into a web app
- [ ] Refactor `src/` into a trainable package (`src/train.py`, `src/evaluate.py`)

## References

Full list in `docs/REFERENCES.md`. Key sources: SteelProBench (2026),
Tiwari et al. (2026) *Crystals*, Devraju et al. (SteelsGPT),
Ward et al. (2018) Matminer.

## License

MIT — see `LICENSE`.
