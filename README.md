# ML Metallurgy — Predicting Steel Yield Strength from Composition

Predict steel **yield strength (MPa)** from chemical composition and heat-treatment
temperatures, using open data. A materials-informatics project:
composition → mechanical properties, evaluated honestly — not just on a random split.

> **Live notebooks:** open any notebook in `notebooks/` with
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmadishamulayadyakmal/ml-metallurgy/blob/main/notebooks/06_Tuning_Honest_Evaluation_SHAP.ipynb)
> or import it into Kaggle (free 2× T4 GPU, ~30 h/week).

## Results at a glance

| Test | Best model | R² | RMSE (MPa) |
|---|---|---|---|
| Random 80/20 split (Notebook 06, run of 1 Dec 2026; n_test = 2,462 of 12,308 rows, seed 42) | Random Forest, untuned | **0.801** | **183** |
| 5-fold GroupKFold by DOI (12,308 rows) — no paper in train and test | LightGBM, tuned | **0.373** | **321** |
| Leave-one-family-out, AHSS hold-out (n = 2,860 rows) | LightGBM, tuned | 0.278 | 289 |

The gap between the first and second rows **is the finding**: a random split
leaks papers (same DOI in train and test) and flatters the model. GroupKFold
by DOI is the number to trust for a new paper. Leave-one-family-out is still
poor (mean R² ≈ 0.04 across families; Tool & Special Steels R² ≈ −0.97),
so the next gain is better physics features, not more tuning — see Notebook 07
in [Roadmap](#roadmap).

Top SHAP / permutation features: **C, CE_IIW, Ti, Cr** — consistent with
metallurgy theory.

Full tables: `outputs/nb06_random_split_comparison.csv`,
`outputs/nb06_groupcv_comparison.csv`, `outputs/nb06_lofo_comparison.csv`.
Plots: `outputs/nb06_shap_bar.png`, `outputs/nb06_shap_beeswarm.png`.

**Why other random-split numbers differ (0.750 / 0.778 / 0.785 / 0.801).**
All four use the same split (`train_test_split(test_size=0.2, random_state=42)`,
n_train 9,846, n_test 2,462, Random Forest). They differ in the feature set,
not in the data or the split. Only 0.801 is quoted as the headline.

| R² | Notebook / date | Features | Where |
|---|---|---|---|
| 0.750 | 04, 25 Nov (re-checked by `scripts/repro_nb04_rf.py`) | 24 (elements, CE_IIW, total_alloy, 5 process flags) | `outputs/nb04_model_comparison.csv:3`, guide line 31 |
| 0.778 | 05, 25 Nov (first run, +HT temperatures) | NB04 features + HT temperatures | NB06 cell 5 comment, `docs/STEELPROBENCH_GUIDE.md` (bracket values) |
| 0.785 | 05, 2 Dec re-run (+HT temperatures) | NB04 features + HT temperatures (the guide says the set grew between 25 Nov and 2 Dec) | executed output of `notebooks/05_HeatTreatment_Temperatures.ipynb` |
| 0.801 | 06, 1 Dec (headline) | 47 columns (`outputs/nb06_run_metadata.json`) | `outputs/nb06_random_split_comparison.csv:3` |

**Reproduction run (1 Dec 2026):** Notebook 06 was re-executed from a clean
checkout on CPU with `NB06_TRIALS=5`, `NB06_FOLDS=3`, seed 42, 12,308 rows,
1,293.5 s. The committed tables and SHAP plots above come from that run;
the notebook default remains `N_TRIALS=30` for the full search. Exact versions
are in `outputs/nb06_run_metadata.json`.

### Figures

Regenerate with `python figures/make_figures.py` (needs `pandas`, `numpy`, `matplotlib`; reads only the tables in `outputs/` and `corrosion/outputs/`). PNG (600 dpi) is in `figures/png/`, vector PDF in `figures/pdf/`.

**Fig. 1.** ![Fig. 1](figures/png/fig1_random_vs_grouped_cv.png)
Steel yield strength, 12,308 rows (Notebook 06). Blue: one random 80/20 split (n_test = 2,462, seed 42). Red: 5-fold GroupKFold by DOI, mean ± SD over folds.
*Reading:* every model loses 0.2 to 0.5 in R² once whole papers are held out; the models are within one SD of each other (0.33 to 0.37).

**Fig. 2.** ![Fig. 2](figures/png/fig2_leave_one_family_out.png)
Leave-one-family-out hold-out R² per steel family (Notebook 06; n is the size of the held-out family).
*Reading:* stainless steels (0.10 to 0.18) and Tool & Special Steels (negative R²) are the hardest families to predict from the other families.

**Fig. 3.** ![Fig. 3](figures/png/fig3_subfamily_feature.png)
GroupKFold (5 folds) by DOI with and without the sub-family feature (Notebook 07c; yield n = 11,486, tensile n = 9,870 rows), mean ± SD.
*Reading:* adding the sub-family feature changes R² by at most about 0.01, well inside the fold SD.

**Fig. 4.** ![Fig. 4](figures/png/fig4_train_without_fe_based.png)
XGBoost yield-strength GroupKFold R² on three test subsets, trained with or without the Fe-based rows (Notebook 07d), mean ± SD.
*Reading:* dropping the Fe-based rows lowers R² slightly on every subset; the largest drop is on the Fe-based rows themselves, where the SD is also largest (n = 1,574).

**Fig. 5.** ![Fig. 5](figures/png/fig5_corrosion_random_vs_grouped.png)
Corroded rebar, 1,353 tests from 26 studies. Random 80/20 split (n_test = 271, Notebook 03) versus 5-fold GroupKFold by study (Notebook 04).
*Reading:* a random split gives R² 0.87 to 0.92; holding out whole studies gives 0.13 (Ridge) to 0.55 (XGBoost).

**Fig. 6.** ![Fig. 6](figures/png/fig6_corrosion_leave_one_study_out.png)
Leave-one-study-out RMSE for each of the 26 studies (Notebook 04; n is the number of tests in the held-out study). Dashed line: RMSE of the tuned XGBoost over all 26 folds (82.4 MPa).
*Reading:* error varies by a factor of seven between studies (21 to 159 MPa).

**Caveats for these figures.**
- Fig. 1 random-split bars come from a single split and have no spread; the GroupKFold bars are tuned with 5 Optuna trials and 3 tuning folds (Notebook 06 run of 1 Dec 2026), so differences between models are not significant.
- Fig. 3 and Fig. 4 use Notebook 07 tables (cleaned data, 11,486 rows, XGBoost for Fig. 4 only); they are not comparable with the 12,308-row numbers in Fig. 1.
- Fig. 2 shows each family held out once; the Tool & Special Steels colour scale is clipped at the legend limit, the printed number is exact.
- Fig. 5 mixes two notebooks: Notebook 03 (untuned, random split) and Notebook 04 (untuned, GroupKFold).
- No parity plot, residual plot or feature-importance figure is included: per-row predictions and SHAP values were never saved to a file (see `corrosion/README.md`), and `outputs/nb06_shap_bar.png` is an existing image, not redrawn here.

## Corrosion chapter (`corrosion/`)

The folder `corrosion/` holds the former repository `fatigue-corrosion` (imported
with its history). It predicts the residual yield strength of corroded
reinforcing bars (1,353 tests, 26 studies; GroupKFold-by-study R² 0.547). It is
a separate project with its own data, notebooks and tests: see
[`corrosion/README.md`](corrosion/README.md). Its numbers are not comparable
with the steel-composition numbers on this page.

## Data

| Dataset | Rows used | Source |
|---|---|---|
| MatBench Steels | 312 | `matminer.datasets.load_dataset('matbench_steels')` |
| SteelProBench (2026) | 12,308 clean rows from 14,825 | Research Square preprint, DOI: 10.21203/rs.3.rs-9983833/v1 |

SteelProBench is LLM-extracted, so it is noisy: Fe is missing in ~47% of rows
(`Fe == 0` means *not reported*, not 0% Fe — see `has_Fe` in Notebook 02),
and processing is free text. Notebook 05 extracts real heat-treatment
temperatures from the structured JSON: 46.0% of rows have any HT temperature.

The full CSVs (3.3 MB each) are **not** in this repo. Rebuild both from the
pinned open dataset with:

```bash
python scripts/prepare_data.py
```

That downloads `dataset.zip` if missing, mirrors the cleaning in Notebooks 04
and 05, and writes `data/steelprobench_clean.csv` and
`data/steelprobench_ht.csv`. Or run with the 500-row sample in
`data/steelprobench_sample.csv` for a quick check. See `data/README.md` and
`docs/STEELPROBENCH_GUIDE.md` for sources and decisions.

After `pip install -r requirements.txt`, run Notebook 06 from the repo root:

```bash
NB06_TRIALS=5 NB06_FOLDS=3 jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=python3 \
  notebooks/06_Tuning_Honest_Evaluation_SHAP.ipynb
```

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
| 07 | `07_Physics_Features_MultiOutput.ipynb` | Physics features (Ms, Ac3, Pcm, Magpie) + multi-output (yield + tensile + elongation) |
| 07b | `07b_Per-Family_Data_Audit.ipynb` | Per-family data audit + cleaning rules (12,308 → 11,486 rows) |
| 07c | `07c_Sub-Family_Feature.ipynb` | Sub-family (`classification`) feature, with-vs-without |
| 07d | `07d_Train_Without_Fe-Based.ipynb` | Train without Fe-based alloys, control vs treatment |
| 07e | `07e_Merge_New_Datasets_Retest.ipynb` | Merge two new open datasets (steel process–property + SteelBench) and re-test the Notebook 08 bar |
| 08 | `08_Inverse_Design_Scoped.ipynb` | Scoped inverse design (4 families; Tool & Special Steels out) |

> **Note on the two 0.392 figures.** Notebook 06-GPU on Kaggle (kernel
> 148222724, v4 COMPLETE 29 Nov 2026) reported tuned LightGBM GroupCV
> R² 0.392 / RMSE 317.3 MPa — but its executed notebook and output tables
> are **not** in this repo yet, so that number is not reproduced here.
> Notebook 07e's "XGBoost GroupCV yield 0.392 / RMSE 317.9 MPa" (2 Dec 2026
> re-run; on 30 Nov the same 0.392 belonged to HistGB) is a
> **different** number: the best model on the *merged* dataset (13,971 rows).
> Same R² to three decimals, different data and model — do not confuse them.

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

Besides the tree below, the repo has `scripts/` (data rebuild and a Notebook 04
check), `tests/`, `corrosion/` (own README, data, notebooks, tests) and a CI
workflow in `.github/workflows/ci.yml` that runs both parts.

```
ml-metallurgy/
├── README.md
├── requirements.txt
├── notebooks/          # 01-08 + 06-GPU, run in order
├── data/
│   ├── README.md       # where to get the full data
│   └── steelprobench_sample.csv   # 500 rows, for smoke tests
├── src/
│   └── features.py     # CE_IIW, total_alloy, has_Fe — same logic as Notebook 02
├── outputs/            # verified Notebook 06 tables + SHAP plots (no .pkl — retrain),
│                       # plus Notebook 07–08 comparison tables (nb07*, nb07b*, nb07c*,
│                       # nb07d*, nb07e*, nb08*)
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
- Fe missing ~47%, C missing in 1,317 rows (C==0 in the clean file; corrected by the 07b audit 29 Nov 2026 — the old 1,793 figure was wrong).
- Heat-treatment coverage is partial (46% have any HT temperature).
- LOFO generalisation is poor — do not deploy this model as a design tool.
  It predicts; it does not replace tensile testing or standards.

## Roadmap

- [x] Notebooks 01–06, verified end-to-end on real data (Notebook 06 re-verified 1 Dec 2026, 5-trial smoke run; Notebooks 01–05 re-executed 2 Dec 2026, all cells passed)
- [x] GPU version for free Kaggle / Colab
- [x] Notebook 07 — physics features (Ms, Ac3, Pcm, Magpie) + multi-output
      (yield + tensile + elongation) + `confidence_score` filtering — verified
      end-to-end 29 Nov 2026; re-executed 2 Dec 2026 (2,779 s / 46 min, all
      cells passed). Honest result: physics features did not beat the Notebook
      06 yield baselines (re-run: best yield GroupCV HistGB 0.368 / 322.0 MPa,
      LightGBM 0.364 / 322.6 MPa, vs Notebook 06 LightGBM 0.373 / 321 MPa);
      confidence filtering did not help honest validation either.
- [x] Notebook 07b — per-family data audit + cleaning rules (822 of 12,308 rows
      dropped: non-steels, C > 2.5 wt%, all-zero compositions, exact duplicates) —
      verified end-to-end 29 Nov 2026; re-executed 2 Dec 2026 (1,556 s / 26 min,
      all cells passed; LOFO table byte-identical to 29 Nov). Honest result:
      cleaning helps modestly — Random Forest yield GroupCV 0.332 → 0.361,
      LOFO mean 0.072 → 0.129 — but Notebook 08 inverse design is still premature.
- [x] Notebook 07c — sub-family (`classification`) feature, with-vs-without on the
      cleaned data — verified end-to-end 29 Nov 2026; re-executed 2 Dec 2026
      (2,066 s / 34 min, all cells passed). Honest result: tiny GroupCV
      gains (yield XGBoost 0.387 → 0.393, tensile XGBoost 0.453 → 0.457) but LOFO
      gets worse (yield XGB 0.153 → 0.126, Tool −0.499 → −0.676) — the feature does
      not help honest metrics, and Notebook 08 is still not viable. (The 29 Nov
      text said Tool −0.487 → −0.668; the correct figures from the LOFO table are
      −0.499 → −0.676. Best-2 models flipped to XGBoost+LightGBM on the re-run;
      best model XGBoost, 0.387 / 319.1 MPa.)
- [x] Notebook 07d — train without Fe-based, control vs treatment on identical
      test rows — verified end-to-end 30 Nov 2026; re-executed 2 Dec 2026
      (1,322 s / 22 min, all cells passed).
      Honest result: dropping Fe-based does NOT help — GroupCV on matched 4-family
      test rows is flat to slightly worse (yield HistGB 0.385 → 0.377, XGBoost
      0.389 → 0.385), and LOFO gets much worse (yield XGB 0.089 → 0.007; second
      model flips to LightGBM, 0.090 on no_fe; Stainless collapses 0.188 → −0.081,
      AHSS −0.121, Carbon −0.093) while Tool improves (−0.488 → −0.153). The
      treatment model still predicts Fe-based rows almost as well as the control
      (yield XGB 0.335 vs 0.366), so Fe-based is not a different regime — its rows
      carry signal, especially for Stainless. Notebook 08 is still not viable.
- [x] Notebook 07e — merge two new open datasets (steel process–property,
      Zenodo 24231683; SteelBench v1.0, Zenodo 18530558, both CC BY 4.0) into
      SteelProBench and re-test the Notebook 08 bar — verified end-to-end
      30 Nov 2026; re-executed 2 Dec 2026 (3,471 s / 58 min, all cells passed).
      Honest result: the merge adds Tool 359 → 405 rows (+46, +40 with
      yield, +38 with all three targets — all from the process–property set;
      SteelBench adds 0 Tool rows) and only 87 of 1,601 conflicting-label
      groups (5.4%) gain a distinguishing processing feature, so GroupCV does
      not move (yield deltas −0.005 to +0.001, noise) and LOFO gets slightly
      worse (yield 5-family mean 0.147 → 0.145, 4-family 0.081 → 0.074, Tool
      −0.402 → −0.417). The Notebook 08 bar FAILS on all three counts, so the
      next move is the scoped Notebook 08, not hand-extraction. EMK
      sensitivity re-run 2 Dec 2026: adding the 753 EMK
      spec-minimum rows to training does not move the bar (GroupCV yield
      deltas −0.009 to +0.003) — the exclusion stands. Best merged model:
      XGBoost (on 30 Nov it was HistGB at the same 0.392), GroupCV yield
      0.392/317.9 MPa, retrained on 12,698 merged rows.
- [x] Notebook 08 — scoped inverse design (Carbon & Low-alloy, AHSS, Fe-based,
      Stainless; Tool & Special Steels OUT) — verified end-to-end 30 Nov 2026;
      re-executed 2 Dec 2026 (160 s, all cells passed). Forward models: yield
      HistGB + XGBoost + RF, tensile LightGBM + HistGB + XGBoost, 86 features,
      12,841 train_default rows; live 3-fold GroupCV check R² 0.389 / RMSE
      319.1 MPa confirms the 07e error bars (yield ±319 MPa, tensile ±316 MPa).
      Tool guard (signature + nearest-neighbour + manifold cap 0.629) refuses
      98.0% of Tool rows; D2-like request refused, AISI 4140 passes,
      off-manifold request refused. Recovery test: the designer recovers the
      property (miss ≤ 5 MPa on all four steels — 0 / −1 / +4 / +1 MPa; joint
      recovery −1 / −13 MPa) but NOT the composition (distances 1.85–3.55
      standardized units from the real steels; joint 0.62) — inverse design here
      is non-unique. Worked examples: Carbon 900 MPa (902 ± 319 MPa), Stainless
      350 MPa (352 ± 319 MPa, 310S-like), joint Carbon 800/1000 MPa
      (811/997 MPa); Carbon 2200 MPa is flagged NOT_ACHIEVABLE (range caps at
      1981 MPa, best candidate 2062 MPa).
- [ ] Plugging the model into a web app
- [ ] Refactor `src/` into a trainable package (`src/train.py`, `src/evaluate.py`)

## References

Full list in `docs/REFERENCES.md`. Key sources: SteelProBench (2026),
Tiwari et al. (2026) *Crystals*, Devraju et al. (SteelsGPT),
Ward et al. (2018) Matminer.

## License

MIT — see `LICENSE`.
