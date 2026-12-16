# Model Card — Residual Yield Strength of Corroded Rebar (Notebook 04)

## Model
Best model by 5-fold GroupKFold-by-study: **XGBoost, untuned**
(n_estimators 300, learning_rate 0.05, max_depth 5, subsample 0.9,
colsample_bytree 0.9). The Optuna-tuned XGBoost (5 trials, seed 42) did not
beat it on the honest metric, so the untuned model is the reported best.

Tuned params (5 trials, verified 29 Nov 2026, reproducible — re-running
Notebook 04 gives identical values):
n_estimators 117, max_depth 7, learning_rate 0.067, subsample 0.912,
colsample_bytree 0.706, reg_lambda 8.71.
`outputs/nb04_best_params.json` records them; `outputs/nb04_best_model_info.json`
records the features and scores.

The saved `.pkl` is **not** in this repo — retrain with Notebook 03/04.

## Intended use
Research on corrosion → residual-strength
prediction and honest evaluation. **Not** an assessment tool for real
structures and not a replacement for inspection, testing or standards.

## Data
Matthews et al. corroded-rebar database, Zenodo DOI 10.5281/zenodo.8035720
(CC BY 4.0). 1,387 tests from 26 studies; 1,353 rows with the target.
Target: `yield_eng_mpa` — engineering yield stress (MPa).
Features (11 numeric + 5 categorical): diameter, mass loss, penetration
depth, residual area ratio, penetration ratio, log mass loss, exposure
duration, NaCl concentration, corrosion current density, corroded length,
gauge length; corrosion method, specimen type, bar type, grouped bar grade,
cleaning method.

## Evaluation (verified 29 Nov 2026, all notebooks executed end-to-end)

| Test | Best | R² | RMSE |
|---|---|---|---|
| Random 80/20 (n_test = 271) | XGBoost (untuned) | 0.923 | 35.2 MPa |
| GroupKFold by study, 5-fold | XGBoost (untuned) | 0.547 | 81.4 MPa |
| GroupKFold by study, 5-fold | XGBoost (tuned, 5 trials) | 0.533 | 82.8 MPa |
| LOSO, tuned XGBoost | — | 0.537 | 82.4 MPa |
| Random 80/20, secondary target (ultimate stress, RF) | — | 0.915 | 45.7 MPa |

Tuning for GroupKFold does not help here (untuned 0.547 vs tuned 0.533) —
with 5 trials the search barely moves, and the tuned model trades a little
random-split fit for nothing on the honest metric. That null result is
reported as-is; a larger search is future work, not assumed to help.

LOSO per study (`outputs/nb04_loso_by_study.csv`): worst Zhang et al. (2012)
RMSE 159 MPa (n=66) and Fernandez & Berrocal (2019) RMSE 145 MPa (n=126);
best This Study (2023) RMSE 31 MPa (n=284) and Chen et al. (2020) RMSE 28 MPa
(n=61). Studies with few bars or unusual protocols transfer worst.

## Interpretation
SHAP (tuned XGBoost, 300 sampled bars, mean |value|): area_ratio 31.7 MPa,
mass_loss_pct 25.3 MPa, exposure_days 19.9 MPa, bar grade Ks60 14.6 MPa,
bar grade Other 6.4 MPa. Permutation importance in Notebook 03 agrees on
the top two (area ratio / mass loss). The physics reading is straightforward:
strength is lost because cross-section is lost; exposure duration adds
information beyond the measured mass loss, and grade sets the uncorroded
baseline. Note area_ratio and mass_loss_pct are near-duplicates (r = −0.98),
so their SHAP credit is split — together they are ~57 MPa of the
explanation, not two independent effects.

## Limitations
- Cross-study R² 0.55 — modest; no chemistry or microstructure inputs.
- Exposure duration missing 28.8%, gauge length 30.6% (median-imputed).
- `area_ratio`/`mass_loss_pct` collinearity (see above).
- LOSO fails worst on Zhang et al. (2012) and Fernandez & Berrocal (2019) —
  the model has not learned transferable behaviour for those programs.
- One raw typo cell (`.20.1`) coerced to NaN; 12 specimen names reused
  across programs (rows treated as independent tests, per the authors).

## Ethical / safety notes
No personal data in the training data. Do not use predictions for
safety-critical structural decisions without experimental validation.
