# Model Card — Steel Yield Strength (Notebook 06)

## Model
Best model by 5-fold GroupKFold-by-DOI: **LightGBM, tuned with Optuna**
(`outputs/nb06_best_params.json`).

Tuned params (reproduction run, 1 Dec 2026, 5 Optuna trials, 3 folds, seed 42):
n_estimators 337, num_leaves 53, max_depth 4, learning_rate 0.0403,
subsample 0.837, colsample_bytree 0.619, reg_lambda 1.641, min_child_weight 4.

The saved `.pkl` is **not** in this repo — retrain with Notebook 06.
`outputs/nb06_best_model_info.json` records the features and GroupCV scores.

## Intended use
Research on composition → yield-strength prediction
and honest evaluation. **Not** a design tool and not a replacement for
tensile testing or standards.

## Data
SteelProBench, 12,308 clean rows, 1,706 source papers (DOIs), 5 steel families.
Target: `yield_strength` (MPa) — see Notebook 01/04 for distributions.
Features (42 numeric + `steel_family`): 17 elements, CE_IIW, total_alloy,
confidence_score, has_Fe, 6 HT temperatures + `has_*` flags, 4 holding times,
5 process flags.

## Evaluation (reproduction run, 1 Dec 2026, 5 Optuna trials, 3 folds, seed 42)

| Test | Best | R² | RMSE |
|---|---|---|---|
| Random 80/20 (n_test = 2,462 of 12,308; seed 42) | Random Forest (untuned) | 0.801 | 183 MPa |
| GroupKFold by DOI, 5-fold | LightGBM (tuned) | 0.373 | 321 MPa |
| LOFO, AHSS hold-out | LightGBM (tuned) | 0.278 | 289 MPa |
| LOFO, mean across families | — | 0.038 | — |

Tuning for GroupKFold improves the honest metric slightly (untuned RF
GroupCV R² 0.329 → tuned LightGBM 0.373) but worsens the random split
(e.g. tuned XGBoost RMSE 265 MPa vs untuned 190 MPa). That trade-off is
expected: tuning for cross-paper generalisation sacrifices within-paper fit.

## Limitations
- LLM-extracted data, noisy; Fe missing ~47%.
- HT temperature coverage only 46% of rows.
- LOFO fails badly on Tool & Special Steels (R² ≈ −0.97, n=407) — the model
  has not learned transferable physics for that family.
- SHAP top features (C, CE_IIW, Ti, Cr) agree with metallurgy, but
  correlated features (CE_IIW vs C) mean SHAP and permutation importance
  should be read together.

## Related notebooks
- Notebook 06-GPU (Kaggle kernel 148222724, v4 COMPLETE 29 Nov 2026) is not
  in this repo as an executed notebook — see the README note on the two 0.392
  figures.
- Notebooks 07–08 (physics features, per-family audit, dataset merge,
  scoped inverse design) are executed in this repo — re-executed 2 Dec 2026 —
  with their comparison tables in `outputs/`; see the README roadmap.

## Ethical / safety notes
No personal data in the training data. Do not use predictions for
safety-critical design decisions without experimental validation.
