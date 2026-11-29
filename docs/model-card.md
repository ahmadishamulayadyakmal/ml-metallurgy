# Model Card — Steel Yield Strength (Notebook 06)

## Model
Best model by 5-fold GroupKFold-by-DOI: **LightGBM, tuned with Optuna**
(`outputs/nb06_best_params.json`).

Tuned params (5-trial smoke test, verified 28 Nov 2026):
n_estimators 382, num_leaves 40, max_depth 5, learning_rate 0.022,
subsample 0.845, colsample_bytree 0.656, reg_lambda 0.384, min_child_weight 8.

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

## Evaluation (verified 28 Nov 2026, 5 Optuna trials)

| Test | Best | R² | RMSE |
|---|---|---|---|
| Random 80/20 | Random Forest (untuned) | 0.801 | 183 MPa |
| GroupKFold by DOI, 5-fold | LightGBM (tuned) | 0.374 | 321 MPa |
| LOFO, AHSS hold-out | LightGBM (tuned) | 0.275 | 290 MPa |
| LOFO, mean across families | — | ~0.04 | — |

Tuning for GroupKFold improves the honest metric slightly (untuned RF
GroupCV R² 0.329 → tuned LightGBM 0.374) but worsens the random split
(e.g. tuned XGBoost RMSE 265 MPa vs untuned 190 MPa). That trade-off is
expected: tuning for cross-paper generalisation sacrifices within-paper fit.

## Limitations
- LLM-extracted data, noisy; Fe missing ~47%.
- HT temperature coverage only 46% of rows.
- LOFO fails badly on Tool & Special Steels (R² ≈ −0.95, n=407) — the model
  has not learned transferable physics for that family.
- SHAP top features (C, CE_IIW, Ti, Cr) agree with metallurgy, but
  correlated features (CE_IIW vs C) mean SHAP and permutation importance
  should be read together.

## Ethical / safety notes
No personal data in the training data. Do not use predictions for
safety-critical design decisions without experimental validation.
