# References

## Dataset (primary source — the only data used in this project)

- Matthews, B., Palermo, A., & Scott, A. (2023). *Monotonic Tensile Testing
  of Corroded Reinforcing Steel Bars Database*. Zenodo, Version 1.0.0.
  DOI: [10.5281/zenodo.8035720](https://doi.org/10.5281/zenodo.8035720).
  Licence: CC BY 4.0. Files: `Complete Reinforcement Database - FINAL.xlsx`
  (1,387 tests, 26 programs, 19 independent + 17 dependent variables) and
  `Database Key.pdf` (variable definitions and derivation formulas,
  including the Faraday-law estimate of corrosion current density).
  Downloaded and verified 29 Nov 2026.

## Paper describing the database and its machine-learning baseline

- Matthews, B., Palermo, A., Logan, T., & Scott, A. (2024). Experimental
  testing and predictive machine learning to determine the mechanical
  characteristics of corroded reinforcing steel. *Construction and Building
  Materials*, 438, 137023.
  DOI: [10.1016/j.conbuildmat.2024.137023](https://doi.org/10.1016/j.conbuildmat.2024.137023).
  Open access (CC BY). The paper's own program (284 artificially corroded
  25 mm Grade 500E bars) is the "This Study (2023)" group in the database,
  and its regression models are the baseline this project is compared
  against in spirit (random-split numbers only — the paper does not report
  a grouped-by-study evaluation).

## Companion project (same evaluation standard)

- ML Metallurgy — Predicting Steel Yield Strength from Composition.
  [ML Metallurgy](https://github.com/ahmadishamulayadyakmal/ml-metallurgy) (Notebooks 01–06). The honest
  evaluation protocol used here (random split vs GroupKFold by source vs
  leave-one-out, SHAP + permutation importance, guard assert on tuned
  hyperparameters) mirrors that project's Notebook 06.

## Methods

- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting
  model predictions. *Advances in Neural Information Processing Systems*, 30.
  (SHAP.)
- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A
  next-generation hyperparameter optimization framework. *KDD '19*.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system.
  *KDD '16*.
