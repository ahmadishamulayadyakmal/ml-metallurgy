"""Reproduce the Notebook 04 random-split Random Forest number without Colab.

Mirrors cell 'section 4' of notebooks/04_SteelProBench_ScaleUp.ipynb:
features = 17 element columns + CE_IIW + total_alloy + proc_* flags,
train_test_split(test_size=0.2, random_state=42), RandomForest(300, seed 42).
Needs data/steelprobench_clean.csv (python scripts/prepare_data.py).

    python scripts/repro_nb04_rf.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ELEMS = ["C", "Mn", "Si", "Cr", "Ni", "Mo", "V", "Cu", "Al", "Ti",
         "Nb", "P", "S", "N", "Co", "W", "Fe"]
df = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "steelprobench_clean.csv")
features = ELEMS + ["CE_IIW", "total_alloy"] + [c for c in df.columns if c.startswith("proc_")]
X, y = df[features], df["yield_strength"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
rf = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=2).fit(Xtr, ytr)
p = rf.predict(Xte)
print(f"rows={len(df)} features={len(features)} n_train={len(Xtr)} n_test={len(Xte)}")
print(f"RF R2={r2_score(yte, p):.3f} RMSE={np.sqrt(mean_squared_error(yte, p)):.1f} "
      f"MAE={mean_absolute_error(yte, p):.1f}")
