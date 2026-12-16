"""Check src/features.py against the committed 500-row sample.

Run from corrosion/:  python -m pytest tests
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import add_physics_features

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "corroded_rebar_sample.csv"


def test_physics_features_match_sample():
    df = pd.read_csv(SAMPLE)
    out = add_physics_features(df.drop(columns=["area_nominal_mm2", "area_ratio",
                                                "penetration_ratio", "log1p_mass_loss"]))
    for col in ["area_ratio", "penetration_ratio", "log1p_mass_loss"]:
        assert np.allclose(out[col], df[col], equal_nan=True), col


def test_sample_shape_and_studies():
    df = pd.read_csv(SAMPLE)
    assert len(df) == 500
    assert df["study"].nunique() == 26
    assert df["yield_eng_mpa"].notna().sum() == 486
