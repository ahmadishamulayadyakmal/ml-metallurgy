"""Metallurgy features — same logic as Notebook 02.

CE_IIW (carbon equivalent, IIW formula, wt%):
    CE = C + Mn/6 + (Cr + Mo + V)/5 + (Ni + Cu)/15

total_alloy: sum of alloying elements (excluding Fe).
has_Fe: Fe == 0 in SteelProBench means "not reported", not 0% Fe.
"""
import pandas as pd

ELEMENTS = ["C", "Mn", "Si", "Cr", "Ni", "Mo", "V", "Cu", "Al",
            "Ti", "Nb", "P", "S", "N", "Co", "W", "Fe"]


def ce_iiw(df: pd.DataFrame) -> pd.Series:
    """Carbon equivalent (IIW). Expects wt% columns C, Mn, Cr, Mo, V, Ni, Cu."""
    return (
        df["C"]
        + df["Mn"] / 6.0
        + (df["Cr"] + df["Mo"] + df["V"]) / 5.0
        + (df["Ni"] + df["Cu"]) / 15.0
    )


def add_metallurgy_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with CE_IIW, total_alloy and has_Fe added."""
    out = df.copy()
    out["CE_IIW"] = ce_iiw(out)
    alloy_cols = [c for c in ELEMENTS if c != "Fe"]
    out["total_alloy"] = out[alloy_cols].sum(axis=1)
    out["has_Fe"] = (out["Fe"] > 0).astype(int)
    return out
