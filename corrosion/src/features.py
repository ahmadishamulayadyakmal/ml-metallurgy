"""Corroded-rebar features — same logic as Notebook 02.

Physics (all from the Matthews et al. database, Zenodo 10.5281/zenodo.8035720):
  area_nominal_mm2 = pi * diameter^2 / 4          (nominal, uncorroded area)
  area_ratio       = Acorr / area_nominal         (residual cross-section, 0-1)
  penetration_ratio = 2 * Xaver / diameter        (mean penetration depth as a
                                                   fraction of the bar radius)
  log1p_mass_loss  = log(1 + mass_loss_pct)       (mass loss is right-skewed)

Sanity facts (verified 29 Nov 2026 on the real data):
  area_ratio is in (0, 1] for every row, and corr(area_ratio, 1 - mass_loss/100)
  = 0.98 — the two corrosion measures agree, as Faraday's law requires.
  One typo cell exists in the raw file: Corroded Length '.20.1' (row 480,
  Salvatore et al. 2014) — pd.to_numeric(errors='coerce') turns it into NaN
  instead of silently inventing a value; the pipeline median-imputes it.

Leakage rule: NEVER use post-test outcomes as features — no Fy/Fu (forces),
no Es, no yield/ultimate strain or elongation, no residual-stress ratios
(Ry/Ru), no ductility, no yield-plateau length. Those are measured in the
same tensile test as the target, so they would leak it.
"""
import numpy as np
import pandas as pd

ZENODO_XLSX_URL = (
    "https://zenodo.org/api/records/8035720/files/"
    "Complete%20Reinforcement%20Database%20-%20FINAL.xlsx/content"
)

RENAME = {
    "No.": "row_no",
    "Author, Specimen Name": "specimen",
    "Comments": "comments",
    "Specimen Type": "specimen_type",
    "Load History": "load_history",
    "Test Type": "test_type",
    "Bar Type": "bar_type",
    "Steel Manufacturing Origin": "origin",
    "Bar Grade/ Designation": "bar_grade",
    "Bar Nominal Diameter (mm)": "diameter_mm",
    "Bar Gauge Length, x (mm)": "gauge_length_mm",
    "Displacement Rate (mm/sec)": "displacement_rate",
    "Corrosion Method": "corrosion_method",
    "Cathode Type": "cathode_type",
    "Cleaning Method": "cleaning_method",
    "Corrosion Current Density, Icorr (μA/cm2)": "icorr",
    "Exposure Duration, (days)": "exposure_days",
    "Solution Concentration (% NaCl)": "nacl_pct",
    "Average Mass Loss (%)": "mass_loss_pct",
    "Corroded Length, (mm)": "corroded_length_mm",
    "Corrosion Penetration Depth, Xaver (mm)": "xaver_mm",
    "Elongation Gauge Length (mm)": "elongation_gauge_mm",
    "Average Residual Cross-sectional Area, Acorr (mm2)": "acorr_mm2",
    "Elastic Modulus, Es (GPa)": "elastic_modulus_gpa",
    "Yield Elongation, δy (mm)": "yield_elongation_mm",
    "Yield Force, Fy (kN)": "yield_force_kn",
    "Yield Strain, εy (mm/mm)": "yield_strain",
    "Engineering Yield Stress,  σy,eng (MPa)": "yield_eng_mpa",
    "Effective Yield Stress,  σy,eff (MPa)": "yield_eff_mpa",
    "Residual Engineering Yield Stress, Ry,eng (%)": "resid_yield_eng_pct",
    "Residual Effective Yield Stress, Ry,eff (%)": "resid_yield_eff_pct",
    "Yield Plateau Length, Δypl": "yield_plateau_length",
    "Ultimate Elongation, δult (mm)": "ult_elongation_mm",
    "Ultimate Force, Fu (kN)": "ult_force_kn",
    "Ultimate Strain, εult (mm/mm)": "ult_strain",
    "Engineering Ultimate Stress,  σult,eng (MPa)": "ult_eng_mpa",
    "Effective Ultimate Stress,  σult,eff (MPa)": "ult_eff_mpa",
    "Engineering Nominal Ultimate Stress, Ru,eng (%)": "resid_ult_eng_pct",
    "Residual Effective Ultimate Stress, Ru,eff (%)": "resid_ult_eff_pct",
    "Ductility, μ": "ductility",
    "Extra Notes": "extra_notes",
}

NUMERIC_COLS = [
    "diameter_mm", "gauge_length_mm", "displacement_rate", "icorr",
    "exposure_days", "nacl_pct", "mass_loss_pct", "corroded_length_mm",
    "xaver_mm", "elongation_gauge_mm", "acorr_mm2", "elastic_modulus_gpa",
    "yield_elongation_mm", "yield_force_kn", "yield_strain",
    "yield_eng_mpa", "yield_eff_mpa", "resid_yield_eng_pct",
    "resid_yield_eff_pct", "yield_plateau_length", "ult_elongation_mm",
    "ult_force_kn", "ult_strain", "ult_eng_mpa", "ult_eff_mpa",
    "resid_ult_eng_pct", "resid_ult_eff_pct", "ductility",
]

NUM_FEATURES = [
    "diameter_mm", "mass_loss_pct", "xaver_mm", "area_ratio",
    "penetration_ratio", "log1p_mass_loss", "exposure_days", "nacl_pct",
    "icorr", "corroded_length_mm", "gauge_length_mm",
]
CAT_FEATURES = [
    "corrosion_method", "specimen_type", "bar_type",
    "bar_grade_grouped", "cleaning_method",
]
TARGET = "yield_eng_mpa"
GROUP = "study"


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns, extract the study (source program) and coerce numerics.

    `study` is the first author group before the comma in the specimen name,
    e.g. 'Allam et al. (1994)' — 26 studies. It is the grouping variable for
    honest evaluation: no study may appear in both train and test.
    """
    out = df.copy()
    out.columns = [c.strip() for c in out.columns]
    out = out.rename(columns=RENAME)
    out[GROUP] = out["specimen"].str.split(",").str[0].str.strip()
    for c in NUMERIC_COLS:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with corrosion-physics features and grouped bar grade."""
    out = df.copy()
    out["area_nominal_mm2"] = np.pi * out["diameter_mm"] ** 2 / 4.0
    out["area_ratio"] = out["acorr_mm2"] / out["area_nominal_mm2"]
    out["penetration_ratio"] = 2.0 * out["xaver_mm"] / out["diameter_mm"]
    out["log1p_mass_loss"] = np.log1p(out["mass_loss_pct"])
    counts = out["bar_grade"].value_counts()
    keep = counts[counts >= 20].index
    out["bar_grade_grouped"] = out["bar_grade"].where(
        out["bar_grade"].isin(keep), "Other"
    )
    out["bar_grade_grouped"] = out["bar_grade_grouped"].fillna("Not reported")
    for c in ["corrosion_method", "specimen_type", "bar_type", "cleaning_method"]:
        out[c] = out[c].fillna("Not reported")
    return out
