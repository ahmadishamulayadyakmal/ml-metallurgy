"""Rebuild the two full CSVs used by Notebooks 04-08 from SteelProBench.

This mirrors the cleaning in notebooks/04_SteelProBench_ScaleUp.ipynb and the
strict heat-treatment parser in notebooks/05_HeatTreatment_Temperatures.ipynb.
Run from the repo root:

    python scripts/prepare_data.py

Outputs (gitignored):
    data/steelprobench_clean.csv
    data/steelprobench_ht.csv
"""

from __future__ import annotations

import json
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ZIP = DATA / "dataset.zip"
URL = "https://github.com/Chengyiao0730/steelprobench/raw/main/dataset.zip"

ELEMS = ["C", "Mn", "Si", "Cr", "Ni", "Mo", "V", "Cu", "Al", "Ti",
         "Nb", "P", "S", "N", "Co", "W", "Fe"]
HT = ["aust_temp", "temper_temp", "anneal_temp", "solution_temp",
      "aging_temp", "homog_temp"]
TIMES = ["temper_time_min", "anneal_time_min", "aust_time_min", "aging_time_min"]
VALID = {
    "aust_temp": (700, 1350),
    "temper_temp": (100, 900),
    "anneal_temp": (400, 1300),
    "solution_temp": (800, 1300),
    "aging_temp": (100, 900),
    "homog_temp": (800, 1400),
}


def load_raw() -> pd.DataFrame:
    DATA.mkdir(exist_ok=True)
    if not ZIP.exists():
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, ZIP)
    with zipfile.ZipFile(ZIP) as z:
        z.extract("dataset.csv", DATA)
    raw = pd.read_csv(DATA / "dataset.csv", low_memory=False)
    print(f"Raw dataset: {raw.shape}")
    return raw


def clean_rows(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.dropna(subset=["yield_strength"]).copy()
    d = d[(d["yield_strength"] >= 100) & (d["yield_strength"] <= 2500)].copy()
    for e in ELEMS:
        d[e] = d[e].fillna(0)
    d["CE_IIW"] = (d["C"] + d["Mn"] / 6
                   + (d["Cr"] + d["Mo"] + d["V"]) / 5
                   + (d["Ni"] + d["Cu"]) / 15)
    d["total_alloy"] = d[ELEMS].sum(axis=1) - d["Fe"]
    txt = d["process_description"].fillna("").str.lower()
    for kw in ["quench", "temper", "anneal", "rolling", "austenit"]:
        d["proc_" + kw] = txt.str.contains(kw).astype(int)
    d["steel_family"] = d["classification"].astype(str).str.split("/").str[0]
    return d


def extract_temp(txt) -> float:
    if txt is None or (isinstance(txt, float) and np.isnan(txt)):
        return np.nan
    t = str(txt).strip()
    low = t.lower()
    if "room temperature" in low:
        return 25.0
    if any(b in low for b in ["/min", "/s", "fig.", "fig ", "rate", "superheat"]):
        return np.nan
    if "°" not in t and "deg" not in low:
        return np.nan
    if "±" in t:
        m0 = re.search(r"(-|−)?\s*(\d+(?:\.\d+)?)", t.split("±")[0])
        if m0:
            return (-1 if m0.group(1) else 1) * float(m0.group(2))
    m = re.search(r"(-|−)?\s*(\d+(?:\.\d+)?)\s*(?:[-–]\s*(\d+(?:\.\d+)?))?\s*°", t)
    if not m:
        return np.nan
    sign = -1 if m.group(1) else 1
    v1 = float(m.group(2))
    v2 = float(m.group(3)) if m.group(3) else None
    return sign * ((v1 + v2) / 2 if v2 else v1)


def extract_dur_min(txt) -> float:
    if txt is None or (isinstance(txt, float) and np.isnan(txt)):
        return np.nan
    m = re.search(
        r"(\d+(?:\.\d+)?)\s*(h|hr|hrs|hour|hours|min|mins|minute|minutes|s|sec|secs|second|seconds)\b",
        str(txt).lower(),
    )
    if not m:
        return np.nan
    v, unit = float(m.group(1)), m.group(2)
    if unit.startswith("h"):
        return v * 60
    if unit.startswith("min"):
        return v
    return v / 60


def parse_json(s):
    try:
        v = json.loads(s)
        return v if isinstance(v, list) else []
    except Exception:
        return []


def ht_features(steps) -> dict:
    out: dict = {}
    for step in steps:
        if not isinstance(step, dict):
            continue
        detail = step.get("detail", {}) or {}
        op = str(detail.get("operation", "")).lower()
        t = extract_temp(detail.get("temperature"))
        dur = extract_dur_min(detail.get("duration"))
        if "austenit" in op:
            out.setdefault("aust_temp", t)
            out.setdefault("aust_time_min", dur)
        elif "temper" in op:
            out.setdefault("temper_temp", t)
            out.setdefault("temper_time_min", dur)
        elif "anneal" in op:
            out.setdefault("anneal_temp", t)
            out.setdefault("anneal_time_min", dur)
        elif "solution" in op:
            out.setdefault("solution_temp", t)
        elif "aging" in op or "ageing" in op:
            out.setdefault("aging_temp", t)
            out.setdefault("aging_time_min", dur)
        elif "homogen" in op:
            out.setdefault("homog_temp", t)
            out.setdefault("homog_time_min", dur)
    return out


def build() -> None:
    raw = load_raw()

    # Parser regression checks from Notebook 05.
    assert extract_temp("1160 ± 10°C") == 1160.0
    assert extract_temp("1020°±5°C") == 1020.0
    assert np.isnan(extract_temp("10 °C/min"))
    assert np.isnan(extract_temp("as per Fig. 9 c"))
    assert extract_temp("room temperature") == 25.0
    assert extract_temp("800-900 °C") == 850.0
    assert np.isnan(extract_temp("20 °C superheat"))
    assert extract_temp("515°C") == 515.0

    ht_all = pd.DataFrame(
        [ht_features(x) for x in raw["process_structured_summary"].apply(parse_json)],
        index=raw.index,
    )
    for col, (lo, hi) in VALID.items():
        if col in ht_all:
            ht_all.loc[(ht_all[col] < lo) | (ht_all[col] > hi), col] = np.nan

    clean = clean_rows(raw)
    ht = clean.copy()
    for col in HT + TIMES:
        ht[col] = ht_all[col].reindex(clean.index).values if col in ht_all else np.nan

    clean.to_csv(DATA / "steelprobench_clean.csv", index=False)
    out_cols = (["doi", "material_name", "steel_family", "classification", "confidence_score"]
                + ELEMS + ["CE_IIW", "total_alloy"] + HT + TIMES
                + ["yield_strength", "tensile_strength", "elongation"])
    ht[out_cols].to_csv(DATA / "steelprobench_ht.csv", index=False)

    print(f"Cleaned copy: {clean.shape}")
    print(f"HT copy:      {(ht[out_cols]).shape}")
    for col in ["doi", "material_name", "yield_strength", "steel_family"]:
        assert (clean[col].astype(str).values == ht[col].astype(str).values).all(), col
    assert len(clean) == len(ht) == 12308, "Source dataset changed — update notebooks' assertions"
    assert (ht["Fe"] == 0).mean() > 0.4
    print("Row alignment and sanity checks passed.")


if __name__ == "__main__":
    build()
