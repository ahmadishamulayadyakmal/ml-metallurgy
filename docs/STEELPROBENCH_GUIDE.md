# SteelProBench — Scale-Up Guide

## Source (verified 25 Nov 2026)
- Paper: *A large scale benchmark resource for data driven steel materials design*, Research Square preprint, posted 6 July 2026, DOI: 10.21203/rs.3.rs-9983833/v1, CC BY 4.0.
- Data: https://github.com/Chengyiao0730/steelprobench — `dataset.zip` (4.3 MB) contains `dataset.csv` (14,825 rows × 48 columns, 23.5 MB) and `dataset.jsonl`. Prompt templates / validation scripts are also in that repo (`code.zip`, `fusion.zip`, `models.zip`).
- Archival copy: Liaoning Provincial Database Center (see the paper's Data Availability section).

## What is in dataset.csv
- 14,825 DOI-traceable records from 18,019 metallurgical articles; 12 steel families.
- Targets: `yield_strength` (12,339 present, MPa), `tensile_strength` (12,710 present, MPa), `elongation` (11,584 present, %).
- Composition: element columns in wt%. Missing values are common: Fe missing in 6,986 rows, C in 1,793, Mn in 2,437, Si in 3,578. A blank means "not reported in the source paper", not necessarily zero — Notebook 04 fills trace elements with 0 and does not impute Fe.
- `classification`: e.g. Carbon & Low-alloy Steels/Low-alloy steel (3,203), Stainless Steels/Austenitic (1,619), AHSS/Medium-Mn (1,001), AHSS/DP (712), AHSS/TWIP (594).
- `process_description` (free text, median ~350 chars) and `process_structured_summary` (JSON with operation / temperature / time). Notebook 04 uses keyword flags only; extracting temperatures from the JSON is the highest-value next step.
- `confidence_score`: LLM fusion confidence, mean 0.51, range 0.33–1.0.

## Cleaned copy in this project
- `01_Data/steelprobench_clean.csv` — 12,308 rows × 32 columns. Cleaning: yield_strength present and 100–2500 MPa; missing alloy elements filled with 0; CE_IIW, total_alloy, 5 process flags (quench / temper / anneal / rolling / austenit), steel_family, plus doi / material_name / classification / confidence_score and all three targets.
- Notebook 04 can either download the original from GitHub (Option A, reproducible) or load this cleaned copy (Option B, fast).

## Verified results (local run, 25 Nov 2026, same pipeline as Notebook 04)
Random 80/20 split, 12,308 clean rows, 24 features:
- Random Forest: R²=0.750, RMSE=205.0 MPa, MAE=124.1 MPa
- HistGradientBoosting: R²=0.682, RMSE=231.1 MPa, MAE=163.2 MPa
- Ridge (linear): R²=0.127, RMSE=382.8 MPa

Learning curve (HistGradientBoosting, same test set):
- n=312: R²=0.318, RMSE=338.4 MPa
- n=1,000: R²=0.451, RMSE=303.6 MPa
- n=3,000: R²=0.580, RMSE=265.5 MPa
- n=8,000: R²=0.670, RMSE=235.3 MPa

Interpretation: scale helps steadily, but absolute error is larger than on the small curated MatBench set because SteelProBench is heterogeneous, LLM-extracted, and has text-only processing data. Report these numbers with that context — do not compare R² across different test sets as if they were the same task.

## How to cite
SteelProBench authors (2026), Research Square, DOI 10.21203/rs.3.rs-9983833/v1. Dataset: https://github.com/Chengyiao0730/steelprobench


## Notebook 05 — Real Heat-Treatment Temperatures (25 Nov 2026)
- Extraction: strict parser over `process_structured_summary` JSON (see Notebook 05 Section 2 for the trap table). `room temperature` → 25 °C; `±` → value before it; ranges → mean; rejects `/min`, `/s`, `Fig.`, `rate`, `superheat`; requires a `°` symbol. Quenching temperature is NOT extracted (ambiguous: austenitizing temperature before the quench vs quench-medium temperature).
- Validation ranges: austenitize 700–1350 °C, temper 100–900 °C, anneal 400–1300 °C, solution 800–1300 °C, aging 100–900 °C, homogenize 800–1400 °C. Out-of-range values (16–73 per feature) set to NaN.
- Coverage on the cleaned yield subset (n=12,308): anneal_temp 2,346 (19.1%, median 780 °C), aust_temp 1,525 (12.4%, median 910 °C), temper_temp 1,416 (11.5%, median 500 °C), homog_temp 1,157 (9.4%, median 1,200 °C), solution_temp 940 (7.6%, median 1,040 °C), aging_temp 720 (5.8%, median 500 °C). Any HT temperature: 5,659 rows (46.0%).
- Prepared file: `01_Data/steelprobench_ht.csv` (12,308 rows × 37 cols).
- Verified results, same 80/20 split as Notebook 04: Random Forest R² 0.750 → 0.778, RMSE 205 → 193 MPa, MAE 124 → 114 MPa; HistGradientBoosting R² 0.682 → 0.705, RMSE 231 → 223 MPa. Adding holding times: no gain (RF 0.777, HistGB 0.697). Tempered-only subset (n=1,416): RF baseline R²=0.762 RMSE=205 → +HT R²=0.753 RMSE=209 (no gain). Permutation importance (HistGB): temper_temp 5th (0.059), aging_temp 8th, anneal_temp 10th, after C (0.199), CE_IIW (0.135), Cr (0.073).
