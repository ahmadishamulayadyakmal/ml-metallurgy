# Data

## Full data (not in git)

The full CSVs are ~3.3 MB each and are intentionally **not** tracked in git
(see `.gitignore`). Download them and place them in this folder as:

- `data/steelprobench_clean.csv` — 12,308 rows, composition + `proc_*` flags
- `data/steelprobench_ht.csv` — 12,308 rows, composition + heat-treatment temperatures

Source: **SteelProBench (2026)**, 14,825 DOI-traceable steel records.
Research Square preprint, DOI: 10.21203/rs.3.rs-9983833/v1
https://www.researchsquare.com/article/rs-9983833/v1

Original repository: https://github.com/Chengyiao0730/steelprobench
(`dataset.zip` → `dataset.csv`, 14,825 rows × 48 cols)

MatBench Steels (312 rows, Notebooks 01–03) is loaded directly in code, so this
repo does not store the file. The sibling repos pin the upstream MatBench file
`matbench_steels.json.gz` (8,836 bytes) at SHA-256
`473bc4957b2ea5e6465aef84bc29bb48ac34db27d69ea4ec5f508745c6fae252`
(`reproducible-steel-models/data/SOURCES.md`). This repo has not checked that
matminer's cached copy has that hash, so the pin is a reference, not a proof:
```python
from matminer.datasets import load_dataset
df = load_dataset('matbench_steels')
```

## Sample in this repo

`steelprobench_sample.csv` — 500 rows sampled (seed 42) from
`steelprobench_clean.csv`. Use it for smoke tests and for running the
notebooks without downloading the full data. Results on the sample are
**not** comparable to the full-data results in the README.

## Notes

- `Fe == 0` means *not reported*, not 0% Fe (missing in ~47% of rows).
  See `has_Fe` in Notebook 02 / `src/features.py`.
- `confidence_score` (mean ≈ 0.51) is the LLM-extraction confidence from
  SteelProBench — Notebook 07 tested filtering on it (confidence_score ≥ 0.5)
  and it did not help honest validation (see Notebook 07).
