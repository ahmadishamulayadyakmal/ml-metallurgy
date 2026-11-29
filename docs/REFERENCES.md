# References — Open-Source Datasets & Recent Journals

## A. Open-Source Datasets
1. **MatBench Steels** — 312 steels, composition → yield strength. Via matminer: `load_dataset('matbench_steels')`. Materials Project benchmark. https://hackingmaterials.lbl.gov/matminer/dataset_summary.html
2. **SteelProBench (2026)** — 14,825 DOI-traceable steel records (composition + processing + mechanical properties). Research Square preprint, DOI: 10.21203/rs.3.rs-9983833/v1. https://www.researchsquare.com/article/rs-9983833/v1
3. **A deep learning dataset for metal multiaxial fatigue life prediction** — 1,167 points, 40 materials. Scientific Data (Nature) 2024. https://www.nature.com/articles/s41597-024-03862-4
4. **Materials Project / Matminer** — 45 datasets, matminer toolkit. https://docs.materialsproject.org
5. **TCM Cold Rolling Predictive Maintenance (2024, Zenodo)** — Synthetic steel cold-rolling datasets, 51 features. https://www.indatlas.com/datasets/tcm-cold-rolling-pdm-benchmark/

## B. Recent & Relevant Journals (2024–2026)
1. Tiwari, Dash, Heo, Park & Reddy (2026). Machine Learning-Driven Prediction of Microstructural Evolution and Mechanical Properties in Heat-Treated Steels. *Crystals* 2026, 1, 61. — Gradient Boosting R²=0.955 for hardness, tempering temperature 38.4% importance.
2. Devraju et al. An Integrated NLP-ML Framework for Property Prediction and Design of Steels. *Advanced Science* (Wiley). DOI: 10.1002/advs.202521457 — 3,234 steels open-access dataset, SteelsGPT.
3. Deep learning-driven innovation in metallic materials: A comprehensive review on microstructure analysis, property prediction, and inverse design. *ScienceDirect* 2026. — Review of the PSPP framework.
4. Critical Review of Recent Advances in AI-Enhanced SEM and EDS Techniques for Metallic Microstructure Characterization. *Applied Sciences* 2026, 16, 975. DOI: 10.3390/app16020975 — Review 2010–2025.
5. Machine Learning-Driven Prediction of Steel Crack Arrest Toughness (2026, via literature mining, 473 points, 18 features). Composite neural network, 11.8% error. https://bioengineer.org/machine-learning-model-predicts-steel-crack-arrest-toughness-from-historical-literature/
6. Overview: Machine Learning for Segmentation and Classification of Complex Steel Microstructures. *Metals* (MDPI) 2024, 14, 553. https://www.mdpi.com/2075-4701/14/5/553
7. Ward et al. (2018). Matminer: An open source toolkit for materials data mining. *Computational Materials Science* 152, 60–69. DOI: 10.1016/j.commatsci.2018.05.018

## C. Tools
- matminer, pymatgen, scikit-learn, Materials Project API (mp-api), OQMD, Alexandria (OPTIMADE; no API key needed for OQMD/Alexandria).
