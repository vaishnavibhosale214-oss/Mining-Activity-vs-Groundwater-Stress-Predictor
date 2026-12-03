# Progress log (SYNTHETIC data project)

Phase 0 - Setup & Tools Check (completed)
- Python 3.12.9 verified; installed Git 2.56.1 with winget; fixed terminal PATH.

Phase 1 - GitHub repo + local clone (completed)
- Set Git name/email, cloned repo, added README, first push to GitHub.

Phase 2 - Virtual environment + requirements (completed)
- Created venv, upgraded pip, installed pinned libraries, added .gitignore.

Phase 3 - Project folder structure (completed)
- Created src, app, docs, models, notebooks, tests, data/raw, data/processed with .gitkeep files.

Phase 4 - Synthetic data design (completed)
- Row = block x year x season (~1,680 rows); target = depth_decline_m; seed 42.

Phase 5 - Write generate_data.py (completed)
- 1,680 rows, 14 columns, 25 missing rainfall_mm; target mean 0.51 m.

Phase 6 - EDA (completed)
- 5 charts; season is the strongest driver, rainfall negative, mining weak.

Phase 7 - Feature engineering + split (completed)
- Time split train 2010-2020 / test 2021-2023; 32 features; no leakage.

Phase 8 - Train models (completed)
- Linear Regression best: R2 0.956, MAE 0.125 m, RMSE 0.156 m.

Phase 9 - Model explanation (completed)
- Grouped permutation importance: season 1.79, location 0.09, rainfall deviation 0.07.

Phase 10 - Streamlit app, local (completed)
- Sidebar inputs, prediction + risk label, 3 tabs, synthetic-data warning.

Phase 11 - Deploy to Streamlit Community Cloud (completed)
- App deployed with Python 3.12; prediction, performance and about tabs verified on the public link.