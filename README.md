# Mining Activity vs Groundwater Stress Predictor

Predicts the **annual groundwater depth decline (metres)** of a block from mining area, rainfall, district characteristics, season and year.

> ⚠️ **Synthetic data – for learning purposes.** This project does NOT use real CGWB or data.gov.in data. All numbers come from a script (`src/generate_data.py`, seed 42) that follows simple hydrogeology rules.

## 🔗 Live app
https://mining-activity-vs-groundwater-stress-predictor-y5mthiksps85qj.streamlit.app/

(Free Streamlit apps sleep when idle. If you see a sleep screen, click the wake-up button and wait a few seconds.)
## Screenshots
![Prediction tab](docs/screenshots/prediction.png)
![Model performance tab](docs/screenshots/performance.png)
![About data tab](docs/screenshots/about.png)
## What the app does
- Sidebar inputs: district, block, year, season, mining area, rainfall, previous groundwater depth
- Output: predicted depth decline (m), predicted depth now, and a risk label (Low / Moderate / High / Critical)
- Charts: district trend, actual vs predicted, top drivers
- Tabs: Prediction, Model performance, About data

## Results (test years 2021-2023)
| Model | MAE (m) | RMSE (m) | R² |
|---|---|---|---|
| Baseline (average) | 0.704 | 0.748 | -0.006 |
| Linear Regression (best) | 0.125 | 0.156 | 0.956 |
| Gradient Boosting | 0.131 | 0.164 | 0.951 |
| Random Forest | 0.136 | 0.171 | 0.947 |

Time-aware split: train 2010-2020, test 2021-2023. High scores are expected because the synthetic data follows a clean formula, so they do not show real-world accuracy.

## Key findings
- Season is by far the strongest driver, then location and rainfall deviation.
- Mining ranks low because of how the synthetic formula was set, not because mining is unimportant in real life.

## Run it locally (Windows, PowerShell)
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src\generate_data.py
python src\train.py
streamlit run app\streamlit_app.py
```

## Project structure