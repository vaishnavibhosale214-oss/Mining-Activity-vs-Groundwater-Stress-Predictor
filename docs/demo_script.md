# 5-minute demo script (SYNTHETIC data project)

Open the live app 5 minutes before the talk, so it is awake:
https://mining-activity-vs-groundwater-stress-predictor-y5mthiksps85qj.streamlit.app/

## 1. Problem (45 sec)
- Mining pumps water out of pits (dewatering), and low rainfall reduces recharge.
- Both can push the groundwater table down.
- Question: can we predict how much the water table falls in a block, in metres?

## 2. Data (45 sec)
- The data is SYNTHETIC, made by a script with seed 42. It is NOT real CGWB data.
- 1,680 rows: 15 districts x 4 blocks x 14 years (2010-2023) x 2 seasons.
- Decline = mining effect + rainfall deficit - rainfall surplus + geology + depth + season + noise.

## 3. Model (60 sec)
- Compared 3 regressors plus a baseline. Train 2010-2020, test 2021-2023.
- Best: Linear Regression, R2 0.956, MAE 0.125 m. Baseline R2 is about 0.
- High scores are expected, because the data follows a clean formula.
- Top drivers: season, then location, then rainfall deviation. Mining ranks low because of how we set the formula.

## 4. Live demo (90 sec)
1. Prediction tab: Ballari, Pre-monsoon, 200 ha, 602 mm. Shows +1.41 m, Critical.
2. Switch Season to Post-monsoon. Shows about -0.02 m, Low.
3. Change the district (for example Korba) and show the trend chart changing.
4. Model performance tab: MAE, RMSE, R2 and the actual vs predicted plot.
5. About data tab: point to the red synthetic-data disclaimer.

## 5. Limitations and next step (30 sec)
- Synthetic data only, so the scores do not show real-world accuracy.
- Risk labels use simple invented cut-offs.
- Next step: retrain on real CGWB groundwater data.

## If something goes wrong
- Sleep screen: click the wake-up button and wait a few seconds.
- App down: show the screenshots in docs/screenshots.