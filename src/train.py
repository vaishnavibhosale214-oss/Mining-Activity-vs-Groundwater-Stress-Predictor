# src/train.py
# Trains regression models on the SYNTHETIC mining vs groundwater dataset.
# NOTE: This is NOT real CGWB data. For learning purposes only.

from pathlib import Path

import joblib
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import load_data, time_split, fill_missing_rainfall, encode_features

SEED = 42

# Project folder = one level above the "src" folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"


def prepare_data():
    """Run the feature steps from features.py and return train/test tables."""
    df = load_data()
    train_df, test_df = time_split(df)
    train_df, test_df = fill_missing_rainfall(train_df, test_df)
    return encode_features(train_df, test_df)


def get_models():
    """The models we compare. Baseline always predicts the training average."""
    return {
        "Baseline (average)": DummyRegressor(strategy="mean"),
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=SEED),
        "Gradient Boosting": GradientBoostingRegressor(random_state=SEED),
    }


def score_model(model, X_test, y_test):
    """Return MAE, RMSE and R2 on the test years."""
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    return mae, rmse, r2


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = prepare_data()

    results = {}
    print(f"{'Model':<22}{'MAE (m)':>10}{'RMSE (m)':>10}{'R2':>8}")
    for name, model in get_models().items():
        model.fit(X_train, y_train)
        mae, rmse, r2 = score_model(model, X_test, y_test)
        results[name] = {"model": model, "mae": mae, "rmse": rmse, "r2": r2}
        print(f"{name:<22}{mae:>10.3f}{rmse:>10.3f}{r2:>8.3f}")

    # Pick the best real model (skip the baseline) by highest R2
    candidates = {k: v for k, v in results.items() if not k.startswith("Baseline")}
    best_name = max(candidates, key=lambda k: candidates[k]["r2"])
    best = candidates[best_name]

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best["model"],
            "model_name": best_name,
            "feature_columns": list(X_train.columns),
            "metrics": {"MAE": best["mae"], "RMSE": best["rmse"], "R2": best["r2"]},
        },
        MODEL_PATH,
    )
    print()
    print("Best model:", best_name)
    print("Saved to:", MODEL_PATH)