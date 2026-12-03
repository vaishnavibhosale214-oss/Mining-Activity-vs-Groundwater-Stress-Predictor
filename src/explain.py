# src/explain.py
# Explains which inputs drive the model's predictions (SYNTHETIC data).
# NOTE: This is NOT real CGWB data. For learning purposes only.

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")   # draw to a file, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from features import load_data, time_split, fill_missing_rainfall, encode_features

SEED = 42

# Project folder = one level above the "src" folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"


def load_model():
    """Load the saved model bundle. Stops with a clear message if missing."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}. Run src/train.py first.")
    return joblib.load(MODEL_PATH)


def prepare_test_data():
    """Rebuild the same train/test tables used in training."""
    df = load_data()
    train_df, test_df = time_split(df)
    train_df, test_df = fill_missing_rainfall(train_df, test_df)
    return encode_features(train_df, test_df)


def compute_importance(model, X_test, y_test):
    """Group permutation importance: shuffle related columns together."""
    groups = {
        "season": [c for c in X_test.columns if c.startswith("season_")],
        "location (district, geology, mining type)": [
            c for c in X_test.columns
            if c.startswith(("district_", "geology_", "mining_type_"))
        ],
    }
    grouped = {c for cols in groups.values() for c in cols}
    for column in X_test.columns:
        if column not in grouped:
            groups[column] = [column]

    rng = np.random.default_rng(SEED)
    base_r2 = r2_score(y_test, model.predict(X_test))
    rows = []
    for name, cols in groups.items():
        drops = []
        for _ in range(20):
            shuffled = X_test.copy()
            order = rng.permutation(len(shuffled))
            shuffled[cols] = shuffled[cols].to_numpy()[order]   # same row order for the whole group
            drops.append(base_r2 - r2_score(y_test, model.predict(shuffled)))
        rows.append({"feature": name, "importance": float(np.mean(drops))})
    table = pd.DataFrame(rows)
    return table.sort_values("importance", ascending=False).reset_index(drop=True)


def save_importance_chart(importance, path):
    """Save a horizontal bar chart of the top drivers."""
    top = importance.head(8).iloc[::-1]   # reverse so the biggest bar is on top
    plt.figure(figsize=(9, 4.5))
    plt.barh(top["feature"], top["importance"], color="#3b7dd8")
    plt.xlabel("Drop in R2 when shuffled (bigger = more important)")
    plt.title("Top drivers of depth decline (SYNTHETIC data)")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


if __name__ == "__main__":
    bundle = load_model()
    X_train, X_test, y_train, y_test = prepare_test_data()
    importance = compute_importance(bundle["model"], X_test, y_test)

    print("Top 10 drivers (drop in R2 when shuffled):")
    print(importance.head(10).round(4).to_string(index=False))

    chart_path = PROJECT_ROOT / "docs" / "feature_importance.png"
    save_importance_chart(importance, chart_path)
    print("Chart saved to:", chart_path)