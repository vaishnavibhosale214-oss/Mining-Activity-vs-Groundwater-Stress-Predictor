# src/features.py
# Feature engineering for the SYNTHETIC mining vs groundwater dataset.
# NOTE: This is NOT real CGWB data. For learning purposes only.

from pathlib import Path

import pandas as pd

# Project folder = one level above the "src" folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "mining_gw.csv"

TARGET = "depth_decline_m"
TRAIN_END_YEAR = 2020   # train: 2010-2020, test: 2021-2023
CATEGORY_COLUMNS = ["season", "geology", "mining_type", "district"]
DROP_COLUMNS = ["state", "block_id", "groundwater_depth_m"]


def load_data():
    """Read the raw CSV. Stops with a clear message if the file is missing."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_PATH}. Run src/generate_data.py first.")
    return pd.read_csv(DATA_PATH)


def time_split(df):
    """Split by year: train = up to 2020, test = 2021 onwards."""
    train_df = df[df["year"] <= TRAIN_END_YEAR].copy()
    test_df = df[df["year"] > TRAIN_END_YEAR].copy()
    return train_df, test_df


def fill_missing_rainfall(train_df, test_df):
    """Fill blank rainfall_mm with the district median (computed from TRAIN only)."""
    district_median = train_df.groupby("district")["rainfall_mm"].median()
    overall_median = train_df["rainfall_mm"].median()   # backup if a district is all blank

    filled = []
    for part in (train_df, test_df):
        part = part.copy()
        part["is_rainfall_missing"] = part["rainfall_mm"].isna().astype(int)
        fill_values = part["district"].map(district_median).fillna(overall_median)
        part["rainfall_mm"] = part["rainfall_mm"].fillna(fill_values)
        filled.append(part)
    return filled[0], filled[1]


def encode_features(train_df, test_df):
    """One-hot encode text columns; return X_train, X_test, y_train, y_test."""
    combined = pd.concat([train_df, test_df], keys=["train", "test"])
    combined = combined.drop(columns=DROP_COLUMNS)
    combined = pd.get_dummies(combined, columns=CATEGORY_COLUMNS, dtype=int)

    train_part = combined.loc["train"]
    test_part = combined.loc["test"]
    X_train = train_part.drop(columns=[TARGET])
    X_test = test_part.drop(columns=[TARGET])
    return X_train, X_test, train_part[TARGET], test_part[TARGET]


if __name__ == "__main__":
    df = load_data()
    train_df, test_df = time_split(df)
    train_df, test_df = fill_missing_rainfall(train_df, test_df)
    X_train, X_test, y_train, y_test = encode_features(train_df, test_df)
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)
    print("Same columns in train and test:", list(X_train.columns) == list(X_test.columns))
    print("Any missing values:", X_train.isna().sum().sum() + X_test.isna().sum().sum())
    print("Leakage check, groundwater_depth_m in X_train:", "groundwater_depth_m" in X_train.columns)
    print()
    print(list(X_train.columns))