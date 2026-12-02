# src/generate_data.py
# Generates a SYNTHETIC dataset: Mining Activity vs Groundwater Stress.
# NOTE: This is NOT real CGWB data. For learning purposes only.

from pathlib import Path

import numpy as np
import pandas as pd

# Fixed seed so results are the same every run
SEED = 42
rng = np.random.default_rng(SEED)

# Project folder = one level above the "src" folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "mining_gw.csv"

# Fixed (invented) properties of each district.
# normal_rain_mm = normal yearly rainfall, base_depth_m = starting depth to water,
# mining_start_ha = typical block mining area in 2010, mining_growth = yearly growth rate
DISTRICTS = [
    {"district": "Chandrapur", "state": "Maharashtra", "geology": "Basalt", "mining_type": "Coal", "normal_rain_mm": 1250, "base_depth_m": 9, "mining_start_ha": 120, "mining_growth": 0.08},
    {"district": "Nagpur", "state": "Maharashtra", "geology": "Basalt", "mining_type": "Mixed", "normal_rain_mm": 1100, "base_depth_m": 11, "mining_start_ha": 60, "mining_growth": 0.05},
    {"district": "Dhanbad", "state": "Jharkhand", "geology": "Hard rock", "mining_type": "Coal", "normal_rain_mm": 1300, "base_depth_m": 12, "mining_start_ha": 150, "mining_growth": 0.07},
    {"district": "West Singhbhum", "state": "Jharkhand", "geology": "Hard rock", "mining_type": "Iron ore", "normal_rain_mm": 1350, "base_depth_m": 10, "mining_start_ha": 100, "mining_growth": 0.09},
    {"district": "Keonjhar", "state": "Odisha", "geology": "Hard rock", "mining_type": "Iron ore", "normal_rain_mm": 1500, "base_depth_m": 8, "mining_start_ha": 140, "mining_growth": 0.10},
    {"district": "Sundargarh", "state": "Odisha", "geology": "Sandstone", "mining_type": "Coal", "normal_rain_mm": 1450, "base_depth_m": 9, "mining_start_ha": 110, "mining_growth": 0.06},
    {"district": "Korba", "state": "Chhattisgarh", "geology": "Sandstone", "mining_type": "Coal", "normal_rain_mm": 1300, "base_depth_m": 10, "mining_start_ha": 180, "mining_growth": 0.07},
    {"district": "Dantewada", "state": "Chhattisgarh", "geology": "Hard rock", "mining_type": "Iron ore", "normal_rain_mm": 1500, "base_depth_m": 7, "mining_start_ha": 70, "mining_growth": 0.08},
    {"district": "Ballari", "state": "Karnataka", "geology": "Hard rock", "mining_type": "Iron ore", "normal_rain_mm": 650, "base_depth_m": 18, "mining_start_ha": 160, "mining_growth": 0.06},
    {"district": "Udaipur", "state": "Rajasthan", "geology": "Hard rock", "mining_type": "Limestone", "normal_rain_mm": 620, "base_depth_m": 22, "mining_start_ha": 80, "mining_growth": 0.05},
    {"district": "Bhilwara", "state": "Rajasthan", "geology": "Hard rock", "mining_type": "Mixed", "normal_rain_mm": 600, "base_depth_m": 24, "mining_start_ha": 90, "mining_growth": 0.04},
    {"district": "Khammam", "state": "Telangana", "geology": "Alluvial", "mining_type": "Coal", "normal_rain_mm": 1000, "base_depth_m": 6, "mining_start_ha": 70, "mining_growth": 0.06},
    {"district": "Katni", "state": "Madhya Pradesh", "geology": "Sandstone", "mining_type": "Limestone", "normal_rain_mm": 1150, "base_depth_m": 13, "mining_start_ha": 50, "mining_growth": 0.05},
    {"district": "Singrauli", "state": "Madhya Pradesh", "geology": "Sandstone", "mining_type": "Coal", "normal_rain_mm": 1100, "base_depth_m": 14, "mining_start_ha": 200, "mining_growth": 0.07},
    {"district": "North Goa", "state": "Goa", "geology": "Alluvial", "mining_type": "Iron ore", "normal_rain_mm": 1600, "base_depth_m": 5, "mining_start_ha": 40, "mining_growth": 0.03},
]

BLOCKS = ["B1", "B2", "B3", "B4"]
YEARS = list(range(2010, 2024))
SEASONS = ["Pre-monsoon", "Post-monsoon"]

# Drought years that hit many districts at once
DROUGHT_YEARS = [2014, 2015, 2018]


def make_rainfall_table():
    """One rainfall value per district per year (shared by all blocks)."""
    rows = []
    for d in DISTRICTS:
        for year in YEARS:
            if year in DROUGHT_YEARS and rng.random() < 0.7:
                factor = rng.uniform(0.60, 0.85)   # drought: 15-40% below normal
            else:
                factor = rng.normal(1.0, 0.12)     # normal monsoon variability
            factor = max(factor, 0.45)             # keep rainfall realistic
            rainfall = d["normal_rain_mm"] * factor
            deviation = (rainfall - d["normal_rain_mm"]) / d["normal_rain_mm"] * 100
            rows.append({
                "district": d["district"],
                "year": year,
                "rainfall_mm": round(rainfall, 1),
                "rainfall_deviation_pct": round(deviation, 1),
            })
    return pd.DataFrame(rows)


def make_mining_table():
    """Mining area per block per year: steady growth plus occasional new leases."""
    rows = []
    for d in DISTRICTS:
        for block in BLOCKS:
            area = d["mining_start_ha"] * rng.uniform(0.6, 1.4)  # block-specific start
            previous_area = area
            for year in YEARS:
                if year != YEARS[0]:
                    previous_area = area
                    area = area * (1 + d["mining_growth"])
                    if rng.random() < 0.12:                      # new lease
                        area += rng.uniform(10, 60)
                rows.append({
                    "district": d["district"],
                    "block_id": block,
                    "year": year,
                    "mining_area_ha": round(area, 1),
                    "mining_area_ha_lag1": round(previous_area, 1),
                })
    return pd.DataFrame(rows)


# Geology factor: hard rock recharges slowly (bigger decline), alluvial faster
GEOLOGY_FACTOR = {"Hard rock": 0.30, "Basalt": 0.20, "Sandstone": 0.10, "Alluvial": 0.00}

# Season effect: pre-monsoon declines more, post-monsoon recovers
SEASON_EFFECT = {"Pre-monsoon": 0.60, "Post-monsoon": -0.80}
A_MINING = 0.05     # per log(1 + mining area)
B_DEFICIT = 0.015   # per % of rainfall deficit
C_SURPLUS = 0.010   # per % of rainfall surplus
D_DEPTH = 0.04      # per (previous depth / 10)
NOISE_SD = 0.15     # random noise (std deviation)


def build_dataset():
    """Combine all pieces into the final table, one row per block-year-season."""
    rain_df = make_rainfall_table()
    mining_df = make_mining_table()
    rain_lookup = rain_df.set_index(["district", "year"])
    district_info = {d["district"]: d for d in DISTRICTS}

    rows = []
    for mining_row in mining_df.itertuples(index=False):
        info = district_info[mining_row.district]
        rain = rain_lookup.loc[(mining_row.district, mining_row.year)]
        deviation = rain["rainfall_deviation_pct"]

        # Starting depth for the very first row of each block
        if mining_row.year == YEARS[0]:
            depth_now = info["base_depth_m"] + rng.normal(0, 1.0)

        for season in SEASONS:
            depth_prev = depth_now
            decline = (
                A_MINING * np.log(1 + mining_row.mining_area_ha)
                + B_DEFICIT * max(0, -deviation)
                - C_SURPLUS * max(0, deviation)
                + GEOLOGY_FACTOR[info["geology"]]
                + D_DEPTH * (depth_prev / 10)
                + SEASON_EFFECT[season]
                + rng.normal(0, NOISE_SD)
            )
            depth_now = float(np.clip(depth_prev + decline, 1, 80))
            decline = depth_now - depth_prev   # keep target consistent after clipping

            rows.append({
                "district": mining_row.district,
                "state": info["state"],
                "block_id": mining_row.block_id,
                "year": mining_row.year,
                "season": season,
                "geology": info["geology"],
                "mining_type": info["mining_type"],
                "mining_area_ha": mining_row.mining_area_ha,
                "mining_area_ha_lag1": mining_row.mining_area_ha_lag1,
                "rainfall_mm": rain["rainfall_mm"],
                "rainfall_deviation_pct": deviation,
                "groundwater_depth_prev_m": round(depth_prev, 2),
                "groundwater_depth_m": round(depth_now, 2),
                "depth_decline_m": round(decline, 2),
            })

    df = pd.DataFrame(rows)

    # Blank out ~1.5% of rainfall_mm to practise cleaning later
    missing_index = rng.choice(df.index, size=int(len(df) * 0.015), replace=False)
    df.loc[missing_index, "rainfall_mm"] = np.nan
    return df


if __name__ == "__main__":
    df = build_dataset()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print("Saved:", OUTPUT_PATH)
    print("Shape:", df.shape)
    print()
    print(df.head(4).to_string())
    print()
    print("Missing values per column:")
    print(df.isna().sum())
    print()
    print("Target summary (depth_decline_m):")
    print(df["depth_decline_m"].describe().round(2))
    print()
    print("Depth range:", df["groundwater_depth_m"].min(), "to", df["groundwater_depth_m"].max())
   