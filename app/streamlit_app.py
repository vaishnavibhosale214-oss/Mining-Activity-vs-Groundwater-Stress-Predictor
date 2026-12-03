# app/streamlit_app.py
# Streamlit app: Mining Activity vs Groundwater Stress Predictor.
# NOTE: SYNTHETIC data, NOT real CGWB data. For learning purposes only.

import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

# Let the app import the helper functions from the src folder
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from features import time_split, fill_missing_rainfall, encode_features  # noqa: E402

# Project folder = one level above the "app" folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "model.joblib"
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "mining_gw.csv"

st.set_page_config(page_title="Mining vs Groundwater", page_icon="💧", layout="wide")


@st.cache_resource
def load_model():
    """Load the saved model bundle once."""
    if not MODEL_PATH.exists():
        st.error(f"Model file not found: {MODEL_PATH}")
        st.stop()
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    """Load the synthetic dataset once."""
    if not DATA_PATH.exists():
        st.error(f"Data file not found: {DATA_PATH}")
        st.stop()
    return pd.read_csv(DATA_PATH)


def build_feature_row(feature_columns, values):
    """Make a one-row table with exactly the columns the model was trained on."""
    row = {col: 0 for col in feature_columns}
    for name, value in values.items():
        if name in row:
            row[name] = value
    return pd.DataFrame([row], columns=feature_columns)


def risk_label(decline):
    """Simple risk label from the predicted decline (metres)."""
    if decline < 0.3:
        return "Low", "success"
    if decline < 0.8:
        return "Moderate", "info"
    if decline < 1.3:
        return "High", "warning"
    return "Critical", "error"


@st.cache_data
def get_test_results():
    """Predict the test years (2021-2023) with the saved model."""
    raw = pd.read_csv(DATA_PATH)
    train_df, test_df = time_split(raw)
    train_df, test_df = fill_missing_rainfall(train_df, test_df)
    _, X_test, _, y_test = encode_features(train_df, test_df)
    saved = load_model()
    predictions = saved["model"].predict(X_test[saved["feature_columns"]])
    return pd.DataFrame({"Actual": y_test.to_numpy(), "Predicted": predictions})


bundle = load_model()
data = load_data()

st.title("💧 Mining Activity vs Groundwater Stress Predictor")
st.warning("**Synthetic data – for learning purposes.** This app does NOT use real CGWB data.")

# ---------- Sidebar inputs ----------
st.sidebar.header("Inputs")

districts = sorted(data["district"].unique())
district = st.sidebar.selectbox("District", districts)

# Fixed properties of the chosen district (looked up from the data)
district_rows = data[data["district"] == district]
state = district_rows["state"].iloc[0]
geology = district_rows["geology"].iloc[0]
mining_type = district_rows["mining_type"].iloc[0]
normal_rain = float(district_rows["rainfall_mm"].median())

block = st.sidebar.selectbox("Block", ["B1", "B2", "B3", "B4"])
year = st.sidebar.slider("Year", 2010, 2030, 2023)
season = st.sidebar.selectbox("Season", ["Pre-monsoon", "Post-monsoon"])
mining_area = st.sidebar.slider("Mining area (ha)", 10.0, 800.0, 200.0, step=5.0)
rainfall = st.sidebar.slider("Annual rainfall (mm)", 300.0, 2500.0, float(round(normal_rain)), step=10.0)
depth_prev = st.sidebar.slider("Previous groundwater depth (m)", 1.0, 60.0, 15.0, step=0.5)

st.sidebar.caption(f"{district}, {state} | Geology: {geology} | Mining: {mining_type}")
st.sidebar.caption(f"Typical rainfall here: about {normal_rain:.0f} mm")

# Rainfall deviation from this district's typical (median) rainfall
rain_deviation = (rainfall - normal_rain) / normal_rain * 100

# ---------- Prediction ----------
values = {
    "year": year,
    "mining_area_ha": mining_area,
    "mining_area_ha_lag1": mining_area,   # app assumes last year's area equals this year's
    "rainfall_mm": rainfall,
    "rainfall_deviation_pct": rain_deviation,
    "groundwater_depth_prev_m": depth_prev,
    "is_rainfall_missing": 0,
    f"season_{season}": 1,
    f"geology_{geology}": 1,
    f"mining_type_{mining_type}": 1,
    f"district_{district}": 1,
}
X_new = build_feature_row(bundle["feature_columns"], values)
predicted_decline = float(bundle["model"].predict(X_new)[0])
label, level = risk_label(predicted_decline)

# ---------- Tabs ----------
tab_predict, tab_perf, tab_about = st.tabs(["Prediction", "Model performance", "About data"])

with tab_predict:
    st.subheader("Prediction")
    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted depth decline", f"{predicted_decline:+.2f} m")
    col2.metric("Predicted depth now", f"{depth_prev + predicted_decline:.2f} m")
    col3.metric("Risk label", label)
    getattr(st, level)(
        f"{label} risk. Positive decline = water table falling; negative = recovering. "
        "(Synthetic model, not for real decisions.)"
    )

    st.subheader(f"Historical trend in {district} (synthetic)")
    trend = (
        district_rows.groupby(["year", "season"], as_index=False)["depth_decline_m"].mean()
    )
    fig_trend = px.line(
        trend, x="year", y="depth_decline_m", color="season", markers=True,
        labels={"depth_decline_m": "Average depth decline (m)", "year": "Year"},
    )
    st.plotly_chart(fig_trend, use_container_width=True)

with tab_perf:
    st.subheader(f"Model: {bundle['model_name']} (test years 2021-2023)")
    m = bundle["metrics"]
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"{m['MAE']:.3f} m")
    c2.metric("RMSE", f"{m['RMSE']:.3f} m")
    c3.metric("R²", f"{m['R2']:.3f}")
    st.caption("Scores come from synthetic data, so they do not show how the model would do on real data.")

    results = get_test_results()
    fig_avp = px.scatter(results, x="Actual", y="Predicted", opacity=0.5,
                         labels={"Actual": "Actual decline (m)", "Predicted": "Predicted decline (m)"})
    low, high = float(results.min().min()), float(results.max().max())
    fig_avp.add_shape(type="line", x0=low, y0=low, x1=high, y1=high, line=dict(dash="dash", color="red"))
    st.plotly_chart(fig_avp, use_container_width=True)

    st.subheader("Top drivers")
    image_path = PROJECT_ROOT / "docs" / "feature_importance.png"
    if image_path.exists():
        st.image(str(image_path))
    else:
        st.warning("Feature importance chart not found. Run src/explain.py first.")

with tab_about:
    st.subheader("About the data")
    st.error(
        "**Synthetic data – for learning purposes.** Every number in this app was generated by "
        "a script (seed 42) using simple hydrogeology rules. It is NOT real CGWB or data.gov.in data."
    )
    st.write(
        "Each row is one block, in one year and one season. "
        f"The dataset has {len(data):,} rows: 15 districts x 4 blocks x 14 years (2010-2023) x 2 seasons. "
        "The target is the **depth decline**: depth now minus previous depth. "
        "Positive means the water table is falling."
    )

    dictionary = pd.DataFrame(
        [
            ("district", "District name"),
            ("state", "State of the district"),
            ("block_id", "Block within the district (B1 to B4)"),
            ("year", "Year, 2010 to 2023"),
            ("season", "Pre-monsoon or Post-monsoon"),
            ("geology", "Hard rock, Alluvial, Basalt or Sandstone"),
            ("mining_type", "Coal, Iron ore, Limestone or Mixed"),
            ("mining_area_ha", "Active mining area in the block (hectares)"),
            ("mining_area_ha_lag1", "Previous year's mining area"),
            ("rainfall_mm", "Annual rainfall (mm); about 1.5% left blank on purpose"),
            ("rainfall_deviation_pct", "% difference from the district's normal rainfall"),
            ("groundwater_depth_prev_m", "Depth to water in the previous period (m below ground)"),
            ("groundwater_depth_m", "Depth to water now (m below ground)"),
            ("depth_decline_m", "TARGET: depth now minus previous depth (m)"),
        ],
        columns=["Column", "Meaning"],
    )
    st.dataframe(dictionary, hide_index=True, use_container_width=True)

    st.subheader("Sample rows")
    sample = data.head(10).copy()
    sample["year"] = sample["year"].astype(str)   # avoids the 2,010 comma format
    st.dataframe(sample, hide_index=True, use_container_width=True)
    st.caption(
        "Note: mining ranks low as a driver because of how the synthetic formula was set, "
        "not because mining is unimportant in real life."
    )
