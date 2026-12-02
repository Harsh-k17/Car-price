from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "car_price_model.joblib"
artifact = joblib.load(MODEL_PATH)

pipeline = artifact["pipeline"]
mae = artifact["mae"]
r2 = artifact["r2"]

st.set_page_config(page_title="Used Car Price Estimator", layout="centered")
st.title("Used Car Price Estimator")
st.caption(f"Model benchmark — MAE: ±₹{mae:.2f} Lakhs | R²: {r2:.3f}")

col1, col2 = st.columns(2)
with col1:
    brand = st.selectbox("Brand", artifact["brands"])
    fuel = st.selectbox("Fuel Type", artifact["fuels"])
    transmission = st.selectbox("Transmission", artifact["transmissions"])

with col2:
    year = st.slider("Manufacturing Year", min_value=2014, max_value=2025, value=2020)
    km_driven = st.number_input(
        "Kilometers Driven", min_value=0, max_value=300000, value=45000, step=5000
    )
    engine_cc = st.selectbox("Engine (CC)", [796, 998, 1197, 1498, 1998], index=2)

if st.button("Estimate Price", type="primary"):
    input_df = pd.DataFrame(
        [
            {
                "brand": brand,
                "fuel": fuel,
                "transmission": transmission,
                "year": year,
                "km_driven": float(km_driven),
                "engine_cc": float(engine_cc),
            }
        ]
    )

    pred_price = float(pipeline.predict(input_df)[0])
    low = max(0.5, pred_price - mae)
    high = pred_price + mae

    st.metric(label="Estimated Fair Price", value=f"₹{pred_price:.2f} Lakhs")
    st.info(f"Typical error margin (±MAE): **₹{low:.2f}L – ₹{high:.2f}L**")