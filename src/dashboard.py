"""
dashboard.py
============
Car Price Prediction using Machine Learning

Purpose:
    Streamlit interactive dashboard for dataset overview, brand/fuel analysis,
    model performance, feature importance, and real-time inference with
    prediction history and CSV exports.

Usage:
    streamlit run src/dashboard.py

Author: Data Scientist
Date  : June 2025
"""

import os
import sys
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

# Config paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR     = PROJECT_ROOT / "data"
MODELS_DIR   = PROJECT_ROOT / "models"
OUTPUTS_DIR  = PROJECT_ROOT / "outputs"

sys.path.append(str(PROJECT_ROOT))
from src.predict import predict_price, load_model_artifacts

st.set_page_color = "dark"
st.set_page_config(
    page_title="Car Price Prediction Dashboard",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title
st.title("🚗 Car Price Prediction Dashboard")
st.markdown("### Production-Grade Machine Learning Estimation Tool")
st.write("---")

# Load data helper
@st.cache_data
def get_data():
    path = DATA_DIR / "cleaned_car_data.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()

df = get_data()

# ===========================================================================
# SIDEBAR FILTERS
# ===========================================================================
st.sidebar.header("🛠️ Interactive Filters")
if not df.empty:
    brands_list = ["All"] + sorted(df["Brand"].unique().tolist())
    selected_brand = st.sidebar.selectbox("Filter by Brand", brands_list)

    fuel_list = ["All"] + sorted(df["fuel"].unique().tolist())
    selected_fuel = st.sidebar.selectbox("Filter by Fuel Type", fuel_list)

    # Filter data
    filtered_df = df.copy()
    if selected_brand != "All":
        filtered_df = filtered_df[filtered_df["Brand"] == selected_brand]
    if selected_fuel != "All":
        filtered_df = filtered_df[filtered_df["fuel"] == selected_fuel]
else:
    filtered_df = pd.DataFrame()

# ===========================================================================
# MAIN TABS
# ===========================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Dataset Overview",
    "🔮 Prediction Tool",
    "📈 Model Performance",
    "🔍 Feature Importance"
])

# ---------------------------------------------------------------------------
# TAB 1: DATASET OVERVIEW
# ---------------------------------------------------------------------------
with tab1:
    if filtered_df.empty:
        st.warning("No data matches the selected filters or dataset is missing.")
    else:
        st.subheader("Key Performance Indicators (KPIs)")
        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Records", f"{len(filtered_df):,}")
        col2.metric("Average Price (INR)", f"₹ {filtered_df['selling_price'].mean():,.0f}")
        col3.metric("Median Price (INR)", f"₹ {filtered_df['selling_price'].median():,.0f}")
        col4.metric("Avg Power (BHP)", f"{filtered_df['max_power_bhp'].mean():.1f} bhp")

        st.markdown("### Price Distribution")
        fig_dist = px.histogram(
            filtered_df, x="selling_price", nbins=50, kde=True,
            title="Selling Price Distribution Plot",
            labels={"selling_price": "Price (INR)"},
            color_discrete_sequence=["#3498DB"]
        )
        st.plotly_chart(fig_dist, use_container_width=True)

        st.markdown("### Brand Analysis")
        brand_cnt = filtered_df["Brand"].value_counts().reset_index()
        brand_cnt.columns = ["Brand", "Count"]
        fig_brand = px.bar(
            brand_cnt.head(15), x="Brand", y="Count",
            title="Top 15 Brands in Filtered Dataset",
            color="Count", color_continuous_scale="Viridis"
        )
        st.plotly_chart(fig_brand, use_container_width=True)

        st.markdown("### Sample Data")
        st.dataframe(filtered_df.head(50))

# ---------------------------------------------------------------------------
# TAB 2: PREDICTION TOOL (ENHANCED WITH HISTORY)
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("🔮 Estimate Selling Price")
    st.write("Input vehicle parameters below to get estimated fair-market selling price:")

    # Initialize Prediction History
    if "pred_history" not in st.session_state:
        st.session_state["pred_history"] = []

    # Input Form
    pred_col1, pred_col2 = st.columns(2)

    with pred_col1:
        brand_in = st.selectbox("Brand", sorted(df["Brand"].unique().tolist()) if not df.empty else ["Maruti"])
        year_in = st.number_input("Year of Manufacture", min_value=1990, max_value=datetime.now().year, value=2018)
        km_in = st.number_input("Kilometers Driven", min_value=0, max_value=1000000, value=50000, step=1000)
        fuel_in = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG", "LPG"])
        trans_in = st.selectbox("Transmission", ["Manual", "Automatic"])

    with pred_col2:
        owner_in = st.selectbox("Owner", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"])
        mileage_in = st.slider("Mileage (kmpl)", min_value=5.0, max_value=35.0, value=20.0, step=0.1)
        engine_in = st.number_input("Engine Capacity (CC)", min_value=500, max_value=6000, value=1200, step=50)
        power_in = st.number_input("Max Power (BHP)", min_value=20, max_value=600, value=80, step=1)
        seats_in = st.selectbox("Seats", [2, 4, 5, 7, 8, 10])

    if st.button("🔮 Predict Selling Price", type="primary"):
        car_dict = {
            "Brand": brand_in,
            "year": year_in,
            "km_driven": km_in,
            "fuel": fuel_in,
            "seller_type": "Individual",
            "transmission": trans_in,
            "owner": owner_in,
            "mileage_kmpl": mileage_in,
            "engine_cc": engine_in,
            "max_power_bhp": power_in,
            "seats": seats_in
        }

        try:
            res = predict_price(car_dict)
            price = res["predicted_price"]
            low = res["lower_bound"]
            high = res["upper_bound"]

            # Display prediction card
            st.success(f"### Estimated Price: ₹ {price:,.2f}")
            st.info(f"**Expected Price Range (95% CI):** ₹ {low:,.2f} to ₹ {high:,.2f}")

            # Save prediction history
            history_record = {
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Brand": brand_in,
                "Year": year_in,
                "KM_Driven": km_in,
                "Fuel": fuel_in,
                "Transmission": trans_in,
                "Predicted_Price": price
            }
            st.session_state["pred_history"].append(history_record)

        except Exception as e:
            st.error(f"Inference Error: {e}")

    # Prediction History Table
    if st.session_state["pred_history"]:
        st.markdown("### 📋 Prediction History")
        hist_df = pd.DataFrame(st.session_state["pred_history"])
        st.dataframe(hist_df)

        # Download History Button
        csv = hist_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Prediction History to CSV",
            data=csv,
            file_name=f"car_price_predictions_history_{datetime.now().strftime('%Y%m%d%H%M%S')}.csv",
            mime="text/csv"
        )

# ---------------------------------------------------------------------------
# TAB 3: MODEL PERFORMANCE
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("📈 Model Evaluation Results")

    # Load comparison JSON if exists
    comparison_file = PROJECT_ROOT / "results" / "model_comparison.json"
    if comparison_file.exists():
        with open(comparison_file) as f:
            comparison = json.load(f)

        comp_df = pd.DataFrame(comparison).T
        st.dataframe(comp_df.style.highlight_max(subset=["R2", "Explained_Variance"], color="#D4EFDF")
                     .highlight_min(subset=["MAE", "RMSE", "MAPE"], color="#FADBD8"))

        # Bar chart comparison
        fig_r2 = px.bar(
            comp_df.reset_index(), x="index", y="R2",
            title="Model R2 Comparison Score (Higher is Better)",
            labels={"index": "Model", "R2": "R2 Score"},
            color="R2", color_continuous_scale="Blues"
        )
        st.plotly_chart(fig_r2, use_container_width=True)

        fig_mae = px.bar(
            comp_df.reset_index(), x="index", y="MAE",
            title="Mean Absolute Error (Lower is Better)",
            labels={"index": "Model", "MAE": "MAE (INR)"},
            color="MAE", color_continuous_scale="Reds_r"
        )
        st.plotly_chart(fig_mae, use_container_width=True)

    else:
        st.info("Run model training to populate comparison metrics.")

# ---------------------------------------------------------------------------
# TAB 4: FEATURE IMPORTANCE
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("🔍 Feature Importance & SHAP Insights")

    feat_imp_file = OUTPUTS_DIR / "feature_importance.csv"
    if feat_imp_file.exists():
        feat_df = pd.read_csv(feat_imp_file)
        fig_feat = px.bar(
            feat_df.head(15), x="Importance", y="Feature", orientation="h",
            title="Top 15 Feature Importances (Tree Model)",
            color="Importance", color_continuous_scale="Purples"
        )
        fig_feat.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig_feat, use_container_width=True)
    else:
        st.info("Feature importance data not found. Run model training first.")

    # Show SHAP summary plot if exists
    shap_plot = OUTPUTS_DIR / "shap_summary_plot.png"
    if shap_plot.exists():
        st.markdown("### SHAP Summary Plot (Feature Impact Details)")
        st.image(str(shap_plot), caption="SHAP Summary Plot showing positive and negative feature contribution directions.")
