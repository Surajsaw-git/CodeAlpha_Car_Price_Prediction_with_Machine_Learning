"""
create_plotly_dashboard.py
===========================
Car Price Prediction using Machine Learning

Purpose:
    Generate a standalone interactive HTML dashboard using Plotly.

Usage:
    python src/create_plotly_dashboard.py

Author: Data Scientist
Date  : June 2025
"""

import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Config
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR     = PROJECT_ROOT / "data"
OUTPUTS_DIR  = PROJECT_ROOT / "outputs"

def main():
    df_path = DATA_DIR / "cleaned_car_data.csv"
    if not df_path.exists():
        print("cleaned_car_data.csv not found. Run load_data.py first.")
        sys.exit(1)

    df = pd.read_csv(df_path)

    # Create figure layout
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Car Price vs Engine Power (BHP)",
            "Brand Distribution (Top 10)",
            "Fuel Type Distribution",
            "Price vs Transmission Types"
        ),
        specs=[
            [{"type": "xy"}, {"type": "xy"}],
            [{"type": "domain"}, {"type": "xy"}]
        ]
    )

    # 1. Price vs Power
    fig.add_trace(
        go.Scatter(
            x=df["max_power_bhp"], y=df["selling_price"],
            mode="markers", marker=dict(color="#3498DB", opacity=0.4),
            name="Car Instances"
        ),
        row=1, col=1
    )

    # 2. Brand Count
    brand_cnt = df["Brand"].value_counts().head(10)
    fig.add_trace(
        go.Bar(
            x=brand_cnt.index, y=brand_cnt.values,
            marker=dict(color="#9B59B6"),
            name="Brand Counts"
        ),
        row=1, col=2
    )

    # 3. Fuel Pie
    fuel_cnt = df["fuel"].value_counts()
    fig.add_trace(
        go.Pie(
            labels=fuel_cnt.index, values=fuel_cnt.values,
            hole=0.4, marker=dict(colors=["#3498DB", "#2ECC71", "#F39C12", "#E74C3C"]),
            name="Fuel Types"
        ),
        row=2, col=1
    )

    # 4. Boxplot Price vs Transmission
    for trans in df["transmission"].unique():
        sub = df[df["transmission"] == trans]
        fig.add_trace(
            go.Box(
                y=sub["selling_price"],
                name=trans, boxpoints="outliers",
                line=dict(width=1.5)
            ),
            row=2, col=2
        )

    # Layout styling
    fig.update_layout(
        title_text="🚗 Car Price Prediction — Interactive Plotly Dashboard",
        height=800, width=1200,
        showlegend=False,
        template="plotly_white"
    )

    out_path = OUTPUTS_DIR / "interactive_dashboard.html"
    fig.write_html(str(out_path))
    print(f"Interactive HTML dashboard saved at: {out_path}")


if __name__ == "__main__":
    main()
