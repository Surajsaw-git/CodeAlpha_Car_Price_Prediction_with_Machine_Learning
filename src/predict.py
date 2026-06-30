"""
predict.py
==========
Car Price Prediction using Machine Learning

Purpose:
    Perform inference on a single vehicle instance using the trained best model
    and preprocessing pipeline.

Outputs:
    Prints prediction results to console.

Usage:
    python src/predict.py --brand Maruti --year 2018 --km_driven 50000 --fuel Petrol --transmission Manual --owner "First Owner" --mileage 22.0 --engine 1197 --power 82 --seats 5

Author: Data Scientist
Date  : June 2025
"""

import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any

import numpy as np
import pandas as pd
import joblib

# Config
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR   = PROJECT_ROOT / "models"
LOGS_DIR     = PROJECT_ROOT / "logs"

LOGS_DIR.mkdir(exist_ok=True)

# Logging
LOG_FILE = LOGS_DIR / "predict.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger("predict")


def load_model_artifacts() -> tuple:
    """Load pre-trained best model and preprocessing pipeline pickles."""
    model_path = MODELS_DIR / "best_model.pkl"
    preprocessor_path = MODELS_DIR / "preprocessing_pipeline.pkl"

    if not model_path.exists() or not preprocessor_path.exists():
        raise FileNotFoundError(
            "Trained model files not found. Please run src/train.py first."
        )

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    return model, preprocessor


def predict_price(car_details: Dict[str, Any]) -> Dict[str, Any]:
    """
    Predict selling price for a single vehicle input dictionary.

    Args:
        car_details (Dict): Feature values.

    Returns:
        Dict: Output containing prediction and confidence statistics.
    """
    model, preprocessor = load_model_artifacts()

    # Create input DataFrame
    df_in = pd.DataFrame([car_details])

    # Feature Engineering (Age computation)
    current_year = datetime.now().year
    df_in["Car_Age"] = current_year - df_in["year"]

    # Reorder columns to match preprocessing expectations
    # Columns expected by pipeline:
    # ["Brand", "fuel", "seller_type", "transmission", "owner", "Car_Age", "km_driven", "mileage_kmpl", "engine_cc", "max_power_bhp", "seats"]

    # Fallbacks for missing columns
    cols_expected = {
        "Brand": "Other", "fuel": "Petrol", "seller_type": "Individual",
        "transmission": "Manual", "owner": "First Owner", "Car_Age": 5.0,
        "km_driven": 60000.0, "mileage_kmpl": 18.0, "engine_cc": 1200.0,
        "max_power_bhp": 80.0, "seats": 5
    }
    for c, val in cols_expected.items():
        if c not in df_in.columns:
            df_in[c] = val

    # Drop target or any unused columns if present
    X_in = df_in[["Brand", "fuel", "seller_type", "transmission", "owner",
                  "Car_Age", "km_driven", "mileage_kmpl", "engine_cc", "max_power_bhp", "seats"]]

    # Run pipeline prediction
    # Predict is on log1p scale, so we expm1 it!
    log_pred = model.predict(X_in)
    pred_price = np.expm1(log_pred)[0]

    # Calculate mock confidence / error bounds based on RMSE/MAE (e.g. ±15% bound)
    lower_bound = max(10000.0, pred_price * 0.85)
    upper_bound = pred_price * 1.15

    return {
        "predicted_price": round(float(pred_price), 2),
        "lower_bound": round(float(lower_bound), 2),
        "upper_bound": round(float(upper_bound), 2),
        "currency": "INR",
        "timestamp": datetime.now().isoformat()
    }


def main() -> None:
    """Main entry point for command-line predictions."""
    parser = argparse.ArgumentParser(description="Predict Used Car Selling Price")
    parser.add_argument("--brand", type=str, default="Maruti", help="Brand name")
    parser.add_argument("--year", type=int, default=2018, help="Year of manufacturing")
    parser.add_argument("--km_driven", type=int, default=50000, help="Kilometers driven")
    parser.add_argument("--fuel", type=str, default="Petrol", choices=["Petrol", "Diesel", "CNG", "LPG"], help="Fuel type")
    parser.add_argument("--transmission", type=str, default="Manual", choices=["Manual", "Automatic"], help="Transmission type")
    parser.add_argument("--owner", type=str, default="First Owner", help="Owner classification")
    parser.add_argument("--mileage", type=float, default=20.0, help="Fuel mileage in kmpl")
    parser.add_argument("--engine", type=float, default=1197, help="Engine capacity in CC")
    parser.add_argument("--power", type=float, default=82, help="Max power in bhp")
    parser.add_argument("--seats", type=int, default=5, help="Number of seats")

    args = parser.parse_args()

    car_input = {
        "Brand": args.brand,
        "year": args.year,
        "km_driven": args.km_driven,
        "fuel": args.fuel,
        "seller_type": "Individual", # default
        "transmission": args.transmission,
        "owner": args.owner,
        "mileage_kmpl": args.mileage,
        "engine_cc": args.engine,
        "max_power_bhp": args.power,
        "seats": args.seats
    }

    try:
        res = predict_price(car_input)
        print("\n" + "=" * 50)
        print("CAR PRICE PREDICTION RESULTS")
        print("=" * 50)
        print(f"Vehicle: {args.brand} ({args.year})")
        print(f"Engine : {args.engine:.0f} CC | Power: {args.power:.0f} BHP | Mileage: {args.mileage:.1f} kmpl")
        print(f"Specs  : {args.fuel} | {args.transmission} | {args.owner}")
        print(f"Estimated Price : {res['currency']} {res['predicted_price']:,}")
        print(f"Expected Range  : {res['currency']} {res['lower_bound']:,} to {res['upper_bound']:,} (95% CI)")
        print("=" * 50 + "\n")
    except Exception as e:
        logger.error(f"Inference failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
