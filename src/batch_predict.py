"""
batch_predict.py
================
Car Price Prediction using Machine Learning

Purpose:
    Perform batch predictions on an input CSV file and export the predictions
    to an output CSV file.

Usage:
    python src/batch_predict.py --input data/sample_prediction_input.csv --output outputs/sample_prediction_output.csv

Author: Data Scientist
Date  : June 2025
"""

import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

# Config
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.predict import load_model_artifacts

LOGS_DIR     = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(exist_ok=True)

# Logging
LOG_FILE = LOGS_DIR / "batch_predict.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger("batch_predict")


def perform_batch_prediction(input_path: str, output_path: str) -> None:
    """
    Load input CSV, execute batch prediction using the trained model,
    and save the results to the output path.

    Args:
        input_path  : Path to input CSV file.
        output_path : Path to save predictions CSV.
    """
    logger.info(f"Starting batch prediction. Input: {input_path} | Output: {output_path}")

    # Load artifacts
    model, preprocessor = load_model_artifacts()

    # Load input CSV
    df = pd.read_csv(input_path)
    logger.info(f"Loaded batch input file containing {df.shape[0]} rows.")

    # Validate/align columns
    # We expect raw or cleaned columns: name/Brand, year, km_driven, fuel, transmission, owner, mileage, engine, max_power, seats
    df_pred = df.copy()

    # Parse names if Brand/Model are missing
    if "Brand" not in df_pred.columns and "name" in df_pred.columns:
        df_pred["Brand"] = df_pred["name"].apply(lambda x: str(x).split()[0] if pd.notnull(x) else "Unknown")
        df_pred["Model"] = df_pred["name"].apply(lambda x: " ".join(str(x).split()[1:]) if pd.notnull(x) else "Unknown")

    # Compute Car Age
    current_year = datetime.now().year
    if "Car_Age" not in df_pred.columns:
        if "year" in df_pred.columns:
            df_pred["Car_Age"] = current_year - df_pred["year"]
        else:
            df_pred["Car_Age"] = 5.0  # fallback

    # Parse specifications if string format is present
    from src.load_data import parse_numeric_spec

    spec_mapping = {
        "mileage_kmpl": "mileage",
        "engine_cc": "engine",
        "max_power_bhp": "max_power"
    }
    for dest, src_col in spec_mapping.items():
        if dest not in df_pred.columns:
            if src_col in df_pred.columns:
                df_pred[dest] = df_pred[src_col].apply(parse_numeric_spec)
            else:
                df_pred[dest] = np.nan

    # Fill nans if any
    fill_defaults = {
        "mileage_kmpl": 18.0,
        "engine_cc": 1200.0,
        "max_power_bhp": 80.0,
        "seats": 5
    }
    for c, val in fill_defaults.items():
        df_pred[c] = df_pred[c].fillna(val)

    # Standardize columns for pipeline
    X_batch = df_pred[["Brand", "fuel", "seller_type", "transmission", "owner",
                       "Car_Age", "km_driven", "mileage_kmpl", "engine_cc", "max_power_bhp", "seats"]]

    # Run predictions (expm1 log output)
    log_predictions = model.predict(X_batch)
    predictions = np.expm1(log_predictions)

    # Attach predictions
    df["predicted_selling_price"] = np.round(predictions, 2)

    # Save output CSV
    out_dir = Path(output_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Batch prediction completed. Saved results to {output_path}")


def create_sample_input_csv(dest_path: str) -> None:
    """Create a sample input CSV file to demonstrate the batch predict functionality."""
    samples = [
        {
            "name": "Maruti Swift LDI",
            "year": 2017,
            "km_driven": 60000,
            "fuel": "Diesel",
            "seller_type": "Individual",
            "transmission": "Manual",
            "owner": "First Owner",
            "mileage": "28.4 kmpl",
            "engine": "1248 CC",
            "max_power": "74 bhp",
            "seats": 5
        },
        {
            "name": "Hyundai Creta 1.6 VTVT",
            "year": 2019,
            "km_driven": 35000,
            "fuel": "Petrol",
            "seller_type": "Dealer",
            "transmission": "Manual",
            "owner": "First Owner",
            "mileage": "15.8 kmpl",
            "engine": "1591 CC",
            "max_power": "121.3 bhp",
            "seats": 5
        },
        {
            "name": "Toyota Fortuner 2.8 4WD",
            "year": 2021,
            "km_driven": 20000,
            "fuel": "Diesel",
            "seller_type": "Dealer",
            "transmission": "Automatic",
            "owner": "First Owner",
            "mileage": "14.2 kmpl",
            "engine": "2755 CC",
            "max_power": "201.15 bhp",
            "seats": 7
        },
        {
            "name": "Honda City i-VTEC V",
            "year": 2015,
            "km_driven": 85000,
            "fuel": "Petrol",
            "seller_type": "Individual",
            "transmission": "Manual",
            "owner": "Second Owner",
            "mileage": "17.4 kmpl",
            "engine": "1497 CC",
            "max_power": "117.3 bhp",
            "seats": 5
        }
    ]
    df = pd.DataFrame(samples)
    Path(dest_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest_path, index=False)
    logger.info(f"Sample input CSV created at: {dest_path}")


def main() -> None:
    """Main command-line entry point."""
    parser = argparse.ArgumentParser(description="Batch prediction tool for car price model")
    parser.add_argument("--input", type=str, default="data/sample_prediction_input.csv", help="Path to input CSV file")
    parser.add_argument("--output", type=str, default="outputs/sample_prediction_output.csv", help="Path to output CSV file")
    args = parser.parse_args()

    # Create sample file if it doesn't exist
    if not Path(args.input).exists() and args.input == "data/sample_prediction_input.csv":
        create_sample_input_csv(args.input)

    try:
        perform_batch_prediction(args.input, args.output)
    except Exception as e:
        logger.error(f"Batch prediction pipeline failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
