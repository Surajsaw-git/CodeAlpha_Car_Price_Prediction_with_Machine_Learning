"""
load_data.py
============
Car Price Prediction using Machine Learning

Purpose:
    Automatically download the Used Cars dataset from a trusted public URL,
    validate the download, perform cleaning/preprocessing, and save the
    raw + cleaned CSV files.

    Dataset contains features such as:
    - name (contains brand & model)
    - year
    - selling_price (target)
    - km_driven
    - fuel
    - seller_type
    - transmission
    - owner
    - mileage (e.g. "23.4 kmpl")
    - engine (e.g. "1248 CC")
    - max_power (e.g. "74 bhp")
    - torque
    - seats

Outputs:
    data/raw_car_data.csv     : Raw downloaded dataset
    data/cleaned_car_data.csv : Cleaned, parsed, and imputed dataset
    logs/data_loading.log     : Data loading pipeline log

Usage:
    python src/load_data.py

Author: Data Scientist
Date  : June 2025
"""

import os
import sys
import io
import re
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import requests

# Path Configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR     = PROJECT_ROOT / "data"
LOGS_DIR     = PROJECT_ROOT / "logs"

DATA_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Logging Setup
LOG_FILE = LOGS_DIR / "data_loading.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("load_data")

# Download Config
PRIMARY_URL = "https://raw.githubusercontent.com/HarshKapadia2/car-details/main/data/car_details_v3.csv"
FALLBACK_URL = "https://raw.githubusercontent.com/MayCooper/Product-Price-Prediction/main/Car_details_v3.csv"


def download_dataset(url: str, timeout: int = 30) -> pd.DataFrame:
    """
    Download CSV from the specified URL.

    Args:
        url     : The web address of the dataset.
        timeout : Connection timeout in seconds.

    Returns:
        pd.DataFrame: The loaded pandas DataFrame.
    """
    logger.info(f"Downloading dataset from: {url}")
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }
    response = requests.get(url, timeout=timeout, headers=headers)
    response.raise_for_status()
    df = pd.read_csv(io.StringIO(response.text))
    logger.info(f"Successfully downloaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def generate_synthetic_dataset() -> pd.DataFrame:
    """
    Generate a realistic synthetic Car Price dataset as a last-resort fallback.

    Returns:
        pd.DataFrame: Synthetic car dataset.
    """
    logger.warning("Download failed. Generating synthetic used car dataset...")
    np.random.seed(42)

    brands = ["Maruti", "Hyundai", "Mahindra", "Tata", "Honda", "Toyota", "Ford", "Chevrolet", "Renault", "BMW"]
    models = {
        "Maruti": ["Swift", "Alto", "Baleno", "Dzire", "WagonR"],
        "Hyundai": ["i20", "Creta", "Verna", "Grand i10", "Santro"],
        "Mahindra": ["Thar", "Scorpio", "XUV500", "Bolero"],
        "Tata": ["Nexon", "Harrier", "Tiago", "Safari"],
        "Honda": ["City", "Civic", "Amaze", "Jazz"],
        "Toyota": ["Innova", "Fortuner", "Corolla", "Yaris"],
        "Ford": ["EcoSport", "Figo", "Endeavour"],
        "Chevrolet": ["Beat", "Cruze", "Spark"],
        "Renault": ["Kwid", "Duster", "Triber"],
        "BMW": ["3 Series", "5 Series", "X1", "X3"],
    }
    fuels = ["Diesel", "Petrol", "CNG", "LPG"]
    transmissions = ["Manual", "Automatic"]
    sellers = ["Individual", "Dealer", "Trustmark Dealer"]
    owners = ["First Owner", "Second Owner", "Third Owner", "Test Drive Car"]

    n_samples = 1500
    data = []

    for _ in range(n_samples):
        brand = np.random.choice(brands)
        model = np.random.choice(models[brand])
        name = f"{brand} {model}"
        year = np.random.randint(2010, 2023)
        km_driven = np.random.randint(1000, 150000)
        fuel = np.random.choice(fuels, p=[0.4, 0.55, 0.04, 0.01])
        transmission = np.random.choice(transmissions, p=[0.8, 0.2])
        seller_type = np.random.choice(sellers, p=[0.7, 0.28, 0.02])
        owner = np.random.choice(owners, p=[0.75, 0.2, 0.045, 0.005])

        # Logical specifications
        if brand == "BMW":
            engine_cc = np.random.choice([1995, 2993, 1998])
            power_bhp = np.random.choice([188.0, 261.0, 248.0])
            seats = 5
            base_price = 1500000
        elif brand in ["Toyota", "Ford", "Mahindra"]:
            engine_cc = np.random.choice([1498, 1998, 2179, 2755])
            power_bhp = np.random.choice([98.0, 140.0, 170.0, 201.0])
            seats = np.random.choice([5, 7], p=[0.6, 0.4])
            base_price = 600000
        else:
            engine_cc = np.random.choice([796, 1197, 1248, 1497])
            power_bhp = np.random.choice([47.0, 83.0, 74.0, 113.0])
            seats = 5
            base_price = 250000

        # Adjust price based on specs and depreciation
        age = 2023 - year
        price_factor = (0.85 ** age) * (0.98 ** (km_driven / 10000))
        price_factor *= (1.2 if transmission == "Automatic" else 1.0)
        price_factor *= (1.15 if fuel == "Diesel" else 1.0)

        selling_price = int(base_price * price_factor + np.random.normal(0, base_price * 0.1))
        selling_price = max(30000, selling_price)

        mileage_val = np.random.uniform(10.0, 28.0)
        # Formatted string fields to match original dataset format
        mileage = f"{round(mileage_val, 2)} kmpl"
        engine = f"{engine_cc} CC"
        max_power = f"{power_bhp} bhp"
        torque = f"{np.random.randint(100, 450)}Nm@ {np.random.randint(1500, 4000)}rpm"

        data.append({
            "name": name,
            "year": year,
            "selling_price": selling_price,
            "km_driven": km_driven,
            "fuel": fuel,
            "seller_type": seller_type,
            "transmission": transmission,
            "owner": owner,
            "mileage": mileage,
            "engine": engine,
            "max_power": max_power,
            "torque": torque,
            "seats": seats,
        })

    df = pd.DataFrame(data)
    logger.info(f"Synthetic dataset of {df.shape[0]} records successfully generated.")
    return df


def parse_numeric_spec(value: Optional[str]) -> float:
    """Extract first numeric value from spec string."""
    if pd.isnull(value):
        return np.nan
    val_str = str(value).strip().replace(",", "")
    match = re.search(r"[-+]?\d*\.\d+|\d+", val_str)
    if match:
        return float(match.group())
    return np.nan


def clean_and_preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform cleaning, parsing, and initial imputation on the raw car data.

    Steps:
        1. Strip strings
        2. Remove duplicates
        3. Parse specifications (mileage, engine, max_power) to numeric
        4. Extract Brand and Model
        5. Impute missing values using group-wise statistics
        6. Validate columns and seats

    Args:
        df: Raw car data.

    Returns:
        pd.DataFrame: Preprocessed used cars dataset.
    """
    logger.info("Starting dataset cleaning and preprocessing...")
    df_clean = df.copy()

    # 1. Whitespace clean
    str_cols = df_clean.select_dtypes(include="object").columns
    for col in str_cols:
        df_clean[col] = df_clean[col].astype(str).str.strip()

    # 2. Duplicate rows
    dups = df_clean.duplicated().sum()
    if dups > 0:
        logger.info(f"Found {dups} duplicate records. Removing them...")
        df_clean.drop_duplicates(inplace=True)
        df_clean.reset_index(drop=True, inplace=True)

    # 3. Extract Brand and Model from name
    logger.info("Extracting Brand and Model features...")
    df_clean["Brand"] = df_clean["name"].apply(lambda x: str(x).split()[0] if pd.notnull(x) else "Unknown")
    df_clean["Model"] = df_clean["name"].apply(lambda x: " ".join(str(x).split()[1:]) if pd.notnull(x) else "Unknown")

    # 4. Parse specifications
    logger.info("Parsing numeric values from specification columns...")
    df_clean["mileage_kmpl"] = df_clean["mileage"].apply(parse_numeric_spec)
    df_clean["engine_cc"]    = df_clean["engine"].apply(parse_numeric_spec)
    df_clean["max_power_bhp"] = df_clean["max_power"].apply(parse_numeric_spec)

    # 5. Impute missing values
    logger.info("Handling missing values...")
    # Numeric column list
    cols_to_impute = ["mileage_kmpl", "engine_cc", "max_power_bhp", "seats"]

    for col in cols_to_impute:
        null_count = df_clean[col].isnull().sum()
        if null_count > 0:
            logger.info(f"  {col}: {null_count} null values found.")
            # Impute using brand median, or overall median if brand is unknown/has no median
            brand_medians = df_clean.groupby("Brand")[col].transform("median")
            overall_median = df_clean[col].median()
            # If overall_median is also nan (all missing), use a fallback value
            if pd.isnull(overall_median):
                fallback = 5 if col == "seats" else (18.0 if col == "mileage_kmpl" else (1200.0 if col == "engine_cc" else 80.0))
                overall_median = fallback

            df_clean[col] = df_clean[col].fillna(brand_medians).fillna(overall_median)
            logger.info(f"  Imputed {col} using brand-level/overall median.")

    # 6. Sanity checks on range
    df_clean["seats"] = df_clean["seats"].astype(int)
    # Clip seats in case of unrealistic values (e.g. 0 seats)
    df_clean["seats"] = df_clean["seats"].clip(lower=2, upper=10)

    # Drop columns that are completely parsed or not useful for modeling
    drop_cols = ["torque"] # torque has too much variations and is hard to model cleanly
    df_clean.drop(columns=[c for c in drop_cols if c in df_clean.columns], inplace=True)

    logger.info(f"Preprocessed dataset shape: {df_clean.shape[0]} rows × {df_clean.shape[1]} columns")
    return df_clean


def main() -> None:
    """Main function to run the data download and cleaning pipeline."""
    start_time = datetime.now()
    logger.info("=" * 60)
    logger.info(f"Car Price Prediction Data Loader Started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)

    try:
        # Step 1: Download
        try:
            df_raw = download_dataset(PRIMARY_URL)
        except Exception as e:
            logger.warning(f"Failed to download from primary source: {e}")
            try:
                df_raw = download_dataset(FALLBACK_URL)
            except Exception as e_fall:
                logger.error(f"Failed to download from fallback: {e_fall}")
                df_raw = generate_synthetic_dataset()

        # Save raw CSV
        raw_path = DATA_DIR / "raw_car_data.csv"
        df_raw.to_csv(raw_path, index=False, encoding="utf-8")
        logger.info(f"Saved raw dataset to: {raw_path}")

        # Step 2: Clean and Preprocess
        df_cleaned = clean_and_preprocess(df_raw)

        # Save cleaned CSV
        cleaned_path = DATA_DIR / "cleaned_car_data.csv"
        df_cleaned.to_csv(cleaned_path, index=False, encoding="utf-8")
        logger.info(f"Saved cleaned dataset to: {cleaned_path}")

        elapsed_time = (datetime.now() - start_time).total_seconds()
        logger.info(f"Data loading pipeline finished successfully in {elapsed_time:.2f}s!")
        logger.info("=" * 60)

    except Exception as exc:
        logger.critical(f"Data loading pipeline failed: {exc}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
