"""
api.py
======
Car Price Prediction using Machine Learning

Purpose:
    FastAPI web prediction API for used car price estimations.

Usage:
    uvicorn src.api:app --host 0.0.0.0 --port 8000

Author: Data Scientist
Date  : June 2025
"""

import sys
import logging
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import predict_price, load_model_artifacts

# App Setup
app = FastAPI(
    title="Car Price Prediction API",
    description="Production-grade API for estimating used car selling prices.",
    version="1.0.0"
)

# Logger
logger = logging.getLogger("api")


# ===========================================================================
# PYDANTIC SCHEMAS
# ===========================================================================

class CarInput(BaseModel):
    brand: str = Field(..., example="Maruti")
    year: int = Field(..., ge=1900, le=datetime.now().year, example=2018)
    km_driven: int = Field(..., ge=0, example=50000)
    fuel: str = Field(..., example="Petrol")
    transmission: str = Field(..., example="Manual")
    owner: str = Field(..., example="First Owner")
    mileage: float = Field(..., ge=0, example=22.0)
    engine: float = Field(..., ge=0, example=1197)
    power: float = Field(..., ge=0, example=82)
    seats: int = Field(5, ge=2, le=10, example=5)


class BatchInput(BaseModel):
    inputs: List[CarInput]


# ===========================================================================
# ENDPOINTS
# ===========================================================================

@app.get("/")
def read_root():
    """Health check endpoint returning API metadata."""
    try:
        model, _ = load_model_artifacts()
        status = "healthy"
        model_name = model.named_steps["regressor"].__class__.__name__
    except Exception as e:
        status = f"unhealthy: {e}"
        model_name = "unknown"

    return {
        "status": status,
        "app_title": app.title,
        "model_loaded": model_name,
        "version": app.version,
        "timestamp": datetime.now().isoformat()
    }


@app.post("/predict")
def predict_single(car: CarInput):
    """Predict the selling price of a single used car."""
    car_dict = {
        "Brand": car.brand,
        "year": car.year,
        "km_driven": car.km_driven,
        "fuel": car.fuel,
        "seller_type": "Individual",
        "transmission": car.transmission,
        "owner": car.owner,
        "mileage_kmpl": car.mileage,
        "engine_cc": car.engine,
        "max_power_bhp": car.power,
        "seats": car.seats
    }

    try:
        result = predict_price(car_dict)
        return result
    except Exception as e:
        logger.error(f"Single prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")


@app.post("/predict_batch")
def predict_batch(payload: BatchInput):
    """Predict the selling price of multiple used cars in a single batch request."""
    results = []
    for item in payload.inputs:
        car_dict = {
            "Brand": item.brand,
            "year": item.year,
            "km_driven": item.km_driven,
            "fuel": item.fuel,
            "seller_type": "Individual",
            "transmission": item.transmission,
            "owner": item.owner,
            "mileage_kmpl": item.mileage,
            "engine_cc": item.engine,
            "max_power_bhp": item.power,
            "seats": item.seats
        }
        try:
            res = predict_price(car_dict)
            results.append(res)
        except Exception as e:
            logger.error(f"Batch item prediction failed: {e}")
            results.append({"error": str(e)})

    return {"predictions": results, "count": len(results)}
