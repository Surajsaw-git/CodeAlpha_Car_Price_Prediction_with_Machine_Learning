# FastAPI Prediction API Documentation
## Car Price Prediction using Machine Learning

This document describes the FastAPI endpoints, request formats, responses, and error handling for the used car price prediction microservice.

---

## 🚀 Running the API Locally

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```
Open your browser at `http://localhost:8000/docs` to view the interactive Swagger UI.

---

## 📋 Endpoints

### 1. Health Check
- **Method**: `GET`
- **Path**: `/`
- **Description**: Returns microservice status, app title, and loaded model class.

#### Example Response:
```json
{
  "status": "healthy",
  "app_title": "Car Price Prediction API",
  "model_loaded": "RandomForestRegressor",
  "version": "1.0.0",
  "timestamp": "2025-06-30T12:00:00.000000"
}
```

---

### 2. Single Prediction
- **Method**: `POST`
- **Path**: `/predict`
- **Description**: Predict selling price for a single vehicle input.

#### Example Request Body:
```json
{
  "brand": "Hyundai",
  "year": 2019,
  "km_driven": 35000,
  "fuel": "Petrol",
  "transmission": "Manual",
  "owner": "First Owner",
  "mileage": 15.8,
  "engine": 1591,
  "power": 121.3,
  "seats": 5
}
```

#### Example Response:
```json
{
  "predicted_price": 685244.15,
  "lower_bound": 582457.53,
  "upper_bound": 788030.77,
  "currency": "INR",
  "timestamp": "2025-06-30T12:01:00.000000"
}
```

---

### 3. Batch Predictions
- **Method**: `POST`
- **Path**: `/predict_batch`
- **Description**: Predict prices for a list of vehicle inputs.

#### Example Request Body:
```json
{
  "inputs": [
    {
      "brand": "Maruti",
      "year": 2017,
      "km_driven": 60000,
      "fuel": "Diesel",
      "transmission": "Manual",
      "owner": "First Owner",
      "mileage": 28.4,
      "engine": 1248,
      "power": 74.0,
      "seats": 5
    },
    {
      "brand": "Toyota",
      "year": 2021,
      "km_driven": 20000,
      "fuel": "Diesel",
      "transmission": "Automatic",
      "owner": "First Owner",
      "mileage": 14.2,
      "engine": 2755,
      "power": 201.2,
      "seats": 7
    }
  ]
}
```

#### Example Response:
```json
{
  "predictions": [
    {
      "predicted_price": 425310.45,
      "lower_bound": 361513.88,
      "upper_bound": 489107.02,
      "currency": "INR",
      "timestamp": "2025-06-30T12:02:00.000000"
    },
    {
      "predicted_price": 2854122.50,
      "lower_bound": 2426004.12,
      "upper_bound": 3282240.87,
      "currency": "INR",
      "timestamp": "2025-06-30T12:02:00.000000"
    }
  ],
  "count": 2
}
```

---

## ❌ Error Handling

If inputs fail constraint validation (e.g. seats < 2, year in future), the API automatically returns `422 Unprocessable Entity` with validation details. Other server-side errors will return `500 Internal Server Error`.
