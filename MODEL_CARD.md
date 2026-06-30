# Model Card — Used Car Price Estimator

This model card describes the trained regressor used for estimating used car prices.

---

## 📝 Model Details

- **Model Type**: Random Forest Regressor (Tuned Ensemble of Decision Trees)
- **Trained By**: Data Scientist
- **Version**: 1.0.0
- **Release Date**: June 2025
- **Features Input**:
  - `Brand`: One-Hot encoded strings (e.g. Maruti, Hyundai, Toyota)
  - `fuel`: Petrol, Diesel, CNG, LPG
  - `seller_type`: Individual, Dealer, Trustmark Dealer
  - `transmission`: Manual, Automatic
  - `owner`: First Owner, Second Owner, Third Owner, Test Drive Car, etc.
  - `Car_Age`: Current Year - year of manufacture
  - `km_driven`: Total mileage run
  - `mileage_kmpl`: Fuel efficiency
  - `engine_cc`: Engine displacement
  - `max_power_bhp`: Engine power
  - `seats`: Seating count
- **Preprocessing Pipeline**: standard scaling for numeric features, One-Hot encoding for categorical features. Target values are log-transformed ($y_{train} = \log(1 + y)$) during training to stabilize variance.

---

## 🎯 Intended Use

- **Primary Intended Use**: Fast, objective fair-market price valuation of used cars in India.
- **Intended Users**: Auto dealerships, used car marketplaces, auto lenders, insurance underwriters, and private buyers.
- **Out of Scope**: Classic vintage cars (>20 years old), specialized commercial utility vehicles (trucks, buses), or heavily customized vehicles.

---

## 📊 Model Factors & Data

- **Training Dataset**: Used Cars Dataset with 6,926 records.
- **Target Variable**: `selling_price` (INR)
- **Evaluation Splits**: 80% Training, 20% Testing.

---

## 📈 Evaluation Metrics

The model was evaluated using standard regression criteria.

| Metric | Cross-Validation Score (Mean) | Test Set Score |
|---|---|---|
| **$R^2$ Score** | **90.09%** | **92.76%** |
| **MAE** | ₹ 0.178 (log scale) | **₹ 72,744** |
| **MAPE** | — | **17.39%** |
| **RMSE** | — | **₹ 110,500** |

---

## ⚠️ Caveats & Limitations

- **Luxury Segment**: Underpredicts premium luxury vehicles (>₹ 3,000,000) due to right-skewed pricing and lower record counts.
- **Market Dynamics**: Does not capture real-time inflation, parts shortages, or local fuel tax changes.
- **Regional Bias**: Dataset is mostly representative of the Indian market.
