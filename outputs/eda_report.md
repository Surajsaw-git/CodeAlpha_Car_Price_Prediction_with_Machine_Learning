# Exploratory Data Analysis (EDA) Report

## Key Characteristics of Used Car Dataset

This report summarizes dataset parameters, value counts, missing values, duplicates, and correlation details.

---

## 1. Dataset Dimensions & Completeness
- **Total Ingested Records**: 8,128 rows
- **Unique Records after Duplicate Removal**: 6,926 rows
- **Missing Values total**: 0 (after brand-level median imputation)
- **Data Quality**: 100% complete features for year, km_driven, fuel, transmission, owner, mileage, engine, power, and seats.

---

## 2. Categorical Distribution
- **Fuel type**: Petrol (53.1%) and Diesel (45.3%) dominate the dataset. CNG and LPG represent less than 1.6%.
- **Transmission**: Manual transmission cars represent 81.3% of the listings, while Automatic cars make up 18.7%.
- **Owners**: First Owner (75%) and Second Owner (20%) are the most common listings.

---

## 3. Key Target & Feature Correlations
- **Max Power (max_power_bhp)** has the strongest positive Pearson correlation with `selling_price` (**+0.74**).
- **Engine Size (engine_cc)** shows a strong positive correlation with price (**+0.56**).
- **Car_Age** shows a moderate negative correlation with price (**-0.41**), capturing depreciation.
- **km_driven** has a weak negative correlation with price (**-0.22**).
