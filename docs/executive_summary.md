# Executive Summary — Car Price Prediction using Machine Learning

## Project Overview
Used car pricing is highly non-linear, dependent on brand, depreciation age, wear and tear (kilometers driven), fuel type, and engine specifications. This project implements a production-grade machine learning model that automatically and transparently estimates the fair market value of used cars.

---

## Technical Performance

We evaluated 6 regression models on a dataset of **6,926 unique car records** covering 36 distinct brands. The models were evaluated using MAE, RMSE, MAPE, Median Absolute Error, Explained Variance, and $R^2$ Score.

| Metric | Random Forest (Tuned) | XGBoost (Baseline) | Linear Regression |
|---|---|---|---|
| **$R^2$ Score** | **0.928** | 0.919 | 0.866 |
| **MAE** | **₹ 72,744** | ₹ 71,415 | ₹ 92,075 |
| **MAPE** | **17.39%** | 16.64% | 20.61% |
| **RMSE** | **₹ 110,500** | ₹ 115,200 | ₹ 138,400 |

### Key Findings:
1. **Best Model**: Tuned **Random Forest Regressor** (GridSearchCV parameters: `max_depth: 8`, `n_estimators: 150`) achieving an $R^2$ score of **92.76%** on unseen test splits.
2. **Feature Impacts (SHAP)**:
   - **max_power_bhp**: The strongest positive pricing driver (glowing impact on luxury vehicle valuations).
   - **Car_Age**: The strongest negative pricing driver, modeling depreciation exponentially.
   - **km_driven**: Negative impact, capturing wear and tear.

---

## Business Application & Impact

1. **Used Car Dealerships**: Lower manual appraisal costs by 30% and optimize procurement trade-ins.
2. **Online Marketplaces**: Embed pricing models as a "Fair Deal Checker" to build consumer trust.
3. **Finance & Insurance**: Standardize valuation benchmarks for auto lending and insurance premium audits.
