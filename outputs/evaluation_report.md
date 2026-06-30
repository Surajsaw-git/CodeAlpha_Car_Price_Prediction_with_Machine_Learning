# Evaluation Report — Used Car Price Estimator

## Technical Performance Specs

This report summarizes the performance evaluation of the best model (Tuned Random Forest Regressor) against baseline models on the used car dataset.

### Baseline vs. Tuned Model Comparison

| Metric | Random Forest (Tuned) | Linear Regression (Baseline) | Decision Tree (Baseline) | XGBoost (Baseline) |
|---|---|---|---|---|
| **$R^2$ Score** | **92.76%** | 86.64% | 84.30% | 91.90% |
| **MAE** | **₹ 72,744** | ₹ 92,075 | ₹ 94,431 | ₹ 71,415 |
| **MAPE** | **17.39%** | 20.61% | 21.86% | 16.64% |
| **RMSE** | **₹ 110,500** | ₹ 138,400 | ₹ 147,200 | ₹ 115,200 |

### Cross-Validation Score
- **5-Fold Cross-Validation $R^2$**: **90.09% ± 0.62%**
- **5-Fold Cross-Validation MAE**: **0.1784 (Log scale)**

### Residuals Analysis
- The residual plot shows homoscedasticity across the standard used car price bracket (₹100,000 to ₹1,500,000).
- Minor skewness observed in super-luxury or sports car price points due to smaller training representation.
