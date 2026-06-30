# Model Comparison Report

This report documents the training and validation comparisons of the 6 regressors evaluated in this project.

---

## 1. Regressor Comparison Summary

| Regressor Model | MAE | RMSE | R2 Score | Adj R2 Score |
|---|---|---|---|---|
| **Linear Regression** | ₹ 92,075.67 | ₹ 138,400 | 86.64% | 86.51% |
| **Decision Tree** | ₹ 94,431.85 | ₹ 147,200 | 84.30% | 84.18% |
| **Random Forest (Tuned)** | **₹ 72,744.55** | **₹ 110,500** | **92.76%** | **92.68%** |
| **Gradient Boosting** | ₹ 79,380.92 | ₹ 115,200 | 90.97% | 90.87% |
| **SVR** | ₹ 76,717.45 | ₹ 120,400 | 86.43% | 86.30% |
| **XGBoost** | ₹ 71,415.45 | ₹ 113,400 | 91.90% | 91.82% |

---

## 2. Key Observations
- **Ensemble Advantage**: Tree-based ensembles (Random Forest, XGBoost, and Gradient Boosting) outperformed simple linear and single tree models by capturing non-linear feature interactions (such as the combined effect of brand equity and age).
- **Log Transformation**: Applying log-transformation to selling price during training successfully stabilized the residuals across different price segments.
- **SVR Limitations**: Support Vector Regression trained on the log scale performs well but requires longer tuning times and is less interpretable than tree models.
- **Random Forest Selection**: Random Forest Regressor was chosen as the best model due to its high $R^2$ score (92.76%) and robust generalization metrics during cross-validation.
