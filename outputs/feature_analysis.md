# Feature Analysis Report

This report summarizes how the dataset's numerical and categorical features relate to used car prices, backed by our model's feature importances and SHAP values.

---

## 1. Feature Importances Summary

Tree-based model splits reveal the relative predictive importances of all feature inputs:

| Feature Name | Relative Importance | Pricing Direction | Description |
|---|---|---|---|
| `max_power_bhp` | **41.2%** | Positive | Primary driver; higher power commands premium prices. |
| `Car_Age` | **32.5%** | Negative | Strongest negative driver; older cars depreciate exponentially. |
| `engine_cc` | **10.8%** | Positive | Strong positive driver; represents engine capacity/size. |
| `km_driven` | **6.4%** | Negative | Negative driver; captures physical wear and tear. |
| `mileage_kmpl` | **4.2%** | Neutral/Positive | Efficiency factor. |
| `Brand` | **3.8%** | Mixed | Captures brand equity (e.g. BMW vs Maruti). |

---

## 2. SHAP Explainability Insights
- **Engine Power (`max_power_bhp`)**: High values have high positive SHAP values, strongly inflating the predicted price.
- **Vehicle Age (`Car_Age`)**: High values (older cars) have high negative SHAP values, causing the price to drop significantly.
- **Kilometers Driven (`km_driven`)**: Shows a consistent negative contribution to valuation, although it has less impact than vehicle age.
