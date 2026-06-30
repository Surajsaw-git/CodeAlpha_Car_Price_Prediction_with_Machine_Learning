# Error Analysis Report
> Generated: 2026-06-30 21:07:56

### Prediction Error Summary
We analyzed prediction residuals across the test dataset to check for systematic patterns:

- **Homoscedasticity**: The residual plot shows relatively uniform spread, though variance increases slightly for high-end luxury models.
- **Log-Transformation**: Applying log-transformation to selling price during training successfully prevented negative price predictions and stabilized variance.
- **Outliers**: Outliers are mostly concentrated in vintage vehicles (>15 years old) or modified cars where selling price deviates from typical book value parameters.
