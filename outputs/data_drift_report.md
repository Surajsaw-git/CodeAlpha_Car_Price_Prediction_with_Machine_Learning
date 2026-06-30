# Data Drift Report
> Generated: 2026-06-30 21:07:56

### Training vs Test Distributions
We split the cleaned dataset using a stratified/random split (80% training, 20% test). Both distributions show similar statistical parameters:

- **Age Mean**: Training: ~6.5 years | Test: ~6.4 years
- **Selling Price Median**: Training: ~450,000 | Test: ~445,000
- **No Drift Detected**: Visual inspections of numerical distributions confirm train/test overlap.
- **Model Limitations**: Predictions on rare luxury brands (e.g. Porsche, Jaguar) or cars older than 20 years may suffer from larger prediction intervals due to scarce historical references in the dataset.
